//! One redb file holds everything that must survive a restart. Every write is a transaction that is
//! fsynced before it returns, so what `Store` has acknowledged is on disk.
//!
//! Tables (keys -> JSON values):
//!   threads      thread id            -> ThreadMeta
//!   messages     (thread id, n)       -> one chat message, in conversation order
//!   events       seq                  -> Event waiting to run (the queue; due time inside)
//!   processed    event id             -> seq that ran it (dedup: a redelivered event is not run twice)
//!   dlq          seq                  -> Event that failed max_attempts times
//!   replies      seq                  -> Reply nobody has collected yet
//!   invocations  call id              -> a RAP invocation not yet acknowledged by its tool server
//!   toolsets     server url           -> the manifest last read from it
//!   meta         name                 -> u64 counters (seq)

use anyhow::{bail, Context, Result};
use redb::{Database, ReadableDatabase, ReadableTable, ReadableTableMetadata, TableDefinition};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use serde_json::Value;
use std::path::Path;
use crate::routines::{Routine, RoutineOf};

const THREADS: TableDefinition<&str, &[u8]> = TableDefinition::new("threads");
const MESSAGES: TableDefinition<(&str, u64), &[u8]> = TableDefinition::new("messages");
const EVENTS: TableDefinition<u64, &[u8]> = TableDefinition::new("events");
const PROCESSED: TableDefinition<&str, u64> = TableDefinition::new("processed");
const DLQ: TableDefinition<u64, &[u8]> = TableDefinition::new("dlq");
const REPLIES: TableDefinition<u64, &[u8]> = TableDefinition::new("replies");
const INVOCATIONS: TableDefinition<&str, &[u8]> = TableDefinition::new("invocations");
const TOOLSETS: TableDefinition<&str, &[u8]> = TableDefinition::new("toolsets");
const EXPERTS: TableDefinition<&str, &[u8]> = TableDefinition::new("experts");
const META: TableDefinition<&str, u64> = TableDefinition::new("meta");
/// Deleted threads (id -> when, ms): a tool result or a wake-up that arrives after DELETE /threads/{id} must not
/// make the thread again and run a turn on it (FF-CLOSE-409 1569b7d055). A person's message may.
const DELETED: TableDefinition<&str, u64> = TableDefinition::new("deleted");
/// Routines (src/routines.rs), by id.
const ROUTINES: TableDefinition<&str, &[u8]> = TableDefinition::new("routines");
/// How long a deleted thread's tombstone is kept.
const TOMBSTONE_KEEP_MS: u64 = 7 * 24 * 3600 * 1000;

/// The layout of the tables above. Stored under meta "schema": a store written by a newer layout is refused, an older
/// one is migrated step by step in `Store::open` (none needed yet: 1 is the layout every store so far has had).
pub const SCHEMA: u64 = 1;
/// Runs failing in a row before a routine's owner is alerted.
pub const ALERT_ERRORS: u32 = 3;

pub fn now_ms() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0)
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum EventKind {
    /// A person's (or pod-ff's) message.
    User { text: String, #[serde(default)] metadata: Value },
    /// A tool's result, including a sleep's wake-up: `call` is the tool call id the model made.
    /// `images` are data:image/... URLs the tool returned beside its text; the model sees them in a user message
    /// right after the batch's tool messages (a tool message carries text only in the templates).
    ToolResult {
        call: String,
        #[serde(default)]
        provider_call_id: Option<String>,
        text: String,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        images: Vec<String>,
    },
    /// A subscription event a tool posted on its own.
    Subscription { call: String, text: String, #[serde(default)] r#final: bool },
    /// Refocus the thread before its next turn: fold what came before into notes around `focus`.
    Compact { #[serde(default)] focus: Option<String> },
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Event {
    /// Unique per event; what `processed` dedups on. A redriven event keeps it.
    pub id: String,
    pub thread: String,
    /// Not run before this wall-clock time: a sleep is an event with a due time, nothing more.
    pub due_ms: u64,
    pub created_ms: u64,
    pub attempts: u32,
    #[serde(flatten)]
    pub kind: EventKind,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PendingCall {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub provider_call_id: Option<String>,
    /// The arguments JSON the model wrote, so the call can be shown again after a compaction.
    #[serde(default)]
    pub arguments: String,
    /// Wall-clock ms when this call was queued (0 on legacy records).
    #[serde(default)]
    pub created_ms: u64,
    /// True when dispatched to an external HTTP RAP tool server (not sleep/goldfish/local).
    #[serde(default)]
    pub external_rap: bool,
}

/// One refocus: from here on the model sees `summary` in place of the history before `from`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Compaction {
    /// History index the live view starts at.
    pub from: u64,
    pub summary: String,
    #[serde(default)]
    pub focus: Option<String>,
    pub at_ms: u64,
    /// Messages this summary replaced (since the previous `from`).
    pub summarized: u64,
    pub tokens_before: u64,
    /// The summary hit `compact_summary_tokens` and may be missing its end.
    #[serde(default)]
    pub truncated: bool,
    /// The agent's `my/MEMORY.md` as it was at this refocus (threads with the workspace tools), and the thread's
    /// standing duties then (threads with the routine tool): shown in the refocus line under headings added when the
    /// view is rendered, so the facts survive the notes. Stored once, so replaying them costs no cache.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duties: Option<String>,
    /// History ranges `(start, end)` (inclusive) kept verbatim right after the system prefix, ordered by `(survived DESC, start ASC)`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub kept: Vec<(u64, u64)>,
    /// Parallel survival count for each entry in `kept` (how many consecutive refocuses it has survived; 1 = newly kept).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub kept_survived: Vec<u32>,
}

/// A preloaded expert: two messages (documents read, acknowledgement) a thread may start from, after the
/// system prompt. Stored by "name@hash"; a thread pins the version it was born with.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Expert {
    pub name: String,
    pub hash: String,
    pub description: String,
    pub messages: Vec<Value>,
    pub bytes: u64,
    pub loaded_ms: u64,
    /// The tools a thread born from it may call, besides the plain built-ins; None = every tool.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<String>>,
    /// Activation steering every request of a thread born from it carries (strixite `steer`: [{vector, scale,
    /// layer?}]); None = unsteered. Part of its version: the nodes cache steered state under its own key.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub steer: Option<Value>,
    /// Where the steering applies: None/"all" = every row of every request (the reading and every generated
    /// token); "prefix" = the reading only - the nodes steer the prompt rendered from the shared prefix (system
    /// prompt + the expert's messages) and leave the thread's own turns and the model's generation plain
    /// (strixite `steer_scope` {"messages": k}). Part of its version: the two scopes cache under different keys.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub steer_scope: Option<String>,
    /// The model a thread born from it runs on (a node serving it, `node_meta`); None = the config's `model`.
    /// Part of its version: another model reads the same documents into another state.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Per-expert `reasoning_effort` override ("low", "medium", "high", or "" to suppress node defaults).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ThreadMeta {
    pub created_ms: u64,
    pub updated_ms: u64,
    /// The instructions the thread ran under, where they changed: (index of the first message under them, id).
    /// The id is the hash of the system prompt and the thread's tool definitions; their text is in
    /// `<data_dir>/instructions/<id>.json`. Empty for turns before 2026-11-11, which were not recorded.
    #[serde(default)]
    pub instructions: Vec<(u64, String)>,
    /// The node whose prompt cache holds this thread, as given in the config.
    #[serde(default)]
    pub node: Option<String>,
    /// What the first /say carried; every reply carries it back.
    #[serde(default)]
    pub metadata: Value,
    pub messages: u64,
    /// Bytes of stored messages: the only token measure kept (tokens ~ bytes / 4).
    pub bytes: u64,
    /// Tool calls the model made whose results have not arrived.
    #[serde(default)]
    pub pending: Vec<PendingCall>,
    /// Set when a turn ended in an error the thread cannot recover from (context full).
    #[serde(default)]
    pub closed: Option<String>,
    /// The node's own prompt-token count for the last turn, and the bytes / 4 estimate of what was sent then:
    /// their ratio corrects the estimate for the next turn (the tokenizer is denser than 4 bytes a token).
    #[serde(default)]
    pub prompt_tokens: u64,
    #[serde(default)]
    pub prompt_est: u64,
    /// Where the window starts the view (at or past the last refocus's `from`), and how often it has moved.
    #[serde(default)]
    pub window_from: u64,
    #[serde(default)]
    pub window_cuts: u64,
    /// Tool results below this history index that qualify are shown as handles (monotone; moves in batches).
    #[serde(default)]
    pub paged_before: u64,
    /// History indices the model recalled: shown in full however old.
    #[serde(default)]
    pub pinned: Vec<u64>,
    /// Pinned messages below the window's start, set at each cut and shown in the notice region from then on:
    /// a pin means resident (until the next cut), not just "never a handle".
    #[serde(default)]
    pub resident: Vec<u64>,
    /// The thread's images in history order: those before this ordinal are shown as stubs. Moved only at a cut,
    /// a paging batch or a refocus, so fading never breaks the prefix between those named events.
    #[serde(default)]
    pub images_kept_from: u64,
    /// What the newest stored message is: user, tool_result, assistant_text, tool_call or assistant_empty.
    /// A watcher reads "stopped talking" here: assistant_empty, or tool_call with nothing pending.
    #[serde(default)]
    pub last: String,
    /// Refocuses so far, oldest first; the last one shapes the live view.
    #[serde(default)]
    pub compactions: Vec<Compaction>,
    /// "name@hash" of the expert prefix this thread was born with.
    #[serde(default)]
    pub expert: Option<String>,
    /// The tools this thread may call besides the plain built-ins (sleeps, recall, refocus, experts); None = all.
    #[serde(default)]
    pub tools: Option<Vec<String>>,
    /// Set on a goldfish: the elephant's thread and the call its answer returns as.
    #[serde(default)]
    pub goldfish_of: Option<GoldfishOf>,
    /// Set on a routine's fresh run: the routine and its owner. The run closes when it has answered.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub routine_of: Option<RoutineOf>,
    /// When a person last spoke to this thread (a user event not marked synthetic); 0 = never. Idle routines
    /// count from it: `updated_ms` moves on every commit.
    #[serde(default)]
    pub last_person_ms: u64,
    /// How many hand-offs or firings away from a person this thread's current work is: 0 after a person's message,
    /// a hand-off's target gets its sender's + 1, a routine run starts at 1. Past `max_hops` a hand-off is refused.
    #[serde(default)]
    pub hops: u64,
    /// When this thread handed off in the last hour (the `max_handoffs_per_hour` guard).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub handoffs_recent: Vec<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq)]
pub struct GoldfishOf {
    pub thread: String,
    pub call: String,
    #[serde(default)]
    pub provider_call_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Reply {
    pub seq: u64,
    pub thread: String,
    pub text: String,
    #[serde(default)]
    pub reply_to: Option<String>,
    #[serde(default = "default_kind")]
    pub kind: String,
    pub metadata: Value,
    pub created_ms: u64,
}
fn default_kind() -> String { "text".into() }

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Invocation {
    pub call: String,
    pub thread: String,
    pub endpoint: String,
    pub body: Value,
    pub attempts: u32,
    pub created_ms: u64,
    /// Not posted again before this time (backoff after a failed attempt).
    #[serde(default)]
    pub next_ms: u64,
}

/// Everything one slice changes, committed in one transaction after the model answered.
pub struct Commit<'a> {
    pub thread: &'a str,
    pub meta: ThreadMeta,
    pub messages: Vec<Value>,
    pub done: Vec<u64>,
    pub done_ids: Vec<String>,
    pub replies: Vec<(String, Option<String>, String, Value)>,
    pub events: Vec<Event>,
    pub invocations: Vec<Invocation>,
    /// Threads the slice starts (its goldfish), made in the same transaction as their first events: a slice that
    /// fails or is cancelled before its commit leaves none behind.
    pub new_threads: Vec<(String, ThreadMeta)>,
    /// A routine run that answered: its routine records the result and is free to fire again, in this transaction.
    pub run_done: Option<RunDone>,
}

/// What a routine's fresh run ended with.
#[derive(Debug, Clone)]
pub struct RunDone {
    pub routine: String,
    pub thread: String,
    pub result: Option<String>,
    pub error: Option<String>,
}

/// What firing a routine starts: its fresh run's thread, and the events to queue.
pub struct Firing {
    pub thread: Option<(String, ThreadMeta)>,
    pub events: Vec<Event>,
}

pub struct Store {
    db: Database,
    transcripts: Option<Transcripts>,
}

/// Each thread's session log (config `transcript_dir`): the messages the store committed, one JSON line each, in
/// `<dir>/<thread>.<created_ms>.jsonl`. Derived from the store, never read back by it: a log behind the store is
/// caught up from it, and a half-written last line (a crash mid-append) is cut before the next append.
struct Transcripts {
    dir: std::path::PathBuf,
    /// lines each log is known to hold, by file name; a log not here is counted from its file
    logged: std::sync::Mutex<std::collections::HashMap<String, u64>>,
}

pub fn message_kind(m: &Value) -> &'static str {
    match m.get("role").and_then(|r| r.as_str()) {
        Some("user") => "user",
        Some("tool") => "tool_result",
        Some("assistant") if m.get("tool_calls").and_then(|t| t.as_array()).is_some_and(|t| !t.is_empty()) => "tool_call",
        Some("assistant") if m.get("content").and_then(|c| c.as_str()).is_some_and(|c| !c.trim().is_empty()) => "assistant_text",
        Some("assistant") => "assistant_empty",
        _ => "other",
    }
}

/// The whole lines a log holds; a partial last line (a crash mid-append) is cut off first.
fn whole_lines(path: &Path) -> Result<u64> {
    let bytes = match std::fs::read(path) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(0),
        Err(e) => return Err(e).with_context(|| format!("reading {}", path.display())),
    };
    let end = bytes.iter().rposition(|b| *b == b'\n').map_or(0, |i| i + 1);
    if end < bytes.len() {
        let f = std::fs::OpenOptions::new().write(true).open(path)?;
        f.set_len(end as u64).with_context(|| format!("cutting the half line off {}", path.display()))?;
    }
    Ok(bytes[..end].iter().filter(|b| **b == b'\n').count() as u64)
}

fn enc<T: Serialize>(v: &T) -> Vec<u8> {
    serde_json::to_vec(v).expect("serializable")
}
fn dec<T: DeserializeOwned>(b: &[u8]) -> Result<T> {
    serde_json::from_slice(b).context("decoding a stored value")
}

impl Store {
    /// Open (or create) the store in `dir`; with `compact`, give back the free space redb keeps (it never shrinks
    /// its file on its own) before anything else uses it.
    pub fn open(dir: &Path, compact: bool) -> Result<Store> {
        std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
        let file = dir.join("freefitty.redb");
        let mut db = Database::create(&file).context("opening the data file")?;
        let w = db.begin_write()?;
        {
            w.open_table(THREADS)?;
            w.open_table(MESSAGES)?;
            w.open_table(EVENTS)?;
            w.open_table(PROCESSED)?;
            w.open_table(DLQ)?;
            w.open_table(REPLIES)?;
            w.open_table(INVOCATIONS)?;
            w.open_table(TOOLSETS)?;
            w.open_table(EXPERTS)?;
            w.open_table(DELETED)?;
            w.open_table(ROUTINES)?;
            let mut meta = w.open_table(META)?;
            let schema = meta.get("schema")?.map(|v| v.value());
            match schema {
                // a store from before the key (all of them had layout 1), or a new one
                None => { meta.insert("schema", SCHEMA)?; }
                Some(v) if v > SCHEMA => bail!("{} was written by a newer freefitty (schema {v}); this binary reads up to {SCHEMA}", file.display()),
                Some(v) if v < SCHEMA => bail!("{} has schema {v} and no migration to {SCHEMA} exists", file.display()),
                Some(_) => {}
            }
        }
        w.commit()?;
        if compact {
            let before = std::fs::metadata(&file).map(|m| m.len()).unwrap_or(0);
            let t = std::time::Instant::now();
            db.compact().context("compacting the data file")?;
            let after = std::fs::metadata(&file).map(|m| m.len()).unwrap_or(0);
            tracing::info!("store compacted: {:.1} -> {:.1} MB in {:.1}s", before as f64 / 1e6, after as f64 / 1e6, t.elapsed().as_secs_f64());
        }
        Ok(Store { db, transcripts: None })
    }

    /// Keep every thread's session log in `dir`, catching each one up with the store now.
    pub fn with_transcripts(mut self, dir: &Path) -> Result<Store> {
        std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
        self.transcripts = Some(Transcripts { dir: dir.to_path_buf(), logged: Default::default() });
        let threads = self.threads()?;
        let mut caught = 0;
        for (id, m) in &threads {
            caught += self.log_thread(id, m)?;
        }
        tracing::info!("transcripts in {}: {} threads, {caught} messages caught up", dir.display(), threads.len());
        Ok(self)
    }

    /// The session log a thread's messages go to.
    pub fn transcript_path(&self, thread: &str, created_ms: u64) -> Option<std::path::PathBuf> {
        self.transcripts.as_ref().map(|t| t.dir.join(format!("{thread}.{created_ms}.jsonl")))
    }

    /// Append what the store holds past the end of a thread's log; the messages appended.
    fn log_thread(&self, thread: &str, meta: &ThreadMeta) -> Result<u64> {
        use std::io::Write;
        let Some(t) = &self.transcripts else { return Ok(0) };
        let name = format!("{thread}.{}.jsonl", meta.created_ms);
        let path = t.dir.join(&name);
        let mut logged = t.logged.lock().unwrap_or_else(|e| e.into_inner());
        let have = match logged.get(&name) {
            Some(n) => *n,
            None => whole_lines(&path)?,
        };
        if have >= meta.messages {
            logged.insert(name, have);
            return Ok(0);
        }
        let r = self.db.begin_read()?;
        let table = r.open_table(MESSAGES)?;
        let at = chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, true);
        let mut text = String::new();
        let mut n = 0;
        for e in table.range((thread, have)..(thread, u64::MAX))? {
            let (k, v) = e?;
            let message: Value = dec(v.value())?;
            let line = serde_json::json!({"thread": thread, "created_ms": meta.created_ms, "index": k.value().1, "at": at, "message": message});
            text.push_str(&line.to_string());
            text.push('\n');
            n += 1;
        }
        let res = std::fs::OpenOptions::new().create(true).append(true).open(&path).and_then(|mut f| f.write_all(text.as_bytes()));
        match res {
            Ok(()) => { logged.insert(name, have + n); Ok(n) }
            Err(e) => {
                // counted again from the file next time
                logged.remove(&name);
                Err(e).with_context(|| format!("appending to {}", path.display()))
            }
        }
    }

    /// After a commit: the thread's log catches up. A failure is logged, not returned: the store committed, and
    /// the next append (or the next start) writes what is missing.
    fn after_commit(&self, thread: &str) {
        if self.transcripts.is_none() { return; }
        let res = self.thread(thread).and_then(|m| match m { Some(m) => self.log_thread(thread, &m), None => Ok(0) });
        if let Err(e) = res { tracing::warn!("transcript of {thread}: {e:#}"); }
    }

    /// A consistent snapshot of every table into a new redb file at `to` (written beside it and renamed), taken
    /// inside one read transaction, so the daemon keeps running. The bytes written.
    pub fn backup(&self, to: &Path) -> Result<u64> {
        let part = to.with_extension("redb.part");
        let _ = std::fs::remove_file(&part);
        {
            let out = Database::create(&part).with_context(|| format!("creating {}", part.display()))?;
            let r = self.db.begin_read()?;
            let w = out.begin_write()?;
            macro_rules! copy {
                ($($t:ident),*) => {$({
                    let src = r.open_table($t)?;
                    let mut dst = w.open_table($t)?;
                    for e in src.iter()? { let (k, v) = e?; dst.insert(k.value(), v.value())?; }
                })*};
            }
            copy!(THREADS, MESSAGES, EVENTS, PROCESSED, DLQ, REPLIES, INVOCATIONS, TOOLSETS, EXPERTS, DELETED, ROUTINES, META);
            w.commit()?;
        }
        std::fs::rename(&part, to).with_context(|| format!("renaming to {}", to.display()))?;
        Ok(std::fs::metadata(to).map(|m| m.len()).unwrap_or(0))
    }

    /// Check that a file is a store this binary can open (its schema), without opening it for writing.
    pub fn schema_of(file: &Path) -> Result<u64> {
        let db = Database::open(file).with_context(|| format!("opening {}", file.display()))?;
        let r = db.begin_read()?;
        Ok(r.open_table(META)?.get("schema")?.map(|v| v.value()).unwrap_or(1))
    }

    fn next_seq(meta: &mut redb::Table<&str, u64>) -> Result<u64> {
        let n = meta.get("seq")?.map(|v| v.value()).unwrap_or(0) + 1;
        meta.insert("seq", n)?;
        Ok(n)
    }

    // ---- threads ---------------------------------------------------------------------------------

    /// Deleted (DELETE /threads/{id}) and not made again since.
    pub fn is_deleted(&self, id: &str) -> Result<bool> {
        Ok(matches!(self.thread_or_deleted(id)?, Err(true)))
    }

    /// The thread's meta, or Err(deleted) when it has none, read in one transaction.
    pub fn thread_or_deleted(&self, id: &str) -> Result<std::result::Result<ThreadMeta, bool>> {
        let r = self.db.begin_read()?;
        if let Some(v) = r.open_table(THREADS)?.get(id)? { return Ok(Ok(dec(v.value())?)); }
        Ok(Err(r.open_table(DELETED)?.get(id)?.is_some()))
    }

    pub fn thread(&self, id: &str) -> Result<Option<ThreadMeta>> {
        let r = self.db.begin_read()?;
        let t = r.open_table(THREADS)?;
        Ok(match t.get(id)? { Some(v) => Some(dec(v.value())?), None => None })
    }

    pub fn threads(&self) -> Result<Vec<(String, ThreadMeta)>> {
        let r = self.db.begin_read()?;
        let t = r.open_table(THREADS)?;
        let mut out = Vec::new();
        for e in t.iter()? {
            let (k, v) = e?;
            out.push((k.value().to_owned(), dec(v.value())?));
        }
        Ok(out)
    }

    pub fn messages(&self, thread: &str) -> Result<Vec<Value>> {
        let r = self.db.begin_read()?;
        let t = r.open_table(MESSAGES)?;
        let mut out = Vec::new();
        for e in t.range((thread, 0)..(thread, u64::MAX))? {
            let (_, v) = e?;
            out.push(dec(v.value())?);
        }
        Ok(out)
    }

    /// Forget a thread: its messages, meta, replies and queued events. Dead letters stay until dropped.
    pub fn delete_thread(&self, thread: &str) -> Result<()> {
        self.delete_threads(&[thread.to_owned()])
    }

    /// Forget several threads in one transaction (one scan of each table, however many). Routines they own are
    /// disabled with the reason "owner deleted", in the same transaction.
    pub fn delete_threads(&self, threads: &[String]) -> Result<()> {
        if threads.is_empty() { return Ok(()); }
        let set: std::collections::HashSet<&str> = threads.iter().map(String::as_str).collect();
        let w = self.db.begin_write()?;
        let mut alerts: Vec<(String, String, Value)> = Vec::new();
        let mut gone_md: std::collections::HashMap<String, Value> = Default::default();
        {
            let mut t = w.open_table(THREADS)?;
            let mut m = w.open_table(MESSAGES)?;
            for thread in threads {
                if let Some(old) = t.remove(thread.as_str())? { gone_md.insert(thread.clone(), dec::<ThreadMeta>(old.value()).map(|m| m.metadata).unwrap_or(Value::Null)); }
                let keys: Vec<u64> = m.range((thread.as_str(), 0)..(thread.as_str(), u64::MAX))?.map(|e| e.map(|(k, _)| k.value().1)).collect::<Result<_, _>>()?;
                for k in keys { m.remove((thread.as_str(), k))?; }
            }
            let mut ev = w.open_table(EVENTS)?;
            let seqs: Vec<u64> = ev.iter()?.filter_map(|e| e.ok()).filter(|(_, v)| dec::<Event>(v.value()).map(|e| set.contains(e.thread.as_str())).unwrap_or(false)).map(|(k, _)| k.value()).collect();
            for s in seqs { ev.remove(s)?; }
            let mut rp = w.open_table(REPLIES)?;
            let seqs: Vec<u64> = rp.iter()?.filter_map(|e| e.ok()).filter(|(_, v)| dec::<Reply>(v.value()).map(|r| set.contains(r.thread.as_str())).unwrap_or(false)).map(|(k, _)| k.value()).collect();
            for s in seqs { rp.remove(s)?; }
            // its dead letters and the invocations still to post, whose callbacks would otherwise recreate it
            let mut dlq = w.open_table(DLQ)?;
            let seqs: Vec<u64> = dlq.iter()?.filter_map(|e| e.ok()).filter(|(_, v)| dec::<Event>(v.value()).map(|e| set.contains(e.thread.as_str())).unwrap_or(false)).map(|(k, _)| k.value()).collect();
            for s in seqs { dlq.remove(s)?; }
            let mut inv = w.open_table(INVOCATIONS)?;
            let calls: Vec<String> = inv.iter()?.filter_map(|e| e.ok()).filter(|(_, v)| dec::<Invocation>(v.value()).map(|i| set.contains(i.thread.as_str())).unwrap_or(false)).map(|(k, _)| k.value().to_owned()).collect();
            for c in calls { inv.remove(c.as_str())?; }
            // routines they own stop: nothing would hear their alerts, and a fresh run needs its owner's tool list
            let mut rt = w.open_table(ROUTINES)?;
            let owned: Vec<Routine> = rt.iter()?.filter_map(|e| e.ok()).filter_map(|(_, v)| dec::<Routine>(v.value()).ok()).filter(|r| set.contains(r.owner.as_str()) && r.enabled).collect();
            let mut by_owner: std::collections::BTreeMap<String, Vec<String>> = Default::default();
            for mut r in owned {
                r.enabled = false;
                r.paused_reason = Some("owner deleted".into());
                r.running = None;
                rt.insert(r.id.as_str(), enc(&r).as_slice())?;
                by_owner.entry(r.owner.clone()).or_default().push(format!("{} ({})", r.name, r.id));
            }
            // one alert per owner, however many duties it had
            for (o, names) in by_owner {
                let md = gone_md.get(&o).cloned().unwrap_or(Value::Null);
                alerts.push((o.clone(), format!("{} was deleted, so its duties were disabled: {} (PATCH /routines/{{id}} with owner and enabled to move one).", o, names.join(", ")), md));
            }

            // and a result still on its way (a run the thread started before it was deleted) is dropped, not
            // turned into a fresh thread that answers it
            // tombstones quiet for a week go (Store::push renews one each time it turns an event away), so the
            // table stays small and a subscription that still fires keeps its thread deleted
            let mut del = w.open_table(DELETED)?;
            let cut = now_ms().saturating_sub(TOMBSTONE_KEEP_MS);
            let old: Vec<String> = del.iter()?.filter_map(|e| e.ok()).filter(|(_, v)| v.value() < cut).map(|(k, _)| k.value().to_owned()).collect();
            for k in old { del.remove(k.as_str())?; }
            for thread in threads { del.insert(thread.as_str(), now_ms())?; }
        }
        // after the tables above are closed (an alert opens some of them again); the reply outlives the thread
        for (o, t, md) in alerts { Self::alert_with(&w, &o, &t, false, Some(md))?; }
        w.commit()?;
        Ok(())
    }

    // ---- the queue -------------------------------------------------------------------------------

    /// Queue an event; its seq. A `metadata` on a first user message becomes the thread's. None, and nothing
    /// stored, when the thread was deleted and the event is not a person's message (a late tool result, a wake-up).
    pub fn push(&self, mut ev: Event) -> Result<Option<u64>> {
        let w = self.db.begin_write()?;
        let seq;
        {
            let mut meta = w.open_table(META)?;
            seq = Self::next_seq(&mut meta)?;
            if ev.created_ms == 0 { ev.created_ms = now_ms(); }
            let mut threads = w.open_table(THREADS)?;
            // FreeFitty's own messages (a hand-off) never make a thread, nor bring back a deleted one, nor go to a
            // closed one: checked here, in the transaction that stores them, so no delete or close can slip between
            let synthetic = matches!(&ev.kind, EventKind::User { metadata, .. } if metadata.get("synthetic").is_some());
            if synthetic {
                let open = threads.get(ev.thread.as_str())?.map(|v| dec::<ThreadMeta>(v.value())).transpose()?.is_some_and(|m| m.closed.is_none());
                if !open {
                    drop((threads, meta));
                    w.commit()?;
                    return Ok(None);
                }
            }
            if threads.get(ev.thread.as_str())?.is_none() {
                let mut deleted = w.open_table(DELETED)?;
                if deleted.get(ev.thread.as_str())?.is_some() {
                    if !matches!(ev.kind, EventKind::User { .. }) {
                        // still being answered: the tombstone is kept a week from the last event it turned away
                        deleted.insert(ev.thread.as_str(), now_ms())?;
                        drop((deleted, threads, meta));
                        w.commit()?;
                        return Ok(None);
                    }
                    deleted.remove(ev.thread.as_str())?;
                }
                let md = match &ev.kind { EventKind::User { metadata, .. } => metadata.clone(), _ => Value::Null };
                let t = ThreadMeta { created_ms: now_ms(), updated_ms: now_ms(), metadata: md, ..Default::default() };
                threads.insert(ev.thread.as_str(), enc(&t).as_slice())?;
            }
            let mut events = w.open_table(EVENTS)?;
            events.insert(seq, enc(&ev).as_slice())?;
        }
        w.commit()?;
        Ok(Some(seq))
    }

    /// Give a thread that has no messages yet a history (a migration from another host). Its meta counts
    /// the messages like a commit would; a trailing assistant tool call is not pending (no result is coming).
    pub fn import_messages(&self, thread: &str, msgs: &[Value]) -> Result<()> {
        let w = self.db.begin_write()?;
        {
            let mut threads = w.open_table(THREADS)?;
            let mut m: ThreadMeta = threads.get(thread)?.map(|v| dec(v.value())).transpose()?.unwrap_or_default();
            if m.messages > 0 { bail!("thread {thread} already has {} messages", m.messages); }
            if m.created_ms == 0 { m.created_ms = now_ms(); }
            let mut messages = w.open_table(MESSAGES)?;
            for msg in msgs {
                let b = enc(msg);
                messages.insert((thread, m.messages), b.as_slice())?;
                m.messages += 1;
                m.bytes += b.len() as u64;
                m.last = message_kind(msg).to_owned();
            }
            m.updated_ms = now_ms();
            threads.insert(thread, enc(&m).as_slice())?;
        }
        w.commit()?;
        self.after_commit(thread);
        Ok(())
    }

    /// Create a thread with this meta unless it exists; whether it was created.
    pub fn new_thread(&self, thread: &str, meta: &ThreadMeta) -> Result<bool> {
        let w = self.db.begin_write()?;
        let created;
        {
            let mut threads = w.open_table(THREADS)?;
            created = threads.get(thread)?.is_none();
            if created { threads.insert(thread, enc(meta).as_slice())?; }
        }
        w.commit()?;
        Ok(created)
    }

    /// Create a thread pinned to an expert version before its first event is queued.
    /// Create a thread before its first message is queued: started from an expert's prefix, given a tool list,
    /// or both. A thread that exists already is left as it is.
    pub fn new_thread_with(&self, thread: &str, expert: Option<&str>, tools: Option<Vec<String>>, first: &Event) -> Result<()> {
        let w = self.db.begin_write()?;
        {
            let mut threads = w.open_table(THREADS)?;
            if threads.get(thread)?.is_none() {
                let md = match &first.kind { EventKind::User { metadata, .. } => metadata.clone(), _ => Value::Null };
                let t = ThreadMeta { created_ms: now_ms(), updated_ms: now_ms(), metadata: md, expert: expert.map(str::to_owned), tools, ..Default::default() };
                threads.insert(thread, enc(&t).as_slice())?;
                // made again on purpose: it is no longer a deleted thread
                w.open_table(DELETED)?.remove(thread)?;
            }
        }
        w.commit()?;
        Ok(())
    }

    pub fn events(&self) -> Result<Vec<(u64, Event)>> {
        let r = self.db.begin_read()?;
        let t = r.open_table(EVENTS)?;
        let mut out = Vec::new();
        for e in t.iter()? {
            let (k, v) = e?;
            out.push((k.value(), dec(v.value())?));
        }
        Ok(out)
    }

    /// Forget processed ids older than `before_ms` (a duplicate of an event that old is not coming). Rows written
    /// before 2026-11-07 hold a seq, which reads as 1970 and goes with the first sweep.
    pub fn expire_processed(&self, before_ms: u64) -> Result<usize> {
        let w = self.db.begin_write()?;
        let n;
        {
            let mut t = w.open_table(PROCESSED)?;
            let old: Vec<String> = t.iter()?.filter_map(|e| e.ok()).filter(|(_, v)| v.value() < before_ms).map(|(k, _)| k.value().to_owned()).collect();
            n = old.len();
            for k in old { t.remove(k.as_str())?; }
        }
        w.commit()?;
        Ok(n)
    }

    pub fn is_processed(&self, id: &str) -> Result<bool> {
        let r = self.db.begin_read()?;
        Ok(r.open_table(PROCESSED)?.get(id)?.is_some())
    }

    /// A slice failed: count the attempt and set when it runs again. Past `max`, the events dead-letter.
    /// Returns the events that dead-lettered.
    /// Run these events again in `retry_ms`, no attempt counted (nothing ran: an on-demand window is not open).
    pub fn defer(&self, seqs: &[u64], retry_ms: u64) -> Result<()> {
        let w = self.db.begin_write()?;
        {
            let mut events = w.open_table(EVENTS)?;
            for &s in seqs {
                let Some(v) = events.get(s)? else { continue };
                let mut ev: Event = dec(v.value())?;
                drop(v);
                ev.due_ms = now_ms() + retry_ms;
                events.insert(s, enc(&ev).as_slice())?;
            }
        }
        w.commit()?;
        Ok(())
    }

    pub fn failed(&self, seqs: &[u64], retry_ms: u64, max: u32) -> Result<Vec<Event>> {
        let w = self.db.begin_write()?;
        let mut dead = Vec::new();
        {
            let mut events = w.open_table(EVENTS)?;
            let mut dlq = w.open_table(DLQ)?;
            for &s in seqs {
                let Some(v) = events.get(s)? else { continue };
                let mut ev: Event = dec(v.value())?;
                drop(v);
                ev.attempts += 1;
                if ev.attempts >= max {
                    events.remove(s)?;
                    dlq.insert(s, enc(&ev).as_slice())?;
                    dead.push(ev);
                } else {
                    ev.due_ms = now_ms() + retry_ms;
                    events.insert(s, enc(&ev).as_slice())?;
                }
            }
        }
        w.commit()?;
        Ok(dead)
    }

    /// Dead-letter at once (an error no retry fixes); the thread is closed with the reason.
    pub fn bury(&self, seqs: &[u64], thread: &str, reason: &str) -> Result<Vec<Event>> {
        let w = self.db.begin_write()?;
        let mut dead = Vec::new();
        {
            let mut events = w.open_table(EVENTS)?;
            let mut dlq = w.open_table(DLQ)?;
            for &s in seqs {
                let Some(v) = events.get(s)? else { continue };
                let ev: Event = dec(v.value())?;
                drop(v);
                events.remove(s)?;
                dlq.insert(s, enc(&ev).as_slice())?;
                dead.push(ev);
            }
            let mut threads = w.open_table(THREADS)?;
            let found = threads.get(thread)?.map(|v| dec::<ThreadMeta>(v.value())).transpose()?;
            if let Some(mut m) = found {
                m.closed = Some(reason.to_owned());
                threads.insert(thread, enc(&m).as_slice())?;
            }
        }
        w.commit()?;
        Ok(dead)
    }

    pub fn dlq(&self) -> Result<Vec<(u64, Event)>> {
        let r = self.db.begin_read()?;
        let t = r.open_table(DLQ)?;
        let mut out = Vec::new();
        for e in t.iter()? {
            let (k, v) = e?;
            out.push((k.value(), dec(v.value())?));
        }
        Ok(out)
    }

    /// Put dead letters back on the queue, with their attempts reset and their ids kept (a redriven event
    /// whose turn already ran is skipped by `processed`). Returns the events requeued.
    pub fn redrive(&self, thread: Option<&str>) -> Result<Vec<(u64, Event)>> {
        let w = self.db.begin_write()?;
        let mut out = Vec::new();
        {
            let mut dlq = w.open_table(DLQ)?;
            let mut events = w.open_table(EVENTS)?;
            let mut meta = w.open_table(META)?;
            let mut threads = w.open_table(THREADS)?;
            let all: Vec<(u64, Event)> = dlq.iter()?.map(|e| e.map(|(k, v)| (k.value(), dec::<Event>(v.value())))).collect::<Result<Vec<_>, _>>()?.into_iter().map(|(k, v)| v.map(|v| (k, v))).collect::<Result<_>>()?;
            for (s, mut ev) in all {
                if thread.is_some_and(|t| t != ev.thread) { continue; }
                dlq.remove(s)?;
                // a routine run its routine no longer follows is not reopened: its dead letter goes, nothing reruns
                let run_closed = threads.get(ev.thread.as_str())?.map(|v| dec::<ThreadMeta>(v.value())).transpose()?.is_some_and(|m| m.routine_of.is_some() && m.closed.is_some());
                if run_closed { continue; }
                ev.attempts = 0;
                ev.due_ms = 0;
                let seq = Self::next_seq(&mut meta)?;
                events.insert(seq, enc(&ev).as_slice())?;
                let found = threads.get(ev.thread.as_str())?.map(|v| dec::<ThreadMeta>(v.value())).transpose()?;
                if let Some(mut m) = found {
                    if m.closed.is_some() {
                        m.closed = None;
                        threads.insert(ev.thread.as_str(), enc(&m).as_slice())?;
                    }
                }
                out.push((seq, ev));
            }
        }
        w.commit()?;
        Ok(out)
    }

    pub fn drop_dlq(&self, thread: Option<&str>) -> Result<usize> {
        let w = self.db.begin_write()?;
        let mut n = 0;
        {
            let mut dlq = w.open_table(DLQ)?;
            let seqs: Vec<u64> = dlq.iter()?.filter_map(|e| e.ok()).filter(|(_, v)| thread.is_none_or(|t| dec::<Event>(v.value()).map(|e| e.thread == t).unwrap_or(false))).map(|(k, _)| k.value()).collect();
            for s in seqs { dlq.remove(s)?; n += 1; }
        }
        w.commit()?;
        Ok(n)
    }

    // ---- the slice's commit ----------------------------------------------------------------------

    /// Apply a finished slice in one transaction: the new messages, the events it consumed (and their ids as
    /// processed), the replies it produced, the events it schedules (wake-ups) and the tool invocations to
    /// dispatch. Returns the seqs of the new events and replies. None when the thread was deleted while its
    /// events waited or its slice ran (FF-DELETE-RACE 1fb8b949c1): only the consumed events are removed and
    /// their ids marked processed; the thread is not made again and nothing else is written.
    pub fn commit(&self, c: Commit<'_>) -> Result<Option<(Vec<u64>, Vec<u64>)>> {
        let w = self.db.begin_write()?;
        let gone = {
            let threads = w.open_table(THREADS)?;
            let deleted = w.open_table(DELETED)?;
            threads.get(c.thread)?.is_none() && deleted.get(c.thread)?.is_some()
        };
        if gone {
            {
                let mut events = w.open_table(EVENTS)?;
                for s in &c.done { events.remove(*s)?; }
                let mut processed = w.open_table(PROCESSED)?;
                let ran_at = now_ms();
                for id in &c.done_ids { processed.insert(id.as_str(), ran_at)?; }
            }
            w.commit()?;
            return Ok(None);
        }
        let mut new_events = Vec::new();
        let mut new_replies = Vec::new();
        {
            let mut meta = w.open_table(META)?;
            let mut threads = w.open_table(THREADS)?;
            let mut messages = w.open_table(MESSAGES)?;
            let mut events = w.open_table(EVENTS)?;
            let mut processed = w.open_table(PROCESSED)?;
            let mut replies = w.open_table(REPLIES)?;
            let mut invocations = w.open_table(INVOCATIONS)?;
            let mut m = c.meta;
            // the tool list is the operator's (PUT /threads/{id}/tools), never a slice's: a slice that read the thread
            // before a change must not write the old list back
            if let Some(stored) = threads.get(c.thread)?.map(|v| dec::<ThreadMeta>(v.value())).transpose()? {
                m.tools = stored.tools;
                // a thread closed under a running slice (a routine run past its limit) stays closed
                if stored.closed.is_some() && m.closed.is_none() { m.closed = stored.closed; }
            }
            for msg in &c.messages {
                let b = enc(msg);
                messages.insert((c.thread, m.messages), b.as_slice())?;
                m.messages += 1;
                m.bytes += b.len() as u64;
                m.last = message_kind(msg).to_owned();
            }
            m.updated_ms = now_ms();
            threads.insert(c.thread, enc(&m).as_slice())?;
            for s in &c.done { events.remove(*s)?; }
            let ran_at = now_ms();
            for id in &c.done_ids { processed.insert(id.as_str(), ran_at)?; }
            for (text, reply_to, kind, extra) in c.replies {
                let seq = Self::next_seq(&mut meta)?;
                let r = Reply { seq, thread: c.thread.to_owned(), text, reply_to, kind, metadata: extra, created_ms: now_ms() };
                replies.insert(seq, enc(&r).as_slice())?;
                new_replies.push(seq);
            }
            for (t, tm) in &c.new_threads {
                if threads.get(t.as_str())?.is_none() { threads.insert(t.as_str(), enc(tm).as_slice())?; }
            }
            for mut ev in c.events {
                let seq = Self::next_seq(&mut meta)?;
                if ev.created_ms == 0 { ev.created_ms = now_ms(); }
                events.insert(seq, enc(&ev).as_slice())?;
                new_events.push(seq);
            }
            for inv in &c.invocations {
                invocations.insert(inv.call.as_str(), enc(inv).as_slice())?;
            }
        }
        // after the tables above are closed: an alert it raises opens some of them again
        if let Some(d) = &c.run_done { new_events.extend(Self::apply_run_done(&w, d)?); }
        w.commit()?;
        self.after_commit(c.thread);
        Ok(Some((new_events, new_replies)))
    }

    // ---- replies ---------------------------------------------------------------------------------

    pub fn replies(&self, thread: Option<&str>) -> Result<Vec<Reply>> {
        let r = self.db.begin_read()?;
        let t = r.open_table(REPLIES)?;
        let mut out = Vec::new();
        for e in t.iter()? {
            let (_, v) = e?;
            let rp: Reply = dec(v.value())?;
            if thread.is_none_or(|th| th == rp.thread) { out.push(rp); }
        }
        Ok(out)
    }

    /// A reply outside a slice: an error the operator must see.
    pub fn push_reply(&self, thread: &str, text: &str, reply_to: Option<&str>, kind: &str) -> Result<u64> {
        let w = self.db.begin_write()?;
        let seq;
        {
            let mut meta = w.open_table(META)?;
            seq = Self::next_seq(&mut meta)?;
            let md = w.open_table(THREADS)?.get(thread)?.map(|v| dec::<ThreadMeta>(v.value()).map(|m| m.metadata).unwrap_or(Value::Null)).unwrap_or(Value::Null);
            let r = Reply { seq, thread: thread.to_owned(), text: text.to_owned(), reply_to: reply_to.map(str::to_owned), kind: kind.to_owned(), metadata: md, created_ms: now_ms() };
            w.open_table(REPLIES)?.insert(seq, enc(&r).as_slice())?;
        }
        w.commit()?;
        Ok(seq)
    }

    pub fn remove_reply(&self, seq: u64) -> Result<()> {
        let w = self.db.begin_write()?;
        w.open_table(REPLIES)?.remove(seq)?;
        w.commit()?;
        Ok(())
    }

    pub fn expire_replies(&self, older_than_ms: u64) -> Result<usize> {
        let w = self.db.begin_write()?;
        let mut n = 0;
        {
            let mut t = w.open_table(REPLIES)?;
            let seqs: Vec<u64> = t.iter()?.filter_map(|e| e.ok()).filter(|(_, v)| dec::<Reply>(v.value()).map(|r| r.created_ms < older_than_ms).unwrap_or(true)).map(|(k, _)| k.value()).collect();
            for s in seqs { t.remove(s)?; n += 1; }
        }
        w.commit()?;
        Ok(n)
    }

    // ---- invocations and toolsets ----------------------------------------------------------------

    pub fn invocations(&self) -> Result<Vec<Invocation>> {
        let r = self.db.begin_read()?;
        let t = r.open_table(INVOCATIONS)?;
        let mut out = Vec::new();
        for e in t.iter()? {
            let (_, v) = e?;
            out.push(dec(v.value())?);
        }
        Ok(out)
    }

    pub fn invocation_done(&self, call: &str) -> Result<()> {
        let w = self.db.begin_write()?;
        w.open_table(INVOCATIONS)?.remove(call)?;
        w.commit()?;
        Ok(())
    }

    pub fn invocation_attempt(&self, call: &str, attempts: u32, next_ms: u64) -> Result<()> {
        let w = self.db.begin_write()?;
        {
            let mut t = w.open_table(INVOCATIONS)?;
            let found = t.get(call)?.map(|v| dec::<Invocation>(v.value())).transpose()?;
            if let Some(mut inv) = found {
                inv.attempts = attempts;
                inv.next_ms = next_ms;
                t.insert(call, enc(&inv).as_slice())?;
            }
        }
        w.commit()?;
        Ok(())
    }

    pub fn toolset(&self, url: &str) -> Result<Option<Value>> {
        let r = self.db.begin_read()?;
        let t = r.open_table(TOOLSETS)?;
        Ok(match t.get(url)? { Some(v) => Some(dec(v.value())?), None => None })
    }

    pub fn save_toolset(&self, url: &str, manifest: &Value) -> Result<()> {
        let w = self.db.begin_write()?;
        w.open_table(TOOLSETS)?.insert(url, enc(manifest).as_slice())?;
        w.commit()?;
        Ok(())
    }

    // ---- compaction and experts -------------------------------------------------------------------

    // ---- routines --------------------------------------------------------------------------------

    pub fn routine(&self, id: &str) -> Result<Option<Routine>> {
        let r = self.db.begin_read()?;
        r.open_table(ROUTINES)?.get(id)?.map(|v| dec(v.value())).transpose()
    }

    pub fn routines(&self) -> Result<Vec<Routine>> {
        let r = self.db.begin_read()?;
        let t = r.open_table(ROUTINES)?;
        let mut out = Vec::new();
        for e in t.iter()? { out.push(dec(e?.1.value())?); }
        Ok(out)
    }

    /// Store a new routine; refused when its owner already has one of that name.
    pub fn add_routine(&self, r: &Routine) -> Result<()> {
        let w = self.db.begin_write()?;
        {
            let mut t = w.open_table(ROUTINES)?;
            let clash = t.iter()?.filter_map(|e| e.ok()).filter_map(|(_, v)| dec::<Routine>(v.value()).ok()).any(|x| x.owner == r.owner && x.name == r.name);
            if clash { bail!("{} already has a routine named {:?}", r.owner, r.name); }
            t.insert(r.id.as_str(), enc(r).as_slice())?;
        }
        w.commit()?;
        Ok(())
    }

    /// Change a routine in one transaction; the routine as it is after, None when there is none.
    pub fn update_routine(&self, id: &str, f: impl FnOnce(&mut Routine) -> Result<()>) -> Result<Option<Routine>> {
        let w = self.db.begin_write()?;
        let out;
        {
            let mut t = w.open_table(ROUTINES)?;
            let found: Option<Routine> = t.get(id)?.map(|v| dec(v.value())).transpose()?;
            out = match found {
                Some(mut r) => {
                    f(&mut r)?;
                    t.insert(id, enc(&r).as_slice())?;
                    Some(r)
                }
                None => None,
            };
        }
        w.commit()?;
        Ok(out)
    }

    pub fn delete_routine(&self, id: &str) -> Result<bool> {
        let w = self.db.begin_write()?;
        let found;
        {
            let mut t = w.open_table(ROUTINES)?;
            found = t.remove(id)?.is_some();
        }
        w.commit()?;
        Ok(found)
    }

    /// Fire (or decline to fire) a routine in one transaction: `f` sees the routine, its owner's meta and whether an
    /// event whose id starts with a prefix is still queued, changes the routine as it decides, and returns what to
    /// start. The routine, the run's thread and the events are written together, so a crash leaves either all of
    /// a firing or none of it. The new events' seqs; None when the routine is gone.
    pub fn fire_routine(&self, id: &str, f: impl FnOnce(&mut Routine, Option<&ThreadMeta>, &dyn Fn(&str) -> bool) -> Option<Firing>) -> Result<Option<Vec<u64>>> {
        let w = self.db.begin_write()?;
        let mut seqs = Vec::new();
        {
            let mut rt = w.open_table(ROUTINES)?;
            let Some(mut r) = rt.get(id)?.map(|v| dec::<Routine>(v.value())).transpose()? else { return Ok(None) };
            let mut threads = w.open_table(THREADS)?;
            let owner: Option<ThreadMeta> = threads.get(r.owner.as_str())?.map(|v| dec(v.value())).transpose()?;
            let mut events = w.open_table(EVENTS)?;
            let queued_ids: Vec<String> = events.iter()?.filter_map(|e| e.ok()).filter_map(|(_, v)| dec::<Event>(v.value()).ok()).map(|e| e.id).collect();
            let queued = |prefix: &str| queued_ids.iter().any(|i| i.starts_with(prefix));
            let was_enabled = r.enabled;
            let firing = f(&mut r, owner.as_ref(), &queued);
            rt.insert(id, enc(&r).as_slice())?;
            if was_enabled && !r.enabled {
                let why = r.paused_reason.clone().unwrap_or_else(|| "disabled".into());
                let open = owner.as_ref().is_some_and(|o| o.closed.is_none());
                drop(events);
                drop(threads);
                seqs.extend(Self::alert(&w, &r.owner, &format!("Duty {} paused: {why}. It stays off until it is enabled again (routine enable, or PATCH /routines/{}).", r.name, r.id), open)?);
                threads = w.open_table(THREADS)?;
                events = w.open_table(EVENTS)?;
            }
            if let Some(fi) = firing {
                if let Some((t, tm)) = &fi.thread {
                    if threads.get(t.as_str())?.is_none() { threads.insert(t.as_str(), enc(tm).as_slice())?; }
                    w.open_table(DELETED)?.remove(t.as_str())?;
                }
                let mut meta = w.open_table(META)?;
                for mut ev in fi.events {
                    let seq = Self::next_seq(&mut meta)?;
                    if ev.created_ms == 0 { ev.created_ms = now_ms(); }
                    events.insert(seq, enc(&ev).as_slice())?;
                    seqs.push(seq);
                }
            }
        }
        w.commit()?;
        Ok(Some(seqs))
    }

    /// A fresh run ended outside a slice's commit (its run limit passed, it dead-lettered, a fatal error): the run's
    /// thread is closed with `why`, its queued events are dropped, and its routine records the end.
    pub fn end_run(&self, d: &RunDone, why: &str) -> Result<Vec<u64>> {
        let w = self.db.begin_write()?;
        {
            let mut threads = w.open_table(THREADS)?;
            let found: Option<ThreadMeta> = threads.get(d.thread.as_str())?.map(|v| dec(v.value())).transpose()?;
            if let Some(mut m) = found {
                if m.closed.is_none() { m.closed = Some(why.to_owned()); }
                threads.insert(d.thread.as_str(), enc(&m).as_slice())?;
            }
            let mut ev = w.open_table(EVENTS)?;
            let seqs: Vec<u64> = ev.iter()?.filter_map(|e| e.ok()).filter(|(_, v)| dec::<Event>(v.value()).map(|e| e.thread == d.thread).unwrap_or(false)).map(|(k, _)| k.value()).collect();
            for s in seqs { ev.remove(s)?; }
            // and its calls still to post or run: nothing will read their results
            let mut inv = w.open_table(INVOCATIONS)?;
            let calls: Vec<String> = inv.iter()?.filter_map(|e| e.ok()).filter(|(_, v)| dec::<Invocation>(v.value()).map(|i| i.thread == d.thread).unwrap_or(false)).map(|(k, _)| k.value().to_owned()).collect();
            for c in calls { inv.remove(c.as_str())?; }
        }
        let seqs = Self::apply_run_done(&w, d)?;
        w.commit()?;
        Ok(seqs)
    }

    fn apply_run_done(w: &redb::WriteTransaction, d: &RunDone) -> Result<Vec<u64>> {
        let mut rt = w.open_table(ROUTINES)?;
        let found: Option<Routine> = rt.get(d.routine.as_str())?.map(|v| dec(v.value())).transpose()?;
        if let Some(mut r) = found {
            let before = r.errors_in_row;
            r.run_ended(d);
            rt.insert(d.routine.as_str(), enc(&r).as_slice())?;
            if before < ALERT_ERRORS && r.errors_in_row >= ALERT_ERRORS {
                drop(rt);
                let open = w.open_table(THREADS)?.get(r.owner.as_str())?.map(|v| dec::<ThreadMeta>(v.value())).transpose()?.is_some_and(|o| o.closed.is_none());
                return Self::alert(w, &r.owner, &format!("Duty {}: its last {} runs failed; the last error: {}", r.name, r.errors_in_row, r.last_error.as_deref().unwrap_or("?")), open);
            }
        }
        Ok(vec![])
    }

    /// An alert for a routine's owner: a reply of kind `alert` on /output (what the Buzz side posts to the owner's DM,
    /// so it reaches a person even when the owner's model does not relay it, or the owner is closed), and, when the
    /// owner is open, one `[FreeFitty]` message to it. The new event seqs.
    fn alert(w: &redb::WriteTransaction, owner: &str, text: &str, owner_open: bool) -> Result<Vec<u64>> {
        Self::alert_with(w, owner, text, owner_open, None)
    }

    /// `alert`, with the owner's metadata given (a deleted owner's, read before its row went: the Buzz side routes an
    /// alert by it).
    fn alert_with(w: &redb::WriteTransaction, owner: &str, text: &str, owner_open: bool, md: Option<Value>) -> Result<Vec<u64>> {
        let mut meta = w.open_table(META)?;
        let md = match md { Some(m) => m, None => w.open_table(THREADS)?.get(owner)?.map(|v| dec::<ThreadMeta>(v.value()).map(|m| m.metadata).unwrap_or(Value::Null)).unwrap_or(Value::Null) };
        let seq = Self::next_seq(&mut meta)?;
        let r = Reply { seq, thread: owner.to_owned(), text: format!("[FreeFitty] {text}"), reply_to: None, kind: "alert".into(), metadata: md, created_ms: now_ms() };
        w.open_table(REPLIES)?.insert(seq, enc(&r).as_slice())?;
        tracing::warn!("{owner}: alert: {text}");
        let mut out = Vec::new();
        if owner_open {
            let seq = Self::next_seq(&mut meta)?;
            let ev = Event { id: format!("alert-{}-{seq}", crate::rap::short_hash(text)), thread: owner.to_owned(), due_ms: 0, created_ms: now_ms(), attempts: 0,
                             kind: EventKind::User { text: format!("[FreeFitty] {text}"), metadata: serde_json::json!({"synthetic": "alert"}) } };
            w.open_table(EVENTS)?.insert(seq, enc(&ev).as_slice())?;
            out.push(seq);
        }
        Ok(out)
    }

    /// A signal: every enabled routine listening for `name` fires at the next tick, or, within its cooldown after
    /// its last firing, once when the cooldown ends; a signal arriving while a firing already waits merges into it
    /// (its text replaces the waiting one's). The routines and when each fires, in one transaction.
    pub fn signal(&self, name: &str, text: Option<&str>, now: u64) -> Result<Vec<(String, u64)>> {
        let w = self.db.begin_write()?;
        let mut out = Vec::new();
        {
            let mut rt = w.open_table(ROUTINES)?;
            let hits: Vec<Routine> = rt.iter()?.filter_map(|e| e.ok()).filter_map(|(_, v)| dec::<Routine>(v.value()).ok())
                .filter(|r| r.enabled && matches!(&r.trigger, crate::routines::Trigger::Signal { name: n, .. } if n == name)).collect();
            for mut r in hits {
                let cooldown = match &r.trigger { crate::routines::Trigger::Signal { cooldown_s, .. } => cooldown_s * 1000, _ => 0 };
                if r.signal_due_ms == 0 {
                    let open_at = r.last_fired_ms + cooldown;
                    r.signal_due_ms = if r.last_fired_ms > 0 && now < open_at { open_at } else { now };
                }
                if let Some(t) = text { r.signal_text = Some(t.chars().take(2000).collect()); }
                out.push((r.id.clone(), r.signal_due_ms));
                rt.insert(r.id.as_str(), enc(&r).as_slice())?;
            }
        }
        w.commit()?;
        Ok(out)
    }

    /// Give an existing thread another tool list (None = every tool but the opt-in ones). Whether it existed.
    pub fn set_tools(&self, thread: &str, tools: Option<Vec<String>>) -> Result<bool> {
        let w = self.db.begin_write()?;
        let found;
        {
            let mut threads = w.open_table(THREADS)?;
            let m = threads.get(thread)?.map(|v| dec::<ThreadMeta>(v.value())).transpose()?;
            found = m.is_some();
            if let Some(mut m) = m {
                m.tools = tools;
                m.node = None;
                threads.insert(thread, enc(&m).as_slice())?;
            }
        }
        w.commit()?;
        Ok(found)
    }

    /// Record a refocus: its own transaction, touching only the thread's compactions and node, so a crash
    /// between it and the slice's commit leaves a consistent thread (the events are still queued; the
    /// re-run finds the compacted view and does not summarize again).
    pub fn compact(&self, thread: &str, c: &Compaction) -> Result<()> {
        let w = self.db.begin_write()?;
        {
            let mut threads = w.open_table(THREADS)?;
            let found = threads.get(thread)?.map(|v| dec::<ThreadMeta>(v.value())).transpose()?;
            if let Some(mut m) = found {
                m.compactions.push(c.clone());
                m.node = None;
                threads.insert(thread, enc(&m).as_slice())?;
            }
        }
        w.commit()?;
        Ok(())
    }

    pub fn expert(&self, key: &str) -> Result<Option<Expert>> {
        let r = self.db.begin_read()?;
        let t = r.open_table(EXPERTS)?;
        Ok(match t.get(key)? { Some(v) => Some(dec(v.value())?), None => None })
    }

    pub fn experts(&self) -> Result<Vec<Expert>> {
        let r = self.db.begin_read()?;
        let t = r.open_table(EXPERTS)?;
        let mut out = Vec::new();
        for e in t.iter()? {
            let (_, v) = e?;
            out.push(dec(v.value())?);
        }
        Ok(out)
    }

    /// Store a version; the key. Same bytes, same key: a no-op.
    pub fn save_expert(&self, e: &Expert) -> Result<String> {
        let key = format!("{}@{}", e.name, e.hash);
        let w = self.db.begin_write()?;
        {
            let mut t = w.open_table(EXPERTS)?;
            if t.get(key.as_str())?.is_none() {
                t.insert(key.as_str(), enc(e).as_slice())?;
            }
        }
        w.commit()?;
        Ok(key)
    }

    pub fn counts(&self) -> Result<Value> {
        let r = self.db.begin_read()?;
        Ok(serde_json::json!({
            "threads": r.open_table(THREADS)?.len()?,
            "queued": r.open_table(EVENTS)?.len()?,
            "dlq": r.open_table(DLQ)?.len()?,
            "replies": r.open_table(REPLIES)?.len()?,
            "invocations": r.open_table(INVOCATIONS)?.len()?,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_store_from_a_newer_schema_is_refused_and_a_backup_reopens() {
        let d = tempfile::tempdir().unwrap();
        {
            let s = Store::open(d.path(), true).unwrap();
            let ev = Event { id: "e1".into(), thread: "t1".into(), due_ms: 0, created_ms: 0, attempts: 0, kind: EventKind::User { text: "hi".into(), metadata: Value::Null } };
            s.push(ev).unwrap();
            let r = crate::routines::Routine { id: "r-1".into(), owner: "t1".into(), name: "x".into(), prompt: "p".into(), trigger: crate::routines::Trigger::Every { seconds: 600 },
                run: Default::default(), enabled: true, paused_reason: None, next_due_ms: 0, fire_now: false, last_fired_ms: 0, fired_recent: vec![], max_per_hour: 12,
                running: None, run_limit_s: 900, last_result: None, last_error: None, errors_in_row: 0, fires: 0, skipped: 0, idle_fired_for: 0, signal_due_ms: 0,
                signal_text: None, signal_waiting: false, created_ms: 0, created_by: "t".into() };
            s.add_routine(&r).unwrap();
            let b = d.path().join("snap.redb");
            assert!(s.backup(&b).unwrap() > 0);
            assert_eq!(Store::schema_of(&b).unwrap(), SCHEMA);
            let back = Database::open(&b).unwrap();
            assert!(back.begin_read().unwrap().open_table(THREADS).unwrap().get("t1").unwrap().is_some(), "the snapshot holds the thread");
            assert!(back.begin_read().unwrap().open_table(ROUTINES).unwrap().get("r-1").unwrap().is_some(), "and the routines");
            let w = s.db.begin_write().unwrap();
            w.open_table(META).unwrap().insert("schema", SCHEMA + 1).unwrap();
            w.commit().unwrap();
        }
        let e = Store::open(d.path(), false).err().expect("refused");
        assert!(e.to_string().contains("newer freefitty"), "{e}");
    }
    #[test]
    fn three_failed_runs_in_a_row_alert_the_owner_once() {
        let d = tempfile::tempdir().unwrap();
        let s = Store::open(d.path(), false).unwrap();
        s.new_thread("agent", &ThreadMeta::default()).unwrap();
        let r = crate::routines::Routine { id: "r-1".into(), owner: "agent".into(), name: "x".into(), prompt: "p".into(), trigger: crate::routines::Trigger::Every { seconds: 600 },
            run: Default::default(), enabled: true, paused_reason: None, next_due_ms: 0, fire_now: false, last_fired_ms: 0, fired_recent: vec![], max_per_hour: 12,
            running: None, run_limit_s: 900, last_result: None, last_error: None, errors_in_row: 0, fires: 0, skipped: 0, idle_fired_for: 0, signal_due_ms: 0,
            signal_text: None, signal_waiting: false, created_ms: 0, created_by: "t".into() };
        s.add_routine(&r).unwrap();
        for i in 0..4 {
            let t = format!("agent.rt-x-{i}");
            s.new_thread(&t, &ThreadMeta::default()).unwrap();
            let tt = t.clone();
            s.update_routine("r-1", move |r| { r.running = Some(crate::routines::Running { thread: tt, since_ms: 0 }); Ok(()) }).unwrap();
            s.end_run(&RunDone { routine: "r-1".into(), thread: t, result: None, error: Some(format!("boom {i}")) }, "failed").unwrap();
        }
        let alerts: Vec<Reply> = s.replies(Some("agent")).unwrap().into_iter().filter(|r| r.kind == "alert").collect();
        assert_eq!(alerts.len(), 1, "once, at the third: {alerts:?}");
        assert!(alerts[0].text.contains("its last 3 runs failed; the last error: boom 2"), "{}", alerts[0].text);
        assert!(s.events().unwrap().iter().any(|(_, e)| e.thread == "agent" && matches!(&e.kind, EventKind::User { text, .. } if text.starts_with("[FreeFitty] Duty x"))), "the open owner is told");
        assert!(s.thread("agent.rt-x-0").unwrap().unwrap().closed.is_some(), "end_run closes the run");
    }

    #[test]
    fn freefittys_own_messages_never_make_bring_back_or_reach_a_closed_thread() {
        let d = tempfile::tempdir().unwrap();
        let s = Store::open(d.path(), false).unwrap();
        let ho = |t: &str| Event { id: format!("handoff-{t}"), thread: t.into(), due_ms: 0, created_ms: 0, attempts: 0,
                                   kind: EventKind::User { text: "[Hand-off from a, hop 1]\n\nx".into(), metadata: serde_json::json!({"synthetic": "hand_off"}) } };
        assert!(s.push(ho("nobody")).unwrap().is_none() && s.thread("nobody").unwrap().is_none(), "a missing thread is not made");
        s.new_thread("gone", &ThreadMeta::default()).unwrap();
        s.delete_thread("gone").unwrap();
        assert!(s.push(ho("gone")).unwrap().is_none() && s.thread("gone").unwrap().is_none() && s.is_deleted("gone").unwrap(), "a deleted one stays deleted");
        s.new_thread("shut", &ThreadMeta { closed: Some("x".into()), ..Default::default() }).unwrap();
        assert!(s.push(ho("shut")).unwrap().is_none(), "a closed one gets nothing");
        s.new_thread("open", &ThreadMeta::default()).unwrap();
        assert!(s.push(ho("open")).unwrap().is_some());
    }

    #[test]
    fn a_redrive_does_not_reopen_a_closed_routine_run() {
        let d = tempfile::tempdir().unwrap();
        let s = Store::open(d.path(), false).unwrap();
        let run = ThreadMeta { routine_of: Some(crate::routines::RoutineOf { routine: "r-1".into(), owner: "agent".into() }), closed: Some("routine run done".into()), ..Default::default() };
        s.new_thread("agent.rt-x-1", &run).unwrap();
        s.new_thread("plain", &ThreadMeta { closed: Some("boom".into()), ..Default::default() }).unwrap();
        for t in ["agent.rt-x-1", "plain"] {
            let seq = s.push(Event { id: format!("e-{t}"), thread: t.into(), due_ms: 0, created_ms: 0, attempts: 0, kind: EventKind::User { text: "x".into(), metadata: Value::Null } }).unwrap().unwrap();
            s.bury(&[seq], t, "test").unwrap();
        }
        let back = s.redrive(None).unwrap();
        assert_eq!(back.iter().map(|(_, e)| e.thread.as_str()).collect::<Vec<_>>(), vec!["plain"], "the run's dead letter is dropped, not run");
        assert!(s.dlq().unwrap().is_empty());
        assert!(s.thread("agent.rt-x-1").unwrap().unwrap().closed.is_some(), "the run stays closed");
        assert!(s.thread("plain").unwrap().unwrap().closed.is_none(), "a plain thread reopens as before");
    }

    #[test]
    fn a_deleted_thread_is_not_made_again_by_a_late_result() {
        // FF-CLOSE-409 1569b7d055: a run a thread started before DELETE posts its result afterwards
        let d = tempfile::tempdir().unwrap();
        let s = Store::open(d.path(), false).unwrap();
        let ev = |id: &str, kind: EventKind| Event { id: id.into(), thread: "t1".into(), due_ms: 0, created_ms: 0, attempts: 0, kind };
        let result = |id: &str| ev(id, EventKind::ToolResult { call: "c1".into(), provider_call_id: None, text: "late".into(), images: vec![] });
        let user = |id: &str| ev(id, EventKind::User { text: "hi".into(), metadata: Value::Null });
        // a thread that never existed is still made by a result: a result nobody awaits is said to the model
        assert!(s.push(result("r0")).unwrap().is_some());
        s.delete_thread("t1").unwrap();
        assert!(s.thread("t1").unwrap().is_none());
        assert_eq!(s.push(result("r1")).unwrap(), None, "a result for a deleted thread is dropped");
        assert!(s.thread("t1").unwrap().is_none(), "and the thread stays deleted");
        assert!(s.events().unwrap().is_empty(), "nothing is queued");
        let sub = ev("s1", EventKind::Subscription { call: "c1".into(), text: "tick".into(), r#final: false });
        assert_eq!(s.push(sub).unwrap(), None, "nor a subscription event");
        // a person's message to that id makes it again, and then results reach it as before
        assert!(s.push(user("u1")).unwrap().is_some());
        assert!(s.thread("t1").unwrap().is_some());
        assert!(s.push(result("r2")).unwrap().is_some());
        // the tombstone survives a restart
        s.delete_thread("t1").unwrap();
        drop(s);
        let s = Store::open(d.path(), false).unwrap();
        assert_eq!(s.push(result("r3")).unwrap(), None);
    }
    #[test]
    fn a_slice_of_a_thread_deleted_under_it_commits_nothing() {
        // FF-DELETE-RACE 1fb8b949c1: an event stored just before DELETE, whose slice commits after it
        let d = tempfile::tempdir().unwrap();
        let s = Store::open(d.path(), false).unwrap();
        let user = Event { id: "u1".into(), thread: "t1".into(), due_ms: 0, created_ms: 0, attempts: 0, kind: EventKind::User { text: "hi".into(), metadata: Value::Null } };
        let seq = s.push(user.clone()).unwrap().unwrap();
        s.delete_thread("t1").unwrap();
        assert!(s.is_deleted("t1").unwrap());
        let wake = Event { id: "w1".into(), thread: "t1".into(), due_ms: now_ms() + 60_000, created_ms: 0, attempts: 0, kind: EventKind::User { text: "later".into(), metadata: Value::Null } };
        let c = Commit { thread: "t1", meta: ThreadMeta::default(), messages: vec![serde_json::json!({"role": "assistant", "content": "hi"})], done: vec![seq], done_ids: vec!["u1".into()],
            replies: vec![("hi".into(), None, "text".into(), Value::Null)], events: vec![wake], invocations: vec![], new_threads: vec![("g1".into(), ThreadMeta::default())], run_done: None };
        assert!(s.commit(c).unwrap().is_none(), "the commit is dropped");
        assert!(s.thread("t1").unwrap().is_none() && s.thread("g1").unwrap().is_none(), "no thread is made");
        assert!(s.events().unwrap().is_empty() && s.replies(None).unwrap().is_empty(), "no wake-up and no reply");
        assert!(s.is_processed("u1").unwrap(), "the consumed event counts as run");
        // a thread that is there commits as before
        let seq = s.push(Event { id: "u2".into(), ..user }).unwrap().unwrap();
        assert!(!s.is_deleted("t1").unwrap());
        let c = Commit { thread: "t1", meta: s.thread("t1").unwrap().unwrap(), messages: vec![], done: vec![seq], done_ids: vec!["u2".into()], replies: vec![], events: vec![], invocations: vec![], new_threads: vec![], run_done: None };
        assert!(s.commit(c).unwrap().is_some());
    }

    #[test]
    fn tombstones_go_when_the_thread_is_made_again_or_after_a_week() {
        let d = tempfile::tempdir().unwrap();
        let s = Store::open(d.path(), false).unwrap();
        let user = |t: &str| Event { id: format!("u-{t}"), thread: t.into(), due_ms: 0, created_ms: 0, attempts: 0, kind: EventKind::User { text: "hi".into(), metadata: Value::Null } };
        s.push(user("t1")).unwrap();
        s.delete_thread("t1").unwrap();
        // /say with tools or an expert makes the id again through new_thread_with
        s.new_thread_with("t1", None, Some(vec!["echo".into()]), &user("t1")).unwrap();
        assert!(s.db.begin_read().unwrap().open_table(DELETED).unwrap().get("t1").unwrap().is_none(), "made again: no tombstone");
        // a tombstone quiet for TOMBSTONE_KEEP_MS is pruned by the next delete; a fresh one stays, and so does an
        // old one that just turned away an event (a subscription still firing)
        let w = s.db.begin_write().unwrap();
        w.open_table(DELETED).unwrap().insert("old", now_ms() - TOMBSTONE_KEEP_MS - 1).unwrap();
        w.open_table(DELETED).unwrap().insert("firing", now_ms() - TOMBSTONE_KEEP_MS - 1).unwrap();
        w.open_table(DELETED).unwrap().insert("recent", now_ms() - 1000).unwrap();
        w.commit().unwrap();
        let tick = Event { id: "s1".into(), thread: "firing".into(), due_ms: 0, created_ms: 0, attempts: 0, kind: EventKind::Subscription { call: "c1".into(), text: "tick".into(), r#final: false } };
        assert_eq!(s.push(tick).unwrap(), None, "turned away");
        s.delete_thread("t1").unwrap();
        let r = s.db.begin_read().unwrap();
        let del = r.open_table(DELETED).unwrap();
        assert!(del.get("old").unwrap().is_none(), "a week-quiet tombstone is gone");
        assert!(del.get("firing").unwrap().is_some(), "one still turning events away stays");
        assert!(del.get("recent").unwrap().is_some() && del.get("t1").unwrap().is_some());
    }

    #[test]
    fn transcripts_follow_the_store_and_catch_up_after_a_crash() {
        let d = tempfile::tempdir().unwrap();
        let logs = d.path().join("logs");
        let msg = |r: &str, t: &str| serde_json::json!({"role": r, "content": t});
        let created;
        {
            let s = Store::open(d.path(), false).unwrap().with_transcripts(&logs).unwrap();
            s.import_messages("t1", &[msg("user", "one"), msg("assistant", "two")]).unwrap();
            created = s.thread("t1").unwrap().unwrap().created_ms;
            let path = s.transcript_path("t1", created).unwrap();
            let lines: Vec<Value> = std::fs::read_to_string(&path).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
            assert_eq!(lines.len(), 2);
            assert_eq!((lines[1]["thread"].as_str(), lines[1]["index"].as_u64(), lines[1]["message"]["content"].as_str()), (Some("t1"), Some(1), Some("two")));
            assert_eq!(lines[0]["created_ms"].as_u64(), Some(created));
            // a crash: the second line half written, and a message the log never got
            let text = std::fs::read_to_string(&path).unwrap();
            let first = text.lines().next().unwrap().len() + 1;
            std::fs::write(&path, &text[..first + 10]).unwrap();
            let w = s.db.begin_write().unwrap();
            {
                let mut m = w.open_table(MESSAGES).unwrap();
                m.insert(("t1", 2), enc(&msg("user", "three")).as_slice()).unwrap();
                let mut t = w.open_table(THREADS).unwrap();
                let mut meta: ThreadMeta = dec(t.get("t1").unwrap().unwrap().value()).unwrap();
                meta.messages = 3;
                t.insert("t1", enc(&meta).as_slice()).unwrap();
            }
            w.commit().unwrap();
        }
        let s = Store::open(d.path(), false).unwrap().with_transcripts(&logs).unwrap();
        let path = s.transcript_path("t1", created).unwrap();
        let idx: Vec<u64> = std::fs::read_to_string(&path).unwrap().lines().map(|l| serde_json::from_str::<Value>(l).unwrap()["index"].as_u64().unwrap()).collect();
        assert_eq!(idx, vec![0, 1, 2], "the half line is cut and the log caught up from the store");
        // a thread id used again after a delete is a new log; the old one stays
        s.delete_thread("t1").unwrap();
        std::thread::sleep(std::time::Duration::from_millis(5));
        s.import_messages("t1", &[msg("user", "again")]).unwrap();
        let again = s.thread("t1").unwrap().unwrap().created_ms;
        assert_ne!(again, created);
        assert_eq!(std::fs::read_to_string(s.transcript_path("t1", again).unwrap()).unwrap().lines().count(), 1);
        assert_eq!(std::fs::read_to_string(&path).unwrap().lines().count(), 3);
    }
}
