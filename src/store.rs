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
/// How long a deleted thread's tombstone is kept.
const TOMBSTONE_KEEP_MS: u64 = 7 * 24 * 3600 * 1000;

/// The layout of the tables above. Stored under meta "schema": a store written by a newer layout is refused, an older
/// one is migrated step by step in `Store::open` (none needed yet: 1 is the layout every store so far has had).
pub const SCHEMA: u64 = 1;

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
}

pub struct Store {
    db: Database,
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
        Ok(Store { db })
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
            copy!(THREADS, MESSAGES, EVENTS, PROCESSED, DLQ, REPLIES, INVOCATIONS, TOOLSETS, EXPERTS, META);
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
        let w = self.db.begin_write()?;
        {
            let mut t = w.open_table(THREADS)?;
            t.remove(thread)?;
            let mut m = w.open_table(MESSAGES)?;
            let keys: Vec<u64> = m.range((thread, 0)..(thread, u64::MAX))?.map(|e| e.map(|(k, _)| k.value().1)).collect::<Result<_, _>>()?;
            for k in keys { m.remove((thread, k))?; }
            let mut ev = w.open_table(EVENTS)?;
            let seqs: Vec<u64> = ev.iter()?.filter_map(|e| e.ok()).filter(|(_, v)| dec::<Event>(v.value()).map(|e| e.thread == thread).unwrap_or(false)).map(|(k, _)| k.value()).collect();
            for s in seqs { ev.remove(s)?; }
            let mut rp = w.open_table(REPLIES)?;
            let seqs: Vec<u64> = rp.iter()?.filter_map(|e| e.ok()).filter(|(_, v)| dec::<Reply>(v.value()).map(|r| r.thread == thread).unwrap_or(false)).map(|(k, _)| k.value()).collect();
            for s in seqs { rp.remove(s)?; }
            // its dead letters and the invocations still to post, whose callbacks would otherwise recreate it
            let mut dlq = w.open_table(DLQ)?;
            let seqs: Vec<u64> = dlq.iter()?.filter_map(|e| e.ok()).filter(|(_, v)| dec::<Event>(v.value()).map(|e| e.thread == thread).unwrap_or(false)).map(|(k, _)| k.value()).collect();
            for s in seqs { dlq.remove(s)?; }
            let mut inv = w.open_table(INVOCATIONS)?;
            let calls: Vec<String> = inv.iter()?.filter_map(|e| e.ok()).filter(|(_, v)| dec::<Invocation>(v.value()).map(|i| i.thread == thread).unwrap_or(false)).map(|(k, _)| k.value().to_owned()).collect();
            for c in calls { inv.remove(c.as_str())?; }
            // and a result still on its way (a run the thread started before it was deleted) is dropped, not
            // turned into a fresh thread that answers it
            // tombstones quiet for a week go (Store::push renews one each time it turns an event away), so the
            // table stays small and a subscription that still fires keeps its thread deleted
            let mut del = w.open_table(DELETED)?;
            let cut = now_ms().saturating_sub(TOMBSTONE_KEEP_MS);
            let old: Vec<String> = del.iter()?.filter_map(|e| e.ok()).filter(|(_, v)| v.value() < cut).map(|(k, _)| k.value().to_owned()).collect();
            for k in old { del.remove(k.as_str())?; }
            del.insert(thread, now_ms())?;
        }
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
        w.commit()?;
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
            let b = d.path().join("snap.redb");
            assert!(s.backup(&b).unwrap() > 0);
            assert_eq!(Store::schema_of(&b).unwrap(), SCHEMA);
            let back = Database::open(&b).unwrap();
            assert!(back.begin_read().unwrap().open_table(THREADS).unwrap().get("t1").unwrap().is_some(), "the snapshot holds the thread");
            let w = s.db.begin_write().unwrap();
            w.open_table(META).unwrap().insert("schema", SCHEMA + 1).unwrap();
            w.commit().unwrap();
        }
        let e = Store::open(d.path(), false).err().expect("refused");
        assert!(e.to_string().contains("newer freefitty"), "{e}");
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
            replies: vec![("hi".into(), None, "text".into(), Value::Null)], events: vec![wake], invocations: vec![], new_threads: vec![("g1".into(), ThreadMeta::default())] };
        assert!(s.commit(c).unwrap().is_none(), "the commit is dropped");
        assert!(s.thread("t1").unwrap().is_none() && s.thread("g1").unwrap().is_none(), "no thread is made");
        assert!(s.events().unwrap().is_empty() && s.replies(None).unwrap().is_empty(), "no wake-up and no reply");
        assert!(s.is_processed("u1").unwrap(), "the consumed event counts as run");
        // a thread that is there commits as before
        let seq = s.push(Event { id: "u2".into(), ..user }).unwrap().unwrap();
        assert!(!s.is_deleted("t1").unwrap());
        let c = Commit { thread: "t1", meta: s.thread("t1").unwrap().unwrap(), messages: vec![], done: vec![seq], done_ids: vec!["u2".into()], replies: vec![], events: vec![], invocations: vec![], new_threads: vec![] };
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
}
