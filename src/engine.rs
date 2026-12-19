//! A slice: one thread, the events that arrived for it, one model turn, one commit.
//!
//! The conversation is loaded, the new events become messages (a person's text, a tool's result, a wake-up),
//! the model answers once. Its text becomes a reply; each tool call becomes a wake-up event (the sleeps) or
//! a RAP invocation. All of it, the consumed events included, is one transaction in the store, and only
//! after that commit are invocations posted and replies handed out. A crash before the commit re-runs the
//! slice from the same events; one after it cannot run the turn twice, because the events are gone and
//! their ids are recorded as processed.
//!
//! What the model sees is the *live view*: the shared prefix (the system prompt, then the thread's expert
//! messages if it has one), the bridge left by the last refocus (a framing line and the model's own notes with
//! the calls still awaited), then the history from the refocus point. The history itself is never changed.

use crate::config::Config;
use crate::rap::{self, ToolBox};
use crate::router::{ChatError, Router};
use crate::store::{now_ms, Commit, Compaction, Event, EventKind, GoldfishOf, Invocation, PendingCall, Store, ThreadMeta};
use crate::window;
use serde_json::{json, Value};
use std::sync::Arc;

pub struct Engine {
    pub cfg: Config,
    pub store: Arc<Store>,
    pub router: Arc<Router>,
    pub tools: Arc<ToolBox>,
    pub system: String,
    /// What `system_prompt_commands` put into `system`, as it was at start.
    pub hoisted: Vec<crate::config::Hoisted>,
    /// Instruction ids whose text is on disk already.
    pub instructions_seen: std::sync::Mutex<std::collections::HashSet<String>>,
    pub compact_prompt: String,
    pub callback_url: String,
    /// The latest node-count-over-estimate ratio any thread saw, times 1000; 0 until a turn has run.
    pub scale_hint: std::sync::atomic::AtomicU64,
    /// Where quiet threads' cached state is parked (`park`); None = off.
    pub parking: Option<Arc<crate::park::Parking>>,
    /// Whether a slice of a thread is running (the queue's own record, waiting for a slot included); set once the
    /// queue exists. A thread is never parked mid-turn.
    pub inflight: Arc<std::sync::OnceLock<Box<dyn Fn(&str) -> bool + Send + Sync>>>,
    /// This engine, for tasks that outlive a call (a park firing later); set once the engine is in its Arc.
    pub me: std::sync::OnceLock<std::sync::Weak<Engine>>,
    pub experts: Arc<crate::experts::Experts>,
    pub metrics: Arc<crate::metrics::Metrics>,
    /// Queues an event from outside a slice (a commissioned expert's result); set once the queue exists.
    pub deliver: Arc<std::sync::OnceLock<Box<dyn Fn(Event) + Send + Sync>>>,
}

/// What a goldfish's turn said, for its elephant: the text of its assistant messages.
fn text_for_elephant(msgs: &[Value]) -> String {
    msgs.iter().filter(|m| m["role"] == "assistant").filter_map(|m| m["content"].as_str()).map(str::trim).filter(|t| !t.is_empty()).collect::<Vec<_>>().join("\n")
}


pub enum Outcome {
    Done,
    /// Nothing ran (the daemon is stopping and the turn never reached a node): the events stay as they were, no
    /// attempt counted, and run after the restart.
    Requeue,
    /// Nothing was committed; the events run again after `retry_after_s`, and dead-letter past `max_attempts`.
    Transient(String),
    /// Nothing was committed and no retry can help; the events dead-letter now and the thread is closed.
    Fatal(String),
    /// Nothing ran (an on-demand window is not open yet): the events run again in the given seconds, no attempt counted.
    Defer(String, u64),
}

const UNKNOWN_TOOL_ROUNDS: usize = 3;
const MAX_INLINE_ROUNDS: usize = 16;
/// A model making the same calls (names and arguments) again and again is a harness bug until shown otherwise
/// (dad 2026-11-11; that day a goldfish ran one `ls | grep` 335 times because it saw every result one turn late).
/// At REPEAT_WARN in a row the journal says so, loudly. Looking for the bug does not stop the loop, and a loop holds
/// a node for hours (pod 2026-11-17: a librarian thread on the DeepSeek pair, no goldfish, made one call in 293
/// turns, a fixed point of greedy decoding). So the repeat guard acts on every thread: at the config's
/// `repeat_nudge` (5) in a row the next request says so in one line (`repeat_note`), and at `repeat_end` (20) the
/// thread is ended with that reason, the turn's calls not run (`repeat_over`). The journal names the thread, the
/// call and the count each time, so the bug behind a loop is still there to find.
const REPEAT_WARN: usize = 3;
/// How FreeFitty's own notes to the model begin (a cut-off reply, the repeat guard's line).
const NOTE: &str = "[FreeFitty]";
/// Turns cut off at the output limit with no whole tool call that a slice answers with a note and goes on.
const CUT_OFF_ROUNDS: usize = 2;
/// Empty replies (no text, no tool call) that a slice answers with a note and goes on.
const SILENT_ROUNDS: usize = 2;
/// Malformed raw DSML replies with no recoverable tool call that a slice answers with a note and retries.
const MALFORMED_DSML_ROUNDS: usize = 2;

pub fn tokens(v: &[Value]) -> u64 {
    v.iter().map(window::weigh).sum()
}

/// The bytes / 4 estimate scaled up by `scale` (never down: a node that reports fewer tokens than the estimate,
/// a fake, a different accounting, never makes the guard looser than bytes / 4).
pub fn calibrated(est: u64, scale: f64) -> u64 {
    if scale <= 1.0 { est } else { (est as f64 * scale) as u64 }
}

/// The bytes / 4 of a request's tool definitions: counted by the node, left out of the messages' estimate. On a
/// short thread they are most of the prompt (4,258 tokens over a 450-token estimate on 2026-11-08), and that ratio,
/// as the shared hint, closed a new goldfish as "context full" at ten times its size.
pub fn overhead_tokens(body: &Value) -> u64 {
    body.get("tools").map(|t| serde_json::to_vec(t).map(|b| b.len()).unwrap_or(0) as u64 / 4).unwrap_or(0)
}

/// The most the latest ratio of some other thread can scale a thread that has no count of its own yet. Qwen runs
/// about 1.3 over bytes / 4; a thread's own count, or the node's overflow count, still scales past this.
pub const HINT_SCALE_MAX: f64 = 2.0;

/// A thread's own node-count-over-estimate ratio from its last turn, if it has one and it is over 1.
pub fn own_scale(meta: &ThreadMeta) -> Option<f64> {
    (meta.prompt_est > 0 && meta.prompt_tokens > meta.prompt_est).then(|| meta.prompt_tokens as f64 / meta.prompt_est as f64)
}

/// The node's count in a context-overflow message, if it says.
/// Matches `serve.flerp.http`/strixite ("prompt is N"), `dsv41-flash.strixfold-tp4` ("rendered prompt has N"),
/// `gguf.llamacpp-cpu` ("request (N tokens)"), and `glm53-flash.enginelab-tp4` ("prompt of N tokens").
pub fn overflow_count(msg: &str) -> Option<u64> {
    let m = msg.to_ascii_lowercase();
    for prefix in ["prompt is ", "rendered prompt has ", "request (", "prompt of "] {
        if let Some(pos) = m.find(prefix) {
            let start = pos + prefix.len();
            let digits: String = m[start..].chars().take_while(|c| c.is_ascii_digit()).collect();
            if let Ok(n) = digits.parse::<u64>() {
                if n > 0 {
                    return Some(n);
                }
            }
        }
    }
    None
}

/// A node's 400 that says the prompt does not fit its context: no retry fixes it.
pub fn is_context_overflow(msg: &str) -> bool {
    // the servers' own phrasings only: an overflow closes the thread, so any other 400 that happens to mention
    // context and tokens must not read as one (review 2026-11-11)
    let m = msg.to_ascii_lowercase();
    [
        "the context holds",
        "maximum context length",
        "exceeds the available context size",
        "exceed the context window",
        "exceeds the context window",
        "context_length_exceeded",
        "does not fit the context",
        "does not fit options.num_ctx",
        "exceeds context capacity",
    ]
        .iter().any(|p| m.contains(p))
}

/// The shared prefix: the system prompt, then the expert's own messages. The system message is always the
/// first and the same for every thread, so every node's cache serves it to all of them.
pub fn prefix(system: &str, store: &Store, meta: &ThreadMeta) -> anyhow::Result<Vec<Value>> {
    let mut p = vec![json!({"role": "system", "content": system})];
    if let Some(key) = &meta.expert {
        let e = store.expert(key)?.ok_or_else(|| anyhow::anyhow!("expert {key} is not stored"))?;
        p.extend(e.messages);
    }
    Ok(p)
}

/// The paging rule's `page_results_after_turns` for this thread: 0 (never advances) for a goldfish. A goldfish
/// lives a few turns on its expert's frozen state, so a paging batch only breaks the cache it was born to reuse;
/// an elephant lives long enough to need the room (dad 2026-11-09). Handles already shown stay.
pub fn page_after(after_turns: u64, meta: &ThreadMeta) -> u64 {
    if meta.goldfish_of.is_some() { 0 } else { after_turns }
}

/// What the model sees: the prefix, then (after a refocus) the bridge and notes, then (after a window cut) the
/// `[Paged.]` notice, then history from the window's start. A result whose call is not in the shown tail gets a
/// stub call on the notes or notice side so the template sees a call before every result. `pending` is the
/// thread's pending list as read at slice start.
pub fn live_view(prefix: &[Value], meta: &ThreadMeta, history: &[Value], pending: &[PendingCall], page_min_bytes: u64) -> Vec<Value> {
    live_view_opts(prefix, meta, history, pending, page_min_bytes, false)
}

pub fn live_view_opts(prefix: &[Value], meta: &ThreadMeta, history: &[Value], pending: &[PendingCall], page_min_bytes: u64, append_only_recall: bool) -> Vec<Value> {
    let mut v: Vec<Value> = prefix.to_vec();
    let low = meta.compactions.last().map(|c| c.from as usize).unwrap_or(0).min(history.len());
    let from = (meta.window_from as usize).max(low).min(history.len());
    // pending calls need a stub only once the view no longer starts at the beginning (their own message may have left)
    let stubs = window::orphan_calls(history, from, if from > 0 { pending } else { &[] });
    let mut stubs_placed = false;
    if let Some(c) = meta.compactions.last() {
        // Stable kept anchors FIRST (right after system prefix, sorted by survived DESC, start ASC)
        // so frequently-kept anchors lock into the front of the context for KV-cache prefix reuse across refocuses.
        if from == low && !c.kept.is_empty() {
            for &(a, b) in &c.kept {
                let a = (a as usize).min(low);
                let b = (b as usize).min(low.saturating_sub(1));
                if a <= b && b < history.len() {
                    let marker = format!("[kept msgs #{a}..#{b} of the earlier conversation]");
                    let mut first = history[a].clone();
                    if v.last().and_then(|m| m.get("role")).and_then(Value::as_str) == Some("user") {
                        v.push(json!({"role": "assistant", "content": "[kept anchor acknowledged]"}));
                    }
                    if first.get("role").and_then(Value::as_str) == Some("user") {
                        match first.get_mut("content") {
                            Some(Value::String(s)) => { *s = format!("{marker}\n{s}"); }
                            Some(Value::Array(arr)) => { arr.insert(0, json!({"type": "text", "text": marker})); }
                            _ => { first["content"] = json!(marker); }
                        }
                        v.push(first);
                        for msg in &history[a + 1..=b] {
                            v.push(msg.clone());
                        }
                    } else {
                        v.push(json!({"role": "user", "content": marker}));
                        for msg in &history[a..=b] {
                            v.push(msg.clone());
                        }
                    }
                }
            }
            if v.last().and_then(|m| m.get("role")).and_then(Value::as_str) == Some("user") {
                v.push(json!({"role": "assistant", "content": "[kept anchor acknowledged]"}));
            }
        }
        let focus = c.focus.as_deref().map(|f| format!(" Focus: {f}")).unwrap_or_default();
        // the memory snapshot goes inside this line: the notes message may carry stub calls the tail's results follow
        let memory = c.memory.as_deref().map(|m| format!("\n[Your memory file my/{} as of this refocus:]\n{m}", crate::workspace::MEMORY)).unwrap_or_default()
            + &c.duties.as_deref().map(|d| format!("\n[Your standing duties as of this refocus:]\n{d}")).unwrap_or_default();
        v.push(json!({"role": "user", "content": format!("[Refocus. The conversation so far is replaced by your notes, which follow.{focus}]{memory}")}));
        let mut notes = json!({"role": "assistant", "content": c.summary});
        if !stubs.is_empty() && from == low { notes["tool_calls"] = Value::Array(stubs.clone()); stubs_placed = true; }
        v.push(notes);
    }
    if from > low {
        let resident: Vec<u64> = meta.resident.iter().copied().filter(|&i| (i as usize) < from).collect();
        // one fixed sentence for a thread with the workspace: it changes only with the tool list, never between cuts
        let memory = if crate::workspace::listed(meta.tools.as_deref()) { format!(" Your memory file is my/{}.", crate::workspace::MEMORY) } else { String::new() };
        v.push(json!({"role": "user", "content": format!("{}{memory}{}", window::notice(history, low, from), window::resident_text(history, &resident))}));
        if !stubs.is_empty() { v.push(json!({"role": "assistant", "content": "", "tool_calls": stubs.clone()})); stubs_placed = true; }
    }
    if !stubs.is_empty() && !stubs_placed {
        // no refocus and no cut, yet a result's call is missing (a migrated history): a stub turn before the tail
        v.push(json!({"role": "user", "content": "[The calls these results answer were made before this view begins.]"}));
        v.push(json!({"role": "assistant", "content": "", "tool_calls": stubs}));
    }
    // old tool results below the paging mark are handles; the text stays stored and `recall` returns it
    let paged_before = (meta.paged_before as usize).min(history.len());
    let calls = if page_min_bytes > 0 && paged_before > from { window::calls_by_id(history) } else { Default::default() };
    let pins: &[u64] = if append_only_recall { &[] } else { &meta.pinned };
    for i in from..history.len() {
        if page_min_bytes > 0 && i < paged_before && window::pageable(history, i, page_min_bytes, pins) {
            v.push(window::handle(i, &history[i], &calls));
        } else {
            v.push(history[i].clone());
        }
    }
    v
}

/// A `commission_expert` call checked and built during a slice, registered after its commit.
struct Commissioned {
    expert: crate::store::Expert,
    definition: Option<(std::path::PathBuf, String)>,
    thread: String,
    call: String,
    provider_call_id: Option<String>,
}

impl Engine {
    /// The expert that answers a call to an expert's tool now: the tool's own, or its `fallback` while no node of
    /// the own one's model can take a turn.
    async fn tool_expert(&self, tool: &str, expert: String, spec: &crate::experts::ToolSpec) -> String {
        let Some(fallback) = spec.fallback.as_deref() else { return expert };
        let model = match self.experts.key(&expert).await.and_then(|k| self.store.expert(&k).ok().flatten()) {
            Some(e) => e.model.unwrap_or_else(|| self.cfg.model.clone()),
            None => return expert,
        };
        if self.router.usable_for(&model).await || self.experts.key(fallback).await.is_none() { return expert; }
        tracing::info!("{tool}: no {model} node can take a turn now; {fallback} answers instead of {expert}");
        fallback.to_owned()
    }

    /// The instructions this turn runs under (the system prompt and the thread's tool definitions, by the hash an
    /// expert's frozen context carries too): recorded on the thread where they change, their text kept once under
    /// `<data_dir>/instructions/<id>.json`, so every turn in every log traces to exactly what the model was told
    /// (dad 2026-11-11: an instruction change invalidates what earlier logs say about a tool's use).
    fn note_instructions(&self, meta: &mut ThreadMeta, from: u64, defs: &[Value]) {
        let id = crate::experts::context(&self.system, defs);
        if meta.instructions.last().map(|(_, i)| i) != Some(&id) { meta.instructions.push((from, id.clone())); }
        if !self.instructions_seen.lock().unwrap().insert(id.clone()) { return; }
        let dir = self.cfg.data_dir.join("instructions");
        let body = json!({"id": id, "system": self.system, "tools": defs, "hoisted": self.hoisted, "build": crate::BUILD, "first_used_ms": now_ms()});
        let wrote = std::fs::create_dir_all(&dir)
            .and_then(|_| std::fs::OpenOptions::new().write(true).create_new(true).open(dir.join(format!("{id}.json"))))
            .and_then(|mut f| std::io::Write::write_all(&mut f, &serde_json::to_vec_pretty(&body).unwrap_or_default()));
        match wrote {
            Ok(()) => tracing::info!("instructions {id}: first used; kept in {}", dir.display()),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(e) => {
                tracing::warn!("instructions {id}: not kept ({e}); tried again on the next turn");
                self.instructions_seen.lock().unwrap().remove(&id);
            }
        }
    }

    pub async fn slice(&self, thread: &str, batch: &[(u64, Event)]) -> Outcome {
        match self.run(thread, batch).await {
            Ok(o) => o,
            Err(e) => Outcome::Transient(format!("store: {e:#}")),
        }
    }

    /// The live view of a stored thread, for the API.
    pub fn view(&self, thread: &str) -> anyhow::Result<Vec<Value>> {
        let meta = self.store.thread(thread)?.unwrap_or_default();
        let history = self.store.messages(thread)?;
        let p = prefix(&self.system, &self.store, &meta)?;
        Ok(live_view_opts(&p, &meta, &history, &meta.pending, self.page_min_for(&meta), self.cfg.append_only_recall))
    }

    async fn run(&self, thread: &str, batch: &[(u64, Event)]) -> anyhow::Result<Outcome> {
        let mut meta = match self.store.thread_or_deleted(thread)? {
            Ok(m) => m,
            // FF-DELETE-RACE 1fb8b949c1: an event stored just before DELETE removed its thread reached the queue
            // after DELETE had emptied it; its thread stays deleted and no turn runs
            Err(true) => {
                tracing::info!("{thread}: deleted; {} queued event(s) dropped", batch.len());
                // a person's stale message may have taken a live slot as it was queued
                self.router.end_live(thread);
                let done: Vec<u64> = batch.iter().map(|(s, _)| *s).collect();
                let done_ids: Vec<String> = batch.iter().map(|(_, e)| e.id.clone()).collect();
                self.store.commit(Commit { thread, meta: Default::default(), messages: vec![], done, done_ids, replies: vec![], events: vec![], invocations: vec![], new_threads: vec![], run_done: None })?;
                return Ok(Outcome::Done);
            }
            Err(false) => Default::default(),
        };
        // the view's named events: a cut, a paging batch, a refocus (images fade only at one of them)
        let marks = (meta.window_from, meta.paged_before, meta.compactions.len());
        if let Some(why) = &meta.closed {
            // a routine run that has ended: a late result or a firing's leftover is consumed without a turn, not
            // dead-lettered (its routine no longer follows it, and a redrive would reopen it)
            if meta.routine_of.is_some() {
                tracing::info!("{thread}: routine run is closed ({why}); {} late event(s) dropped", batch.len());
                let done: Vec<u64> = batch.iter().map(|(s, _)| *s).collect();
                let done_ids: Vec<String> = batch.iter().map(|(_, e)| e.id.clone()).collect();
                self.store.commit(Commit { thread, meta, messages: vec![], done, done_ids, replies: vec![], events: vec![], invocations: vec![], new_threads: vec![], run_done: None })?;
                return Ok(Outcome::Done);
            }
            return Ok(Outcome::Fatal(format!("thread is closed: {why}")));
        }
        // events already run (a redrive of something that had committed) are consumed without effect
        let mut live: Vec<&(u64, Event)> = Vec::new();
        for e in batch {
            if self.store.is_processed(&e.1.id)? {
                tracing::info!("{thread}: event {} already ran, dropped", e.1.id);
            } else {
                live.push(e);
            }
        }
        let done: Vec<u64> = batch.iter().map(|(s, _)| *s).collect();
        let done_ids: Vec<String> = batch.iter().map(|(_, e)| e.id.clone()).collect();
        if live.is_empty() {
            self.store.commit(Commit { thread, meta, messages: vec![], done, done_ids, replies: vec![], events: vec![], invocations: vec![], new_threads: vec![], run_done: None })?;
            return Ok(Outcome::Done);
        }

        // ---- the new messages ------------------------------------------------------------------
        let pending_at_start = meta.pending.clone();
        let mut new_messages: Vec<Value> = Vec::new();
        let mut reply_to: Option<String> = None;
        let mut refocus: Option<Option<String>> = None;
        // images go after every tool message of the batch: a user message between two results would split them
        let mut image_messages: Vec<Value> = Vec::new();
        for (_, ev) in &live {
            match &ev.kind {
                EventKind::User { text, .. } if !self.cfg.test_panic_on.is_empty() && *text == self.cfg.test_panic_on => {
                    panic!("test_panic_on: {text}");
                }
                EventKind::User { text, metadata } => {
                    // a person may speak while tool calls are outstanding: the calls stay pending and their
                    // results land later as tool messages (the templates render that)
                    new_messages.push(json!({"role": "user", "content": text}));
                    // what FreeFitty itself says (a duty firing, a hand-off, an alert) is not a person speaking
                    if metadata.get("synthetic").is_none() { meta.last_person_ms = now_ms(); meta.hops = 0; }
                    // a hand-off carries its chain's length: the work it brings is that many steps from a person
                    if metadata.get("synthetic").and_then(|s| s.as_str()) == Some("hand_off") {
                        if let Some(h) = metadata.get("hops").and_then(|h| h.as_u64()) { meta.hops = meta.hops.max(h); }
                    }
                    reply_to = Some(ev.id.clone());
                }
                EventKind::ToolResult { call, text, images, .. } => {
                    // a result for a call nobody is waiting on (a late one, a thread moved here from another
                    // host) is said in the user role: a tool message with no call before it breaks the template
                    // the stored tool message names the call by the id the assistant message carries (the model's
                    // own when it gave one), so a template or validator that pairs them finds the pair
                    let awaited = meta.pending.iter().any(|p| &p.id == call);
                    let shown_id = meta.pending.iter().find(|p| &p.id == call).and_then(|p| p.provider_call_id.clone()).unwrap_or_else(|| call.clone());
                    meta.pending.retain(|p| &p.id != call);
                    let text = if images.is_empty() { text.clone() } else { format!("{text}\n[{} image(s) follow]", images.len()) };
                    new_messages.push(if awaited {
                        json!({"role": "tool", "tool_call_id": shown_id, "content": text})
                    } else {
                        json!({"role": "user", "content": format!("[late result for tool call {call}] {text}")})
                    });
                    if !images.is_empty() { image_messages.push(window::image_message(&format!("[image(s) from tool call {shown_id}]"), images)); }
                }
                EventKind::Subscription { call, text, r#final } => {
                    // how a Buzz member hears its people (buzz-rap subscriptions, owner-only by default): contact for
                    // Idle routines, and the start of a fresh chain of hand-offs
                    meta.last_person_ms = now_ms();
                    meta.hops = 0;
                    if *r#final { meta.pending.retain(|p| &p.id != call); }
                    new_messages.push(json!({"role": "user", "content": format!("[event for tool call {call}] {text}")}));
                }
                EventKind::Compact { focus } => {
                    if self.cfg.compaction { refocus = Some(focus.clone()); } else { tracing::warn!("{thread}: a refocus was asked for but compaction is off"); }
                }
            }
        }
        new_messages.extend(image_messages);
        if reply_to.is_none() { reply_to = live.last().map(|(_, e)| e.id.clone()); }
        // the model takes a turn only once it can see the results of every call it made last: tool results alone
        // never start a turn while a call of the latest assistant turn is still out; they are stored and wait.
        // Otherwise the model acts without its newest results and, as far as it can tell, its calls did nothing:
        // pod 2026-11-11, a librarian goldfish woke on one result of a two-call turn, from then on always saw its
        // results one turn late, and repeated one call 591 times. A person's message, an event or a refocus wakes
        // the thread as before (the model is told nothing is lost: the results land when they come); sleeps of
        // the latest turn are not waited for.
        let latest: Vec<String> = self.store.messages(thread)?.iter().rev().find(|m| m["role"] == "assistant")
            .and_then(|m| m["tool_calls"].as_array().cloned()).unwrap_or_default()
            .iter().filter_map(|c| c["id"].as_str().map(str::to_owned)).collect();
        let shown = |p: &PendingCall| p.provider_call_id.clone().unwrap_or_else(|| p.id.clone());
        let latest_out = meta.pending.iter()
            .filter(|p| p.name != rap::SLEEP && p.name != rap::SLEEP_UNTIL)
            .filter(|p| latest.contains(&shown(p)))
            .count();
        if latest_out > 0 && live.iter().all(|(_, e)| matches!(e.kind, EventKind::ToolResult { .. })) {
            let answered = live.len();
            tracing::info!("{thread}: {answered} result(s) in; waiting for {latest_out} call(s) of its latest turn before it runs");
            self.store.commit(Commit { thread, meta, messages: new_messages, done, done_ids, replies: vec![], events: vec![], invocations: vec![], new_threads: vec![], run_done: None })?;
            return Ok(Outcome::Done);
        }

        let prefix = prefix(&self.system, &self.store, &meta)?;
        let history = self.store.messages(thread)?;
        // the repeat guard's line, once, behind the results of the turn that made the same calls again: stored with
        // them, so the transcript holds what the model was shown
        let all: Vec<&Value> = history.iter().chain(&new_messages).collect();
        if let Some((note, call)) = repeat_note(&all, self.cfg.repeat_nudge, self.cfg.repeat_end, meta.goldfish_of.is_some()) {
            tracing::warn!("{thread}: the same call {} times in a row: {call}; the next request tells the model so", self.cfg.repeat_nudge);
            new_messages.push(note);
        }
        let tools = self.tools.current().await;
        let mut defs = rap::builtin_defs(self.cfg.compaction, self.cfg.window);
        defs.extend(tools.defs.iter().cloned());
        let defs = self.experts.with_tools(defs).await;
        // a thread born with a tool list (a goldfish, an expert that declares one) sees and may call only those
        let defs = rap::scope_defs(defs, meta.tools.as_deref(), &tools.optin_defs);
        let allowed: std::collections::HashSet<String> = defs.iter().filter_map(|d| d.pointer("/function/name").and_then(|n| n.as_str()).map(str::to_owned)).collect();
        self.note_instructions(&mut meta, history.len() as u64, &defs);
        let mut asked = 0usize;

        // ---- refocus -----------------------------------------------------------------------------
        let mut view = live_view_opts(&prefix, &meta, &history, &pending_at_start, self.page_min_for(&meta), self.cfg.append_only_recall);
        let mut est = calibrated(tokens(&view) + tokens(&new_messages), self.scale(&meta));
        if self.cfg.compaction && (refocus.is_some() || (self.cfg.compact_at_tokens > 0 && est > self.cfg.compact_at_tokens)) {
            let focus = refocus.clone().flatten();
            match self.refocus(thread, &meta, &view, &history, &defs, focus, est).await? {
                Refocused::Done(c) => {
                    meta.window_from = c.from;
                    meta.compactions.push(c);
                    meta.node = None;
                    view = live_view_opts(&prefix, &meta, &history, &pending_at_start, self.page_min_for(&meta), self.cfg.append_only_recall);
                    est = calibrated(tokens(&view) + tokens(&new_messages), self.scale(&meta));
                    if self.cfg.compact_at_tokens > 0 && est > self.cfg.compact_at_tokens {
                        tracing::warn!("{thread}: still ~{est} tokens after refocusing (the kept tail or the new messages are large)");
                    }
                }
                Refocused::Nothing => {
                    if refocus.is_some() { tracing::info!("{thread}: refocus asked for, nothing to fold yet"); }
                }
                Refocused::Failed(why) => return Ok(Outcome::Transient(why)),
                Refocused::Stopping => return Ok(Outcome::Requeue),
            }
        }
        if new_messages.is_empty() {
            // only a refocus was asked for: no turn
            self.store.commit(Commit { thread, meta, messages: vec![], done, done_ids, replies: vec![], events: vec![], invocations: vec![], new_threads: vec![], run_done: None })?;
            return Ok(Outcome::Done);
        }

        // ---- paging of old tool results ------------------------------------------------------------
        let after = page_after(self.cfg.page_results_after_turns, &meta);
        if after > 0 {
            let low = meta.compactions.last().map(|c| c.from as usize).unwrap_or(0);
            let from = (meta.window_from as usize).max(low).min(history.len());
            let boundary = window::page_boundary(&history, from, after);
            if let Some(to) = window::page_advance(&history, from, meta.paged_before as usize, boundary, self.cfg.page_results_min_bytes, self.cfg.page_results_batch, &meta.pinned) {
                let n = (from.max(meta.paged_before as usize)..to).filter(|&i| window::pageable(&history, i, self.cfg.page_results_min_bytes, &meta.pinned)).count();
                meta.paged_before = to as u64;
                view = live_view_opts(&prefix, &meta, &history, &pending_at_start, self.page_min_for(&meta), self.cfg.append_only_recall);
                let before = est;
                est = calibrated(tokens(&view) + tokens(&new_messages), self.scale(&meta));
                tracing::info!("{thread}: paged {n} tool results below #{to} (view ~{before} -> ~{est} tokens)");
            }
        }

        // ---- the window --------------------------------------------------------------------------
        if let Some((v, e)) = self.window_cut(thread, &mut meta, &prefix, &history, &pending_at_start, &new_messages, est).await {
            view = v;
            est = e;
        }

        // ---- room in the context -----------------------------------------------------------------
        let model = self.model_of(&meta);
        let limit = if self.cfg.max_context_tokens > 0 { self.cfg.max_context_tokens } else { self.router.context_length_for(&model).await.saturating_sub(self.cfg.max_output_tokens) };
        if limit > 0 && est > limit {
            if let Some((v, e)) = self.emergency_fit_context(thread, &mut meta, &prefix, &history, &pending_at_start, &defs, &new_messages, view.clone(), est, limit, false).await? {
                view = v;
                est = e;
            }
        }
        if limit > 0 && est > limit {
            return Ok(Outcome::Fatal(format!("context full: about {est} tokens, the limit is {limit}")));
        }

        // ---- the model's turn --------------------------------------------------------------------
        let mut messages = view.clone();
        messages.extend(new_messages.iter().cloned());
        if marks != (meta.window_from, meta.paged_before, meta.compactions.len()) {
            self.keep_newest_images(&mut meta, &history, &new_messages);
        }
        self.fade(&mut messages, &meta, &history);
        let sent_est = tokens(&messages);
        let mut body = json!({"model": model, "messages": messages, "tools": defs, "max_tokens": self.cfg.max_output_tokens, "stream": false});
        self.steer_into(&mut body, &meta);

        let mut reply_text = String::new();
        let mut events: Vec<Event> = Vec::new();
        let mut invocations: Vec<Invocation> = Vec::new();
        // goldfish threads and commissioned experts take effect with the commit, not before it: a slice that fails or
        // is cancelled and runs again would otherwise leave an orphan goldfish, or find its own expert "exists
        // already" while the first freeze's result arrives late (review 2026-11-11)
        let mut new_threads: Vec<(String, ThreadMeta)> = Vec::new();
        let mut commissions: Vec<Commissioned> = Vec::new();
        let mut rounds = 0;
        let mut inline_rap_used = 0usize;
        let mut accepted_async = 0usize;
        let mut recut = false;
        let mut cut_off = 0;
        let mut silent = 0;
        let mut malformed_dsml = 0;
        let mut waits_for_event = false;
        // set when the repeat guard ends the thread: what its reader is told
        let mut ended: Option<String> = None;
        let mut restore = self.parking.as_ref().and_then(|p| p.has(thread));
        // a thread born from an expert, with no node holding it yet: the expert's frozen state goes into whichever
        // node takes the turn; not frozen for this context yet, it is frozen now for the next thread
        if let (None, None, Some(key)) = (&restore, &meta.node, &meta.expert) {
            let ctx = crate::experts::context(&self.system, &defs);
            restore = self.experts.use_state(key, &ctx);
            if restore.is_none() {
                let (experts, store, router, system, defs, key, max) = (self.experts.clone(), self.store.clone(), self.router.clone(), self.system.clone(), defs.clone(), key.clone(), self.cfg.max_output_tokens);
                tokio::spawn(async move {
                    if let Err(e) = experts.freeze(&key, &store, &router, &system, &defs, max).await { tracing::info!("expert {key}: not frozen: {e:#}"); }
                });
            }
        }
        loop {
            rounds += 1;
            let r = restore.take();
            // the seed the node samples this reply with, from where the reply will be stored: a replay of the stored
            // transcript sends the same seed, so a recorded turn can be reproduced (a node picks a random one without it)
            body["seed"] = json!(turn_seed(thread, (history.len() + new_messages.len()) as u64));
            let turn = match self.router.chat_restoring(Some(thread), meta.node.as_deref(), &body, r.as_deref()).await {
                Ok(t) => t,
                // the node says the prompt does not fit. With the window on and the node's own count in the message,
                // the estimate was wrong: learn the ratio, cut, and send once more; otherwise the thread is done
                Err(ChatError::Rejected(e)) if is_context_overflow(&e) => {
                    if let Some(n) = overflow_count(&e) {
                        meta.prompt_tokens = n;
                        meta.prompt_est = sent_est.max(1);
                        self.scale_hint.store((own_scale(&meta).unwrap_or(1.0) * 1000.0) as u64, std::sync::atomic::Ordering::Relaxed);
                    }
                    if rounds == 1 && !recut && (self.cfg.window || self.cfg.compaction) {
                        let est_now = calibrated(tokens(&view) + tokens(&new_messages), self.scale(&meta));
                        tracing::warn!("{thread}: context overflow ({e}); attempting in-place recovery (calibrated ~{est_now} tokens, limit {limit})");
                        let recovered = if self.cfg.window {
                            match self.window_cut(thread, &mut meta, &prefix, &history, &pending_at_start, &new_messages, est_now).await {
                                Some(pair) => Some(pair),
                                None => self.emergency_fit_context(thread, &mut meta, &prefix, &history, &pending_at_start, &defs, &new_messages, view.clone(), est_now, limit, self.cfg.compaction).await?,
                            }
                        } else {
                            self.emergency_fit_context(thread, &mut meta, &prefix, &history, &pending_at_start, &defs, &new_messages, view.clone(), est_now, limit, true).await?
                        };
                        if let Some((v, _)) = recovered {
                            view = v;
                            let mut msgs = view.clone();
                            msgs.extend(new_messages.iter().cloned());
                            self.keep_newest_images(&mut meta, &history, &new_messages);
                            self.fade(&mut msgs, &meta, &history);
                            body["messages"] = Value::Array(msgs);
                            recut = true;
                            rounds -= 1;
                            continue;
                        }
                    }
                    return Ok(Outcome::Fatal(format!("context full: {e}")));
                }
                // a node refusing the thread's steering (no such vector, no steer-dir) refuses every retry the same
                Err(ChatError::Rejected(e)) if body.get("steer").is_some() && e.contains("steer") => {
                    return Ok(Outcome::Fatal(format!("the node refuses this thread's steering: {e}")));
                }
                Err(ChatError::Stopping) => return Ok(Outcome::Requeue),
                Err(ChatError::Pending(e, s)) => return Ok(Outcome::Defer(e, s)),
                Err(ChatError::Transient(e)) | Err(ChatError::Rejected(e)) => return Ok(Outcome::Transient(e)),
            };
            meta.node = Some(turn.node.clone());
            self.metrics.turn(&turn.node, turn.prompt_tokens, turn.cached_tokens, turn.ran_ms, turn.waited_ms);
            // the parenthesis closes right after the cache count: harvesters match "(N prompt tokens, M from its cache)"
            let timing = format!(" in {:.0} s{}", turn.ran_ms as f64 / 1000.0,
                                 if turn.waited_ms >= 1000 { format!(", after {} s waiting for a slot", turn.waited_ms / 1000) } else { String::new() });
            if let (Some(p), Some(c)) = (turn.prompt_tokens, turn.cached_tokens) {
                tracing::info!("{thread}: turn on {} ({p} prompt tokens, {c} from its cache){timing}", turn.node);
            } else {
                tracing::info!("{thread}: turn on {}{timing}", turn.node);
            }
            if let Some(p) = turn.prompt_tokens.filter(|&p| p > 0) {
                meta.prompt_tokens = p;
                // the node's count includes the tool definitions and the template, which the estimate leaves out:
                // learn a ratio only when the messages outweigh them, else a short thread's ratio runs to 10
                meta.prompt_est = if overhead_tokens(&body) * 4 <= sent_est { sent_est.max(1) } else { 0 };
                if let Some(r) = own_scale(&meta) { self.scale_hint.store((r * 1000.0) as u64, std::sync::atomic::Ordering::Relaxed); }
            }
            let (assistant, calls) = normalize(&turn.message);
            new_messages.push(assistant.clone());
            let leaked_dsml = calls.is_empty()
                && assistant.get("content").and_then(|c| c.as_str()).is_some_and(contains_leaked_dsml);
            if !(leaked_dsml && malformed_dsml < MALFORMED_DSML_ROUNDS) {
                if let Some(t) = assistant.get("content").and_then(|c| c.as_str()) {
                    if !t.trim().is_empty() {
                        if !reply_text.is_empty() { reply_text.push('\n'); }
                        reply_text.push_str(t.trim());
                    }
                }
            }
            // cut off at the output limit with no whole tool call: the model was acting (a file too long for one
            // reply, usually), so the text is not its answer and the slice must not end on it (a goldfish would
            // answer with it, and its elephant wait on a call that never comes). Say so and let it go on.
            if calls.is_empty() && turn.finish_reason.as_deref() == Some("length") && cut_off < CUT_OFF_ROUNDS {
                cut_off += 1;
                tracing::warn!("{thread}: the reply hit the output limit ({} tokens) with no whole tool call; asking it to go on in smaller calls", self.cfg.max_output_tokens);
                let note = json!({"role": "user", "content": format!("{NOTE} Your reply reached the output limit ({} tokens) and was cut off; a tool call in it was lost. Go on from where you were, keeping each tool call well under the limit: write a long file in parts (write_file the first part, then add the rest with further calls).", self.cfg.max_output_tokens)});
                new_messages.push(note.clone());
                let mut msgs = body["messages"].as_array().cloned().unwrap_or_default();
                msgs.push(assistant);
                msgs.push(note);
                body["messages"] = Value::Array(msgs);
                continue;
            }
            // an empty reply (no text, no tool call) is not an answer: the model said nothing at all. A node that
            // answers a tool result with finish_reason "stop" and an empty message ends the slice there, and the
            // thread stops without a word (card a45278385e, 2026-12-18: four such turns in a row). Say so and go on.
            if calls.is_empty() && turn.finish_reason.as_deref() != Some("length") && assistant.get("content").and_then(|c| c.as_str()).is_none_or(|t| t.trim().is_empty()) && silent < SILENT_ROUNDS {
                silent += 1;
                tracing::warn!("{thread}: the model answered with an empty reply (no text, no tool call); asking it to go on");
                let note = json!({"role": "user", "content": format!("{NOTE} Your reply was empty: no text and no tool call. Go on with the work: call a tool, or answer in text.")});
                new_messages.push(note.clone());
                let mut msgs = body["messages"].as_array().cloned().unwrap_or_default();
                msgs.push(assistant);
                msgs.push(note);
                body["messages"] = Value::Array(msgs);
                continue;
            }
            // leaked raw DSML with empty tool_calls: recover_dsml_calls() in normalize() already rescued any
            // parseable invokes; if we are still here, the markup was genuinely corrupted or repetition-collapsed.
            // Ask the model to re-issue cleanly in the same slice instead of committing raw XML and stalling 10m.
            if leaked_dsml && malformed_dsml < MALFORMED_DSML_ROUNDS {
                malformed_dsml += 1;
                tracing::warn!("{thread}: the model leaked unrecoverable raw DSML markup; asking it to retry cleanly");
                let note = json!({"role": "user", "content": format!("{NOTE} Your reply contained malformed tool-call markup that could not be parsed. Re-issue your tool call cleanly, or answer in plain text without raw DSML tags.")});
                new_messages.push(note.clone());
                let mut msgs = body["messages"].as_array().cloned().unwrap_or_default();
                msgs.push(assistant);
                msgs.push(note);
                body["messages"] = Value::Array(msgs);
                continue;
            }
            let mut unknown = Vec::new();
            let mut recalled: Vec<(Call, String)> = Vec::new();
            let repeated = repeats(history.iter().chain(&new_messages[..new_messages.len() - 1]), &assistant);
            if repeated >= REPEAT_WARN {
                tracing::warn!("{thread}: the same call {} times in a row; look for a harness bug (what the model is shown, when its turns run)", repeated + 1);
            }
            if repeat_over(repeated + 1, self.cfg.repeat_end, meta.goldfish_of.is_some(), &assistant) {
                let (count, call) = (repeated + 1, calls_line(&assistant));
                tracing::error!("{}", repeat_end_line(thread, &call, count));
                for c in &calls { new_messages.push(json!({"role": "tool", "tool_call_id": c.shown_id(), "content": "Not run: the thread was ended for repeating this call."})); }
                if let Some(e) = self.goldfish_failed(thread, &format!("it made the same call {count} times in a row without an answer")) { events.push(e); }
                ended = Some(format!("Error: this thread made the same call {count} times in a row ({call}). The thread is closed; start a new one."));
                meta.closed = Some(format!("repeated itself: the same call {count} times in a row"));
                break;
            }
            for call in &calls {
                match call.name.as_str() {
                    rap::EXPERTS => recalled.push((call.clone(), self.experts.catalog(&self.store).await)),
                    rap::GOLDFISH if allowed.contains(rap::GOLDFISH) => match self.goldfish(thread, call).await {
                        Ok((child_meta, first)) => {
                            tracing::info!("{thread}: asks goldfish {}", first.thread);
                            new_threads.push((first.thread.clone(), child_meta));
                            events.push(first);
                            meta.pending.push(call.pending());
                            asked += 1;
                            reply_text.push_str(&format!("\n[Tool Call: goldfish with arguments {}]", call.args));
                        }
                        Err(e) => recalled.push((call.clone(), format!("Error: {e:#}"))),
                    },
                    rap::COMMISSION if allowed.contains(rap::COMMISSION) => match self.commission(thread, call, &commissions).await {
                        Ok(c) => {
                            commissions.push(c);
                            meta.pending.push(call.pending());
                            asked += 1;
                            reply_text.push_str(&format!("\n[Tool Call: commission_expert with arguments {}]", call.args));
                        }
                        Err(e) => recalled.push((call.clone(), format!("Error: {e:#}"))),
                    },
                    rap::RECALL if self.cfg.window => {
                        // answered from the store within the slice: a fault costs one more model pass, no tool round trip
                        let text = match window::recall_indices(&call.args, history.len()) {
                            Ok(idx) => {
                                // what the model asked for again stays in full from now on
                                for &i in &idx { if !meta.pinned.contains(&(i as u64)) { meta.pinned.push(i as u64); } }
                                window::recall_text(&history, &idx)
                            }
                            Err(e) => format!("Error: {e}"),
                        };
                        recalled.push((call.clone(), text));
                    }
                    rap::SLEEP => {
                        let secs = call.args.get("seconds").and_then(|s| s.as_f64()).unwrap_or(0.0).clamp(0.0, 366.0 * 86400.0);
                        events.push(wake(thread, call, now_ms() + (secs * 1000.0) as u64, format!("Slept for {secs} seconds")));
                        meta.pending.push(call.pending());
                        reply_text.push_str(&format!("\n[Tool Call: sleep with arguments {}]", call.args));
                    }
                    rap::SLEEP_UNTIL => {
                        match until(&call.args) {
                            Ok(due) => {
                                events.push(wake(thread, call, due, format!("Woke up: it is now {}", call.args.get("date").and_then(|d| d.as_str()).unwrap_or(""))));
                                meta.pending.push(call.pending());
                            }
                            Err(e) => {
                                events.push(wake(thread, call, 0, format!("Error: {e}")));
                                meta.pending.push(call.pending());
                            }
                        }
                        reply_text.push_str(&format!("\n[Tool Call: sleep_until with arguments {}]", call.args));
                    }
                    rap::SLEEP_UNTIL_EVENT => {
                        // nothing is pending for this call: the next event or message wakes the thread anyway. Its
                        // result is written now, so the transcript is whole and a watcher does not read a stall
                        new_messages.push(json!({"role": "tool", "tool_call_id": call.shown_id(), "content": "Waiting for the next event or message."}));
                        waits_for_event = true;
                        reply_text.push_str(&format!("\n[Tool Call: sleep_until_event_or_input with arguments {}]", call.args));
                    }
                    rap::REFOCUS if self.cfg.compaction => {
                        // the refocus runs at the start of the next slice, before the result is answered
                        let focus = call.args.get("focus").and_then(|f| f.as_str()).map(|f| f.chars().take(2000).collect::<String>());
                        events.push(Event { id: format!("refocus-{}", call.id), thread: thread.to_owned(), due_ms: 0, created_ms: 0, attempts: 0, kind: EventKind::Compact { focus } });
                        events.push(wake(thread, call, 0, "Refocused: your notes now stand in for the conversation before them.".into()));
                        meta.pending.push(call.pending());
                        reply_text.push_str(&format!("\n[Tool Call: refocus with arguments {}]", call.args));
                    }
                    rap_name if rap_name == crate::routines::HAND_OFF && allowed.contains(rap_name) && meta.goldfish_of.is_some() => {
                        recalled.push((call.clone(), "Error: a goldfish cannot hand off; say in your answer who should get what".into()));
                    }
                    rap_name if rap_name == crate::routines::HAND_OFF && allowed.contains(rap_name) && let Err(why) = crate::routines::handoff_check(&meta, &self.cfg, now_ms()) => {
                        // the guards are checked here, in the sender's slice, so their record commits with it
                        tracing::warn!("{thread}: hand-off refused: {why}");
                        events.push(wake(thread, call, 0, format!("Error: {why}")));
                        meta.pending.push(call.pending());
                        reply_text.push_str(&format!("\n[Tool Call: hand_off with arguments {}]", call.args));
                    }
                    name => match tools.get(name).filter(|_| allowed.contains(name)) {
                        Some(tool) => {
                            let mut args = call.args.clone();
                            if name == crate::routines::HAND_OFF {
                                let now = now_ms();
                                meta.handoffs_recent.retain(|&t| t + 3_600_000 > now);
                                meta.handoffs_recent.push(now);
                                if let Value::Object(m) = &mut args { m.insert("_hops".into(), json!(meta.hops + 1)); }
                            }
                            let is_external = !tool.endpoint.starts_with("local:");
                            let inv = Invocation {
                                call: call.id.clone(),
                                thread: thread.to_owned(),
                                endpoint: tool.endpoint.clone(),
                                body: rap::invocation(thread, &call.id, call.provider_call_id.as_deref(), name, args, &self.callback_url),
                                attempts: 0,
                                created_ms: 0,
                                next_ms: 0,
                            };
                            if is_external && self.cfg.inline_rap && inline_rap_used < self.cfg.inline_rap_rounds {
                                match rap::try_invoke_inline(&self.tools.client, &self.cfg, inv).await {
                                    rap::InlineOutcome::Completed(text) => {
                                        inline_rap_used += 1;
                                        recalled.push((call.clone(), text));
                                    }
                                    rap::InlineOutcome::Accepted => {
                                        accepted_async += 1;
                                        meta.pending.push(call.pending_with_rap(true));
                                        reply_text.push_str(&format!("\n[Tool Call: {name} with arguments {}]", call.args));
                                    }
                                    rap::InlineOutcome::Retry(inv) => {
                                        invocations.push(inv);
                                        meta.pending.push(call.pending_with_rap(true));
                                        reply_text.push_str(&format!("\n[Tool Call: {name} with arguments {}]", call.args));
                                    }
                                }
                            } else {
                                invocations.push(inv);
                                meta.pending.push(call.pending_with_rap(is_external));
                                reply_text.push_str(&format!("\n[Tool Call: {name} with arguments {}]", call.args));
                            }
                        }
                        None => match self.experts.tool(name).await.filter(|_| allowed.contains(name)) {
                            // a tool an expert answers: a goldfish of it, briefed with the call's arguments
                            Some((expert, spec)) if meta.goldfish_of.is_none() => {
                                let expert = self.tool_expert(name, expert, &spec).await;
                                let ask = Call { args: json!({"expert": expert, "question": spec.brief(&call.args)}), ..call.clone() };
                                match self.goldfish(thread, &ask).await {
                                    Ok((child_meta, first)) => {
                                        tracing::info!("{thread}: {name} goes to goldfish {}", first.thread);
                                        new_threads.push((first.thread.clone(), child_meta));
                                        events.push(first);
                                        meta.pending.push(call.pending());
                                        asked += 1;
                                        reply_text.push_str(&format!("\n[Tool Call: {name} with arguments {}]", call.args));
                                    }
                                    Err(e) => recalled.push((call.clone(), format!("Error: {e:#}"))),
                                }
                            }
                            Some((expert, _)) => recalled.push((call.clone(), format!("Error: {name} is answered by a goldfish of the expert {expert}, and a goldfish cannot ask one; say in your answer that {name} should be called"))),
                            None => unknown.push(call.clone()),
                        },
                    },
                }
            }
            if unknown.is_empty() && recalled.is_empty() { break; }
            // recalls are answered here; tools that do not exist are explained; both within the same slice
            let names: Vec<String> = defs.iter().filter_map(|d| d.pointer("/function/name").and_then(|n| n.as_str()).map(str::to_owned)).collect();
            let answered = unknown.len() + recalled.len();
            for (c, text) in &recalled {
                new_messages.push(json!({"role": "tool", "tool_call_id": c.shown_id(), "content": text}));
                reply_text.push_str(&format!("\n[Tool Call: {} with arguments {}]", c.name, c.args));
            }
            for u in &unknown {
                new_messages.push(json!({"role": "tool", "tool_call_id": u.shown_id(), "content": format!("Error: there is no tool named {:?}. The tools are: {}", u.name, names.join(", "))}));
            }
            if !unknown.is_empty() && (rounds >= UNKNOWN_TOOL_ROUNDS || !events.is_empty() || !invocations.is_empty() || asked > 0 || accepted_async > 0) {
                reply_text.push_str(&format!("\n[Error: the model called tools that do not exist: {}]", unknown.iter().map(|u| u.name.as_str()).collect::<Vec<_>>().join(", ")));
                break;
            }
            // a turn that also slept or called an async tool ends here; inline results stay in the same slice up to MAX_INLINE_ROUNDS
            if (!unknown.is_empty() && rounds >= UNKNOWN_TOOL_ROUNDS) || rounds >= MAX_INLINE_ROUNDS || !events.is_empty() || !invocations.is_empty() || asked > 0 || accepted_async > 0 { break; }
            let mut msgs = body["messages"].as_array().cloned().unwrap_or_default();
            msgs.extend(new_messages[new_messages.len() - 1 - answered..].iter().cloned());
            body["messages"] = Value::Array(msgs);
        }

        // ---- commit ------------------------------------------------------------------------------
        let mut replies = Vec::new();
        let text = reply_text.trim().to_owned();
        if !text.is_empty() {
            replies.push((text, reply_to.clone(), "text".to_owned(), meta.metadata.clone()));
        }
        if let Some(why) = ended {
            replies.push((why, reply_to, "error".to_owned(), meta.metadata.clone()));
        }
        // parking: at once for a long sleep or a wait on events alone; after park_after_s for a tool call out or
        // a finished turn; never for a sleep that ends sooner (the node still has the state then)
        // (a goldfish asked or an expert commissioned counts as a tool call out; a goldfish's first event is
        // its own thread's, not this one's)
        let after_ms = self.cfg.park_after_s * 1000;
        let out = !invocations.is_empty() || asked > 0 || accepted_async > 0;
        let park_in = match events.iter().filter(|e| e.thread == thread).map(|e| e.due_ms).min() {
            Some(due) if !out && due >= now_ms() + after_ms => Some(0),
            Some(_) => None,
            None if waits_for_event && !out => Some(0),
            None => Some(after_ms),
        };
        // a goldfish that ended a turn with nothing out has answered: its text returns to the elephant as the
        // call's result, and the goldfish is done
        if let Some(g) = meta.goldfish_of.clone() {
            if !out && meta.pending.is_empty() && meta.closed.is_none() && !events.iter().any(|e| e.thread == thread) {
                let answer = if text_for_elephant(&new_messages).is_empty() { "(the goldfish ended without an answer)".to_owned() } else { text_for_elephant(&new_messages) };
                events.push(Event { id: format!("goldfish-{}", g.call), thread: g.thread.clone(), due_ms: 0, created_ms: 0, attempts: 0,
                                    kind: EventKind::ToolResult { call: g.call.clone(), provider_call_id: g.provider_call_id.clone(), text: answer, images: vec![] } });
                meta.closed = Some("answered its elephant".into());
                tracing::info!("{thread}: answered {}", g.thread);
            }
        }
        // a routine's fresh run that ended a turn with nothing out has answered: its text is the routine's result,
        // recorded in this commit, and the run is done (a wait on events alone counts as an end: nothing would wake it)
        let mut run_done = None;
        if let Some(ro) = meta.routine_of.clone() {
            if !out && meta.pending.is_empty() && meta.closed.is_none() && !events.iter().any(|e| e.thread == thread) {
                let answer = text_for_elephant(&new_messages);
                meta.closed = Some("routine run done".into());
                run_done = Some(crate::store::RunDone { routine: ro.routine, thread: thread.to_owned(), result: Some(if answer.is_empty() { "(the run ended without a result)".into() } else { answer }), error: None });
                tracing::info!("{thread}: routine run done");
            }
        }
        let node = meta.node.clone();
        let closed = meta.closed.is_some();
        let covered = meta.node.as_deref().map_or(meta.prompt_tokens.saturating_sub(64), |n| self.cfg.min_cover(n, meta.prompt_tokens));
        if self.store.commit(Commit { thread, meta, messages: new_messages, done, done_ids, replies, events, invocations, new_threads, run_done })?.is_none() {
            // deleted while the slice ran: its calls, replies and goldfish are not written, so none of them acts
            tracing::info!("{thread}: deleted while its slice ran; nothing committed");
            self.router.end_live(thread);
            return Ok(Outcome::Done);
        }
        for c in commissions { self.register(c).await; }
        if closed { self.router.end_live(thread); } else if out { self.router.extend_live_if_active(thread); }
        if let Some(p) = &self.parking {
            // the node's cache is newer than any parked copy from here on, including one whose write began
            // before this slice and ended during it
            p.forget(thread);
            // a closed thread (a goldfish that answered) never runs again: nothing to park
            if let (Some(node), Some(delay), false) = (node, park_in, closed) {
                self.park_later(thread, node, delay, covered);
            }
        }
        Ok(Outcome::Done)
    }

    /// At a named event: images before the newest `keep_images` (counting this turn's) fade from now on.
    fn keep_newest_images(&self, meta: &mut ThreadMeta, history: &[Value], new_messages: &[Value]) {
        let total = window::count_images(history) + window::count_images(new_messages);
        meta.images_kept_from = meta.images_kept_from.max(total.saturating_sub(self.cfg.keep_images as u64));
    }

    /// Stub the images the thread's fade mark says are out of view, in messages whose history part starts at the
    /// view's start.
    fn fade(&self, messages: &mut [Value], meta: &ThreadMeta, history: &[Value]) {
        let low = meta.compactions.last().map(|c| c.from as usize).unwrap_or(0).min(history.len());
        let from = (meta.window_from as usize).max(low).min(history.len());
        let kept_imgs: u64 = if from == low {
            meta.compactions.last().map(|c| {
                c.kept.iter().map(|&(a, b)| {
                    let a = (a as usize).min(low);
                    let b = (b as usize).min(low.saturating_sub(1));
                    if a <= b && b < history.len() { window::count_images(&history[a..=b]) } else { 0 }
                }).sum()
            }).unwrap_or(0)
        } else { 0 };
        window::fade_images_before(messages, window::count_images(&history[..from]).saturating_sub(kept_imgs), meta.images_kept_from);
    }

    /// A person's message (a `User` or `Subscription` event) reached `thread`: with `live_threads` matching it, the
    /// router holds a slot for it from now until `live_idle_s` after the last such message (router.rs, `Live`).
    pub fn touch_live(&self, thread: &str) {
        if !self.cfg.live_match(thread) { return; }
        let meta = self.store.thread(thread).ok().flatten();
        if meta.as_ref().is_some_and(|m| m.closed.is_some()) { return; }
        let model = meta.as_ref().map_or_else(|| self.cfg.model.clone(), |m| self.model_of(m));
        self.router.touch_live(thread, meta.and_then(|m| m.node), &model);
    }

    /// The model this thread runs on: its expert's, else the config's (the router places the turn on a node
    /// serving it).
    fn model_of(&self, meta: &ThreadMeta) -> String {
        meta.expert.as_ref().and_then(|k| self.store.expert(k).ok().flatten()).and_then(|e| e.model).unwrap_or_else(|| self.cfg.model.clone())
    }

    /// The steering every request of this thread carries: its expert's (a thread born from a steered expert is
    /// that persona on every turn, and the nodes cache its state under the steering's own key).
    fn steer_into(&self, body: &mut Value, meta: &ThreadMeta) {
        if let Some(e) = meta.expert.as_ref().and_then(|k| self.store.expert(k).ok().flatten()) {
            crate::experts::steer_into(body, &e);
            crate::experts::shared_into(body, &e, self.cfg.takes_shared_messages(&self.model_of(meta)));
            crate::experts::effort_into(body, &e);
        }
    }

    /// A goldfish for a `goldfish` call: its thread's meta and first event. Born from the expert, with the
    /// expert's tool list (or the call's), never the tools only an elephant may call.
    async fn goldfish(&self, thread: &str, call: &Call) -> anyhow::Result<(ThreadMeta, Event)> {
        let name = call.args.get("expert").and_then(|e| e.as_str()).unwrap_or("");
        let question = call.args.get("question").and_then(|q| q.as_str()).unwrap_or("").trim();
        if question.is_empty() { anyhow::bail!("goldfish needs a question"); }
        let Some(key) = self.experts.key(name).await else {
            anyhow::bail!("there is no expert named {name:?}.\n{}", self.experts.catalog(&self.store).await)
        };
        let expert = self.store.expert(&key)?.ok_or_else(|| anyhow::anyhow!("expert {key} is not stored"))?;
        let granted: Vec<String> = match call.args.get("tools").and_then(|t| t.as_array()) {
            Some(a) => a.iter().filter_map(|t| t.as_str().map(str::to_owned)).collect(),
            None => expert.tools.clone().unwrap_or_default(),
        };
        let mut text = String::from("You are a goldfish: you were born for this one brief and answer it once; your answer returns to the agent that asked. You cannot ask goldfish or commission experts. If another expert should look at something, say so in your answer and name it (`experts` lists them).\n\n");
        let mut total = 0usize;
        for p in call.args.get("documents").and_then(|d| d.as_array()).into_iter().flatten().filter_map(|p| p.as_str()) {
            let doc = std::fs::read_to_string(self.cfg.model_read(p)?).map_err(|e| anyhow::anyhow!("reading document {p}: {e}"))?;
            if doc.len() > 256 << 10 { anyhow::bail!("document {p} is {} bytes, over 256 KiB", doc.len()); }
            total += doc.len();
            if total > 1 << 20 { anyhow::bail!("the documents are over 1 MiB together"); }
            text.push_str(&format!("<document path=\"{p}\">\n{doc}\n</document>\n\n"));
        }
        text.push_str(question);
        let tag: String = call.id.chars().filter(|c| c.is_ascii_alphanumeric()).take(8).collect();
        let mut child = format!("{thread}.gf-{name}-{tag}");
        if child.len() > 128 { child = format!("gf-{name}-{tag}-{}", crate::config::id()).chars().take(128).collect(); }
        let meta = ThreadMeta {
            created_ms: now_ms(), updated_ms: now_ms(),
            metadata: json!({"goldfish_of": thread, "expert": key}),
            expert: Some(key),
            tools: Some(rap::goldfish_tools(&granted)),
            goldfish_of: Some(GoldfishOf { thread: thread.to_owned(), call: call.id.clone(), provider_call_id: call.provider_call_id.clone() }),
            ..Default::default()
        };
        let first = Event { id: format!("gf-{}", call.id), thread: child, due_ms: 0, created_ms: 0, attempts: 0, kind: EventKind::User { text, metadata: Value::Null } };
        Ok((meta, first))
    }

    /// Check and build a `commission_expert` call's expert; `register` makes it real once the slice commits.
    async fn commission(&self, thread: &str, call: &Call, earlier: &[Commissioned]) -> anyhow::Result<Commissioned> {
        let a = &call.args;
        let name = a.get("name").and_then(|n| n.as_str()).unwrap_or("");
        if self.experts.key(name).await.is_some() || earlier.iter().any(|c| c.expert.name == name) { anyhow::bail!("an expert named {name:?} exists already"); }
        let reads: Vec<crate::experts::Read> = serde_json::from_value(a.get("reads").cloned().unwrap_or(json!([])))
            .map_err(|e| anyhow::anyhow!("reads must be a list of {{path}} or {{text}}: {e}"))?;
        let tools: Vec<String> = a.get("tools").and_then(|t| t.as_array()).map(|t| t.iter().filter_map(|x| x.as_str().map(str::to_owned)).collect()).unwrap_or_default();
        let steer: Vec<crate::experts::Steer> = serde_json::from_value(a.get("steer").cloned().unwrap_or(json!([])))
            .map_err(|e| anyhow::anyhow!("steer must be a list of {{vector, scale, layer?}}: {e}"))?;
        let steer_scope = a.get("steer_scope").and_then(|s| s.as_str());
        crate::experts::steer_scope_of(steer_scope, &steer)?;
        if !steer.is_empty() {
            if !self.cfg.commission_steer {
                anyhow::bail!("commissioned experts cannot be steered yet (commission_steer is off until a steered goldfish is measured against a plain one); commission it without steer");
            }
            if let Some(s) = steer.iter().find(|s| !s.scale.is_finite() || s.scale.abs() > self.cfg.max_steer_scale) {
                anyhow::bail!("steer scale {} for {} is over the limit of {}", s.scale, s.vector, self.cfg.max_steer_scale);
            }
            // checked now, against what the nodes hold: a wrong name would fail every goldfish of the expert later
            match self.router.steer_vectors().await {
                Ok(held) => if let Some(s) = steer.iter().find(|s| !held.contains_key(&s.vector)) {
                    let mut names: Vec<&String> = held.keys().collect();
                    names.sort();
                    anyhow::bail!("not every node holds a steering vector named {:?} (a thread may run on any of them); all of them hold: {}", s.vector, if names.is_empty() { "none".to_owned() } else { names.iter().map(|n| n.as_str()).collect::<Vec<_>>().join(", ") });
                },
                Err(e) => anyhow::bail!("the steering could not be checked: {e}"),
            }
            if steer_scope == Some("prefix") {
                match self.router.steer_scope_everywhere().await {
                    Ok(true) => {}
                    Ok(false) => anyhow::bail!("steer_scope \"prefix\" needs every node to take steer_scope; one does not (commission with scope \"all\", or not at all)"),
                    Err(e) => anyhow::bail!("steer_scope could not be checked: {e}"),
                }
            }
        }
        let (expert, definition) = crate::experts::commission(&self.cfg, name, a.get("description").and_then(|d| d.as_str()).unwrap_or(""), a.get("ack").and_then(|d| d.as_str()), &reads, rap::goldfish_tools(&tools), steer, steer_scope, thread)?;
        Ok(Commissioned { expert, definition, thread: thread.to_owned(), call: call.id.clone(), provider_call_id: call.provider_call_id.clone() })
    }

    /// A committed commission: the expert is registered now and frozen in the background; the result returns to
    /// the caller when the freeze ends, or at once when registering fails.
    async fn register(&self, c: Commissioned) {
        let Commissioned { expert: e, definition, thread, call: call_id, provider_call_id: provider } = c;
        let deliver = self.deliver.clone();
        let result = move |text: String| if let Some(d) = deliver.get() {
            d(Event { id: format!("commission-{call_id}"), thread, due_ms: 0, created_ms: 0, attempts: 0,
                      kind: EventKind::ToolResult { call: call_id, provider_call_id: provider, text, images: vec![] } });
        };
        let added = match definition.as_ref().map(crate::experts::write_definition).transpose() {
            Ok(_) => self.experts.add(&self.store, &e).await,
            Err(err) => Err(err),
        };
        let key = match added {
            Ok(k) => k,
            Err(err) => return result(format!("Error: expert {} could not be registered: {err:#}", e.name)),
        };
        tracing::info!("commissioned expert {key}");
        // frozen in the context its goldfish will see: the plain built-ins and its own tools (from the whole set,
        // not the commissioning thread's, which may be scoped)
        let mut full = rap::builtin_defs(self.cfg.compaction, self.cfg.window);
        let all = self.tools.current().await;
        full.extend(all.defs.iter().cloned());
        let full = self.experts.with_tools(full).await;
        let scoped = rap::scope_defs(full, e.tools.as_deref(), &all.optin_defs);
        let (experts, store, router, system, max) = (self.experts.clone(), self.store.clone(), self.router.clone(), self.system.clone(), self.cfg.max_output_tokens);
        tokio::spawn(async move {
            let text = match experts.freeze(&key, &store, &router, &system, &scoped, max).await {
                Ok(r) => format!("Expert {key} is ready: frozen from {} prompt tokens ({:.2} GB of cached state). Ask it with goldfish {{\"expert\": \"{}\", ...}}.",
                                 r["prompt_tokens"].as_u64().unwrap_or(0), r["bytes"].as_u64().unwrap_or(0) as f64 / 1e9, key.split('@').next().unwrap_or("")),
                Err(e) => format!("Expert {key} is registered, but freezing it failed ({e:#}); a goldfish born from it reads it instead."),
            };
            result(text);
        });
    }

    /// The error result a failed goldfish owes its elephant, if the thread is one.
    /// A routine's fresh run that failed outside a commit (dead-lettered, a fatal error): close it and record the
    /// error on its routine, which may then fire again.
    pub fn routine_run_failed(&self, thread: &str, why: &str) {
        let Some(ro) = self.store.thread(thread).ok().flatten().and_then(|m| m.routine_of) else { return };
        let d = crate::store::RunDone { routine: ro.routine, thread: thread.to_owned(), result: None, error: Some(why.to_owned()) };
        if let Err(e) = self.store.end_run(&d, "routine run failed") { tracing::error!("{thread}: {e:#}"); }
    }

    pub fn goldfish_failed(&self, thread: &str, why: &str) -> Option<Event> {
        let g = self.store.thread(thread).ok().flatten()?.goldfish_of?;
        Some(Event { id: format!("goldfish-{}", g.call), thread: g.thread, due_ms: 0, created_ms: 0, attempts: 0,
                     kind: EventKind::ToolResult { call: g.call, provider_call_id: g.provider_call_id, text: format!("Error: the goldfish failed: {why}"), images: vec![] } })
    }

    /// Park the thread's state `delay_ms` from now unless it has run another turn by then. The request the export
    /// is sent with is rebuilt then from the store (the view the node cached, as of the last turn), so a sleeper
    /// holds no messages or images in memory while it waits; the engine is held weakly until then.
    fn park_later(&self, thread: &str, node: String, delay_ms: u64, min_tokens: u64) {
        let (Some(park), Ok(Some(m)), Some(me)) = (self.parking.clone(), self.store.thread(thread), self.me.get().cloned()) else { return };
        let (thread, stamp) = (thread.to_owned(), m.updated_ms);
        tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_millis(delay_ms)).await;
            let Some(engine) = me.upgrade() else { return };
            // no turn committed since, and none running now (a turn waiting for a slot would never read the copy)
            let unchanged = |e: &Engine| !e.inflight.get().is_some_and(|f| f(&thread)) && matches!(e.store.thread(&thread), Ok(Some(m)) if m.updated_ms == stamp);
            if !unchanged(&engine) { return; }
            let Some(body) = engine.park_body(&thread).await else { return };
            let path = park.path(&thread);
            let t = std::time::Instant::now();
            match engine.router.park_state(&node, &body, &path, min_tokens).await {
                Ok(Some(n)) => {
                    if unchanged(&engine) {
                        tracing::info!("{thread}: parked its cached state from {node} ({:.1} GB in {:.1}s)", n as f64 / 1e9, t.elapsed().as_secs_f64());
                        park.prune(|_, _| false);
                    } else {
                        park.forget(&thread);  // a turn ran while it was written
                    }
                }
                Ok(None) => tracing::info!("{thread}: nothing to park, {node} no longer holds its state"),
                Err(e) => tracing::warn!("{thread}: parking its state from {node} failed: {e:#}"),
            }
        });
    }

    /// A hash of what renders before every saved state's own messages: the system prompt and the full tool set.
    async fn context_hash(&self) -> String {
        let mut defs = rap::builtin_defs(self.cfg.compaction, self.cfg.window);
        defs.extend(self.tools.current().await.defs.iter().cloned());
        let defs = self.experts.with_tools(defs).await;
        rap::short_hash(&format!("{}\u{0}{}", self.system, serde_json::to_string(&defs).unwrap_or_default()))
    }

    /// Keep the saved states (frozen experts, parked threads) to what can still be used; run at start and hourly.
    /// A state is made under one system prompt and tool set, and when either changes it can never be imported
    /// again. `<data_dir>/state-epoch.json` holds since when the current pair has held: a state not written or
    /// used since then is superseded and goes, as do an expert version that has been replaced and a parked
    /// state whose thread is gone. Age alone removes nothing; the caps only bite on what is left, least recently
    /// used first, and every pass logs what it kept.
    pub async fn prune_states(&self, at_start: bool) {
        let path = self.cfg.data_dir.join("state-epoch.json");
        let now = now_ms() / 1000;
        let hash = self.context_hash().await;
        let prev: Option<Value> = std::fs::read(&path).ok().and_then(|b| serde_json::from_slice(&b).ok());
        let since = epoch_since(prev.as_ref(), &hash, now, at_start);
        if let Err(e) = std::fs::write(&path, json!({"hash": hash, "since": since, "checked": now}).to_string()) {
            tracing::warn!("saved states: {}: {e}", path.display());
            return;
        }
        if at_start {
            // what a thread born now would import stays: every current expert in the current context, with every
            // tool and with its own tool list (a goldfish's)
            let mut defs = rap::builtin_defs(self.cfg.compaction, self.cfg.window);
            let all = self.tools.current().await;
            defs.extend(all.defs.iter().cloned());
            let defs = self.experts.with_tools(defs).await;
            for key in self.experts.current.read().await.values() {
                let own = self.store.expert(key).ok().flatten().and_then(|e| e.tools).unwrap_or_default();
                for scope in [None, Some(own.as_slice())] {
                    let ctx = crate::experts::context(&self.system, &rap::scope_defs(defs.clone(), scope, &all.optin_defs));
                    if let Some(p) = self.experts.state(key, &ctx) { crate::park::touch(&p); }
                }
            }
        }
        let epoch = std::time::UNIX_EPOCH + std::time::Duration::from_secs(since);
        // the first record: an expert's current-context states were just marked, so the rest of its states (other
        // contexts) are known superseded; a parked state's context cannot be told, so only a gone thread's goes
        let expert_epoch = if prev.is_none() { std::time::UNIX_EPOCH + std::time::Duration::from_secs(now) } else { epoch };
        let e = self.experts.prune(self.cfg.expert_states_max_gib.saturating_mul(1 << 30), expert_epoch).await;
        let p = self.parking.as_ref().map(|park| park.prune(|f, written| {
            let thread = f.file_stem().and_then(|s| s.to_str()).unwrap_or("");
            written < epoch || matches!(self.store.thread(thread), Ok(None))
        })).unwrap_or_default();
        let gb = |b: u64| b as f64 / 1e9;
        tracing::info!("saved states (context {hash} since {since}): experts {} kept ({:.1} GB), {:.1} GB superseded, {:.1} GB over cap; parked {} kept ({:.1} GB), {:.1} GB superseded, {:.1} GB over cap",
            e.kept, gb(e.kept_bytes), gb(e.superseded_bytes), gb(e.over_cap_bytes), p.kept, gb(p.kept_bytes), gb(p.superseded_bytes), gb(p.over_cap_bytes));
    }

    /// The request a parked thread's state is exported with: its view now (what the node cached for its last
    /// turn, extended by the reply), with the thread's tools and steering, as a turn would send it.
    async fn park_body(&self, thread: &str) -> Option<Value> {
        let meta = self.store.thread(thread).ok()??;
        let history = self.store.messages(thread).ok()?;
        let p = prefix(&self.system, &self.store, &meta).ok()?;
        let mut defs = rap::builtin_defs(self.cfg.compaction, self.cfg.window);
        let all = self.tools.current().await;
        defs.extend(all.defs.iter().cloned());
        let defs = rap::scope_defs(self.experts.with_tools(defs).await, meta.tools.as_deref(), &all.optin_defs);
        let mut messages = live_view_opts(&p, &meta, &history, &meta.pending, self.page_min_for(&meta), self.cfg.append_only_recall);
        self.fade(&mut messages, &meta, &history);
        let mut body = json!({"model": self.model_of(&meta), "messages": messages, "tools": defs, "max_tokens": self.cfg.max_output_tokens, "stream": false});
        self.steer_into(&mut body, &meta);
        Some(body)
    }

    /// The paging size threshold, or 0 while paging is off.
    fn page_min_for(&self, meta: &ThreadMeta) -> u64 {
        if self.cfg.page_results_after_turns > 0 || meta.paged_before > 0 { self.cfg.page_results_min_bytes.max(1) } else { 0 }
    }

    /// Emergency context reduction when a thread is about to exceed or just exceeded the node's context limit.
    /// Runs compaction first (if enabled), then pages older unpinned tool results, then cuts the window as a last
    /// resort so active threads recover in place instead of being permanently closed.
    #[allow(clippy::too_many_arguments)]
    async fn emergency_fit_context(
        &self,
        thread: &str,
        meta: &mut ThreadMeta,
        prefix: &[Value],
        history: &[Value],
        pending: &[PendingCall],
        defs: &[Value],
        new_messages: &[Value],
        mut view: Vec<Value>,
        mut est: u64,
        limit: u64,
        allow_refocus: bool,
    ) -> anyhow::Result<Option<(Vec<Value>, u64)>> {
        let orig_tokens = tokens(&view);
        if allow_refocus && self.cfg.compaction {
            match self.refocus(thread, meta, &view, history, defs, None, est).await? {
                Refocused::Done(c) => {
                    meta.window_from = c.from;
                    meta.compactions.push(c);
                    meta.node = None;
                    view = live_view_opts(prefix, meta, history, pending, self.page_min_for(meta), self.cfg.append_only_recall);
                    est = calibrated(tokens(&view) + tokens(new_messages), self.scale(meta));
                    tracing::warn!("{thread}: emergency compaction reduced view to ~{est} tokens (limit {limit})");
                }
                Refocused::Nothing | Refocused::Failed(_) | Refocused::Stopping => {}
            }
        }
        if limit == 0 || est > limit {
            let low = meta.compactions.last().map(|c| c.from as usize).unwrap_or(0);
            let from = (meta.window_from as usize).max(low).min(history.len());
            let target_paged = history.len() as u64;
            if target_paged > meta.paged_before && from < history.len() {
                let min_bytes = self.cfg.page_results_min_bytes.max(1);
                let n = (from.max(meta.paged_before as usize)..history.len())
                    .filter(|&i| window::pageable(history, i, min_bytes, &meta.pinned))
                    .count();
                if n > 0 {
                    meta.paged_before = target_paged;
                    meta.node = None;
                    view = live_view_opts(prefix, meta, history, pending, self.page_min_for(meta), self.cfg.append_only_recall);
                    est = calibrated(tokens(&view) + tokens(new_messages), self.scale(meta));
                    tracing::warn!("{thread}: emergency paged {n} tool results below #{target_paged} (view now ~{est} tokens, limit {limit})");
                }
            }
        }
        if limit > 0 && est > limit {
            let low = meta.compactions.last().map(|c| c.from as usize).unwrap_or(0);
            let from = (meta.window_from as usize).max(low).min(history.len());
            let scale = self.scale(meta);
            let tail_est = calibrated(tokens(&history[from..]), scale);
            let fixed = est.saturating_sub(tail_est);
            let target = (limit * 7) / 10;
            let new_from = window::cut(history, from, target.saturating_sub(fixed), scale);
            if new_from > from {
                meta.window_from = new_from as u64;
                meta.window_cuts += 1;
                meta.node = None;
                let mut pins: Vec<u64> = meta.pinned.iter().copied().filter(|&i| (i as usize) < new_from).collect();
                pins.sort_unstable();
                pins.dedup();
                meta.resident = pins.split_off(pins.len().saturating_sub(32));
                view = live_view_opts(prefix, meta, history, pending, self.page_min_for(meta), self.cfg.append_only_recall);
                est = calibrated(tokens(&view) + tokens(new_messages), self.scale(meta));
                tracing::warn!("{thread}: emergency window cut to #{new_from} (view now ~{est} tokens, limit {limit})");
            }
        }
        if tokens(&view) < orig_tokens {
            Ok(Some((view, est)))
        } else {
            Ok(None)
        }
    }

    /// How far over bytes / 4 to count this thread: its own last ratio, else the latest any thread saw, else the
    /// config's default.
    fn scale(&self, meta: &ThreadMeta) -> f64 {
        own_scale(meta).unwrap_or_else(|| {
            let hint = self.scale_hint.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1000.0;
            if hint > 1.0 { hint.min(HINT_SCALE_MAX) } else { self.cfg.est_scale_default }
        })
    }

    /// Move the window if the view (`est`, calibrated) is over the budget. Returns the new view and estimate when
    /// it moved.
    #[allow(clippy::too_many_arguments)]
    async fn window_cut(&self, thread: &str, meta: &mut ThreadMeta, prefix: &[Value], history: &[Value], pending: &[PendingCall], new_messages: &[Value], est: u64) -> Option<(Vec<Value>, u64)> {
        if !self.cfg.window { return None; }
        let (budget, target) = self.window_limits(&self.model_of(meta)).await?;
        if est <= budget { return None; }
        let low = meta.compactions.last().map(|c| c.from as usize).unwrap_or(0);
        let from = (meta.window_from as usize).max(low).min(history.len());
        let scale = self.scale(meta);
        // the tail may use what the budget leaves after the prefix, the bridges and the new messages
        let tail_est = calibrated(tokens(&history[from..]), scale);
        let fixed = est.saturating_sub(tail_est);
        let new_from = window::cut(history, from, target.saturating_sub(fixed), scale);
        if new_from <= from { return None; }
        meta.window_from = new_from as u64;
        meta.window_cuts += 1;
        // pins below the new start become resident: the notice shows them until the next cut (newest 32)
        let mut pins: Vec<u64> = meta.pinned.iter().copied().filter(|&i| (i as usize) < new_from).collect();
        pins.sort_unstable();
        pins.dedup();
        meta.resident = pins.split_off(pins.len().saturating_sub(32));
        // the cut costs the cache anyway: page every result the rule allows at the same time
        let after = page_after(self.cfg.page_results_after_turns, meta);
        if after > 0 {
            let b = window::page_boundary(history, new_from, after) as u64;
            meta.paged_before = meta.paged_before.max(b);
        }
        let view = live_view_opts(prefix, meta, history, pending, self.page_min_for(meta), self.cfg.append_only_recall);
        let after = calibrated(tokens(&view) + tokens(new_messages), scale);
        tracing::info!("{thread}: paged out messages #{from} to #{} (view ~{est} -> ~{after} tokens, budget {budget}, cut {})", new_from - 1, meta.window_cuts);
        Some((view, after))
    }

    /// The window's budget and trim target: the config's numbers, or from the nodes' context length (none while
    /// no node has said).
    async fn window_limits(&self, model: &str) -> Option<(u64, u64)> {
        const MARGIN: u64 = 8192;
        let budget = if self.cfg.window_tokens > 0 {
            self.cfg.window_tokens
        } else {
            let ctx = if self.cfg.max_context_tokens > 0 { self.cfg.max_context_tokens } else { self.router.context_length_for(model).await };
            if ctx == 0 { return None; }
            ctx.saturating_sub(self.cfg.max_output_tokens + MARGIN)
        };
        if budget == 0 { return None; }
        let target = if self.cfg.window_trim_tokens > 0 { self.cfg.window_trim_tokens.min(budget - 1) } else { budget * 5 / 8 };
        Some((budget, target))
    }

    /// Ask the model for its notes and record the refocus. The cut keeps `compact_keep_messages` newest
    /// history messages (fewer while they alone are over half of `compact_at_tokens`), moved earlier past
    /// leading tool results so the tail never opens with an answer whose call is gone.
    #[allow(clippy::too_many_arguments)]
    async fn refocus(&self, thread: &str, meta: &ThreadMeta, view: &[Value], history: &[Value], defs: &[Value], focus: Option<String>, est: u64) -> anyhow::Result<Refocused> {
        let n = history.len() as u64;
        let from = meta.compactions.last().map(|c| c.from).unwrap_or(0).max(meta.window_from);
        let mut keep = self.cfg.compact_keep_messages.min(n.saturating_sub(from));
        if self.cfg.compact_at_tokens > 0 {
            while keep > 1 && tokens(&history[(n - keep) as usize..]) > self.cfg.compact_at_tokens / 2 { keep -= 1; }
        }
        let mut keep_from = n - keep;
        while keep_from > from && (keep_from as usize) < history.len() && history[keep_from as usize].get("role").and_then(|r| r.as_str()) == Some("tool") { keep_from -= 1; }
        if keep_from <= from {
            return Ok(Refocused::Nothing);
        }
        let prev_kept: Vec<(u64, u64)> = meta.compactions.last().map(|c| c.kept.clone()).unwrap_or_default();
        let prev_survived: Vec<u32> = meta.compactions.last().map(|c| c.kept_survived.clone()).unwrap_or_default();
        let mut instruction = self.compact_prompt.clone();
        if self.cfg.compact_artifacts && self.cfg.workspace_dir.is_some() {
            instruction.push_str(&format!("\n\nMessages being compacted (valid KEEP/ARTIFACT/SLICE indices): #{from}..#{}", keep_from.saturating_sub(1)));
        } else {
            instruction.push_str(&format!("\n\nMessages being compacted (valid KEEP indices): #{from}..#{}", keep_from.saturating_sub(1)));
        }
        if !prev_kept.is_empty() {
            let prior: Vec<String> = prev_kept.iter().map(|&(a, b)| format!("#{a}..#{b}")).collect();
            instruction.push_str(&format!(" (prior kept anchors that may also be re-kept: {})", prior.join(", ")));
        }
        if let Some(f) = &focus { instruction.push_str(&format!("\n\nThe focal point to write around: {f}")); }
        let awaited: Vec<String> = meta.pending.iter().map(|p| format!("{} ({})", p.id, p.name)).collect();
        if !awaited.is_empty() { instruction.push_str(&format!("\n\nTool calls still awaiting results: {}", awaited.join(", "))); }
        // the messages the notes replace: the view up to the cut (the prefix and bridge included), then the ask
        let cut = view.len().saturating_sub((n - keep_from) as usize);
        let mut messages: Vec<Value> = view[..cut].to_vec();
        messages.push(json!({"role": "user", "content": instruction}));
        self.fade(&mut messages, meta, history);
        // the same tools as every turn, so the node's cache serves the view; the prompt asks for text only
        // tool_choice none keeps the model from answering the ask with a tool call; a node that does not know
        // the field (400) gets the request again without it
        // unsteered: the notes are stored text the thread will believe, so memory stays separate from voice (a
        // persona's steering never colors what a later freeze of these notes bakes in). The cost: the node reads
        // this view without the steered cache.
        let model = self.model_of(meta);
        let reasoning_tokens = self.cfg.compact_reasoning_tokens_for(meta.node.as_deref(), &model);
        let keep_tokens = self.cfg.compact_keep_tokens_for(meta.node.as_deref(), &model);
        let mut body = json!({"model": model, "messages": messages, "tools": defs, "tool_choice": "none", "max_tokens": self.cfg.compact_summary_tokens + reasoning_tokens, "stream": false});
        // under scope "prefix" the generation is plain by construction, so the refocus keeps the steering fields and
        // the node serves the view from the expert's cached (steered) reading instead of reading it again
        if let Some(e) = meta.expert.as_ref().and_then(|k| self.store.expert(k).ok().flatten()) {
            if e.steer_scope.as_deref() == Some("prefix") { crate::experts::steer_into(&mut body, &e); }
        }
        let mut truncated = false;
        let mut summary = String::new();
        let mut last_completion_tokens: Option<u64> = None;
        let mut last_reasoning_tokens: Option<u64> = None;
        let mut last_reasoning_chars: usize = 0;
        for attempt in 0..2 {
            let turn = match self.router.chat(Some(thread), meta.node.as_deref(), &body).await {
                Ok(t) => t,
                Err(ChatError::Stopping) => return Ok(Refocused::Stopping),
                Err(ChatError::Transient(e)) | Err(ChatError::Pending(e, _)) => return Ok(Refocused::Failed(format!("refocus: {e}"))),
                Err(ChatError::Rejected(_)) if body.get("tool_choice").is_some() => {
                    body.as_object_mut().unwrap().remove("tool_choice");
                    match self.router.chat(Some(thread), meta.node.as_deref(), &body).await {
                        Ok(t) => t,
                        Err(e) => return Ok(Refocused::Failed(format!("refocus: {e}"))),
                    }
                }
                Err(ChatError::Rejected(e)) => return Ok(Refocused::Failed(format!("refocus: the node refused the request: {e}"))),
            };
            last_completion_tokens = turn.completion_tokens;
            last_reasoning_tokens = turn.reasoning_tokens;
            last_reasoning_chars = turn.message.get("reasoning_content").or(turn.message.get("reasoning")).and_then(|r| r.as_str()).map(|r| r.len()).unwrap_or(0);
            let content = turn.message.get("content").and_then(|c| c.as_str()).unwrap_or("").trim().to_owned();
            if content.is_empty() {
                let calls = turn.message.get("tool_calls").and_then(|t| t.as_array()).map(|a| a.len()).unwrap_or(0);
                return Ok(Refocused::Failed(format!("refocus: the model wrote no notes (finish_reason {:?}, {calls} tool call(s), {last_reasoning_chars} chars of reasoning)", turn.finish_reason)));
            }
            // the cap now also covers the model's thinking, so a finish_reason of "length" is not the only sign of notes past
            // their budget: measure pure notes (without directive lines, ~4 chars/token) and ask again at half length
            let pure_notes = crate::compact_artifacts::strip_directive_lines(&content);
            let cut_short = turn.finish_reason.as_deref() == Some("length") || pure_notes.len() as u64 / 4 > self.cfg.compact_summary_tokens;
            summary = content;
            if !cut_short { truncated = false; break; }
            truncated = true;
            if attempt == 0 {
                tracing::info!("{thread}: notes hit the cap, asking for half the length");
                body["messages"].as_array_mut().unwrap().last_mut().unwrap()["content"] = json!(format!("{instruction}\n\nWrite at most half of what you would otherwise; the previous attempt was cut off."));
            }
        }
        // a thread with the workspace keeps its memory file across the notes: a snapshot taken now, shown in the line
        let memory = if crate::workspace::listed(meta.tools.as_deref()) {
            crate::workspace::Workspace::from_cfg(&self.cfg).and_then(|w| w.memory(&crate::workspace::Workspace::agent_of(&self.store, thread)))
        } else { None };
        // and its standing duties, when it may have any
        let duties = meta.tools.as_deref().is_some_and(|t| t.iter().any(|n| n == crate::routines::TOOL))
            .then(|| crate::routines::duty_lines(&self.store, &self.cfg, thread));
        let now = now_ms();
        let agent = crate::workspace::Workspace::agent_of(&self.store, thread);
        let compaction_gen = (meta.compactions.len() as u64) + 1;
        let pending_ids: Vec<String> = meta.pending.iter()
            .flat_map(|p| [Some(p.id.clone()), p.provider_call_id.clone()].into_iter().flatten())
            .collect();
        let plan = crate::compact_artifacts::process_refocus_plan(
            &self.cfg, &agent, compaction_gen, from, keep_from, history, &summary, now, keep_tokens, &pending_ids, &prev_kept, &prev_survived,
        );
        let c = Compaction { from: keep_from, summary: plan.summary, focus, at_ms: now, summarized: keep_from - from, tokens_before: est, truncated, memory, duties, kept: plan.kept, kept_survived: plan.kept_survived };
        self.store.compact(thread, &c)?;
        tracing::info!(
            "{thread}: refocused at {keep_from} ({} messages folded, {} kept spans (~{} tok), {} artifacts, {} plan_notes, ~{est} tokens before, completion={:?} reasoning={:?} reasoning_chars={last_reasoning_chars}{})",
            c.summarized, c.kept.len(), plan.kept_tokens, plan.artifacts_saved, plan.rejected_count, last_completion_tokens, last_reasoning_tokens, if truncated { ", notes truncated" } else { "" }
        );
        Ok(Refocused::Done(c))
    }
}

enum Refocused {
    Done(Compaction),
    Nothing,
    Failed(String),
    /// The daemon is stopping before the notes' request reached a node.
    Stopping,
}

#[derive(Debug, Clone)]
struct Call {
    id: String,
    provider_call_id: Option<String>,
    name: String,
    args: Value,
}

impl Call {
    /// The id the stored assistant message carries for this call: the model's own when it gave one.
    fn shown_id(&self) -> String {
        self.provider_call_id.clone().unwrap_or_else(|| self.id.clone())
    }

    fn pending(&self) -> PendingCall {
        self.pending_with_rap(false)
    }

    fn pending_with_rap(&self, external_rap: bool) -> PendingCall {
        PendingCall {
            id: self.id.clone(),
            name: self.name.clone(),
            provider_call_id: self.provider_call_id.clone(),
            arguments: self.args.to_string(),
            created_ms: now_ms(),
            external_rap,
        }
    }
}

fn wake(thread: &str, call: &Call, due_ms: u64, text: String) -> Event {
    Event {
        id: format!("wake-{}", call.id),
        thread: thread.to_owned(),
        due_ms,
        created_ms: 0,
        attempts: 0,
        kind: EventKind::ToolResult { call: call.id.clone(), provider_call_id: call.provider_call_id.clone(), text, images: vec![] },
    }
}

/// The assistant message as stored and resent: role, content, tool_calls with arguments that always render
/// (a model sometimes JSON-encodes them twice, or writes a bare value; a node refuses the whole thread then).
/// Reasoning is dropped: it is not resent.
/// The sampling seed of the reply stored at `index` in `thread`'s history: derived, so nothing is stored for it and a
/// replay of the transcript recomputes it. 31 bits: every node takes it as a plain integer.
pub fn turn_seed(thread: &str, index: u64) -> u64 {
    u64::from_str_radix(&rap::short_hash(&format!("{thread}\u{0}{index}"))[..8], 16).unwrap_or(0) & 0x7fff_ffff
}

/// How many assistant turns in a row, newest first, made exactly the calls `this` makes (names and arguments,
/// in any order). Tool results, their images and FreeFitty's own notes between them do not break the run; a turn
/// with other calls, or with none, does, and so does anything new the thread was told (a person's message, an
/// event): the turn after it answers that, whatever it calls.
fn repeats<'a>(earlier: impl DoubleEndedIterator<Item = &'a Value>, this: &Value) -> usize {
    fn sig(m: &Value) -> Option<Vec<(String, String)>> {
        let mut s: Vec<(String, String)> = m.get("tool_calls")?.as_array()?.iter().map(|c| {
            let f = &c["function"];
            let args = f["arguments"].as_str().map(|a| serde_json::from_str::<Value>(a).map(|v| v.to_string()).unwrap_or_else(|_| a.to_owned())).unwrap_or_else(|| f["arguments"].to_string());
            (f["name"].as_str().unwrap_or("").to_owned(), args)
        }).collect();
        if s.is_empty() { return None; }
        s.sort();
        Some(s)
    }
    let Some(mine) = sig(this) else { return 0 };
    let mut n = 0;
    for m in earlier.rev() {
        if m["role"] == "assistant" {
            if sig(m).as_ref() != Some(&mine) { break; }
            n += 1;
        } else if told(m) && !m["content"].as_str().is_some_and(|c| c.starts_with(NOTE)) {
            break;
        }
    }
    n
}

/// Whether a message is words the thread was told: a person's message, an event, a note of FreeFitty's (a tool
/// result's images are a user message too, with a list for content, and are not).
fn told(m: &Value) -> bool {
    m["role"] == "user" && m["content"].is_string()
}

/// An assistant turn's calls in one line, for the journal and the repeat guard: the first call's name and arguments
/// (300 characters at most), and how many more the turn made.
fn calls_line(m: &Value) -> String {
    let calls = m["tool_calls"].as_array().map(Vec::as_slice).unwrap_or_default();
    let Some(f) = calls.first().map(|c| &c["function"]) else { return "no call".to_owned() };
    let args = f["arguments"].as_str().map(str::to_owned).unwrap_or_else(|| f["arguments"].to_string());
    let mut line = format!("{} {}", f["name"].as_str().unwrap_or("?"), args.replace('\n', " "));
    if line.chars().count() > 300 { line = format!("{}...", line.chars().take(300).collect::<String>()); }
    if calls.len() > 1 { line.push_str(&format!(" (and {} more in the same turn)", calls.len() - 1)); }
    line
}

/// Whether a turn does nothing but wait (sleep, sleep_until, sleep_until_event_or_input). A thread that waits again
/// and again holds no node and is not stuck; the repeat guard leaves it alone, but for a goldfish, which was born to
/// answer once.
fn only_waits(m: &Value) -> bool {
    m["tool_calls"].as_array().is_some_and(|c| !c.is_empty() && c.iter().all(|c| {
        [rap::SLEEP, rap::SLEEP_UNTIL, rap::SLEEP_UNTIL_EVENT].contains(&c["function"]["name"].as_str().unwrap_or(""))
    }))
}

/// The repeat guard's line for the request about to be built, with the call it names, when it is due: the latest
/// assistant turn is the `nudge`th in a row to make the same calls, every result of it is in, and the thread has
/// been told nothing since (a person's message or an event is what the next turn answers; a line already there is
/// not said twice). It says the results were the same only when they were. `msgs` is the thread's whole stored
/// history and the new messages of this slice.
fn repeat_note(msgs: &[&Value], nudge: usize, end: usize, goldfish: bool) -> Option<(Value, String)> {
    if nudge == 0 { return None; }
    let turns: Vec<usize> = (0..msgs.len()).filter(|&i| msgs[i]["role"] == "assistant").collect();
    let &i = turns.last()?;
    let (last, after) = (msgs[i], &msgs[i + 1..]);
    let calls = last["tool_calls"].as_array().filter(|c| !c.is_empty())?;
    if only_waits(last) && !goldfish { return None; }
    if after.iter().any(|m| told(m)) || after.iter().filter(|m| m["role"] == "tool").count() < calls.len() { return None; }
    if repeats(msgs[..i].iter().copied(), last) + 1 != nudge { return None; }
    // the results of each turn of the run: the tool messages between it and the next turn
    let results = |k: usize| -> Vec<&Value> {
        let (from, to) = (turns[k] + 1, turns.get(k + 1).copied().unwrap_or(msgs.len()));
        let mut r: Vec<&Value> = msgs[from..to].iter().filter(|m| m["role"] == "tool").map(|m| &m["content"]).collect();
        r.sort_by_key(|c| c.to_string());
        r
    };
    let newest = results(turns.len() - 1);
    let same = (turns.len() - nudge..turns.len() - 1).all(|k| results(k) == newest);
    let call = calls_line(last);
    let mut text = format!("{NOTE} You have made this same call {nudge} times in a row: {call}. ");
    text.push_str(if same { "It was already made and returned the same result each time; that result is above, and calling again will not change it. Use the result, or do something else." }
                  else { "It was already made and its results are above. Use them, or do something else." });
    if end > 0 { text.push_str(&format!(" A thread that makes the same call {end} times in a row is ended.")); }
    Some((json!({"role": "user", "content": text}), call))
}

/// Whether the repeat guard ends the thread on this reply: it is the `end`th turn in a row (`count`) to make the
/// same calls, and not a turn that only waits (a goldfish's counts all the same).
fn repeat_over(count: usize, end: usize, goldfish: bool, reply: &Value) -> bool {
    end > 0 && count >= end && (goldfish || !only_waits(reply))
}

/// The journal line for a thread the repeat guard ends: the thread, the count and the call.
fn repeat_end_line(thread: &str, call: &str, count: usize) -> String {
    format!("{thread}: ended by the repeat guard: the same call {count} times in a row: {call}")
}

fn normalize(m: &Value) -> (Value, Vec<Call>) {
    let content = m.get("content").and_then(|c| c.as_str()).map(|s| s.to_owned());
    let mut calls = Vec::new();
    let mut tool_calls = Vec::new();
    for (i, tc) in m.get("tool_calls").and_then(|t| t.as_array()).into_iter().flatten().enumerate() {
        let f = tc.get("function").cloned().unwrap_or(Value::Null);
        let name = f.get("name").and_then(|n| n.as_str()).unwrap_or("").to_owned();
        let args = repair_args(f.get("arguments").unwrap_or(&Value::Null));
        let provider_call_id = tc.get("id").and_then(|i| i.as_str()).map(str::to_owned);
        // the id the thread knows the call by: ours, unique across the store; the model's id rides along
        let id = format!("{}-{}", crate::config::id(), i);
        tool_calls.push(json!({"id": provider_call_id.clone().unwrap_or_else(|| id.clone()), "type": "function",
            "function": {"name": name, "arguments": args.to_string()}}));
        calls.push(Call { id, provider_call_id, name, args });
    }
    let mut content = content;
    if calls.is_empty() {
        if let Some(ref text) = content {
            if contains_leaked_dsml(text) {
                if let Some((clean_content, recovered)) = recover_dsml_calls(text) {
                    for (i, (name, args)) in recovered.into_iter().enumerate() {
                        let id = format!("{}-{}", crate::config::id(), i);
                        tool_calls.push(json!({
                            "id": id,
                            "type": "function",
                            "function": {"name": name, "arguments": args.to_string()}
                        }));
                        calls.push(Call { id, provider_call_id: None, name, args });
                    }
                    content = clean_content;
                }
            }
        }
    }
    let mut out = json!({"role": "assistant", "content": content});
    if !tool_calls.is_empty() { out["tool_calls"] = Value::Array(tool_calls); }
    (out, calls)
}

fn contains_leaked_dsml(text: &str) -> bool {
    text.contains("<｜DSML｜ calls>")
        || text.contains("<｜DSML｜ invoke")
        || text.contains("<｜DSML｜tool_calls>")
        || text.contains("<｜DSML｜invoke")
}

fn dsml_attr(tag: &str, name: &str) -> Option<String> {
    let pat = format!("{name}=\"");
    let start = tag.find(&pat)? + pat.len();
    let rest = &tag[start..];
    let end = rest.find('"')?;
    Some(rest[..end].to_owned())
}

fn dsml_unescape(val: &str, param_end: &str) -> String {
    let escaped = format!("&lt;{}", &param_end[1..]);
    let double_escaped = format!("&amp;lt;{}", &param_end[1..]);
    val.replace(&escaped, param_end).replace(&double_escaped, &escaped)
}

fn recover_dsml_calls(text: &str) -> Option<(Option<String>, Vec<(String, Value)>)> {
    const STYLES: &[(&str, &str, &str, &str, &str)] = &[
        ("<｜DSML｜ calls>", "<｜DSML｜ invoke", "</｜DSML｜ invoke>", "<｜DSML｜ parameter", "</｜DSML｜ parameter>"),
        ("<｜DSML｜tool_calls>", "<｜DSML｜invoke", "</｜DSML｜invoke>", "<｜DSML｜parameter", "</｜DSML｜parameter>"),
    ];

    let (style_idx, block_start) = STYLES
        .iter()
        .enumerate()
        .filter_map(|(idx, (calls_s, inv_s, _, _, _))| {
            let pos = match (text.find(calls_s), text.find(inv_s)) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (Some(a), None) => Some(a),
                (None, Some(b)) => Some(b),
                (None, None) => None,
            }?;
            Some((idx, pos))
        })
        .min_by_key(|&(_, pos)| pos)?;

    let (_, invoke_start, invoke_end, param_start, param_end) = STYLES[style_idx];
    let prefix = text[..block_start].trim();
    let clean_content = if prefix.is_empty() { None } else { Some(prefix.to_owned()) };

    let mut recovered: Vec<(String, Value)> = Vec::new();
    let mut cursor = &text[block_start..];

    while let Some(inv_pos) = cursor.find(invoke_start) {
        let after_inv = &cursor[inv_pos + invoke_start.len()..];
        let Some(tag_gt) = after_inv.find('>') else { break };
        let open_tag = &after_inv[..tag_gt];
        let Some(tool_name) = dsml_attr(open_tag, "name") else {
            cursor = &after_inv[tag_gt + 1..];
            continue;
        };
        if tool_name.is_empty() || tool_name.contains('<') || tool_name.contains('>') {
            cursor = &after_inv[tag_gt + 1..];
            continue;
        }
        let body_start = &after_inv[tag_gt + 1..];
        let (body, next_cursor) = if let Some(end_pos) = body_start.find(invoke_end) {
            (&body_start[..end_pos], &body_start[end_pos + invoke_end.len()..])
        } else {
            // Allow recovery if the final invoke was truncated mid-closing-tag (e.g. "</｜DSML｜")
            // after all parameters closed.
            let trimmed = body_start.trim_end();
            let mut partial_len = 0;
            for k in (2..invoke_end.len()).rev() {
                if invoke_end.is_char_boundary(k) && trimmed.ends_with(&invoke_end[..k]) {
                    partial_len = k;
                    break;
                }
            }
            if partial_len > 0 {
                (&trimmed[..trimmed.len() - partial_len], "")
            } else {
                break;
            }
        };

        let mut args = serde_json::Map::new();
        let mut saw_param = false;
        let mut parsed_param = false;
        let mut p = body.trim_start();
        while !p.is_empty() {
            if !p.starts_with(param_start) {
                break;
            }
            saw_param = true;
            let after_ps = &p[param_start.len()..];
            let Some(close_pos) = after_ps.find(param_end) else {
                saw_param = true;
                parsed_param = false;
                break;
            };
            let gt_pos = after_ps.find('>');
            // Malformed opening parameter tag (e.g. missing '>' before </｜DSML｜ parameter>): skip it
            if gt_pos.is_none_or(|g| g >= close_pos) {
                p = after_ps[close_pos + param_end.len()..].trim_start();
                continue;
            }
            let g = gt_pos.unwrap();
            let p_tag = &after_ps[..g];
            let Some(pname) = dsml_attr(p_tag, "name") else {
                p = after_ps[close_pos + param_end.len()..].trim_start();
                continue;
            };
            let is_str = dsml_attr(p_tag, "string").as_deref() != Some("false");
            let raw_val = &after_ps[g + 1..close_pos];
            let val = if is_str {
                Value::String(dsml_unescape(raw_val, param_end))
            } else {
                serde_json::from_str::<Value>(raw_val.trim()).unwrap_or_else(|_| Value::String(raw_val.to_owned()))
            };
            args.insert(pname, val);
            parsed_param = true;
            p = after_ps[close_pos + param_end.len()..].trim_start();
        }

        if !saw_param || parsed_param {
            recovered.push((tool_name, Value::Object(args)));
        }
        cursor = next_cursor;
    }

    if recovered.is_empty() { None } else { Some((clean_content, recovered)) }
}

fn repair_args(a: &Value) -> Value {
    let v = match a {
        Value::String(s) => serde_json::from_str::<Value>(s).unwrap_or(Value::String(s.clone())),
        other => other.clone(),
    };
    let v = match v {
        Value::String(s) => serde_json::from_str::<Value>(&s).unwrap_or(Value::String(s)),
        other => other,
    };
    match v {
        Value::Object(_) => v,
        Value::Null => json!({}),
        other => json!({"value": other}),
    }
}

fn until(args: &Value) -> Result<u64, String> {
    use chrono::{NaiveDate, NaiveTime, TimeZone};
    let date = args.get("date").and_then(|d| d.as_str()).ok_or("date is required")?;
    let time = args.get("time").and_then(|t| t.as_str()).ok_or("time is required")?;
    let tz: chrono_tz::Tz = args.get("timezone").and_then(|t| t.as_str()).unwrap_or("UTC").parse().map_err(|_| "unknown timezone".to_owned())?;
    let d = NaiveDate::parse_from_str(date, "%Y-%m-%d").map_err(|_| "date must be YYYY-MM-DD".to_owned())?;
    let t = NaiveTime::parse_from_str(time, "%H:%M:%S").or_else(|_| NaiveTime::parse_from_str(time, "%H:%M")).map_err(|_| "time must be HH:MM or HH:MM:SS".to_owned())?;
    let local = tz.from_local_datetime(&d.and_time(t)).single().ok_or("that local time does not exist")?;
    Ok((local.timestamp_millis().max(0)) as u64)
}

/// Since when (unix seconds) the current system prompt and tool set (`hash`) have held, from the previous record.
/// 0 = no change seen since the record began: what was made before it has an unknown context, and only a change
/// observed later supersedes it (the first record once dated from its own start, and the next restart dropped every
/// parked state as superseded though the prompt had not changed: 62.6 GB on the pod, 2026-11-12).
fn epoch_since(prev: Option<&Value>, hash: &str, now: u64, at_start: bool) -> u64 {
    let field = |k: &str| prev.and_then(|p| p[k].as_u64());
    match prev.and_then(|p| p["hash"].as_str()) {
        Some(h) if h == hash => field("since").unwrap_or(0),
        // the prompt is set at start, so a change found then dates from now; the tool set changes while running, so a
        // change found later dates from the last pass that saw the old one (a state written in between stays)
        Some(_) if !at_start => field("checked").unwrap_or(now),
        Some(_) => now,
        None => 0,
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_epoch_moves_only_on_an_observed_change() {
        // first record: nothing before it is judged; a restart under the same prompt keeps that
        assert_eq!(epoch_since(None, "a", 100, true), 0);
        let rec = |h: &str, since: u64, checked: u64| json!({"hash": h, "since": since, "checked": checked});
        assert_eq!(epoch_since(Some(&rec("a", 0, 100)), "a", 200, true), 0);
        // a new prompt at start dates from that start; a tool change found while running, from the last pass before it
        assert_eq!(epoch_since(Some(&rec("a", 0, 100)), "b", 200, true), 200);
        assert_eq!(epoch_since(Some(&rec("a", 0, 100)), "b", 200, false), 100);
        assert_eq!(epoch_since(Some(&rec("b", 200, 300)), "b", 400, true), 200);
    }

    #[test]
    fn append_only_recall_keeps_paged_prefix_byte_identical_and_survives_window_cut() {
        let prefix = vec![json!({"role": "system", "content": "sys"})];
        let big = "payload-".repeat(40);
        let history = vec![
            json!({"role": "user", "content": "start"}),
            json!({"role": "assistant", "content": null, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"/a\"}"}}]}),
            json!({"role": "tool", "tool_call_id": "c1", "content": big}),
            json!({"role": "assistant", "content": "done"}),
        ];
        let mut meta = ThreadMeta { paged_before: 3, ..Default::default() };
        let before = live_view_opts(&prefix, &meta, &history, &[], 64, true);
        assert!(before[3]["content"].as_str().unwrap().contains("[Paged out:") && before[3]["content"].as_str().unwrap().contains("recall(#2)"), "handle expected before recall: {before:?}");

        // Model calls recall on #2 -> meta.pinned records 2
        meta.pinned.push(2);
        let after_append_only = live_view_opts(&prefix, &meta, &history, &[], 64, true);
        assert_eq!(after_append_only, before, "append_only_recall must keep paged prefix byte-for-byte identical for KV-cache hits");

        // Legacy mode (append_only_recall=false) still un-handles #2 in place
        let after_legacy = live_view_opts(&prefix, &meta, &history, &[], 64, false);
        assert_eq!(after_legacy[3]["content"].as_str().unwrap(), big);

        // On a subsequent window cut past #2, resident pins still carry #2 in [Kept in view]
        meta.window_from = 3;
        meta.resident = vec![2];
        let after_cut = live_view_opts(&prefix, &meta, &history, &[], 64, true);
        assert!(after_cut.iter().any(|m| m["content"].as_str().is_some_and(|c| c.contains("payload-"))), "resident pin survives window cut");
    }

    #[test]
    fn resident_pins_show_in_the_notice_region_until_the_next_cut() {
        let h: Vec<Value> = (0..6).map(|i| json!({"role": if i % 2 == 0 { "user" } else { "assistant" }, "content": format!("message {i}")})).collect();
        let p = vec![json!({"role": "system", "content": "s"})];
        let mut meta = ThreadMeta { window_from: 4, pinned: vec![1], ..Default::default() };
        let v = live_view(&p, &meta, &h, &[], 0);
        assert!(!v[1]["content"].as_str().unwrap().contains("Kept in view"), "a pin alone moves nothing");
        meta.resident = vec![1];
        let v = live_view(&p, &meta, &h, &[], 0);
        let notice = v[1]["content"].as_str().unwrap();
        assert!(notice.starts_with("[Paged.") && notice.contains("Kept in view") && notice.contains("#1 assistant: message 1"), "{notice}");
        assert_eq!(v[2]["content"], "message 4");
    }

    use super::*;

    #[test]
    fn goldfish_never_page() {
        let elephant = ThreadMeta::default();
        let goldfish = ThreadMeta { goldfish_of: Some(GoldfishOf { thread: "e".into(), call: "c".into(), provider_call_id: None }), ..Default::default() };
        assert_eq!(page_after(4, &elephant), 4);
        assert_eq!(page_after(4, &goldfish), 0);
        assert_eq!(page_after(0, &elephant), 0);
    }

    #[test]
    fn estimates_scale_up_only() {
        let mut m = ThreadMeta::default();
        assert_eq!(own_scale(&m), None);
        m.prompt_est = 1000; m.prompt_tokens = 1300;
        assert_eq!(calibrated(2000, own_scale(&m).unwrap()), 2600);
        m.prompt_tokens = 10;
        assert_eq!(own_scale(&m), None, "a node that counts fewer never loosens the guard");
        assert_eq!(calibrated(2000, 0.5), 2000);
        assert_eq!(overflow_count("400 Bad Request: {\"error\":{\"message\":\"the prompt is 265526 tokens; the context holds 262144\"}}"), Some(265526));
        assert_eq!(overflow_count("maximum context length is 262144 tokens"), None);
        let defs = json!([{"type": "function", "function": {"name": "read_file", "description": "x".repeat(4000)}}]);
        assert!(overhead_tokens(&json!({"tools": defs})) > 1000);
    }

    #[test]
    fn overflow_messages_are_fatal() {
        // serve.flerp.http / strixite
        let m_flerp = "http://n:5300 answered 400 Bad Request: {\"error\":{\"message\":\"the prompt is 267832 tokens; the context holds 262144\"}}";
        assert!(is_context_overflow(m_flerp));
        assert_eq!(overflow_count(m_flerp), Some(267832));
        // dsv41-flash.strixfold-tp4 (chat.zig)
        let m_sf = "http://n:18080 answered 400 Bad Request: {\"error\":{\"message\":\"This model's maximum context length is 524288 tokens, but the rendered prompt has 530112 tokens (and 16384 max_tokens), which exceeds the context window.\"}}";
        assert!(is_context_overflow(m_sf));
        assert_eq!(overflow_count(m_sf), Some(530112));
        // gguf.llamacpp-cpu (server-context.cpp)
        let m_llama = "http://n:8080 answered 400 Bad Request: {\"error\":{\"message\":\"request (135000 tokens) exceeds the available context size (131072 tokens), try increasing it\"}}";
        assert!(is_context_overflow(m_llama));
        assert_eq!(overflow_count(m_llama), Some(135000));
        // glm53-flash.enginelab-tp4 (api.cpp)
        let m_el1 = "http://n:18080 answered 400 Bad Request: {\"error\":{\"message\":\"prompt of 270000 tokens does not fit the context of 262144 tokens\"}}";
        assert!(is_context_overflow(m_el1));
        assert_eq!(overflow_count(m_el1), Some(270000));
        let m_el2 = "http://n:18080 answered 400 Bad Request: {\"error\":{\"message\":\"prompt of 9000 tokens does not fit options.num_ctx of 8192 tokens\"}}";
        assert!(is_context_overflow(m_el2));
        assert_eq!(overflow_count(m_el2), Some(9000));
        assert!(is_context_overflow("http://n:18080 answered 400 Bad Request: {\"error\":{\"message\":\"request exceeds context capacity\"}}"));

        assert!(is_context_overflow("This model's maximum context length is 262144 tokens"));
        assert!(!is_context_overflow("400 Bad Request: unknown field tool_choice"));
        assert!(is_context_overflow("the request exceeds the available context size, try increasing it"));
        assert!(!is_context_overflow("400 Bad Request: max_tokens must be under the context length in tokens"));
    }

    #[test]
    fn args_repaired() {
        assert_eq!(repair_args(&json!("{\"a\":1}")), json!({"a": 1}));
        assert_eq!(repair_args(&json!("\"{\\\"a\\\":1}\"")), json!({"a": 1}));
        assert_eq!(repair_args(&json!("hello")), json!({"value": "hello"}));
        assert_eq!(repair_args(&json!(null)), json!({}));
        assert_eq!(repair_args(&json!({"x": 2})), json!({"x": 2}));
    }

    #[test]
    fn until_parses() {
        let due = until(&json!({"date": "2030-01-01", "time": "00:00", "timezone": "UTC"})).unwrap();
        assert_eq!(due, 1_893_456_000_000);
        assert!(until(&json!({"date": "2030-01-01"})).is_err());
    }

    #[test]
    fn live_view_bridges_pending_calls_once() {
        let prefix = vec![json!({"role": "system", "content": "s"})];
        let history = vec![
            json!({"role": "user", "content": "a"}),
            json!({"role": "assistant", "content": null, "tool_calls": [{"id": "p1", "type": "function", "function": {"name": "run", "arguments": "{}"}}]}),
            json!({"role": "user", "content": "b"}),
        ];
        let pending = vec![
            PendingCall { id: "x-0".into(), name: "run".into(), provider_call_id: Some("p1".into()), arguments: "{}".into(), created_ms: 0, external_rap: true },
            PendingCall { id: "y-0".into(), name: "echo".into(), provider_call_id: None, arguments: "{\"t\":1}".into(), created_ms: 0, external_rap: true },
        ];
        let mut meta = ThreadMeta::default();
        assert_eq!(live_view(&prefix, &meta, &history, &pending, 0).len(), 4);
        meta.compactions.push(Compaction { from: 1, summary: "notes".into(), focus: Some("f".into()), at_ms: 0, summarized: 1, tokens_before: 0, truncated: false, memory: None, duties: None, kept: Vec::new(), kept_survived: Vec::new() });
        let v = live_view(&prefix, &meta, &history, &pending, 0);
        assert_eq!(v.len(), 1 + 2 + 2);
        assert_eq!(v[2]["content"], "notes");
        let calls = v[2]["tool_calls"].as_array().unwrap();
        assert_eq!(calls.len(), 1, "p1 is in the kept tail; only y-0 is bridged: {calls:?}");
        assert_eq!(calls[0]["id"], "y-0");
        assert!(v[1]["content"].as_str().unwrap().contains("Focus: f"));
    }

    /// A turn of the recorded librarian loop's shape (pod thread 9f777a2827bd7c39, 2026-11-17, the request rebuilt
    /// in /data/pod/plans/50fdeae15b/turn15-request-plain.json): empty content and two `run` calls, ids call_tNN_K.
    fn lib_turn(t: usize, a: &str, b: &str) -> Value {
        let call = |k: usize, cmd: &str| json!({"function": {"arguments": json!({"command": cmd}).to_string(), "name": "run"}, "id": format!("call_t{t:02}_{k}"), "type": "function"});
        json!({"content": "", "role": "assistant", "tool_calls": [call(1, a), call(2, b)]})
    }

    fn lib_result(t: usize, k: usize, stdout: &str) -> Value {
        json!({"content": format!("exit 0 after 0 s\n--- stdout ---\n{stdout}\n"), "role": "tool", "tool_call_id": format!("call_t{t:02}_{k}")})
    }

    const PARTICLES: &str = "/data/ark-inbox/src/github.com__godotengine__godot-docs/tutorials/3d/particles/";
    const FOUND: &str = "attractors.rst\ncollision.rst\ncomplex_shapes.rst\ncreating_a_3d_particle_system.rst\nprocess_material_properties.rst\nsubemitters.rst\ntrails.rst\nturbulence.rst";

    /// The thread up to turn 14, the last turn before the loop: a question, a turn of two other calls, and turn 14.
    fn lib_history() -> Vec<Value> {
        vec![
            json!({"role": "user", "content": "What does the ark hold on 3D particles for the Compatibility renderer?"}),
            lib_turn(13, &format!("ls {}", PARTICLES.replace("3d/particles/", "shaders/")), &format!("ls {} | grep -i -E \"lod|occl|visib|decal|gridmap|multi\"", PARTICLES.replace("particles/", ""))),
            lib_result(13, 1, "compute_shaders.rst\nindex.rst\nshader_reference"),
            lib_result(13, 2, "mesh_lod.rst\nocclusion_culling.rst"),
            lib_turn(14, &format!("ls {PARTICLES} | head -20"), &format!("ls {PARTICLES} | wc -l; ls {PARTICLES} | grep -i -E \"turb|attract|collis|subemit|trail|process|complex|creat\"")),
            lib_result(14, 2, &format!("11\n{FOUND}")),
            lib_result(14, 1, &format!("{FOUND}\nimg\nindex.rst\nproperties.rst")),
        ]
    }

    /// The call turn 15 made twice in one reply, and every turn after it to 307.
    fn lib_loop_call() -> String {
        let grep = format!("ls {PARTICLES} | grep -i -E \"turb|attract|collis|subemit|trail|process|complex|creat\"");
        format!("{grep}; echo ---; ls {PARTICLES} | wc -l; echo ---; {grep}")
    }

    #[test]
    fn the_recorded_librarian_loop_is_told_at_5_and_ended_at_20() {
        let (nudge, end) = (crate::config::Config::fresh().repeat_nudge, crate::config::Config::fresh().repeat_end);
        assert_eq!((nudge, end), (5, 20));
        let thread = "9f777a2827bd7c39";
        let (cmd, out) = (lib_loop_call(), format!("{FOUND}\n---\n11\n---\n{FOUND}"));
        let mut msgs = lib_history();
        let (mut told_before, mut ended) = (Vec::new(), None);
        // on the pod the loop ran from turn 15 to turn 307, when it was stopped by hand
        for t in 15..=307usize {
            // the request of turn t is built: the guard's line goes behind the results when it is due
            if let Some((note, call)) = repeat_note(&msgs.iter().collect::<Vec<_>>(), nudge, end, false) {
                assert!(call.starts_with("run {\"command\":\"ls /data/ark-inbox/"), "{call}");
                told_before.push(t);
                msgs.push(note);
            }
            // the model's reply is the recorded one whatever it was shown: the same call twice
            let reply = lib_turn(t, &cmd, &cmd);
            let count = repeats(msgs.iter(), &reply) + 1;
            assert_eq!(count, t - 14, "turn {t} is identical turn {}", t - 14);
            if repeat_over(count, end, false, &reply) {
                ended = Some((t, repeat_end_line(thread, &calls_line(&reply), count)));
                break;
            }
            msgs.extend([reply, lib_result(t, 1, &out), lib_result(t, 2, &out)]);
        }
        // turns 15 to 19 are five identical turns: the request of turn 20 carries the line, and no other does
        assert_eq!(told_before, vec![20], "one line, in the request after the fifth identical turn");
        let notes: Vec<&str> = msgs.iter().filter(|m| m["role"] == "user").filter_map(|m| m["content"].as_str()).filter(|c| c.starts_with(NOTE)).collect();
        assert_eq!(notes.len(), 1);
        assert!(notes[0].starts_with("[FreeFitty] You have made this same call 5 times in a row: run {\"command\":\"ls /data/ark-inbox/"), "{}", notes[0]);
        assert!(notes[0].contains("(and 1 more in the same turn)"), "{}", notes[0]);
        assert!(notes[0].contains("It was already made and returned the same result each time"), "{}", notes[0]);
        assert!(notes[0].ends_with("A thread that makes the same call 20 times in a row is ended."), "{}", notes[0]);
        assert!(!notes[0].contains('\n'), "one line");
        // turn 34 is the twentieth: the thread ends there, 273 turns before the pod's did
        let (t, line) = ended.expect("the guard ends the loop");
        assert_eq!(t, 34);
        assert!(line.starts_with("9f777a2827bd7c39: ended by the repeat guard: the same call 20 times in a row: run {\"command\":\"ls /data/ark-inbox/"), "{line}");
        println!("journal: {line}");
    }

    #[test]
    fn the_repeat_guard_leaves_new_input_waits_and_changing_results_their_due() {
        let cmd = lib_loop_call();
        let run = |n: usize, out: &dyn Fn(usize) -> String| -> Vec<Value> {
            let mut m = lib_history();
            for t in 15..15 + n { m.extend([lib_turn(t, &cmd, &cmd), lib_result(t, 1, &out(t)), lib_result(t, 2, &out(t))]); }
            m
        };
        let note = |m: &[Value], goldfish: bool| repeat_note(&m.iter().collect::<Vec<_>>(), 5, 20, goldfish).map(|(n, _)| n["content"].as_str().unwrap().to_owned());
        let same = |_: usize| "11".to_owned();
        // not before the fifth, not after it, and not while a result of the fifth is still out
        assert!(note(&run(4, &same), false).is_none() && note(&run(6, &same), false).is_none());
        let mut m = run(5, &same);
        assert!(note(&m, false).is_some());
        m.pop();
        assert!(note(&m, false).is_none(), "a result is still out");
        // results that changed are not called the same
        let n = note(&run(5, &|t| format!("{t}")), false).unwrap();
        assert!(n.contains("its results are above") && !n.contains("same result"), "{n}");
        // a person's message or an event after the fifth: the next turn answers that, no line; and the count starts again
        for said in ["and the trails page?", "[event for tool call call_t03_1] a file changed"] {
            let mut m = run(5, &same);
            m.push(json!({"role": "user", "content": said}));
            assert!(note(&m, false).is_none(), "{said}");
            assert_eq!(repeats(m.iter(), &lib_turn(20, &cmd, &cmd)), 0, "{said}");
        }
        // a result's images and FreeFitty's own notes are not new input
        let mut m = run(19, &same);
        m.push(window::image_message("[image(s) from tool call call_t33_1]", &["data:image/png;base64,AAAA".to_owned()]));
        m.push(json!({"role": "user", "content": format!("{NOTE} Your reply reached the output limit")}));
        assert_eq!(repeats(m.iter(), &lib_turn(34, &cmd, &cmd)), 19);
        // the same calls in another order, with other ids, are the same turn; other arguments are not
        assert_eq!(repeats(m.iter(), &lib_turn(34, &cmd, "ls /")), 0);
        // a thread that only waits is not stuck: no line and no end, but for a goldfish
        let sleep = |t: usize| json!({"role": "assistant", "content": "", "tool_calls": [{"id": format!("s{t}"), "type": "function", "function": {"name": "sleep", "arguments": "{\"seconds\": 600}"}}]});
        let mut w = vec![json!({"role": "user", "content": "wait for the build"})];
        for t in 0..30 { w.extend([sleep(t), json!({"role": "tool", "tool_call_id": format!("s{t}"), "content": "Slept for 600 seconds"})]); }
        assert_eq!(repeats(w.iter(), &sleep(30)), 30);
        assert!(!repeat_over(31, 20, false, &sleep(30)) && repeat_over(31, 20, true, &sleep(30)));
        assert!(note(&w[..11], false).is_none() && note(&w[..11], true).is_some());
        // the counts: off at 0, and the end is at the count, not one past it
        let reply = lib_turn(34, &cmd, &cmd);
        assert!(!repeat_over(19, 20, false, &reply) && repeat_over(20, 20, false, &reply) && !repeat_over(500, 0, false, &reply));
        assert!(repeat_note(&run(5, &same).iter().collect::<Vec<_>>(), 0, 20, false).is_none());
        let unbounded = repeat_note(&run(5, &same).iter().collect::<Vec<_>>(), 5, 0, false).unwrap().0;
        assert!(unbounded["content"].as_str().unwrap().ends_with("do something else."), "no end is promised when repeat_end is 0");
        // a long call is cut in the line
        let long = calls_line(&lib_turn(1, &"x".repeat(900), "y"));
        assert!(long.chars().count() < 350 && long.ends_with("... (and 1 more in the same turn)"), "{long}");
    }
}

#[cfg(test)]
mod dsml_fallback_tests {
    use super::*;

    #[test]
    fn dsml_fallback_recovers_malformed_param_and_truncated_trailer_and_rejects_collapsed() {
        // 1. Live sample (card-647f348fdb): malformed optional param missing '>'
        let msg1 = json!({
            "role": "assistant",
            "content": "Checking repo.\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"run\">\n<｜DSML｜ parameter name=\"command\" string=\"true\">cargo test</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"timeout_s=1800</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"read_file\">\n<｜DSML｜ parameter name=\"path\" string=\"true\">/tmp/a.rs</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>"
        });
        let (out1, calls1) = normalize(&msg1);
        assert_eq!(calls1.len(), 2);
        assert_eq!(calls1[0].name, "run");
        assert_eq!(calls1[0].args["command"], "cargo test");
        assert_eq!(calls1[1].name, "read_file");
        assert_eq!(calls1[1].args["path"], "/tmp/a.rs");
        assert_eq!(out1["content"].as_str(), Some("Checking repo."));

        // 2. Live sample (card-58883a2c62): truncated closing tag "</｜DSML｜"
        let msg2 = json!({
            "role": "assistant",
            "content": "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"run\">\n<｜DSML｜ parameter name=\"command\" string=\"true\">git status</｜DSML｜ parameter>\n</｜DSML｜"
        });
        let (out2, calls2) = normalize(&msg2);
        assert_eq!(calls2.len(), 1);
        assert_eq!(calls2[0].name, "run");
        assert_eq!(calls2[0].args["command"], "git status");
        assert!(out2["content"].is_null());

        // 3. Repetition-collapsed DSML: unrecoverable -> calls empty, detected as leaked DSML
        let msg3 = json!({
            "role": "assistant",
            "content": "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"akb\">\n<｜DSML｜ parameter name=\"card\"card\"card\" should I should I"
        });
        let (out3, calls3) = normalize(&msg3);
        assert!(calls3.is_empty());
        assert!(contains_leaked_dsml(out3["content"].as_str().unwrap()));
    }
}
