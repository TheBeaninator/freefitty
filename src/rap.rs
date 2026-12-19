//! RAP, the Reactive Agent Protocol: tools are HTTP servers. Each publishes a manifest at
//! /.well-known/rap-toolset naming its tools and an invoke endpoint; the agent posts an invocation there and
//! the server acknowledges at once, then posts the result to the invocation's callback URL whenever it is done.
//!
//! `Tools` holds every tool the configured servers offer, as the model sees them. `Dispatcher` owns the
//! invocations a slice committed and posts them until a server acknowledges; one that never does gets its
//! result written as an error so the thread is not stuck waiting for a server that is gone.

use crate::config::Config;
use crate::store::{Event, EventKind, Invocation, Store};
use anyhow::{bail, Context, Result};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::{Notify, RwLock};

#[derive(Debug, Clone)]
pub struct Tool {
    pub name: String,
    pub endpoint: String,
    pub def: Value,
}

#[derive(Default)]
pub struct Tools {
    by_name: HashMap<String, Tool>,
    /// The `tools` array of a chat completion request, built once: every tool but the opt-in servers'.
    pub defs: Vec<Value>,
    /// Tools of `optin_tool_servers`: offered only to a thread whose tool list names them.
    pub optin_defs: Vec<Value>,
}

pub const SLEEP: &str = "sleep";
pub const SLEEP_UNTIL: &str = "sleep_until";
pub const SLEEP_UNTIL_EVENT: &str = "sleep_until_event_or_input";
pub const REFOCUS: &str = "refocus";
pub const RECALL: &str = "recall";
pub const EXPERTS: &str = "experts";
pub const GOLDFISH: &str = "goldfish";
pub const COMMISSION: &str = "commission_expert";

/// Built-ins every thread keeps whatever its tool list says.
const PLAIN: [&str; 6] = [SLEEP, SLEEP_UNTIL, SLEEP_UNTIL_EVENT, REFOCUS, RECALL, EXPERTS];
/// Built-ins a goldfish never has, whatever it was granted: it suggests a goldfish to its elephant instead.
pub const ELEPHANT_ONLY: [&str; 2] = [GOLDFISH, COMMISSION];

/// A name FreeFitty answers itself, whatever the ToolBox and the experts define.
pub fn is_builtin(name: &str) -> bool {
    PLAIN.contains(&name) || ELEPHANT_ONLY.contains(&name)
}

/// The definitions a thread with this tool list sees: the plain built-ins and the named tools; None = all.
/// `optin` is `Tools::optin_defs`: a named opt-in tool joins the list here, and without a list a thread has no
/// opt-in tool at all, so adding an opt-in server leaves every other thread's request byte for byte as it was.
pub fn scope_defs(defs: Vec<Value>, allow: Option<&[String]>, optin: &[Value]) -> Vec<Value> {
    let Some(allow) = allow else { return defs };
    let keep = |d: &Value| {
        let n = d.pointer("/function/name").and_then(|n| n.as_str()).unwrap_or("");
        PLAIN.contains(&n) || allow.iter().any(|a| a == n)
    };
    let mut out: Vec<Value> = defs.into_iter().filter(|d| keep(d)).collect();
    // opt-in tools join after the rest, once each, and only when named
    for d in optin.iter().filter(|d| keep(d)) {
        if !out.iter().any(|o| o.pointer("/function/name") == d.pointer("/function/name")) {
            out.push(d.clone());
        }
    }
    out
}

/// A goldfish's tool list: what it was granted, less what only an elephant may call.
pub fn goldfish_tools(granted: &[String]) -> Vec<String> {
    // nor hand_off and routine: a goldfish answers once and is gone, so it neither hands work on nor owns duties
    granted.iter().filter(|t| !ELEPHANT_ONLY.contains(&t.as_str()) && t.as_str() != crate::routines::HAND_OFF && t.as_str() != crate::routines::TOOL).cloned().collect()
}

/// The built-in tools; `refocus` only with compaction on, `recall` only with the window on.
pub fn builtin_defs(compaction: bool, window: bool) -> Vec<Value> {
    let mut v = vec![
        json!({"type": "function", "function": {"name": SLEEP,
            "description": "Sleep for a number of seconds, then continue. The agent holds nothing while asleep; any message that arrives first wakes it early.",
            "parameters": {"type": "object", "properties": {
                "seconds": {"type": "number", "description": "Seconds to sleep"},
                "reason": {"type": "string", "description": "Why, in a few words"}}, "required": ["seconds"]}}}),
        json!({"type": "function", "function": {"name": SLEEP_UNTIL,
            "description": "Sleep until a date and time, then continue.",
            "parameters": {"type": "object", "properties": {
                "date": {"type": "string", "description": "YYYY-MM-DD"},
                "time": {"type": "string", "description": "HH:MM or HH:MM:SS, 24-hour"},
                "timezone": {"type": "string", "description": "IANA zone name; UTC by default"}}, "required": ["date", "time"]}}}),
        json!({"type": "function", "function": {"name": SLEEP_UNTIL_EVENT,
            "description": "Wait with no timer: the agent runs again only when a message, tool result or event arrives.",
            "parameters": {"type": "object", "properties": {}}}}),
        json!({"type": "function", "function": {"name": EXPERTS,
            "description": "List the experts: each one's name, what it has read in a line, and the tools a goldfish born from it may use. An expert is the model's cached state after reading; a goldfish born from one starts already knowing what it read.",
            "parameters": {"type": "object", "properties": {}}}}),
        json!({"type": "function", "function": {"name": GOLDFISH,
            "description": "Ask a goldfish: a fresh thread born from an expert (see `experts`) that gets your question and any documents, answers once and is gone. Your turn ends and you sleep until its answer returns as this call's result; several calls in one turn run at once. A goldfish cannot ask goldfish or commission experts; it may suggest that you do.",
            "parameters": {"type": "object", "properties": {
                "expert": {"type": "string", "description": "The expert's name"},
                "question": {"type": "string", "description": "What it should do or answer: the whole brief, since it knows nothing of your conversation"},
                "documents": {"type": "array", "items": {"type": "string"}, "description": "Paths of files to put in front of the question (on the host running the agents; up to 256 KiB each)"},
                "tools": {"type": "array", "items": {"type": "string"}, "description": "Tools it may use, instead of the expert's own list"}}, "required": ["expert", "question"]}}}),
        json!({"type": "function", "function": {"name": COMMISSION,
            "description": "Commission a new expert: it reads the documents once and is frozen as cached state under its name. You sleep until it is ready; the result gives its name and version, and from then on any thread can ask goldfish born from it.",
            "parameters": {"type": "object", "properties": {
                "name": {"type": "string", "description": "1-64 of [A-Za-z0-9._-], not yet taken"},
                "description": {"type": "string", "description": "One line: what it knows, for the catalog"},
                "reads": {"type": "array", "items": {"type": "object", "properties": {
                    "path": {"type": "string", "description": "A file to read"},
                    "text": {"type": "string", "description": "Or text to read"}}}, "description": "What it reads, in order"},
                "ack": {"type": "string", "description": "Its one-sentence acknowledgement, in its own voice (a persona goes here)"},
                "tools": {"type": "array", "items": {"type": "string"}, "description": "Tools its goldfish may use; none by default"},
                "steer": {"type": "array", "items": {"type": "object", "properties": {
                    "vector": {"type": "string", "description": "A steering vector the nodes hold"},
                    "scale": {"type": "number", "description": "How hard to push along it"},
                    "layer": {"type": "integer", "description": "The layer it is added after; the vector's own by default"}}},
                    "description": "Activation steering: a persona the expert is on every turn of its goldfish"},
                "steer_scope": {"type": "string", "enum": ["all", "prefix"], "description": "Where the steering applies: all (every turn, the default) or prefix (its reading only; the goldfish answers unsteered)"}}, "required": ["name", "description", "reads"]}}}),
    ];
    if compaction {
        v.push(json!({"type": "function", "function": {"name": REFOCUS,
            "description": "Refocus: before your next turn you will write notes around a focal point, and those notes replace the conversation before them as your memory. Use it when the context has grown muddled with superseded ideas, stale output or finished branches. The full history stays stored.",
            "parameters": {"type": "object", "properties": {
                "focus": {"type": "string", "description": "The focal point the notes should be written around, in a sentence"}}}}}));
    }
    if window {
        v.push(json!({"type": "function", "function": {"name": RECALL,
            "description": "Return stored messages of this conversation by index, exactly as written: the ones a [Paged.] notice says left the view, or anything earlier. Up to 16 KiB per call; ask for a narrower range if it is cut.",
            "parameters": {"type": "object", "properties": {
                "indices": {"type": "array", "items": {"type": "integer"}, "description": "Message indices (#n in the notice)"},
                "from": {"type": "integer", "description": "First index of a range"},
                "to": {"type": "integer", "description": "Last index of the range, inclusive"}}}}}));
    }
    v
}

impl Tools {
    pub fn get(&self, name: &str) -> Option<&Tool> {
        self.by_name.get(name)
    }

    /// Tools FreeFitty runs itself after the commit (the dispatcher answers `endpoint` in-process): opt-in, so only a
    /// thread whose list names them sees them.
    pub fn add_local(&mut self, endpoint: &str, defs: Vec<Value>) {
        for def in defs {
            let name = def.pointer("/function/name").and_then(|n| n.as_str()).unwrap_or("").to_owned();
            self.optin_defs.push(def.clone());
            self.by_name.insert(name.clone(), Tool { name, endpoint: endpoint.to_owned(), def });
        }
    }

    fn from_manifests(manifests: &[(String, Value, bool)]) -> Result<Tools> {
        let mut t = Tools::default();
        for (url, m, optin) in manifests {
            let endpoint = m.get("endpoint").and_then(|e| e.as_str()).with_context(|| format!("{url}: manifest has no endpoint"))?.to_owned();
            for tool in m.get("tools").and_then(|t| t.as_array()).into_iter().flatten() {
                let name = tool.get("name").and_then(|n| n.as_str()).with_context(|| format!("{url}: a tool has no name"))?.to_owned();
                if PLAIN.contains(&name.as_str()) || ELEPHANT_ONLY.contains(&name.as_str()) || crate::workspace::is_name(&name) || name == crate::routines::TOOL || name == crate::routines::HAND_OFF {
                    // one server shadowing a built-in must not take every other tool down with it
                    tracing::warn!("{url}: tool {name:?} is a built-in name; that tool is left out");
                    continue;
                }
                if t.by_name.contains_key(&name) {
                    bail!("{url}: tool name {name:?} is taken");
                }
                let def = json!({"type": "function", "function": {
                    "name": name,
                    "description": tool.get("description").and_then(|d| d.as_str()).unwrap_or(""),
                    "parameters": tool.get("inputSchema").cloned().unwrap_or(json!({"type": "object", "properties": {}})),
                }});
                if *optin { t.optin_defs.push(def.clone()) } else { t.defs.push(def.clone()) }
                t.by_name.insert(name.clone(), Tool { name, endpoint: endpoint.clone(), def });
            }
        }
        Ok(t)
    }
}

/// The bearer for a URL under a configured tool server (longest matching base wins); None when none is set.
/// A `file:<path>` value is read now, trimmed.
pub fn bearer_for(cfg: &Config, url: &str) -> Option<String> {
    let (_, v) = cfg
        .tool_server_tokens
        .iter()
        .filter(|(base, _)| {
            let b = base.trim_end_matches('/');
            url == b || url.starts_with(&format!("{b}/"))
        })
        .max_by_key(|(base, _)| base.trim_end_matches('/').len())?;
    match v.strip_prefix("file:") {
        Some(path) => match std::fs::read_to_string(path) {
            Ok(t) if !t.trim().is_empty() => Some(t.trim().to_owned()),
            Ok(_) => { tracing::warn!("tool server token file {path} is empty"); None }
            Err(e) => { tracing::warn!("tool server token file {path}: {e}"); None }
        },
        None => Some(v.clone()),
    }
}

fn with_bearer(req: reqwest::RequestBuilder, cfg: &Config, url: &str) -> reqwest::RequestBuilder {
    match bearer_for(cfg, url) {
        Some(t) => req.bearer_auth(t),
        None => req,
    }
}

/// Read every server's manifest; a server that does not answer keeps the manifest last stored for it.
pub async fn load_tools(cfg: &Config, store: &Store, client: &reqwest::Client) -> Result<Tools> {
    let mut manifests = Vec::new();
    let servers = cfg.tool_servers.iter().map(|u| (u, false)).chain(cfg.optin_tool_servers.iter().map(|u| (u, true)));
    for (url, optin) in servers {
        let base = url.trim_end_matches('/');
        let manifest_url = format!("{base}/.well-known/rap-toolset");
        match with_bearer(client.get(&manifest_url), cfg, &manifest_url).send().await {
            Ok(r) if r.status().is_success() => match r.json::<Value>().await {
                Ok(m) => {
                    store.save_toolset(base, &m)?;
                    manifests.push((base.to_owned(), m, optin));
                }
                Err(e) => tracing::warn!("tool server {base}: manifest is not JSON ({e})"),
            },
            Ok(r) => tracing::warn!("tool server {base}: manifest answered {}", r.status()),
            Err(e) => tracing::warn!("tool server {base}: {e}"),
        }
        if manifests.last().is_none_or(|(u, _, _)| u != base) {
            if let Some(m) = store.toolset(base)? {
                tracing::info!("tool server {base}: using the manifest stored earlier");
                manifests.push((base.to_owned(), m, optin));
            }
        }
    }
    let mut t = Tools::from_manifests(&manifests)?;
    if cfg.workspace_dir.is_some() {
        t.add_local(crate::workspace::ENDPOINT, crate::workspace::defs());
    }
    t.add_local(crate::routines::ENDPOINT, crate::routines::defs());
    t.add_local(crate::routines::HAND_OFF_ENDPOINT, crate::routines::hand_off_defs());
    tracing::info!("tools: {} from {} server(s), {} opt-in", t.defs.len(), manifests.len(), t.optin_defs.len());
    Ok(t)
}

/// Keeps `Tools` fresh: reloaded every `toolset_refresh_s`.
pub struct ToolBox {
    pub tools: RwLock<Arc<Tools>>,
    pub client: reqwest::Client,
}

impl ToolBox {
    pub async fn start(cfg: Config, store: Arc<Store>, tasks: &mut Vec<tokio::task::JoinHandle<()>>) -> Result<Arc<ToolBox>> {
        let client = reqwest::Client::builder().timeout(Duration::from_secs(10)).connect_timeout(Duration::from_secs(3)).build()?;
        let tools = load_tools(&cfg, &store, &client).await?;
        let tb = Arc::new(ToolBox { tools: RwLock::new(Arc::new(tools)), client: client.clone() });
        let t = tb.clone();
        tasks.push(tokio::spawn(async move {
            loop {
                tokio::time::sleep(Duration::from_secs(cfg.toolset_refresh_s.max(10))).await;
                match load_tools(&cfg, &store, &client).await {
                    Ok(tools) => *t.tools.write().await = Arc::new(tools),
                    Err(e) => tracing::warn!("tools: reload failed: {e}"),
                }
            }
        }));
        Ok(tb)
    }

    pub async fn current(&self) -> Arc<Tools> {
        self.tools.read().await.clone()
    }
}

/// Posts committed invocations to their tool servers until acknowledged. On start it resumes those a
/// crashed daemon left behind: a tool server sees the same call id again and treats it as it must (pod-hands
/// names its unit after the call id, so a repeat is refused there and the first run's result still arrives).
/// What became of a result the dispatcher queued.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Delivered {
    /// Stored (or already there: a duplicate).
    Stored,
    /// Its thread is gone or closed and the event was dropped: final, nothing to retry.
    Gone,
    /// Not stored yet (the queue not up at start, a store error): keep the invocation and try again.
    Later,
}

pub struct Dispatcher {
    store: Arc<Store>,
    client: reqwest::Client,
    notify: Notify,
    /// Wakes the local worker (calls FreeFitty answers itself), which runs apart from the HTTP posts so a slow tool
    /// server never holds a workspace result.
    notify_local: Notify,
    /// Queues a result; true once it is stored (queued, or a duplicate or for a deleted thread, which are final).
    /// False while it could not be (the queue not up yet at start): the invocation stays and is tried again.
    on_result: Box<dyn Fn(Event) -> Delivered + Send + Sync>,
    /// Runs the calls whose endpoint is `workspace::ENDPOINT`; None = no workspace configured.
    workspace: Option<Arc<crate::workspace::Workspace>>,
    cfg: Config,
}

const GIVE_UP_AFTER: u32 = 12; // ~ 6 minutes of retries at 30 s

impl Dispatcher {
    pub fn start(store: Arc<Store>, cfg: Config, workspace: Option<Arc<crate::workspace::Workspace>>, on_result: Box<dyn Fn(Event) -> Delivered + Send + Sync>, tasks: &mut Vec<tokio::task::JoinHandle<()>>) -> Arc<Dispatcher> {
        let d = Self::new(store, cfg, workspace, on_result);
        let me = d.clone();
        tasks.push(tokio::spawn(async move { me.run().await }));
        let me = d.clone();
        tasks.push(tokio::spawn(async move { me.run_locals().await }));
        d
    }

    fn new(store: Arc<Store>, cfg: Config, workspace: Option<Arc<crate::workspace::Workspace>>, on_result: Box<dyn Fn(Event) -> Delivered + Send + Sync>) -> Arc<Dispatcher> {
        Arc::new(Dispatcher {
            store,
            client: reqwest::Client::builder().timeout(Duration::from_secs(30)).connect_timeout(Duration::from_secs(5)).build().expect("client"),
            notify: Notify::new(),
            notify_local: Notify::new(),
            on_result,
            workspace,
            cfg,
        })
    }

    pub fn kick(&self) {
        self.notify.notify_one();
        self.notify_local.notify_one();
    }

    /// The local worker: every call FreeFitty answers itself, in commit order, each run once its result is stored.
    async fn run_locals(&self) {
        let mut held_for = 0u32;
        loop {
            let pending = self.store.invocations().unwrap_or_else(|e| { tracing::error!("dispatcher: {e}"); Vec::new() });
            let mut held = false;
            for inv in pending.into_iter().filter(|i| i.endpoint.starts_with("local:")) {
                if !self.run_local(inv).await { held = true; break; }
            }
            // a result that could not be stored yet (start-up) is tried again soon, then less often (0.5 s doubling to
            // 30 s) if the store keeps refusing; otherwise wait for a kick
            held_for = if held { held_for + 1 } else { 0 };
            let wait = if held { Duration::from_millis((500u64 << held_for.min(6)).min(30_000)) } else { Duration::from_secs(30) };
            let _ = tokio::time::timeout(wait, self.notify_local.notified()).await;
        }
    }

    async fn run(&self) {
        let mut last_sweep = std::time::Instant::now().checked_sub(Duration::from_secs(30)).unwrap_or_else(std::time::Instant::now);
        loop {
            let pending = match self.store.invocations() {
                Ok(p) => p,
                Err(e) => {
                    tracing::error!("dispatcher: {e}");
                    Vec::new()
                }
            };
            let now = crate::store::now_ms();
            for inv in pending {
                if inv.endpoint.starts_with("local:") { continue; }   // the local worker's
                if inv.next_ms > now { continue; }   // backing off after a failure; the 30 s tick returns to it
                self.post(inv).await;
            }
            if last_sweep.elapsed() >= Duration::from_secs(30) {
                self.sweep_orphaned_pending(crate::store::now_ms());
                last_sweep = std::time::Instant::now();
            }
            let _ = tokio::time::timeout(Duration::from_secs(30), self.notify.notified()).await;
        }
    }

    /// Reap accepted-but-never-answered external RAP tool calls whose tool server never posted a callback.
    /// Leaves active invocations, already-queued results, internal timers/goldfish, and subscriptions untouched.
    pub fn sweep_orphaned_pending(&self, now: u64) -> usize {
        if self.cfg.pending_tool_timeout_s == 0 && self.cfg.pending_job_timeout_s == 0 {
            return 0;
        }
        let threads = match self.store.threads() {
            Ok(t) => t,
            Err(e) => { tracing::error!("orphan-sweep threads: {e}"); return 0; }
        };
        let active_invs: std::collections::HashSet<String> = match self.store.invocations() {
            Ok(v) => v.into_iter().map(|i| i.call).collect(),
            Err(e) => { tracing::error!("orphan-sweep invocations: {e}"); return 0; }
        };
        let queued_results: std::collections::HashSet<String> = match self.store.events() {
            Ok(v) => v.into_iter().filter_map(|(_, e)| match e.kind {
                EventKind::ToolResult { call, .. } => Some(call),
                _ => None,
            }).collect(),
            Err(e) => { tracing::error!("orphan-sweep events: {e}"); return 0; }
        };
        let mut reaped = 0usize;
        for (thread, meta) in threads {
            if meta.closed.is_some() || meta.pending.is_empty() { continue; }
            for p in &meta.pending {
                // Only reap external HTTP RAP tool calls (or legacy records with created_ms == 0 whose name is not internal).
                let is_internal_name = matches!(
                    p.name.as_str(),
                    EXPERTS | GOLDFISH | COMMISSION | RECALL | SLEEP | SLEEP_UNTIL | SLEEP_UNTIL_EVENT | REFOCUS
                ) || p.name == crate::routines::HAND_OFF;
                if is_internal_name || p.name.contains("subscribe") { continue; }
                if p.created_ms > 0 && !p.external_rap { continue; }
                if active_invs.contains(&p.id) || queued_results.contains(&p.id) { continue; }
                let timeout_s = if matches!(p.name.as_str(), "run" | "wait_for" | "steward_act" | "steward_undo" | "weights_place" | "weights_request" | "image_generate") {
                    self.cfg.pending_job_timeout_s
                } else {
                    self.cfg.pending_tool_timeout_s
                };
                if timeout_s == 0 { continue; }
                let origin = if p.created_ms > 0 { p.created_ms } else { meta.updated_ms };
                if origin == 0 || now.saturating_sub(origin) < timeout_s.saturating_mul(1000) { continue; }
                let age_s = now.saturating_sub(origin) / 1000;
                tracing::warn!("{thread}: pending tool call {} ({}) orphaned for {age_s}s (limit {timeout_s}s); injecting timeout error", p.id, p.name);
                let ev = Event {
                    id: format!("orphan-timeout-{}", p.id),
                    thread: thread.clone(),
                    due_ms: 0,
                    created_ms: 0,
                    attempts: 0,
                    kind: EventKind::ToolResult {
                        call: p.id.clone(),
                        provider_call_id: p.provider_call_id.clone(),
                        text: format!(
                            "Error: tool call '{}' ({}) timed out after {age_s}s with no callback result from the tool server (orphaned invocation). You may retry or check the tool server.",
                            p.name, p.id
                        ),
                        images: vec![],
                    },
                };
                if (self.on_result)(ev) != Delivered::Later {
                    reaped += 1;
                }
            }
        }
        reaped
    }

    /// A call FreeFitty answers itself: run it, queue its result, then drop the invocation. A crash between the run
    /// and the drop runs it again on start: every local operation is idempotent, and the result's event id is the
    /// call's, so a second result is a duplicate and never a second turn. False (the invocation kept) when the
    /// result could not be stored yet.
    async fn run_local(&self, inv: Invocation) -> bool {
        let name = inv.body.get("operation").and_then(|o| o.as_str()).unwrap_or("").to_owned();
        let args = inv.body.get("arguments").cloned().unwrap_or(Value::Null);
        let text = match (&self.workspace, inv.endpoint.as_str()) {
            (Some(ws), crate::workspace::ENDPOINT) => {
                let (ws, store, thread) = (ws.clone(), self.store.clone(), inv.thread.clone());
                tokio::task::spawn_blocking(move || {
                    let agent = crate::workspace::Workspace::agent_of(&store, &thread);
                    ws.run(&agent, &name, &args)
                }).await.unwrap_or_else(|e| format!("Error: the workspace call failed ({e})"))
            }
            (_, crate::routines::HAND_OFF_ENDPOINT) => {
                let (store, cfg, thread, call) = (self.store.clone(), self.cfg.clone(), inv.thread.clone(), inv.call.clone());
                let (target_ev, text) = tokio::task::spawn_blocking(move || crate::routines::hand_off(&store, &cfg, &thread, &call, &args))
                    .await.unwrap_or_else(|e| (None, format!("Error: the hand-off failed ({e})")));
                // the target's message first: a crash before the sender's result repeats it, and its id dedups it
                match target_ev.map(|ev| { let t = ev.thread.clone(); ((self.on_result)(ev), t) }) {
                    Some((Delivered::Later, _)) => return false,
                    // deleted or closed between the check and the store (the store refuses either in its transaction)
                    Some((Delivered::Gone, t)) => format!("Error: {t} was deleted or closed before the message reached it; nothing was delivered"),
                    _ => text,
                }
            }
            (_, crate::routines::ENDPOINT) => {
                let (store, cfg, thread) = (self.store.clone(), self.cfg.clone(), inv.thread.clone());
                tokio::task::spawn_blocking(move || crate::routines::run_tool(&store, &cfg, &thread, &args))
                    .await.unwrap_or_else(|e| format!("Error: the routine call failed ({e})"))
            }
            _ => format!("Error: {name} is not available here (no workspace_dir is configured)"),
        };
        let stored = Delivered::Later != (self.on_result)(Event {
            id: format!("local-{}", inv.call),
            thread: inv.thread.clone(),
            due_ms: 0,
            created_ms: 0,
            attempts: 0,
            kind: EventKind::ToolResult { call: inv.call.clone(), provider_call_id: inv.body.get("call_id").and_then(|v| v.as_str()).map(str::to_owned), text, images: vec![] },
        });
        if !stored { return false; }
        if let Err(e) = self.store.invocation_done(&inv.call) { tracing::error!("dispatcher: {e}"); }
        true
    }

    async fn post(&self, inv: Invocation) {
        let r = with_bearer(self.client.post(&inv.endpoint), &self.cfg, &inv.endpoint).json(&inv.body).send().await;
        match r {
            Ok(r) if r.status().is_success() => {
                if let Err(e) = self.store.invocation_done(&inv.call) { tracing::error!("dispatcher: {e}"); }
            }
            other => {
                let why = match other { Ok(r) => format!("HTTP {}", r.status()), Err(e) => e.to_string() };
                let attempts = inv.attempts + 1;
                if attempts >= GIVE_UP_AFTER || matches!(&other_status(&why), Some(s) if (400..500).contains(s) && *s != 429) {
                    tracing::warn!("invocation {} to {}: giving up after {attempts} attempts ({why})", inv.call, inv.endpoint);
                    let stored = Delivered::Later != (self.on_result)(Event {
                        id: format!("fail-{}", inv.call),
                        thread: inv.thread.clone(),
                        due_ms: 0,
                        created_ms: 0,
                        attempts: 0,
                        kind: EventKind::ToolResult {
                            call: inv.call.clone(),
                            provider_call_id: inv.body.get("call_id").and_then(|v| v.as_str()).map(str::to_owned),
                            text: format!("Error: the tool server at {} did not accept this call ({why}).", inv.endpoint),
                            images: vec![],
                        },
                    });
                    if stored { let _ = self.store.invocation_done(&inv.call); }
                } else {
                    // 30 s, 60 s, 120 s ... up to 10 min between attempts, so a kick from every commit does not burn them
                    let wait_ms = (30_000u64 << (attempts - 1).min(5)).min(600_000);
                    tracing::warn!("invocation {} to {}: {why}; attempt {attempts}, next in {} s", inv.call, inv.endpoint, wait_ms / 1000);
                    let _ = self.store.invocation_attempt(&inv.call, attempts, crate::store::now_ms() + wait_ms);
                }
            }
        }
    }
}

fn other_status(why: &str) -> Option<u16> {
    why.strip_prefix("HTTP ").and_then(|s| s.split_whitespace().next()).and_then(|s| s.parse().ok())
}

/// The invocation body a tool server receives (rap_protocol::RapInvocation).
/// Result of attempting a synchronous inline RAP invocation (`sync: true`).
pub enum InlineOutcome {
    /// Server returned 200 OK {"status": "completed", "result": ...} (or a non-retryable 4xx error).
    Completed(String),
    /// Server accepted the invocation (202 Accepted or legacy 200 without status=completed); result will arrive via callback.
    Accepted,
    /// Transient transport/5xx/429 failure: queue the Invocation for durable Dispatcher retry.
    Retry(Invocation),
}

/// Attempt a synchronous RAP invocation (`sync: true`, 6s timeout).
/// On 200 OK with `status == "completed"`, returns the tool result inline so the slice continues on the same warm GPU slot.
/// On 202 Accepted, returns `Accepted` so the caller records `meta.pending` without queuing a duplicate Dispatcher POST.
pub async fn try_invoke_inline(client: &reqwest::Client, cfg: &Config, inv: Invocation) -> InlineOutcome {
    let mut body = inv.body.clone();
    if let Some(m) = body.as_object_mut() {
        m.insert("sync".into(), json!(true));
    }
    let req = with_bearer(client.post(&inv.endpoint).json(&body).timeout(Duration::from_secs(6)), cfg, &inv.endpoint);
    match req.send().await {
        Ok(r) if r.status() == reqwest::StatusCode::OK => {
            if let Ok(v) = r.json::<Value>().await {
                if v.get("status").and_then(Value::as_str) == Some("completed") {
                    if let Some(text) = v.get("result").or_else(|| v.get("text")).and_then(Value::as_str) {
                        return InlineOutcome::Completed(text.to_owned());
                    }
                }
            }
            InlineOutcome::Accepted
        }
        Ok(r) if r.status().is_success() => InlineOutcome::Accepted,
        Ok(r) if r.status().is_client_error() && r.status() != reqwest::StatusCode::TOO_MANY_REQUESTS => {
            InlineOutcome::Completed(format!("Error invoking {}: HTTP {}", inv.endpoint, r.status()))
        }
        Ok(r) => {
            tracing::warn!("inline RAP {} returned HTTP {}; falling back to async dispatcher", inv.endpoint, r.status());
            InlineOutcome::Retry(inv)
        }
        Err(e) => {
            tracing::warn!("inline RAP {} failed ({e}); falling back to async dispatcher", inv.endpoint);
            InlineOutcome::Retry(inv)
        }
    }
}

pub fn invocation(thread: &str, call: &str, provider_call_id: Option<&str>, operation: &str, arguments: Value, callback_url: &str) -> Value {
    json!({
        "operation": operation,
        "arguments": arguments,
        "id": call,
        "call_id": provider_call_id,
        "callback_url": callback_url,
        "group_id": thread,
    })
}

/// Images one tool result may carry; more are named in its text and left out.
pub const MAX_IMAGES: usize = 4;

/// An image content part as a data URL: MCP's `{"type":"image","data":<base64>,"mimeType":...}` or an OpenAI
/// `image_url` part. Only inline data is taken: a node asked to fetch a URL could be pointed anywhere.
fn image_url(c: &Value) -> Option<String> {
    let u = match c.get("data").and_then(|d| d.as_str()) {
        Some(d) => format!("data:{};base64,{d}", c.get("mimeType").or_else(|| c.get("mime_type")).and_then(|m| m.as_str()).unwrap_or("image/png")),
        None => c.pointer("/image_url/url").and_then(|u| u.as_str())?.to_owned(),
    };
    u.starts_with("data:image/").then_some(u)
}

/// A callback body (rap_protocol::RapCallback) as the event it queues; None for kinds that carry nothing
/// for the conversation (view updates).
pub fn callback_event(body: &Value) -> Result<Option<Event>> {
    let kind = body.get("type").and_then(|t| t.as_str()).unwrap_or("tool_result");
    let thread = body.get("group_id").and_then(|g| g.as_str()).context("callback has no group_id")?.to_owned();
    if thread.is_empty() || thread.len() > 128 || !thread.bytes().all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b)) {
        bail!("callback group_id is not a thread id");
    }
    let provider_call_id = body.get("call_id").and_then(|c| c.as_str()).map(str::to_owned);
    let ev = match kind {
        "tool_result" => {
            let call = body.get("id").and_then(|i| i.as_str()).context("tool_result has no id")?.to_owned();
            let mut text = body.get("text").and_then(|t| t.as_str()).unwrap_or("").to_owned();
            let mut images = Vec::new();
            for c in body.get("content").and_then(|c| c.as_array()).into_iter().flatten() {
                match c.get("type").and_then(|t| t.as_str()) {
                    Some("text") => {
                        if !text.is_empty() { text.push('\n'); }
                        text.push_str(c.get("text").and_then(|t| t.as_str()).unwrap_or(""));
                    }
                    Some("image") | Some("image_url") => match image_url(c) {
                        Some(u) if images.len() < MAX_IMAGES => images.push(u),
                        Some(_) => text.push_str(&format!("\n[an image beyond the first {MAX_IMAGES} was left out]")),
                        None => text.push_str("\n[an image that is not inline data was left out]"),
                    },
                    Some(other) => text.push_str(&format!("\n[{other} content omitted]")),
                    None => {}
                }
            }
            let id = format!("result-{call}-{}", short_hash(&format!("{text}{}", images.concat())));
            Event { id, thread, due_ms: 0, created_ms: 0, attempts: 0, kind: EventKind::ToolResult { call, provider_call_id, text, images } }
        }
        "subscription_event" => {
            let call = body.get("tool_call_id").and_then(|i| i.as_str()).context("subscription_event has no tool_call_id")?.to_owned();
            let text = body.get("text").and_then(|t| t.as_str()).unwrap_or("").to_owned();
            let fin = body.get("final").and_then(|f| f.as_bool()).unwrap_or(false);
            Event { id: format!("sub-{call}-{}", short_hash(&text)), thread, due_ms: 0, created_ms: 0, attempts: 0, kind: EventKind::Subscription { call, text, r#final: fin } }
        }
        "oauth" | "user_choice" => {
            // the person must act; it reaches them as a message in the conversation and as a reply
            let text = match kind {
                "oauth" => format!("[A tool needs authorization: {}]", body.get("auth_url").and_then(|u| u.as_str()).unwrap_or("?")),
                _ => format!("[A tool asks: {} Choices: {}]", body.get("prompt").and_then(|p| p.as_str()).unwrap_or("?"), body.get("choices").map(|c| c.to_string()).unwrap_or_default()),
            };
            let call = body.get("id").and_then(|i| i.as_str()).unwrap_or("choice").to_owned();
            Event { id: format!("{kind}-{call}-{}", short_hash(&text)), thread, due_ms: 0, created_ms: 0, attempts: 0, kind: EventKind::Subscription { call, text, r#final: false } }
        }
        _ => return Ok(None),
    };
    Ok(Some(ev))
}

/// A short stable hash, so a tool server that posts the same result twice queues it once.
pub fn short_hash(s: &str) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in s.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    format!("{h:016x}")
}

#[cfg(test)]
mod tests {
    #[test]
    fn orphan_sweep_reaps_stale_external_rap_and_spares_internal_or_fresh() {
        let dir = tempfile::tempdir().unwrap();
        let store = Arc::new(Store::open(dir.path(), false).unwrap());
        let mut cfg = Config::default();
        cfg.pending_tool_timeout_s = 180;
        cfg.pending_job_timeout_s = 3600;
        let now = 10_000_000u64;
        let mut meta = crate::store::ThreadMeta::default();
        meta.updated_ms = now - 500_000;
        meta.pending = vec![
            crate::store::PendingCall { id: "stale-probe".into(), name: "unit_journal".into(), provider_call_id: Some("p1".into()), arguments: "{}".into(), created_ms: now - 200_000, external_rap: true },
            crate::store::PendingCall { id: "fresh-probe".into(), name: "unit_journal".into(), provider_call_id: None, arguments: "{}".into(), created_ms: now - 30_000, external_rap: true },
            crate::store::PendingCall { id: "long-job".into(), name: "run".into(), provider_call_id: None, arguments: "{}".into(), created_ms: now - 600_000, external_rap: true },
            crate::store::PendingCall { id: "sub-1".into(), name: "buzz_subscribe".into(), provider_call_id: None, arguments: "{}".into(), created_ms: now - 900_000, external_rap: true },
            crate::store::PendingCall { id: "sleep-1".into(), name: "sleep".into(), provider_call_id: None, arguments: "{}".into(), created_ms: now - 900_000, external_rap: false },
        ];
        store.new_thread("t-orphan", &meta).unwrap();

        let delivered: Arc<std::sync::Mutex<Vec<Event>>> = Arc::new(std::sync::Mutex::new(Vec::new()));
        let d_clone = delivered.clone();
        let disp = Dispatcher::new(store.clone(), cfg, None, Box::new(move |ev| {
            d_clone.lock().unwrap().push(ev);
            Delivered::Stored
        }));
        let n = disp.sweep_orphaned_pending(now);
        assert_eq!(n, 1);
        let evs = delivered.lock().unwrap();
        assert_eq!(evs.len(), 1);
        assert_eq!(evs[0].id, "orphan-timeout-stale-probe");
        assert_eq!(evs[0].thread, "t-orphan");
        match &evs[0].kind {
            EventKind::ToolResult { call, text, .. } => {
                assert_eq!(call, "stale-probe");
                assert!(text.contains("timed out"));
            }
            other => panic!("unexpected event kind: {other:?}"),
        }
    }

    #[test]
    fn bearer_for_picks_the_longest_base_and_reads_token_files() {
        let dir = std::env::temp_dir().join(format!("ff-bearer-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("rap.token"), "from-file\n").unwrap();
        let mut cfg = Config::default();
        cfg.tool_server_tokens.insert("http://127.0.0.1:7171".into(), "plain".into());
        cfg.tool_server_tokens.insert("http://127.0.0.1:7171/scoped/".into(), format!("file:{}", dir.join("rap.token").display()));
        assert_eq!(bearer_for(&cfg, "http://127.0.0.1:7171/invoke").as_deref(), Some("plain"));
        assert_eq!(bearer_for(&cfg, "http://127.0.0.1:7171/.well-known/rap-toolset").as_deref(), Some("plain"));
        assert_eq!(bearer_for(&cfg, "http://127.0.0.1:7171/scoped/invoke").as_deref(), Some("from-file"));
        // another port that only shares a prefix gets nothing
        assert_eq!(bearer_for(&cfg, "http://127.0.0.1:71710/invoke"), None);
        assert_eq!(bearer_for(&cfg, "http://other:7171/invoke"), None);
        cfg.tool_server_tokens.insert("http://127.0.0.1:7171".into(), format!("file:{}", dir.join("missing").display()));
        assert_eq!(bearer_for(&cfg, "http://127.0.0.1:7171/invoke"), None);
    }

    use super::*;

    #[test]
    fn a_goldfish_never_gets_hand_off_or_routine() {
        let g = goldfish_tools(&["echo".into(), "hand_off".into(), "routine".into(), "goldfish".into()]);
        assert_eq!(g, vec!["echo".to_owned()]);
    }

    #[tokio::test]
    async fn a_local_call_is_kept_until_its_result_is_stored_and_a_repeat_yields_the_same_result() {
        // the crash window: the file operation ran but its result could not be stored (the queue not up yet)
        let d = tempfile::tempdir().unwrap();
        let store = Arc::new(Store::open(&d.path().join("data"), false).unwrap());
        let mut cfg = Config::default();
        cfg.data_dir = d.path().join("data");
        cfg.workspace_dir = Some(d.path().join("ws"));
        cfg.workspace_min_free_gib = 0;
        let ws = crate::workspace::Workspace::from_cfg(&cfg).map(Arc::new);
        let up = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let seen: Arc<std::sync::Mutex<Vec<Event>>> = Default::default();
        let (u, sn) = (up.clone(), seen.clone());
        let disp = Dispatcher::new(store.clone(), cfg.clone(), ws, Box::new(move |ev| { sn.lock().unwrap().push(ev); if u.load(std::sync::atomic::Ordering::Relaxed) { Delivered::Stored } else { Delivered::Later } }));
        let inv = Invocation { call: "c-1".into(), thread: "agent".into(), endpoint: crate::workspace::ENDPOINT.into(),
                               body: invocation("agent", "c-1", Some("p1"), crate::workspace::WRITE, json!({"path": "my/n.txt", "text": "one", "if_match": "none"}), "x"),
                               attempts: 0, created_ms: 0, next_ms: 0 };
        let c = crate::store::Commit { thread: "agent", meta: Default::default(), messages: vec![], done: vec![], done_ids: vec![], replies: vec![], events: vec![], invocations: vec![inv.clone()], new_threads: vec![], run_done: None };
        store.commit(c).unwrap();
        assert!(!disp.run_local(inv.clone()).await, "not stored: kept");
        assert_eq!(store.invocations().unwrap().len(), 1, "the invocation stays for the next pass");
        assert_eq!(std::fs::read_to_string(d.path().join("ws/threads/agent/n.txt")).unwrap(), "one");
        up.store(true, std::sync::atomic::Ordering::Relaxed);
        assert!(disp.run_local(inv).await);
        assert!(store.invocations().unwrap().is_empty());
        let seen = seen.lock().unwrap();
        assert_eq!(seen.len(), 2);
        assert_eq!(seen[0].id, seen[1].id, "the same event id both times: the queue keeps one");
        let text = |e: &Event| match &e.kind { EventKind::ToolResult { text, .. } => text.clone(), _ => String::new() };
        assert!(text(&seen[0]).starts_with("Wrote") && text(&seen[1]).starts_with("Wrote"), "the repeat finds its own write done, not a conflict: {}", text(&seen[1]));
    }

    #[test]
    fn a_result_keeps_inline_images_only() {
        let body = json!({"type": "tool_result", "group_id": "thread-1", "id": "c1", "text": "look",
            "content": [{"type": "text", "text": "a frame"},
                        {"type": "image", "data": "AAA=", "mimeType": "image/jpeg"},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,BBB="}},
                        {"type": "image_url", "image_url": {"url": "https://elsewhere/x.png"}},
                        {"type": "image", "data": "CCC=", "mimeType": "text/html"}]});
        let ev = callback_event(&body).unwrap().unwrap();
        let EventKind::ToolResult { text, images, .. } = &ev.kind else { panic!("{ev:?}") };
        assert_eq!(images, &vec!["data:image/jpeg;base64,AAA=".to_owned(), "data:image/png;base64,BBB=".to_owned()]);
        assert!(text.starts_with("look\na frame"), "{text}");
        assert_eq!(text.matches("not inline data was left out").count(), 2, "{text}");
        // the same text with other images is another event, not a duplicate
        let mut other = body.clone();
        other["content"][1]["data"] = json!("ZZZ=");
        assert_ne!(callback_event(&other).unwrap().unwrap().id, ev.id);
    }

    #[test]
    fn optin_tools_reach_only_threads_that_name_them() {
        let m = |name: &str| json!({"endpoint": "http://s/invoke", "tools": [{"name": name}]});
        let t = Tools::from_manifests(&[("a".into(), m("open_tool"), false), ("b".into(), m("buzz_post"), true)]).unwrap();
        assert_eq!(t.defs.len(), 1);
        assert!(t.get("buzz_post").is_some(), "an opt-in tool is still dispatched by name");
        let names = |v: Vec<Value>| v.iter().map(|d| d["function"]["name"].as_str().unwrap().to_owned()).collect::<Vec<_>>();
        let o = &t.optin_defs;
        assert_eq!(names(scope_defs(t.defs.clone(), None, o)), ["open_tool"]);
        assert_eq!(names(scope_defs(t.defs.clone(), Some(&["buzz_post".to_owned()]), o)), ["buzz_post"]);
        assert_eq!(names(scope_defs(t.defs.clone(), Some(&["open_tool".to_owned(), "buzz_post".to_owned()]), o)), ["open_tool", "buzz_post"]);
    }

    #[test]
    fn past_four_images_are_named_not_sent() {
        let parts: Vec<Value> = (0..6).map(|i| json!({"type": "image", "data": format!("D{i}"), "mimeType": "image/png"})).collect();
        let ev = callback_event(&json!({"type": "tool_result", "group_id": "t", "id": "c", "content": parts})).unwrap().unwrap();
        let EventKind::ToolResult { text, images, .. } = &ev.kind else { panic!() };
        assert_eq!(images.len(), MAX_IMAGES);
        assert_eq!(text.matches("beyond the first 4").count(), 2);
    }
}
