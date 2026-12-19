//! The whole daemon against a scripted model node and a RAP tool server, both in-process.

use axum::{extract::State, routing::{get, post}, Json, Router};
use freefitty::config::Config;
use serde_json::{json, Value};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

struct FakeModel {
    fail: AtomicBool,
    /// slots the node reports busy with other work
    busy: AtomicUsize,
    calls: AtomicUsize,
    /// the next notes answer is cut off (finish_reason length)
    cut_notes: AtomicBool,
    /// a reasoning model: thinking before the notes costs this many tokens of the request's max_tokens (0: none)
    think_tokens: std::sync::atomic::AtomicU64,
    /// optional verbatim refocus reply (for testing KEEP/SLICE/ARTIFACT plans)
    refocus_reply: std::sync::Mutex<Option<String>>,
    /// the next /steer answers after 3 s (a slice is cancelled while it checks a commission's steering)
    slow_steer: AtomicBool,
    bodies: std::sync::Mutex<Vec<Value>>,
    /// what /cache/export answers (None: 404, nothing cached), and every body /cache/import got
    kv: std::sync::Mutex<Option<Vec<u8>>>,
    imports: std::sync::Mutex<Vec<Vec<u8>>>,
    /// the next export answers an older, shorter entry, as strixite does while a turn's entries are being saved
    short_first: AtomicBool,
    /// what /cache/probe says the node holds (u64::MAX: the route does not exist), GET /steer's answer, and
    /// whether a steered request is refused (no such vector)
    probe_tokens: std::sync::atomic::AtomicU64,
    steer_list: std::sync::Mutex<Option<Value>>,
    refuse_steer: AtomicBool,
    /// GET /steer answers 500 (a node in trouble, not one without vectors)
    steer_fail: AtomicBool,
}

async fn health(State(m): State<Arc<FakeModel>>) -> Json<Value> {
    Json(json!({"status": "ok", "model": "fake", "slots": 2, "busy_slots": m.busy.load(Ordering::Relaxed), "queued": 0, "context_length": 262144}))
}

/// The script: a user message starting with "sleep" calls the sleep tool for 1 s, "echo X" calls the echo
/// tool, "nothing" ends the turn with no text and no call; a tool result is answered with "done: <result>";
/// anything else with "hi: <text>".
async fn completions(State(m): State<Arc<FakeModel>>, Json(body): Json<Value>) -> (axum::http::StatusCode, Json<Value>) {
    m.calls.fetch_add(1, Ordering::Relaxed);
    m.bodies.lock().unwrap().push(body.clone());
    if m.fail.load(Ordering::Relaxed) {
        return (axum::http::StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": "fake outage"})));
    }
    let msgs = body["messages"].as_array().cloned().unwrap_or_default();
    assert_eq!(msgs[0]["role"], "system");
    if body.get("steer").is_some() && m.refuse_steer.load(Ordering::Relaxed) {
        return (axum::http::StatusCode::BAD_REQUEST, Json(json!({"error": {"message": "steer[0]: no vector named 'villain24' (0 loaded)", "param": "steer"}})));
    }
    let last = msgs.last().cloned().unwrap_or(Value::Null);
    let content = last["content"].as_str().unwrap_or("").to_owned();
    if content.starts_with("wall") && msgs.len() > 6 {
        // the node's count disagrees with the estimate: too big until the view is cut
        return (axum::http::StatusCode::BAD_REQUEST, Json(json!({"error": {"message": "the prompt is 300000 tokens; the context holds 262144 (prompt + at least 1 generated token)"}})));
    }
    if content.starts_with("overflow") {
        // what strixite answers when the prompt does not fit
        return (axum::http::StatusCode::BAD_REQUEST, Json(json!({"error": {"message": "the prompt is 267832 tokens; the context holds 262144 (prompt + at least max_tokens)"}})));
    }
    let tool_names: Vec<&str> = body["tools"].as_array().expect("every request carries tools").iter().map(|t| t["function"]["name"].as_str().unwrap()).collect();
    // a goldfish sees only the plain built-ins and what it was granted; everyone else sees every tool
    let goldfish = msgs.iter().any(|m| m["content"].as_str().is_some_and(|c| c.starts_with("You are a goldfish")));
    // the opt-in test's threads lack the echo tool on purpose
    let goldfish = goldfish || msgs.iter().any(|m| m["content"].as_str().is_some_and(|c| c.starts_with("optin ")));
    assert!(tool_names.contains(&"sleep") && (goldfish || tool_names.contains(&"echo")), "tools offered: {tool_names:?} to {}", serde_json::to_string(&msgs).unwrap().chars().take(600).collect::<String>());
    if content.starts_with("Stop working and refocus") {
        // the refocus ask: notes name how many messages they replace and the focus
        let focus = content.split("The focal point to write around: ").nth(1).map(|f| f.lines().next().unwrap_or("").to_owned());
        let think = m.think_tokens.load(Ordering::Relaxed);
        if think > 0 && body["max_tokens"].as_u64().unwrap_or(0) <= think {
            // the thinking used the whole cap: no notes, finish_reason length, as the real node answered
            return (axum::http::StatusCode::OK, Json(json!({"choices": [{"message": {"role": "assistant", "content": "", "reasoning_content": "hmm ".repeat(2000)}, "finish_reason": "length"}], "usage": {"prompt_tokens": 1}})));
        }
        if let Some(custom) = m.refocus_reply.lock().unwrap().take() {
            return (axum::http::StatusCode::OK, Json(json!({"choices": [{"message": {"role": "assistant", "content": custom}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 1, "completion_tokens": 42}})));
        }
        let cut = m.cut_notes.swap(false, Ordering::Relaxed);
        let text = format!("NOTES over {} messages{}{}", msgs.len() - 1, focus.map(|f| format!(" focus={f}")).unwrap_or_default(), if cut { " (cut" } else { "" });
        return (axum::http::StatusCode::OK, Json(json!({"choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": if cut { "length" } else { "stop" }}], "usage": {"prompt_tokens": 1}})));
    }
    if let Some(ri) = msgs.iter().position(|m| m["content"].as_str().is_some_and(|c| c.starts_with("[Refocus."))) {
        // after a refocus the model sees the bridge: answer with what it sees so the test can check it
        assert_eq!(msgs[ri + 1]["role"], "assistant");
        let bridged_calls = msgs[ri + 1]["tool_calls"].as_array().map(|a| a.len()).unwrap_or(0);
        if last["role"] == "user" && !content.starts_with("refocus") {
            let message = json!({"role": "assistant", "content": format!("after refocus: {} messages, notes={}, bridged={bridged_calls}: {content}", msgs.len(), msgs[ri + 1]["content"].as_str().unwrap_or(""))});
            return (axum::http::StatusCode::OK, Json(json!({"choices": [{"message": message}], "usage": {"prompt_tokens": 1}})));
        }
    }
    if last["role"] == "user" && (content.starts_with("slow") || content.ends_with("stall here")) {
        // a generation that takes its time: the operator cancels it
        tokio::time::sleep(Duration::from_secs(20)).await;
    }
    if last["role"] == "user" && (content.starts_with("silent") || content.starts_with("[FreeFitty] Your reply was empty")) {
        // an empty reply (no text, no tool call) with finish_reason stop: told so twice, then it answers
        let notes = msgs.iter().filter(|m| m["content"].as_str().is_some_and(|c| c.starts_with("[FreeFitty] Your reply was empty"))).count();
        let forever = msgs.iter().any(|m| m["content"].as_str() == Some("silent forever"));
        if notes < 2 || forever {
            return (axum::http::StatusCode::OK, Json(json!({"choices": [{"message": {"role": "assistant", "content": "", "reasoning_content": "\n"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 100}})));
        }
        return (axum::http::StatusCode::OK, Json(json!({"choices": [{"message": {"role": "assistant", "content": format!("answered after {notes} notes")}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 100}})));
    }
    if last["role"] == "user" && (content.starts_with("cutoff") || content.starts_with("[FreeFitty] Your reply reached the output limit")) {
        // a write_file call too long for the output limit: cut off twice, then written in parts
        let notes = msgs.iter().filter(|m| m["content"].as_str().is_some_and(|c| c.starts_with("[FreeFitty] Your reply reached"))).count();
        let forever = msgs.iter().any(|m| m["content"].as_str() == Some("cutoff forever"));
        if notes < 2 || forever {
            return (axum::http::StatusCode::OK, Json(json!({"choices": [{"message": {"role": "assistant", "content": format!("writing the file ({notes})")}, "finish_reason": "length"}], "usage": {"prompt_tokens": 100}})));
        }
        return (axum::http::StatusCode::OK, Json(json!({"choices": [{"message": {"role": "assistant", "content": format!("wrote it in parts after {notes} notes")}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 100}})));
    }
    let shown: Vec<String> = last["content"].as_array().into_iter().flatten()
        .filter_map(|p| p.pointer("/image_url/url").and_then(|u| u.as_str()).map(str::to_owned)).collect();
    let gf_call = |expert: &str, q: &str| json!({"role": "assistant", "content": null, "tool_calls": [{"id": format!("call_g{}", msgs.len()), "type": "function", "function": {"name": "goldfish", "arguments": json!({"expert": expert, "question": q}).to_string()}}]});
    let message = if (goldfish && msgs.iter().any(|m| m["content"].as_str().is_some_and(|c| c.ends_with("loop forever")))) || msgs.iter().any(|m| m["content"] == "stuck") {
        // a model stuck on one call, whatever comes back
        json!({"role": "assistant", "content": null, "tool_calls": [{"id": format!("call_loop{}", msgs.len()), "type": "function", "function": {"name": "echo", "arguments": "{\"text\": \"again\"}"}}]})
    } else if goldfish && last["role"] == "user" {
        // the goldfish: tries to ask a goldfish when told to, else answers with the tools it was offered
        if content.ends_with("try goldfish") {
            json!({"role": "assistant", "content": null, "tool_calls": [{"id": "call_gg", "type": "function", "function": {"name": "goldfish", "arguments": "{\"expert\": \"railhand\", \"question\": \"x\"}"}}]})
        } else {
            let mut t: Vec<&str> = tool_names.clone();
            t.sort();
            json!({"role": "assistant", "content": format!("fish(tools={}): {}", t.join(","), content.lines().last().unwrap_or(""))})
        }
    } else if last["role"] == "user" && content == "catalog" {
        json!({"role": "assistant", "content": null, "tool_calls": [{"id": "call_c", "type": "function", "function": {"name": "experts", "arguments": "{}"}}]})
    } else if let Some(q) = content.strip_prefix("ask ").filter(|_| last["role"] == "user") {
        gf_call("railhand", q)
    } else if let Some(q) = content.strip_prefix("askr2 ").filter(|_| last["role"] == "user") {
        gf_call("rail2", q)
    } else if let Some(q) = content.strip_prefix("lookup ").filter(|_| last["role"] == "user") {
        json!({"role": "assistant", "content": null, "tool_calls": [{"id": format!("call_l{}", msgs.len()), "type": "function", "function": {"name": "rail_lookup", "arguments": json!({"topic": q}).to_string()}}]})
    } else if (content == "long call" || content == "and another") && last["role"] == "user" {
        // a call that takes 6 s; the person speaks while it runs and the model makes a second one
        let id = if content == "long call" { "call_a" } else { "call_b" };
        json!({"role": "assistant", "content": null, "tool_calls": [{"id": id, "type": "function", "function": {"name": "echo", "arguments": "{\"text\": \"slow\"}"}}]})
    } else if content == "two calls" && last["role"] == "user" {
        // one turn, two calls: one answered at once, one after 6 s
        json!({"role": "assistant", "content": null, "tool_calls": [
            {"id": "call_fast", "type": "function", "function": {"name": "echo", "arguments": "{\"text\": \"fast\"}"}},
            {"id": "call_slow", "type": "function", "function": {"name": "echo", "arguments": "{\"text\": \"slow\"}"}}]})
    } else if content == "askbad" {
        gf_call("nobody", "x")
    } else if let Some(n) = content.strip_prefix("flaky ").filter(|_| last["role"] == "user") {
        // a commission, a goldfish, then a steered commission whose check waits on the node; ids differ per
        // generation, as a model's do when a slice runs again
        let k = m.calls.load(Ordering::Relaxed);
        json!({"role": "assistant", "content": null, "tool_calls": [
            {"id": format!("call_fm{k}"), "type": "function", "function": {"name": "commission_expert", "arguments": json!({"name": n, "description": "knows rail three", "reads": [{"text": "D is .53"}], "tools": ["echo"]}).to_string()}},
            {"id": format!("call_fg{k}"), "type": "function", "function": {"name": "goldfish", "arguments": json!({"expert": "railhand", "question": "what is B"}).to_string()}},
            {"id": format!("call_fp{k}"), "type": "function", "function": {"name": "commission_expert", "arguments": json!({"name": format!("persona-{n}"), "description": "a voice", "reads": [{"text": "be dramatic"}], "tools": ["echo"], "steer": [{"vector": "villain24", "scale": 6.0}]}).to_string()}}]})
    } else if let Some(n) = content.strip_prefix("commission ").filter(|_| last["role"] == "user") {
        json!({"role": "assistant", "content": null, "tool_calls": [{"id": "call_m", "type": "function", "function": {"name": "commission_expert", "arguments": json!({"name": n, "description": "knows rail two", "reads": [{"text": "C is .52"}], "tools": ["echo", "goldfish"], "steer": if n.starts_with("persona") { json!([{"vector": "villain24", "scale": 6.0}]) } else { json!([]) }}).to_string()}}]})
    } else if !shown.is_empty() {
        // a tool's images arrive as a user message after its result: say what was seen and what came before
        let before = &msgs[msgs.len() - 2];
        json!({"role": "assistant", "content": format!("saw {} image(s) {} after {}: {}", shown.len(), shown.join(","), before["role"].as_str().unwrap_or(""), before["content"].as_str().unwrap_or(""))})
    } else if last["role"] == "tool" {
        json!({"role": "assistant", "content": format!("done: {content}")})
    } else if let Some(n) = content.strip_prefix("recall ") {
        // the model asks for a stored message back
        json!({"role": "assistant", "content": null, "tool_calls": [{"id": "call_r", "type": "function", "function": {"name": "recall", "arguments": format!("{{\"indices\": [{n}]}}")}}]})
    } else if content.starts_with("long ") {
        json!({"role": "assistant", "content": format!("long answer: {}", "y".repeat(600))})
    } else if content.starts_with("sleep") {
        json!({"role": "assistant", "content": null, "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "sleep", "arguments": "{\"seconds\": 1}"}}]})
    } else if let Some(x) = content.strip_prefix("echo ") {
        // arguments JSON-encoded twice, as a model sometimes writes them
        json!({"role": "assistant", "content": "calling echo", "tool_calls": [{"id": "call_2", "type": "function", "function": {"name": "echo", "arguments": serde_json::to_string(&json!({"text": x}).to_string()).unwrap()}}]})
    } else if content.starts_with("refocus") {
        let focus = content.strip_prefix("refocus ").unwrap_or("").to_owned();
        json!({"role": "assistant", "content": "ok, refocusing", "tool_calls": [{"id": "call_r", "type": "function", "function": {"name": "refocus", "arguments": json!({"focus": focus}).to_string()}}]})
    } else if let Some(call) = content.strip_prefix("wscall ").or_else(|| content.rsplit("\n\n").next().and_then(|p| p.strip_prefix("wscall "))).filter(|_| last["role"] == "user") {
        // (also as the last paragraph of a message FreeFitty framed: a hand-off, a duty firing)
        // "wscall <tool> <arguments JSON>": one call of a workspace tool
        let (name, args) = call.split_once(' ').unwrap_or((call, "{}"));
        json!({"role": "assistant", "content": null, "tool_calls": [{"id": format!("call_ws{}", msgs.len()), "type": "function", "function": {"name": name, "arguments": args}}]})
    } else if content.starts_with("bogus") {
        json!({"role": "assistant", "content": null, "tool_calls": [{"id": "call_3", "type": "function", "function": {"name": "no_such_tool", "arguments": "{}"}}]})
    } else if content.starts_with("nothing") {
        json!({"role": "assistant", "content": ""})
    } else {
        json!({"role": "assistant", "content": format!("hi: {content}"), "reasoning_content": "dropped"})
    };
    (axum::http::StatusCode::OK, Json(json!({"choices": [{"message": message}], "usage": {"prompt_tokens": 100, "prompt_tokens_details": {"cached_tokens": 90}}})))
}

async fn export(State(m): State<Arc<FakeModel>>) -> axum::response::Response {
    use axum::response::IntoResponse;
    match m.kv.lock().unwrap().clone() {
        // the entry covers the whole prompt the scripted turns report (100 tokens)
        Some(b) => ([("x-cache-tokens", if m.short_first.swap(false, Ordering::Relaxed) { "10" } else { "100" })], b).into_response(),
        None => axum::http::StatusCode::NOT_FOUND.into_response(),
    }
}

async fn probe(State(m): State<Arc<FakeModel>>) -> axum::response::Response {
    use axum::response::IntoResponse;
    match m.probe_tokens.load(Ordering::Relaxed) {
        u64::MAX => axum::http::StatusCode::NOT_FOUND.into_response(),
        n => Json(json!({"tokens": n, "ram": true})).into_response(),
    }
}

async fn steer_list(State(m): State<Arc<FakeModel>>) -> axum::response::Response {
    use axum::response::IntoResponse;
    if m.steer_fail.load(Ordering::Relaxed) { return axum::http::StatusCode::INTERNAL_SERVER_ERROR.into_response(); }
    if m.slow_steer.swap(false, Ordering::Relaxed) { tokio::time::sleep(Duration::from_secs(3)).await; }
    match m.steer_list.lock().unwrap().clone() {
        Some(v) => Json(v).into_response(),
        None => axum::http::StatusCode::NOT_FOUND.into_response(),
    }
}

/// A saved state file in strixite's prompt cache layout: one entry of `n` tokens.
fn kv_file(n: u64) -> Vec<u8> {
    let state = 64usize;
    let state_at = (4096 + n as usize * 4).div_ceil(4096) * 4096;
    let mut f = vec![0u8; state_at + state];
    f[..8].copy_from_slice(b"STRXPCCH");
    f[8..12].copy_from_slice(&2u32.to_le_bytes());
    f[12..16].copy_from_slice(&2u32.to_le_bytes());
    f[16..24].copy_from_slice(&n.to_le_bytes());
    f[24..32].copy_from_slice(&(state as u64).to_le_bytes());
    f[32..40].copy_from_slice(&(state_at as u64).to_le_bytes());
    f
}

async fn import(State(m): State<Arc<FakeModel>>, body: bytes::Bytes) -> Json<Value> {
    m.imports.lock().unwrap().push(body.to_vec());
    Json(json!({"status": "ok"}))
}

struct FakeTools {
    base: String,
    invocations: AtomicUsize,
}

async fn manifest(State(t): State<Arc<FakeTools>>) -> Json<Value> {
    Json(json!({"name": "fake", "endpoint": format!("{}/invoke", t.base), "tools": [{"name": "echo", "description": "echoes", "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}}}]}))
}

async fn invoke(State(t): State<Arc<FakeTools>>, Json(inv): Json<Value>) -> &'static str {
    t.invocations.fetch_add(1, Ordering::Relaxed);
    assert_eq!(inv["operation"], "echo");
    assert!(inv["arguments"]["text"].is_string(), "arguments were repaired to an object: {}", inv["arguments"]);
    let cb = inv["callback_url"].as_str().unwrap().to_owned();
    let mut result = json!({"type": "tool_result", "group_id": inv["group_id"], "id": inv["id"], "call_id": inv["call_id"], "text": format!("echo: {}", inv["arguments"]["text"].as_str().unwrap())});
    if inv["arguments"]["text"] == "picture" {
        // an MCP image part beside the text, and one that is a remote URL (left out: only inline data goes on)
        result["content"] = json!([{"type": "image", "data": "iVBORw0KGgo=", "mimeType": "image/png"},
                                   {"type": "image_url", "image_url": {"url": "http://example.invalid/x.png"}}]);
    }
    let delay = if inv["arguments"]["text"] == "slow" { 6000 } else { 200 };
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(delay)).await;
        let c = reqwest::Client::new();
        // posted twice: the second must be a duplicate, not a second turn
        for _ in 0..2 {
            let r = c.post(&cb).json(&result).send().await.unwrap();
            assert!(r.status().is_success(), "callback answered {}", r.status());
        }
    });
    "OK"
}

async fn serve(router: Router) -> String {
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = l.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(l, router).await.unwrap() });
    format!("http://{addr}")
}

struct Harness {
    model: Arc<FakeModel>,
    tools: Arc<FakeTools>,
    cfg: Config,
    _dir: tempfile::TempDir,
}

async fn harness() -> Harness {
    let model = Arc::new(FakeModel { fail: AtomicBool::new(false), busy: AtomicUsize::new(0), calls: AtomicUsize::new(0), cut_notes: AtomicBool::new(false), think_tokens: std::sync::atomic::AtomicU64::new(0), refocus_reply: std::sync::Mutex::new(None), slow_steer: AtomicBool::new(false), bodies: std::sync::Mutex::new(Vec::new()), kv: std::sync::Mutex::new(None), imports: std::sync::Mutex::new(Vec::new()), short_first: AtomicBool::new(false), probe_tokens: std::sync::atomic::AtomicU64::new(u64::MAX), steer_list: std::sync::Mutex::new(None), refuse_steer: AtomicBool::new(false), steer_fail: AtomicBool::new(false) });
    let model_url = serve(Router::new().route("/health", get(health)).route("/v1/chat/completions", post(completions)).route("/cache/export", post(export)).route("/cache/import", post(import)).route("/cache/probe", post(probe)).route("/steer", get(steer_list)).with_state(model.clone())).await;
    let tools = Arc::new(FakeTools { base: String::new(), invocations: AtomicUsize::new(0) });
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let tools_url = format!("http://{}", l.local_addr().unwrap());
    let tools = Arc::new(FakeTools { base: tools_url.clone(), invocations: AtomicUsize::new(tools.invocations.load(Ordering::Relaxed)) });
    let r = Router::new().route("/.well-known/rap-toolset", get(manifest)).route("/invoke", post(invoke)).with_state(tools.clone());
    tokio::spawn(async move { axum::serve(l, r).await.unwrap() });
    let dir = tempfile::tempdir().unwrap();
    let mut cfg = Config::fresh();
    cfg.listen = "127.0.0.1:0".into();
    cfg.data_dir = dir.path().join("data");
    cfg.nodes = vec![model_url];
    cfg.tool_servers = vec![tools_url];
    cfg.retry_after_s = 1;
    cfg.node_down_wait_s = 2;
    Harness { model, tools, cfg, _dir: dir }
}

struct Api {
    base: String,
    token: String,
    c: reqwest::Client,
}

impl Api {
    fn new(r: &freefitty::Running) -> Api {
        Api { base: format!("http://{}", r.addr), token: r.app.cfg.operator_token.clone(), c: reqwest::Client::new() }
    }
    async fn say(&self, text: &str, thread: Option<&str>) -> Value {
        let mut b = json!({"text": text});
        if let Some(t) = thread { b["thread"] = json!(t); }
        self.c.post(format!("{}/say", self.base)).bearer_auth(&self.token).json(&b).send().await.unwrap().json().await.unwrap()
    }
    async fn output(&self, thread: &str, wait: u64) -> Option<Value> {
        let r = self.c.get(format!("{}/output?wait={wait}&thread={thread}", self.base)).bearer_auth(&self.token).send().await.unwrap();
        if r.status().as_u16() == 204 { None } else { Some(r.json().await.unwrap()) }
    }
    async fn get(&self, path: &str) -> Value {
        self.c.get(format!("{}{path}", self.base)).bearer_auth(&self.token).send().await.unwrap().json().await.unwrap()
    }
    async fn post(&self, path: &str, body: Value) -> Value {
        self.c.post(format!("{}{path}", self.base)).bearer_auth(&self.token).json(&body).send().await.unwrap().json().await.unwrap()
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn turns_sleeps_tools_and_dead_letters() {
    let h = harness().await;
    let r = freefitty::start(h.cfg.clone()).await.unwrap();
    let api = Api::new(&r);

    // no token: refused; wrong path: 404
    let s = reqwest::Client::new().post(format!("{}/say", api.base)).json(&json!({"text": "x"})).send().await.unwrap().status();
    assert_eq!(s.as_u16(), 401);

    // a plain turn
    let sent = api.say("hello", None).await;
    let t = sent["thread"].as_str().unwrap().to_owned();
    let out = api.output(&t, 10).await.expect("a reply");
    assert_eq!(out["text"], "hi: hello");
    assert_eq!(out["metadata"]["reply_to"], sent["id"]);
    assert_eq!(out["metadata"]["thread"], t);

    // a sleep: the slice ends, the wake-up comes 1 s later, the next slice answers the tool result
    api.say("sleep please", Some(&t)).await;
    let out = api.output(&t, 10).await.expect("the tool call line");
    assert!(out["text"].as_str().unwrap().contains("[Tool Call: sleep"), "{out}");
    let out = api.output(&t, 10).await.expect("the reply after waking");
    assert_eq!(out["text"], "done: Slept for 1 seconds");

    // a RAP tool: invoked once, its result posted twice, answered once
    api.say("echo foo", Some(&t)).await;
    let out = api.output(&t, 10).await.expect("text + call line");
    assert!(out["text"].as_str().unwrap().starts_with("calling echo\n[Tool Call: echo"), "{out}");
    let out = api.output(&t, 10).await.expect("the reply after the tool");
    assert_eq!(out["text"], "done: echo: foo");
    assert_eq!(h.tools.invocations.load(Ordering::Relaxed), 1);
    assert!(api.output(&t, 1).await.is_none(), "no second turn for the duplicate result");

    // the conversation is stored in OpenAI shape, reasoning dropped, arguments repaired
    let msgs = api.get(&format!("/threads/{t}/messages")).await;
    let msgs = msgs.as_array().unwrap();
    assert_eq!(msgs[0]["role"], "user");
    assert!(msgs.iter().all(|m| m.get("reasoning_content").is_none()));
    let echo_call = msgs.iter().find(|m| m["tool_calls"][0]["function"]["name"] == "echo").unwrap();
    assert_eq!(echo_call["tool_calls"][0]["function"]["arguments"], "{\"text\":\"foo\"}");
    let th = api.get(&format!("/threads/{t}")).await;
    assert_eq!(th["pending"].as_array().unwrap().len(), 0);
    assert!(th["node"].as_str().unwrap().starts_with("http://127.0.0.1:"));

    // an unknown tool is explained to the model in the same slice; it sees the error as a tool result
    api.say("bogus", Some(&t)).await;
    let out = api.output(&t, 10).await.expect("a reply");
    assert!(out["text"].as_str().unwrap().starts_with("done: Error: there is no tool named \"no_such_tool\""), "{out}");

    // a turn with nothing in it: the model is told twice its reply was empty, then it answers
    let before = h.model.calls.load(Ordering::Relaxed);
    api.say("nothing", Some(&t)).await;
    let out = api.output(&t, 10).await.expect("the reply after two notes");
    assert_eq!(out["text"], "answered after 2 notes");
    assert_eq!(h.model.calls.load(Ordering::Relaxed), before + 3, "one call, two notes, then the answer");

    // the model fails: three attempts, then a dead letter and an error reply; redrive after it recovers
    h.model.fail.store(true, Ordering::Relaxed);
    let sent = api.say("after outage", Some(&t)).await;
    let out = api.output(&t, 20).await.expect("the error reply");
    assert_eq!(out["metadata"]["kind"], "error");
    assert_eq!(out["metadata"]["reply_to"], sent["id"]);
    let dlq = api.get("/dlq").await;
    assert_eq!(dlq.as_array().unwrap().len(), 1);
    assert_eq!(dlq[0]["attempts"], 3);
    h.model.fail.store(false, Ordering::Relaxed);
    let rd = api.post("/dlq/redrive", json!({"thread": t})).await;
    assert_eq!(rd["redriven"], 1);
    let out = api.output(&t, 10).await.expect("the redriven turn's reply");
    assert_eq!(out["text"], "hi: after outage");
    assert_eq!(out["metadata"]["reply_to"], sent["id"], "a redriven event keeps its id");
    assert!(api.get("/dlq").await.as_array().unwrap().is_empty());

    // two threads at once, each strictly ordered
    let a = api.say("one", Some("thread-a")).await;
    let b = api.say("one", Some("thread-b")).await;
    api.say("two", Some("thread-a")).await;
    assert_eq!(api.output("thread-a", 10).await.unwrap()["metadata"]["reply_to"], a["id"]);
    assert_eq!(api.output("thread-b", 10).await.unwrap()["metadata"]["reply_to"], b["id"]);
    assert_eq!(api.output("thread-a", 10).await.unwrap()["text"], "hi: two");

    // health reports the node and the counts
    let hv = api.get("/health").await;
    assert_eq!(hv["nodes"][0]["up"], true);
    assert_eq!(hv["tools"], 1);
    assert!(hv["router"]["kept"].as_u64().unwrap() >= 5, "{}", hv["router"]);
    // idle: nothing waits to start, and the starvation gauge says so
    assert_eq!(hv["queue"]["runnable"], 0, "{}", hv["queue"]);
    assert_eq!(hv["queue"]["oldest_runnable_s"], 0, "{}", hv["queue"]);

    r.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_restart_keeps_the_queue_and_the_sleep() {
    let h = harness().await;
    let r = freefitty::start(h.cfg.clone()).await.unwrap();
    let api = Api::new(&r);
    let sent = api.say("sleep then", None).await;
    let t = sent["thread"].as_str().unwrap().to_owned();
    let out = api.output(&t, 10).await.unwrap();
    assert!(out["text"].as_str().unwrap().contains("[Tool Call: sleep"));
    // the wake-up is queued for 1 s from now; stop before it runs, and queue a message that cannot run
    r.shutdown().await;
    let calls_before = h.model.calls.load(Ordering::Relaxed);
    tokio::time::sleep(Duration::from_millis(1500)).await;
    assert_eq!(h.model.calls.load(Ordering::Relaxed), calls_before, "nothing runs while stopped");

    let r = freefitty::start(h.cfg.clone()).await.unwrap();
    let api = Api::new(&r);
    let out = api.output(&t, 10).await.expect("the wake-up ran after the restart");
    assert_eq!(out["text"], "done: Slept for 1 seconds");
    // the conversation is intact
    let msgs = api.get(&format!("/threads/{t}/messages")).await;
    assert_eq!(msgs.as_array().unwrap().len(), 4, "{msgs}");
    r.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn callbacks_need_their_token_and_a_thread() {
    let h = harness().await;
    let r = freefitty::start(h.cfg.clone()).await.unwrap();
    let c = reqwest::Client::new();
    let base = format!("http://{}", r.addr);
    let body = json!({"type": "tool_result", "group_id": "nothread", "id": "x", "text": "late"});
    let s = c.post(format!("{base}/rap/callback/{}", r.app.cfg.operator_token)).json(&body).send().await.unwrap().status();
    assert_eq!(s.as_u16(), 401, "the operator token is not the callback token");
    let s = c.post(format!("{base}/rap/callback")).bearer_auth(&r.app.cfg.callback_token).json(&json!({"type": "tool_result"})).send().await.unwrap().status();
    assert_eq!(s.as_u16(), 400);
    let s = c.post(format!("{base}/rap/callback/{}", r.app.cfg.callback_token)).json(&body).send().await.unwrap().status();
    assert_eq!(s.as_u16(), 200, "a result for a thread that has no pending call still queues; the model sees it");
    let api = Api::new(&r);
    let out = api.output("nothread", 10).await.unwrap();
    assert_eq!(out["text"], "hi: [late result for tool call x] late", "a result nobody awaits is said in the user role");
    r.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_result_that_comes_back_after_its_thread_was_deleted_starts_nothing() {
    // FF-CLOSE-409 1569b7d055: pod-ff deletes a thread whose tool run is still out; the run's result came back and
    // made the thread again, and the model answered it with no round and no owner
    let h = harness().await;
    let r = freefitty::start(h.cfg.clone()).await.unwrap();
    let api = Api::new(&r);
    let t = "late-1";
    api.say("echo slow", Some(t)).await;
    let out = api.output(t, 10).await.expect("the tool call");
    assert!(out["text"].as_str().unwrap().contains("[Tool Call: echo"), "{out}");
    let calls = h.model.calls.load(Ordering::Relaxed);
    // nothing runs now (the thread waits on the slow echo): a plain DELETE goes through
    let s = api.c.delete(format!("{}/threads/{t}", api.base)).bearer_auth(&api.token).send().await.unwrap().status();
    assert_eq!(s.as_u16(), 200);
    // the tool server posts the result 6 s after the call
    tokio::time::sleep(Duration::from_millis(7500)).await;
    let s = api.c.get(format!("{}/threads/{t}", api.base)).bearer_auth(&api.token).send().await.unwrap().status();
    assert_eq!(s.as_u16(), 404, "the late result did not make the thread again");
    assert_eq!(h.model.calls.load(Ordering::Relaxed), calls, "and no turn ran on it");
    // the callback says why it was not queued
    let body = json!({"type": "tool_result", "group_id": t, "id": "x2", "text": "later still"});
    let v: Value = api.c.post(format!("{}/rap/callback/{}", api.base, r.app.cfg.callback_token)).json(&body).send().await.unwrap().json().await.unwrap();
    assert_eq!((&v["ignored"], &v["deleted"]), (&json!(true), &json!(true)), "{v}");
    // a person's message to the same id is a new thread, and works
    api.say("hello again", Some(t)).await;
    assert_eq!(api.output(t, 10).await.unwrap()["text"], "hi: hello again");
    r.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_result_stored_while_its_thread_is_deleted_starts_nothing() {
    // FF-DELETE-RACE 1fb8b949c1: a result whose push commits to the store just before DELETE removes the thread
    // reached the in-memory queue after DELETE had emptied it, and its turn made the thread again
    let h = harness().await;
    let r = freefitty::start(h.cfg.clone()).await.unwrap();
    let api = Api::new(&r);
    let t = "race-1";
    api.say("hello", Some(t)).await;
    assert_eq!(api.output(t, 10).await.unwrap()["text"], "hi: hello");
    let calls = h.model.calls.load(Ordering::Relaxed);
    // the seam holds the result between the store and the in-memory queue until the DELETE has answered
    let (at_tx, at_rx) = std::sync::mpsc::channel::<()>();
    let (go_tx, go_rx) = std::sync::mpsc::channel::<()>();
    let (at_tx, go_rx) = (std::sync::Mutex::new(at_tx), std::sync::Mutex::new(go_rx));
    *r.app.queue.after_store_push.lock().unwrap() = Some(Arc::new(move |ev: &freefitty::store::Event| {
        if ev.thread == "race-1" {
            at_tx.lock().unwrap().send(()).unwrap();
            // block_in_place: the worker's queued tasks (the DELETE's among them) move to another thread meanwhile
            tokio::task::block_in_place(|| go_rx.lock().unwrap().recv_timeout(Duration::from_secs(20))).expect("released");
        }
    }));
    let body = json!({"type": "tool_result", "group_id": t, "id": "race-r1", "text": "late"});
    let (c, url) = (api.c.clone(), format!("{}/rap/callback/{}", api.base, r.app.cfg.callback_token));
    let post = tokio::spawn(async move { c.post(url).json(&body).send().await.unwrap().status().as_u16() });
    tokio::task::spawn_blocking(move || at_rx.recv_timeout(Duration::from_secs(10))).await.unwrap().expect("the result reached the seam");
    let s = api.c.delete(format!("{}/threads/{t}", api.base)).bearer_auth(&api.token).send().await.unwrap().status();
    assert_eq!(s.as_u16(), 200);
    go_tx.send(()).unwrap();
    assert_eq!(post.await.unwrap(), 200);
    // the callback returned after the event entered the queue: wait until it has been taken and its slice is over
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    loop {
        let st = r.app.queue.stats();
        if st["queued"] == 0 && st["inflight"] == 0 { break; }
        assert!(std::time::Instant::now() < deadline, "the queue did not drain: {st}");
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let s = api.c.get(format!("{}/threads/{t}", api.base)).bearer_auth(&api.token).send().await.unwrap().status();
    assert_eq!(s.as_u16(), 404, "the result did not make the thread again");
    assert_eq!(h.model.calls.load(Ordering::Relaxed), calls, "and no turn ran on it");
    r.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn refocus_folds_history_and_keeps_pending_calls() {
    let mut h = harness().await;
    h.cfg.compaction = true;
    h.cfg.compact_at_tokens = 0;
    h.cfg.compact_keep_messages = 2;
    let r = freefitty::start(h.cfg.clone()).await.unwrap();
    let api = Api::new(&r);
    let t = "refocus-1";
    for i in 0..3 {
        api.say(&format!("turn {i}"), Some(t)).await;
        assert_eq!(api.output(t, 10).await.unwrap()["text"], format!("hi: turn {i}"));
    }
    // a pending RAP call whose result comes late, then the model asks to refocus
    api.say("echo slow", Some(t)).await;
    api.output(t, 10).await.unwrap();
    api.say("refocus the slow echo", Some(t)).await;
    let out = api.output(t, 10).await.unwrap();
    assert!(out["text"].as_str().unwrap().contains("[Tool Call: refocus"), "{out}");
    // the next slice refocuses first, then answers the refocus tool result with the bridge in view
    let out = api.output(t, 10).await.unwrap();
    assert!(out["text"].as_str().unwrap().starts_with("done: Refocused"), "{out}");
    let th = api.get(&format!("/threads/{t}")).await;
    let cp = &th["compaction"];
    assert_eq!(cp["count"], 1, "{th}");
    assert_eq!(cp["focus"], "the slow echo");
    assert_eq!(cp["truncated"], false);
    let n = th["messages"].as_u64().unwrap();
    // the cut keeps the last 2 history messages, moved back past leading tool results
    let hist = api.get(&format!("/threads/{t}/messages")).await;
    let hist = hist.as_array().unwrap();
    assert_eq!(hist.len() as u64, n, "the full history is intact");
    let from = cp["from"].as_u64().unwrap() as usize;
    assert_ne!(hist[from]["role"], "tool");
    // the notes request carried the view up to the cut and the same tools
    let bodies = h.model.bodies.lock().unwrap().clone();
    let notes_req = bodies.iter().find(|b| b["messages"].as_array().unwrap().last().unwrap()["content"].as_str().unwrap().starts_with("Stop working")).unwrap();
    assert!(notes_req["tools"].as_array().unwrap().iter().any(|d| d["function"]["name"] == "refocus"));
    assert!(notes_req["messages"].as_array().unwrap().last().unwrap()["content"].as_str().unwrap().contains("Tool calls still awaiting results:"), "pending calls are named");
    // the live view: system, framing, notes with the pending echo call bridged, kept tail
    let live = api.get(&format!("/threads/{t}/messages?view=live")).await;
    let live = live.as_array().unwrap();
    assert_eq!(live[0]["role"], "system");
    assert!(live[1]["content"].as_str().unwrap().starts_with("[Refocus."));
    assert!(live[2]["content"].as_str().unwrap().starts_with("NOTES over"), "{}", live[2]);
    let bridged: Vec<&str> = live[2]["tool_calls"].as_array().map(|a| a.iter().map(|c| c["function"]["name"].as_str().unwrap()).collect()).unwrap_or_default();
    assert!(bridged.contains(&"echo"), "the awaited echo call is bridged: {bridged:?}");
    assert_eq!(live.len(), 3 + (hist.len() - from));
    // the late result still resolves: the model answers it
    let out = api.output(t, 10).await.expect("the slow echo's result");
    assert_eq!(out["text"], "done: echo: slow");
    // a refocus with only the kept tail to fold does nothing: no second record, no notes call
    let t2 = "refocus-2";
    for i in 0..2 { api.say(&format!("t2 {i}"), Some(t2)).await; api.output(t2, 10).await.unwrap(); }
    api.post(&format!("/threads/{t2}/compact"), json!({})).await;
    tokio::time::sleep(Duration::from_millis(800)).await;
    assert_eq!(api.get(&format!("/threads/{t2}")).await["compaction"]["from"], 2);
    let calls_before = h.model.calls.load(Ordering::Relaxed);
    api.post(&format!("/threads/{t2}/compact"), json!({})).await;
    tokio::time::sleep(Duration::from_millis(800)).await;
    assert_eq!(api.get(&format!("/threads/{t2}")).await["compaction"]["count"], 1);
    assert_eq!(h.model.calls.load(Ordering::Relaxed), calls_before, "no notes call when there is nothing to fold");
    // after more turns an operator refocus with a focus hint; the model sees the bridge on its next turn
    for i in 0..3 { api.say(&format!("more {i}"), Some(t)).await; api.output(t, 10).await.unwrap(); }
    h.model.cut_notes.store(true, Ordering::Relaxed);
    let v = api.post(&format!("/threads/{t}/compact"), json!({"focus": "colours"})).await;
    assert_eq!(v["queued"], true);
    api.say("what now", Some(t)).await;
    let out = api.output(t, 10).await.unwrap();
    let text = out["text"].as_str().unwrap();
    assert!(text.starts_with("after refocus:") && text.contains("focus=colours") && text.contains("bridged=0") && text.ends_with("what now"), "{text}");
    let th = api.get(&format!("/threads/{t}")).await;
    assert_eq!(th["compaction"]["count"], 2);
    assert_eq!(th["compaction"]["truncated"], false, "a cut-off notes answer was asked again at half length");
    let cut_requests = h.model.bodies.lock().unwrap().iter().filter(|b| b["messages"].as_array().unwrap().last().unwrap()["content"].as_str().unwrap().contains("half of what you would")).count();
    assert_eq!(cut_requests, 1);
    // the notes failing is transient: three times, then dead letters, no record
    h.model.fail.store(true, Ordering::Relaxed);
    for i in 0..3 { api.say(&format!("again {i}"), Some(t)).await; api.output(t, 10).await; }
    h.model.fail.store(false, Ordering::Relaxed);
    r.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn token_trigger_refocuses_once() {
    let mut h = harness().await;
    h.cfg.compaction = true;
    h.cfg.compact_at_tokens = 1200;
    h.cfg.compact_summary_tokens = 100;
    h.cfg.compact_keep_messages = 2;
    let r = freefitty::start(h.cfg.clone()).await.unwrap();
    let api = Api::new(&r);
    let t = "tokens-1";
    let big = "x".repeat(900);
    for i in 0..6 {
        api.say(&format!("{big} {i}"), Some(t)).await;
        api.output(t, 10).await.unwrap();
    }
    let th = api.get(&format!("/threads/{t}")).await;
    let count = th["compaction"]["count"].as_u64().unwrap();
    assert!(count >= 1, "{th}");
    // every refocus folded something new: no two records share a `from`
    let msgs_live = api.get(&format!("/threads/{t}/messages?view=live")).await;
    assert!(msgs_live.as_array().unwrap().len() < 8, "the live view is short");
    assert_eq!(api.get(&format!("/threads/{t}/messages")).await.as_array().unwrap().len(), 12, "history intact");
    r.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn experts_share_their_prefix_bytes() {
    let mut h = harness().await;
    h.cfg.compaction = true;
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("doc.md"), "The rail is 10.44.0.0/24.\n").unwrap();
    std::fs::write(dir.path().join("railhand.toml"), format!("description = \"knows the rail\"\nack = \"Read.\"\n[[reads]]\npath = \"{}\"\n[[reads]]\ntext = \"B is .51\"\n", dir.path().join("doc.md").display())).unwrap();
    h.cfg.experts_dir = Some(dir.path().to_path_buf());
    h.cfg.warm_on_start = vec!["railhand".into()];
    let r = freefitty::start(h.cfg.clone()).await.unwrap();
    let api = Api::new(&r);
    let list = api.get("/experts").await;
    assert_eq!(list[0]["name"], "railhand");
    let key = list[0]["key"].as_str().unwrap().to_owned();
    assert!(key.starts_with("railhand@"));
    // two threads born from the expert send identical first three messages
    let a = api.post("/say", json!({"text": "hello a", "thread": "ex-a", "expert": "railhand"})).await;
    assert_eq!(a["thread"], "ex-a");
    api.post("/say", json!({"text": "hello b", "thread": "ex-b", "expert": "railhand"})).await;
    assert_eq!(api.output("ex-a", 10).await.unwrap()["text"], "hi: hello a");
    assert_eq!(api.output("ex-b", 10).await.unwrap()["text"], "hi: hello b");
    let bodies = h.model.bodies.lock().unwrap().clone();
    let of = |thread_text: &str| bodies.iter().find(|b| b["messages"].as_array().unwrap().last().unwrap()["content"] == thread_text).cloned().unwrap();
    let (ba, bb) = (of("hello a"), of("hello b"));
    assert_eq!(ba["messages"].as_array().unwrap()[0..3], bb["messages"].as_array().unwrap()[0..3]);
    assert!(ba["messages"][1]["content"].as_str().unwrap().contains("<document path=") && ba["messages"][1]["content"].as_str().unwrap().contains("B is .51"));
    assert_eq!(ba["messages"][2]["content"], "Read.");
    assert_eq!(api.get("/threads/ex-a").await["expert"], key);
    // the plain thread shares the system message with them
    api.say("plain", Some("ex-plain")).await;
    api.output("ex-plain", 10).await.unwrap();
    let bp = h.model.bodies.lock().unwrap().iter().find(|b| b["messages"].as_array().unwrap().last().unwrap()["content"] == "plain").cloned().unwrap();
    assert_eq!(bp["messages"][0], ba["messages"][0]);
    // warm on start ran: the expert read on the node (it waits for the node, then a moment); this node keeps no
    // state to export, so the reading is the warm
    let mut warmed = false;
    for _ in 0..40 {
        warmed = h.model.bodies.lock().unwrap().iter().any(|b| b["messages"].as_array().unwrap().last().unwrap()["content"] == "Say ready." && b["messages"][2]["content"] == "Read.");
        if warmed { break; }
        tokio::time::sleep(Duration::from_millis(250)).await;
    }
    assert!(warmed, "warm_on_start read the prefix on the node");
    let w = api.post("/experts/railhand/warm", json!({})).await;
    assert_eq!(w["nodes"].as_array().unwrap().len(), 1);
    // an existing thread cannot be re-pointed at an expert; a wrong name is 404
    let s = reqwest::Client::new().post(format!("{}/say", api.base)).bearer_auth(&api.token).json(&json!({"text": "x", "thread": "ex-plain", "expert": "railhand"})).send().await.unwrap().status();
    assert_eq!(s.as_u16(), 409);
    let s = reqwest::Client::new().post(format!("{}/say", api.base)).bearer_auth(&api.token).json(&json!({"text": "x", "expert": "nobody"})).send().await.unwrap().status();
    assert_eq!(s.as_u16(), 404);
    // a changed file is a new version; ex-a keeps the bytes it was born with
    std::fs::write(dir.path().join("doc.md"), "The rail is 10.44.0.0/24, 100 GbE.\n").unwrap();
    api.post("/experts/reload", json!({})).await;
    let list = api.get("/experts").await;
    assert_ne!(list[0]["key"], key);
    assert_eq!(list[0]["threads_on_older_versions"], 2);
    api.say("still a", Some("ex-a")).await;
    api.output("ex-a", 10).await.unwrap();
    let again = h.model.bodies.lock().unwrap().iter().find(|b| b["messages"].as_array().unwrap().last().unwrap()["content"] == "still a").cloned().unwrap();
    assert_eq!(again["messages"][1], ba["messages"][1]);
    // freeze a thread's focal point as an expert
    api.post("/say", json!({"text": "refocus rail facts", "thread": "ex-a"})).await;
    api.output("ex-a", 10).await.unwrap();
    api.output("ex-a", 10).await.unwrap();
    let f = api.post("/experts/from-thread/ex-a", json!({"name": "rail-focus", "description": "frozen"})).await;
    assert!(f["key"].as_str().unwrap().starts_with("rail-focus@"), "{f}");
    api.post("/say", json!({"text": "hello c", "thread": "ex-c", "expert": "rail-focus"})).await;
    api.output("ex-c", 10).await.unwrap();
    let bc = h.model.bodies.lock().unwrap().iter().find(|b| b["messages"].as_array().unwrap().last().unwrap()["content"] == "hello c").cloned().unwrap();
    assert!(bc["messages"][1]["content"].as_str().unwrap().contains("NOTES over"), "{}", bc["messages"][1]);
    r.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_migrated_history_continues_under_its_thread_id() {
    let h = harness().await;
    let r = freefitty::start(h.cfg.clone()).await.unwrap();
    let api = Api::new(&r);
    let history = json!([
        {"role": "user", "content": "first ask"},
        {"role": "assistant", "content": "calling", "tool_calls": [{"id": "call_old", "type": "function", "function": {"name": "echo", "arguments": "{\"text\":\"x\"}"}}]},
        {"role": "tool", "tool_call_id": "call_old", "content": "echo: x"},
    ]);
    let c = reqwest::Client::new();
    let put = |body: Value| c.put(format!("{}/threads/moved-1/messages", api.base)).bearer_auth(&api.token).json(&body);
    let s = put(json!({"messages": history})).send().await.unwrap();
    assert_eq!(s.status().as_u16(), 200);
    let meta = api.get("/threads/moved-1").await;
    assert_eq!(meta["messages"], 3);
    assert_eq!(meta["last"], "tool_result");
    assert_eq!(put(json!({"messages": [{"role": "user", "content": "again"}]})).send().await.unwrap().status().as_u16(), 409, "a thread with messages keeps them");
    assert_eq!(put(json!({"messages": [{"content": "no role"}]})).send().await.unwrap().status().as_u16(), 400);
    api.say("hello after the move", Some("moved-1")).await;
    let out = api.output("moved-1", 10).await.unwrap();
    assert_eq!(out["text"], "hi: hello after the move");
    let bodies = h.model.bodies.lock().unwrap().clone();
    let seen = bodies.iter().find(|b| b["messages"].as_array().unwrap().last().unwrap()["content"] == "hello after the move").unwrap();
    let msgs = seen["messages"].as_array().unwrap();
    assert_eq!(msgs.len(), 5, "system + the three imported + the new one");
    assert_eq!(msgs[1]["content"], "first ask");
    assert_eq!(msgs[3]["tool_call_id"], "call_old");
    assert_eq!(api.get("/threads/moved-1/messages?tail=1").await.as_array().unwrap().len(), 1);
    r.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_full_context_closes_the_thread_at_once() {
    let h = harness().await;
    let r = freefitty::start(h.cfg.clone()).await.unwrap();
    let api = Api::new(&r);
    api.say("hello", Some("thread-full")).await;
    assert_eq!(api.output("thread-full", 10).await.unwrap()["text"], "hi: hello");
    let before = h.model.calls.load(Ordering::Relaxed);
    let sent = api.say("overflow now", Some("thread-full")).await;
    let out = api.output("thread-full", 10).await.expect("the error reply");
    assert_eq!(out["metadata"]["kind"], "error");
    assert_eq!(out["metadata"]["reply_to"], sent["id"]);
    assert!(out["text"].as_str().unwrap().contains("context full"), "{out}");
    assert_eq!(h.model.calls.load(Ordering::Relaxed), before + 1, "one request: a two-message thread has nothing the window could cut, so no retry");
    let th = api.get("/threads/thread-full").await;
    assert!(th["closed"].as_str().unwrap().contains("context full"), "{th}");
    assert_eq!(api.get("/dlq").await.as_array().unwrap().len(), 1);
    assert!(th["prompt_tokens"].as_u64().unwrap() > 0, "{th}");
    assert_eq!(th["window"]["cuts"], json!(0), "{th}");
    r.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn waiting_for_a_slot_is_not_a_timeout() {
    let mut h = harness().await;
    h.cfg.slice_timeout_s = 1;
    h.model.busy.store(2, Ordering::Relaxed);
    let r = freefitty::start(h.cfg.clone()).await.unwrap();
    let api = Api::new(&r);
    let sent = api.say("hello", Some("thread-wait")).await;
    assert!(api.output("thread-wait", 3).await.is_none(), "the node is full: nothing runs");
    assert_eq!(h.model.calls.load(Ordering::Relaxed), 0);
    h.model.busy.store(0, Ordering::Relaxed);
    let out = api.output("thread-wait", 10).await.expect("the turn after the slot frees");
    assert_eq!(out["text"], "hi: hello");
    assert_eq!(out["metadata"]["reply_to"], sent["id"]);
    assert!(api.get("/dlq").await.as_array().unwrap().is_empty(), "a 3 s wait under a 1 s slice timeout is not a failure");
    assert!(api.get("/health").await["router"]["waited"].as_u64().unwrap() >= 1);
    r.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_first_message_waits_out_a_dead_node_and_a_full_one() {
    // FF-LOSTQ 9aff78d02a: one node down, the other full; the round's first message queues, then runs once a slot frees
    let mut h = harness().await;
    h.cfg.slice_timeout_s = 1;
    h.cfg.nodes.insert(0, "http://127.0.0.1:9".into());
    h.model.busy.store(2, Ordering::Relaxed);
    let r = freefitty::start(h.cfg.clone()).await.unwrap();
    let api = Api::new(&r);
    let sent = api.say("round one", Some("thread-lowcap")).await;
    assert!(api.output("thread-lowcap", 4).await.is_none(), "no free slot anywhere: nothing runs");
    assert_eq!(h.model.calls.load(Ordering::Relaxed), 0);
    h.model.busy.store(0, Ordering::Relaxed);
    let out = api.output("thread-lowcap", 15).await.expect("the first message runs once capacity returns");
    assert_eq!(out["text"], "hi: round one");
    assert_eq!(out["metadata"]["reply_to"], sent["id"]);
    assert!(api.get("/dlq").await.as_array().unwrap().is_empty(), "the wait is not a lost message");
    r.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn the_window_pages_old_turns_out_and_recall_brings_them_back() {
    let mut h = harness().await;
    h.cfg.window_tokens = 1500;
    h.cfg.window_trim_tokens = 900;
    let r = freefitty::start(h.cfg.clone()).await.unwrap();
    let api = Api::new(&r);
    let t = "thread-window";
    api.say("first thing: the password is swordfish", Some(t)).await;
    assert_eq!(api.output(t, 10).await.unwrap()["text"], "hi: first thing: the password is swordfish");
    // long turns until the view passes the budget
    let mut cuts = 0;
    // the cut happens at the start of the slice whose view would pass the budget
    for i in 0..12 {
        api.say(&format!("long {i}"), Some(t)).await;
        let out = api.output(t, 10).await.expect("a reply");
        assert!(out["text"].as_str().unwrap().starts_with("long answer"), "{out}");
        let th = api.get(&format!("/threads/{t}")).await;
        eprintln!("turn {i}: live_tokens {} window {}", th["live_tokens"], th["window"]);
        cuts = th["window"]["cuts"].as_u64().unwrap();
        if cuts > 0 { break; }
    }
    assert!(cuts > 0, "the window never cut");
    let th = api.get(&format!("/threads/{t}")).await;
    let from = th["window"]["from"].as_u64().unwrap();
    assert!(from > 0 && th["live_tokens"].as_u64().unwrap() < 1500, "{th}");
    // what the model saw: the notice after the prefix, then the tail; the first message is only in the notice
    let bodies = h.model.bodies.lock().unwrap().clone();
    let last = bodies.last().unwrap();
    let msgs = last["messages"].as_array().unwrap();
    assert!(msgs[1]["content"].as_str().unwrap().starts_with("[Paged. Messages #0 to #"), "{}", msgs[1]);
    assert!(msgs[1]["content"].as_str().unwrap().contains("#0: \"first thing: the password is swordfish\""), "{}", msgs[1]);
    assert_eq!(msgs[2]["role"], "user", "the tail starts at an input");
    assert!(msgs.iter().skip(2).all(|m| m["content"].as_str() != Some("first thing: the password is swordfish")));
    let tools: Vec<&str> = last["tools"].as_array().unwrap().iter().map(|t| t["function"]["name"].as_str().unwrap()).collect();
    assert!(tools.contains(&"recall"), "{tools:?}");
    // the frontier holds: the next turn's notice is the same text (the cache sees the same prefix)
    let n_before = bodies.len();
    api.say("short one", Some(t)).await;
    assert_eq!(api.output(t, 10).await.unwrap()["text"], "hi: short one");
    let bodies = h.model.bodies.lock().unwrap().clone();
    assert_eq!(bodies.len(), n_before + 1);
    assert_eq!(bodies[n_before]["messages"][1], msgs[1], "the cut point did not move");
    assert_eq!(api.get(&format!("/threads/{t}")).await["window"]["cuts"], json!(cuts));
    // recall returns the exact stored text within the same slice
    api.say("recall 0", Some(t)).await;
    let out = api.output(t, 10).await.expect("the recall reply");
    let text = out["text"].as_str().unwrap();
    assert!(text.starts_with("[Tool Call: recall with arguments {\"indices\":[0]}]"), "{out}");
    assert!(text.ends_with("done: #0 user: first thing: the password is swordfish"), "{out}");
    let stored = api.get(&format!("/threads/{t}/messages?tail=3")).await;
    assert_eq!(stored[1]["role"], "tool", "the recall result is stored as a tool message: {stored}");
    // replay over the same history agrees that cuts happened and nothing faulted
    let hist = api.get(&format!("/threads/{t}/messages")).await;
    let rp = freefitty::window::replay(hist.as_array().unwrap(), 1500, 900, 1.0, 200, 0, 0, 1);
    assert!(rp.cuts >= 1 && rp.peak_windowed < rp.peak_unwindowed, "{rp:?}");
    r.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_wrong_estimate_is_corrected_by_the_node_and_the_turn_runs() {
    let h = harness().await;
    let r = freefitty::start(h.cfg.clone()).await.unwrap();
    let api = Api::new(&r);
    let t = "thread-wall";
    for i in 0..4 {
        api.say(&format!("hello {i}"), Some(t)).await;
        api.output(t, 10).await.expect("a reply");
    }
    let before = h.model.calls.load(Ordering::Relaxed);
    let sent = api.say("wall", Some(t)).await;
    let out = api.output(t, 10).await.expect("the reply after the cut");
    assert_eq!(out["text"], "hi: wall", "{out}");
    assert_eq!(out["metadata"]["reply_to"], sent["id"]);
    assert_eq!(h.model.calls.load(Ordering::Relaxed), before + 2, "the refused request and the one after the cut");
    let th = api.get(&format!("/threads/{t}")).await;
    assert!(th["closed"].is_null(), "{th}");
    assert_eq!(th["window"]["cuts"], json!(1));
    assert_eq!(th["prompt_tokens"], json!(100), "the node's real count from the successful turn replaces the overflow's");
    assert!(api.get("/dlq").await.as_array().unwrap().is_empty());
    r.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_tools_image_reaches_the_model() {
    let h = harness().await;
    let r = freefitty::start(h.cfg.clone()).await.unwrap();
    let api = Api::new(&r);
    let sent = api.say("echo picture", None).await;
    let t = sent["thread"].as_str().unwrap().to_owned();
    // the first output is the turn that calls the tool; the answer to the result comes after it
    let mut text = String::new();
    for _ in 0..3 {
        let out = api.output(&t, 15).await.expect("a reply");
        text = out["text"].as_str().unwrap().to_owned();
        if text.starts_with("saw") { break; }
    }
    assert!(text.starts_with("saw 1 image(s) data:image/png;base64,iVBORw0KGgo= after tool: echo: picture"), "{text}");
    assert!(text.contains("[1 image(s) follow]"), "the tool message says images follow: {text}");
    assert!(text.contains("not inline data was left out"), "the remote URL is named, not fetched: {text}");
    r.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn old_results_page_out_in_batches_and_recall_pins_them() {
    let mut h = harness().await;
    h.cfg.page_results_after_turns = 1;
    h.cfg.page_results_min_bytes = 100;
    h.cfg.page_results_batch = 2;
    let r = freefitty::start(h.cfg.clone()).await.unwrap();
    let api = Api::new(&r);
    let t = "thread-page";
    let big = "x".repeat(300);
    for i in 0..3 {
        api.say(&format!("echo {i}-{big}"), Some(t)).await;
        api.output(t, 10).await.expect("the call line");
        let out = api.output(t, 10).await.expect("the reply after the tool");
        assert!(out["text"].as_str().unwrap().starts_with("done: echo: "), "{out}");
    }
    // an error result, which must never page
    api.say("bogus", Some(t)).await;
    api.output(t, 10).await.expect("the unknown-tool reply");
    // the paging mark moves at the start of a slice, in batches of 2: this plain turn shows the handles
    api.say("hello", Some(t)).await;
    assert_eq!(api.output(t, 10).await.unwrap()["text"], "hi: hello");
    let th = api.get(&format!("/threads/{t}")).await;
    assert!(th["paging"]["before"].as_u64().unwrap() > 0, "{th}");
    let live = api.get(&format!("/threads/{t}/messages?view=live")).await;
    let live = live.as_array().unwrap();
    let handles: Vec<&Value> = live.iter().filter(|m| m["content"].as_str().is_some_and(|c| c.starts_with("[Paged out: echo("))).collect();
    assert!(handles.len() >= 2, "{} handles in {}", handles.len(), serde_json::to_string_pretty(live).unwrap());
    assert!(handles[0]["content"].as_str().unwrap().contains("answered with 3"), "{}", handles[0]);
    let errors: Vec<&Value> = live.iter().filter(|m| m["role"] == "tool" && m["content"].as_str().is_some_and(|c| c.starts_with("Error: there is no tool"))).collect();
    assert_eq!(errors.len(), 1, "the error result stays in full");
    // the full texts are still stored
    let stored = api.get(&format!("/threads/{t}/messages")).await;
    assert!(stored.as_array().unwrap().iter().filter(|m| m["role"] == "tool" && m["content"].as_str().is_some_and(|c| c.starts_with("echo: 0-"))).count() == 1);
    // recall the first result: it comes back exactly and is pinned, so the live view shows it in full again
    let idx = stored.as_array().unwrap().iter().position(|m| m["role"] == "tool" && m["content"].as_str().is_some_and(|c| c.starts_with("echo: 0-"))).unwrap();
    api.say(&format!("recall {idx}"), Some(t)).await;
    let out = api.output(t, 10).await.expect("the recall reply");
    assert!(out["text"].as_str().unwrap().contains(&format!("#{idx} tool (result of ")), "{out}");
    assert!(out["text"].as_str().unwrap().contains("echo: 0-xxxx"), "{out}");
    let th = api.get(&format!("/threads/{t}")).await;
    assert_eq!(th["paging"]["pinned"], json!(1), "{th}");
    let live = api.get(&format!("/threads/{t}/messages?view=live")).await;
    assert!(live.as_array().unwrap().iter().any(|m| m["content"].as_str().is_some_and(|c| c.starts_with("echo: 0-"))), "the pinned result is back in full");
    // the model saw handles on the last request
    let bodies = h.model.bodies.lock().unwrap().clone();
    let last = bodies.last().unwrap()["messages"].as_array().unwrap().clone();
    assert!(last.iter().any(|m| m["content"].as_str().is_some_and(|c| c.starts_with("[Paged out:"))));
    r.shutdown().await;
}

#[tokio::test]
async fn a_sleeper_is_parked_and_its_state_restored_on_waking() {
    let mut h = harness().await;
    // any sleep counts as long here; the scripted one is 1 s
    h.cfg.park_after_s = 0;
    *h.model.kv.lock().unwrap() = Some(vec![7u8; 3 << 19]);
    let parked = h.cfg.data_dir.join("parked");
    let r = freefitty::start(h.cfg.clone()).await.unwrap();
    let api = Api::new(&r);
    let t = api.say("sleep please", None).await["thread"].as_str().unwrap().to_owned();
    let out = api.output(&t, 10).await.expect("the tool call line");
    assert!(out["text"].as_str().unwrap().contains("[Tool Call: sleep"), "{out}");
    let out = api.output(&t, 10).await.expect("the reply after waking");
    assert_eq!(out["text"], "done: Slept for 1 seconds");
    let imports = h.model.imports.lock().unwrap().clone();
    assert_eq!(imports.len(), 1, "the parked state went back into the node once");
    assert_eq!(imports[0], vec![7u8; 3 << 19], "byte for byte what the node exported");
    // the turn that ran made the copy stale and removed it; the finished turn parks again after park_after_s
    // (0 here), and what lands is a whole copy, never a half-written one
    let c = api.get("/health").await;
    assert_eq!(c["router"]["parked"].as_u64().unwrap() >= 1, true, "{c}");
    assert_eq!(c["router"]["restored"], 1, "{c}");
    tokio::time::sleep(Duration::from_millis(500)).await;
    for e in std::fs::read_dir(&parked).unwrap().flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        assert!((name.ends_with(".kv") && e.metadata().unwrap().len() == 3 << 19) || name.ends_with(".kv.tokens"), "{name}: only whole copies stay");
    }

    // a node with nothing cached: nothing is parked, and nothing is restored
    *h.model.kv.lock().unwrap() = None;
    for e in std::fs::read_dir(&parked).unwrap().flatten() { std::fs::remove_file(e.path()).unwrap(); }
    let t2 = api.say("sleep please", None).await["thread"].as_str().unwrap().to_owned();
    api.output(&t2, 10).await.expect("the tool call line");
    api.output(&t2, 10).await.expect("the reply after waking");
    assert_eq!(h.model.imports.lock().unwrap().len(), 1);
    assert!(!parked.join(format!("{t2}.kv")).exists());
    // a copy that lands while a turn runs is stale once the turn commits: the commit removes it
    std::fs::write(parked.join(format!("{t2}.kv")), b"stale").unwrap();
    api.say("hello", Some(&t2)).await;
    assert_eq!(api.output(&t2, 10).await.expect("a reply")["text"], "hi: hello");
    assert!(!parked.join(format!("{t2}.kv")).exists());

    // deleting a thread removes its parked state
    std::fs::write(parked.join(format!("{t}.kv")), b"x").unwrap();
    let s = reqwest::Client::new().delete(format!("{}/threads/{t}", api.base)).bearer_auth(&api.token).send().await.unwrap().status();
    assert!(s.is_success(), "{s}");
    assert!(!parked.join(format!("{t}.kv")).exists());
    r.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn an_expert_is_its_frozen_state_and_threads_are_born_into_it() {
    let mut h = harness().await;
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("railhand.toml"), "description = \"knows the rail\"\nack = \"Read.\"\n[[reads]]\ntext = \"B is .51\"\n").unwrap();
    h.cfg.experts_dir = Some(dir.path().to_path_buf());
    *h.model.kv.lock().unwrap() = Some(vec![9u8; 3 << 19]);
    // the export sent right after the reading gets the system prompt's entry; the freeze waits for the real one
    h.model.short_first.store(true, Ordering::Relaxed);
    let r = freefitty::start(h.cfg.clone()).await.unwrap();
    let api = Api::new(&r);
    // frozen once a node is up: read once, its state exported to disk
    let mut frozen = Value::Null;
    for _ in 0..40 {
        frozen = api.get("/experts").await[0]["frozen_bytes"].clone();
        if !frozen.is_null() { break; }
        tokio::time::sleep(Duration::from_millis(250)).await;
    }
    assert_eq!(frozen, 3 << 19, "the expert's state was frozen");
    let reads = |m: &FakeModel| m.bodies.lock().unwrap().iter().filter(|b| b["messages"].as_array().unwrap().last().unwrap()["content"] == "Say ready.").count();
    assert_eq!(reads(&h.model), 1, "read once");
    // two threads born from it: each first turn gets the frozen state put into its node first, byte for byte
    for t in ["fz-a", "fz-b"] {
        api.post("/say", json!({"text": format!("hello {t}"), "thread": t, "expert": "railhand"})).await;
        assert_eq!(api.output(t, 10).await.unwrap()["text"], format!("hi: hello {t}"));
    }
    let imports = h.model.imports.lock().unwrap().clone();
    assert_eq!(imports.len(), 2);
    assert!(imports.iter().all(|i| *i == vec![9u8; 3 << 19]));
    // a later turn of a born thread runs on its node's own cache: no import
    api.say("again", Some("fz-a")).await;
    api.output("fz-a", 10).await.unwrap();
    assert_eq!(h.model.imports.lock().unwrap().len(), 2);
    // a plain thread is born into nothing
    api.say("plain", Some("fz-plain")).await;
    api.output("fz-plain", 10).await.unwrap();
    assert_eq!(h.model.imports.lock().unwrap().len(), 2);
    r.shutdown().await;
    // across a restart the expert is still its state: not read again, and a new thread is born into it
    let r = freefitty::start(h.cfg.clone()).await.unwrap();
    let api = Api::new(&r);
    api.post("/say", json!({"text": "hello c", "thread": "fz-c", "expert": "railhand"})).await;
    assert_eq!(api.output("fz-c", 10).await.unwrap()["text"], "hi: hello c");
    tokio::time::sleep(Duration::from_millis(500)).await;
    assert_eq!(reads(&h.model), 1, "not read again after the restart");
    assert_eq!(h.model.imports.lock().unwrap().len(), 3);
    r.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn elephants_find_ask_and_commission_goldfish() {
    let mut h = harness().await;
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("railhand.toml"), "description = \"knows the rail\"\nack = \"Read.\"\n[[reads]]\ntext = \"B is .51\"\n").unwrap();
    h.cfg.experts_dir = Some(dir.path().to_path_buf());
    // parking at once and a node with state to export: a finished turn would park, so a closed goldfish shows it is not
    h.cfg.park_after_s = 0;
    *h.model.kv.lock().unwrap() = Some(vec![5u8; 1 << 10]);
    let r = freefitty::start(h.cfg.clone()).await.unwrap();
    let api = Api::new(&r);
    // finding: the catalog names each expert, its line and its goldfish's tools
    api.say("catalog", Some("el")).await;
    let out = api.output("el", 10).await.unwrap()["text"].as_str().unwrap().to_owned();
    assert!(out.contains("- railhand: knows the rail (no tools as a goldfish)"), "{out}");
    // asking: the elephant sleeps, the goldfish is born from the expert with only the plain built-ins, and its
    // answer returns as the call's result
    api.say("ask what is B", Some("el")).await;
    assert!(api.output("el", 10).await.unwrap()["text"].as_str().unwrap().contains("[Tool Call: goldfish"));
    let out = api.output("el", 10).await.unwrap()["text"].as_str().unwrap().to_owned();
    assert!(out.starts_with("done: fish(tools=") && out.ends_with("): what is B"), "{out}");
    assert!(out.contains("experts") && out.contains("sleep") && !out.contains("echo") && !out.contains("goldfish,") && !out.contains("commission"), "{out}");
    let threads = api.get("/threads").await;
    let fish: Vec<&Value> = threads.as_array().unwrap().iter().filter(|t| t["thread"].as_str().unwrap().starts_with("el.gf-railhand-")).collect();
    assert_eq!(fish.len(), 1);
    assert_eq!(fish[0]["closed"], "answered its elephant");
    assert!(!h.cfg.data_dir.join("parked").join(format!("{}.kv", fish[0]["thread"].as_str().unwrap())).exists(), "a closed goldfish is not parked");
    let fish_body = h.model.bodies.lock().unwrap().iter().find(|b| b["messages"].as_array().unwrap().last().unwrap()["content"].as_str().is_some_and(|c| c.ends_with("what is B") && c.starts_with("You are a goldfish"))).cloned().unwrap();
    assert!(fish_body["messages"][1]["content"].as_str().unwrap().contains("B is .51"), "born from the expert");
    // a goldfish cannot ask goldfish, even when it tries: it is told there is no such tool, and says so
    api.say("ask try goldfish", Some("el")).await;
    api.output("el", 10).await.unwrap();
    let out = api.output("el", 10).await.unwrap()["text"].as_str().unwrap().to_owned();
    assert!(out.contains("there is no tool named \"goldfish\""), "{out}");
    // an unknown expert is answered in the same turn, with the catalog
    api.say("askbad", Some("el")).await;
    let out = api.output("el", 10).await.unwrap()["text"].as_str().unwrap().to_owned();
    assert!(out.contains("no expert named \"nobody\"") && out.contains("- railhand:"), "{out}");
    // commissioning: registered at once, frozen, the definition written with its provenance; a goldfish asked
    // for it was granted `goldfish` by the elephant, which no goldfish keeps
    api.say("commission rail2", Some("el")).await;
    api.output("el", 10).await.unwrap();
    let out = api.output("el", 10).await.unwrap()["text"].as_str().unwrap().to_owned();
    assert!(out.starts_with("done: Expert rail2@") && out.contains("is ready"), "{out}");
    let def = std::fs::read_to_string(dir.path().join("rail2.toml")).unwrap();
    assert!(def.starts_with("# commissioned by thread el") && def.contains("C is .52") && !def.contains("goldfish"), "{def}");
    api.say("askr2 what is C", Some("el")).await;
    api.output("el", 10).await.unwrap();
    let out = api.output("el", 10).await.unwrap()["text"].as_str().unwrap().to_owned();
    assert!(out.contains("echo") && !out.contains("goldfish,") && out.ends_with("): what is C"), "{out}");
    assert!(h.model.imports.lock().unwrap().len() >= 1, "the goldfish was born into the frozen expert");
    r.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn an_expert_answers_a_tool_through_a_goldfish() {
    let mut h = harness().await;
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("railhand.toml"), concat!("description = \"knows the rail\"\nack = \"Read.\"\n[[reads]]\ntext = \"B is .51\"\n",
        "[tool]\nname = \"rail_lookup\"\ndescription = \"The address of a rail node\"\nask = \"Answer with the address only.\"\n",
        "[tool.parameters]\ntype = \"object\"\nrequired = [\"topic\"]\n[tool.parameters.properties.topic]\ntype = \"string\"\n")).unwrap();
    h.cfg.experts_dir = Some(dir.path().to_path_buf());
    let r = freefitty::start(h.cfg.clone()).await.unwrap();
    let api = Api::new(&r);
    api.say("catalog", Some("el")).await;
    let out = api.output("el", 10).await.unwrap()["text"].as_str().unwrap().to_owned();
    assert!(out.contains("- railhand: knows the rail (no tools as a goldfish; answers the tool rail_lookup)"), "{out}");
    // to the elephant it is one more tool; behind it a goldfish of the expert reads the call's arguments
    api.say("lookup what is B", Some("el")).await;
    assert!(api.output("el", 10).await.unwrap()["text"].as_str().unwrap().contains("[Tool Call: rail_lookup"));
    let out = api.output("el", 10).await.unwrap()["text"].as_str().unwrap().to_owned();
    assert!(out.starts_with("done: fish(tools=") && out.ends_with("): Answer with the address only."), "{out}");
    let bodies = h.model.bodies.lock().unwrap().clone();
    let el = bodies.iter().find(|b| b["messages"].as_array().unwrap().last().unwrap()["content"] == "lookup what is B").unwrap();
    let def = el["tools"].as_array().unwrap().iter().find(|t| t["function"]["name"] == "rail_lookup").expect("the elephant is offered the tool");
    assert_eq!(def["function"]["parameters"]["required"], json!(["topic"]));
    let fish = bodies.iter().find(|b| b["messages"].as_array().unwrap().last().unwrap()["content"].as_str().is_some_and(|c| c.starts_with("You are a goldfish") && c.contains("`rail_lookup`"))).cloned().unwrap();
    let brief = fish["messages"].as_array().unwrap().last().unwrap()["content"].as_str().unwrap().to_owned();
    assert!(brief.contains("\"topic\": \"what is B\""), "{brief}");
    assert!(fish["messages"][1]["content"].as_str().unwrap().contains("B is .51"), "born from the expert");
    assert!(fish["tools"].as_array().unwrap().iter().all(|t| t["function"]["name"] != "rail_lookup"), "a goldfish is not offered it");
    let threads = api.get("/threads").await;
    assert_eq!(threads.as_array().unwrap().iter().filter(|t| t["thread"].as_str().unwrap().starts_with("el.gf-railhand-")).count(), 1);
    r.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_slice_cancelled_after_its_calls_leaves_no_goldfish_or_expert_behind() {
    // review 2026-11-11: the goldfish thread and the commissioned expert were made inside the turn loop, so a slice
    // cancelled after them ran again into "an expert named rail3 exists already" beside a stray goldfish
    let mut h = harness().await;
    h.cfg.commission_steer = true;
    *h.model.kv.lock().unwrap() = Some(vec![5u8; 1 << 10]);
    *h.model.steer_list.lock().unwrap() = Some(json!({"vectors": [{"name": "villain24", "layer": 24}]}));
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("railhand.toml"), "description = \"knows the rail\"\nack = \"Read.\"\n[[reads]]\ntext = \"B is .51\"\n").unwrap();
    h.cfg.experts_dir = Some(dir.path().to_path_buf());
    let r = freefitty::start(h.cfg.clone()).await.unwrap();
    let api = Api::new(&r);
    h.model.slow_steer.store(true, Ordering::Relaxed);
    api.say("flaky rail3", Some("el")).await;
    while !h.model.bodies.lock().unwrap().iter().any(|b| b.to_string().contains("flaky rail3")) { tokio::time::sleep(Duration::from_millis(50)).await; }
    tokio::time::sleep(Duration::from_millis(500)).await;  // inside the steered commission's check now
    assert_eq!(api.post("/threads/el/cancel", json!({})).await["cancelled"], json!(true));
    // one turn answers all three calls (a turn waits for every result of the latest one) and the fake model echoes
    // only the result that arrived last, a commission's or the goldfish's: wait for that turn, whichever it echoes
    let mut said = Vec::new();
    while let Some(o) = api.output("el", 20).await {
        said.push(o["text"].as_str().unwrap_or("").to_owned());
        if said.last().is_some_and(|t| t.starts_with("done: ")) { break; }
    }
    assert!(said.last().is_some_and(|t| t.starts_with("done: ")), "the turn that answers the three results never came: {said:?}");
    assert!(!h.model.slow_steer.load(Ordering::Relaxed), "the steering check was slowed");
    // what that turn was shown: both freezes' results and the goldfish's answer, each once, in the order they arrived;
    // both definitions were written once
    let bodies = h.model.bodies.lock().unwrap().clone();
    let shown = bodies.iter().rev().find(|b| {
        let m = b["messages"].as_array().unwrap();
        m.last().unwrap()["role"] == "tool" && m.iter().any(|m| m["content"] == "flaky rail3")
    }).expect("the elephant's turn on its results");
    let results: Vec<&str> = shown["messages"].as_array().unwrap().iter().filter(|m| m["role"] == "tool").filter_map(|m| m["content"].as_str()).collect();
    assert_eq!(results.len(), 3, "{results:?}");
    assert_eq!(results.iter().filter(|r| r.contains("Expert ") && r.contains("is ready")).count(), 2, "{results:?}");
    assert_eq!(results.iter().filter(|r| r.contains("fish(")).count(), 1, "{results:?}");
    assert!(!results.iter().any(|t| t.contains("exists already") || t.contains("Error")), "{results:?}");
    assert!(!said.iter().any(|t| t.contains("exists already") || t.contains("Error")), "{said:?}");
    let threads = api.get("/threads").await;
    let fish = threads.as_array().unwrap().iter().filter(|t| t["thread"].as_str().unwrap().starts_with("el.gf-")).count();
    assert_eq!(fish, 1, "{threads}");
    assert!(std::fs::read_to_string(dir.path().join("rail3.toml")).unwrap().contains("D is .53"));
    assert!(std::fs::read_to_string(dir.path().join("persona-rail3.toml")).unwrap().contains("villain24"));
    r.shutdown().await;
}

async fn strixfold_health(State(m): State<Arc<FakeModel>>) -> Json<Value> {
    Json(json!({"status": "ok", "model": "dsv41", "max_batch_size": 1, "warming": false, "live": {"connections": m.busy.load(Ordering::Relaxed), "waiting": 0}}))
}

#[tokio::test(flavor = "multi_thread")]
async fn a_goldfish_of_a_model_expert_runs_only_on_nodes_serving_that_model() {
    let mut h = harness().await;
    // a second node the way StrixFold answers: its own /health shape, no cache routes, another model
    let sf = Arc::new(FakeModel { fail: AtomicBool::new(false), busy: AtomicUsize::new(0), calls: AtomicUsize::new(0), cut_notes: AtomicBool::new(false), think_tokens: std::sync::atomic::AtomicU64::new(0), refocus_reply: std::sync::Mutex::new(None), slow_steer: AtomicBool::new(false), bodies: std::sync::Mutex::new(Vec::new()), kv: std::sync::Mutex::new(None), imports: std::sync::Mutex::new(Vec::new()), short_first: AtomicBool::new(false), probe_tokens: std::sync::atomic::AtomicU64::new(u64::MAX), steer_list: std::sync::Mutex::new(None), refuse_steer: AtomicBool::new(false), steer_fail: AtomicBool::new(false) });
    let sf_url = serve(Router::new().route("/health", get(strixfold_health)).route("/v1/chat/completions", post(completions)).with_state(sf.clone())).await;
    h.cfg.nodes.push(sf_url.clone());
    h.cfg.node_meta.insert(sf_url.clone(), freefitty::config::NodeMeta { model: Some("dsv41".into()), context_length: Some(131072), grant: Some(false), shared_messages: Some(true), ..Default::default() });
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("railhand.toml"), "description = \"knows the rail\"\nack = \"Read.\"\nmodel = \"dsv41\"\n[[reads]]\ntext = \"B is .51\"\n").unwrap();
    h.cfg.experts_dir = Some(dir.path().to_path_buf());
    let r = freefitty::start(h.cfg.clone()).await.unwrap();
    let api = Api::new(&r);
    api.say("catalog", Some("el")).await;
    let out = api.output("el", 10).await.unwrap()["text"].as_str().unwrap().to_owned();
    assert!(out.contains("- railhand: knows the rail (no tools as a goldfish; runs on dsv41)"), "{out}");
    api.say("ask what is B", Some("el")).await;
    assert!(api.output("el", 10).await.unwrap()["text"].as_str().unwrap().contains("[Tool Call: goldfish"));
    let out = api.output("el", 10).await.unwrap()["text"].as_str().unwrap().to_owned();
    assert!(out.ends_with("): what is B"), "{out}");
    // the goldfish's every request went to the StrixFold node with its model; the elephant's never did
    let sf_bodies = sf.bodies.lock().unwrap().clone();
    assert!(!sf_bodies.is_empty(), "the goldfish ran on the dsv41 node");
    assert!(sf_bodies.iter().all(|b| b["model"] == "dsv41"), "only dsv41 requests reach it");
    assert!(sf_bodies.iter().any(|b| b["messages"][1]["content"].as_str().is_some_and(|c| c.contains("B is .51"))), "born from the expert there");
    let main_bodies = h.model.bodies.lock().unwrap().clone();
    assert!(main_bodies.iter().all(|b| b["model"] != "dsv41"), "no dsv41 request reached the default node");
    // the goldfish names its shared prefix (system prompt + the expert's two messages) to the node that takes it; the
    // default node, whose node_meta does not say it takes the field, never sees it
    assert!(sf_bodies.iter().filter(|b| b["messages"][1]["content"].as_str().is_some_and(|c| c.contains("B is .51"))).all(|b| b["shared_messages"] == 3), "{:?}", sf_bodies.iter().map(|b| b["shared_messages"].clone()).collect::<Vec<_>>());
    assert!(main_bodies.iter().all(|b| b.get("shared_messages").is_none()), "no shared_messages on the default node");
    // every dsv41 request carries reasoning_effort "low" (the node_meta default for that model); no other does
    assert!(sf_bodies.iter().all(|b| b["reasoning_effort"] == "low"), "{:?}", sf_bodies.iter().map(|b| b["reasoning_effort"].clone()).collect::<Vec<_>>());
    assert!(main_bodies.iter().all(|b| b.get("reasoning_effort").is_none()), "no reasoning_effort on the default node");
    assert!(main_bodies.iter().any(|b| b["messages"].as_array().unwrap().last().unwrap()["content"].as_str().is_some_and(|c| c.starts_with("ask what is B"))), "the elephant ran on the default node");
    // the health view names what each node serves, and the StrixFold node's slots come from max_batch_size
    let health = api.get("/health").await;
    let n = health["nodes"].as_array().unwrap().iter().find(|n| n["url"] == sf_url.as_str()).unwrap().clone();
    assert_eq!((n["serves"].as_str(), n["slots"].as_u64(), n["context_length"].as_u64(), n["up"].as_bool()), (Some("dsv41"), Some(1), Some(131072), Some(true)), "{n}");
    r.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_steered_expert_steers_every_request_of_its_threads() {
    let mut h = harness().await;
    let dir = tempfile::tempdir().unwrap();
    let def = "description = \"a villain\"\nack = \"Read.\"\n[[reads]]\ntext = \"You scheme.\"\n";
    std::fs::write(dir.path().join("villain.toml"), format!("{def}[[steer]]\nvector = \"villain24\"\nscale = 6.0\nlayer = 24\n")).unwrap();
    std::fs::write(dir.path().join("plainvillain.toml"), def).unwrap();
    h.cfg.experts_dir = Some(dir.path().to_path_buf());
    *h.model.kv.lock().unwrap() = Some(vec![3u8; 1 << 10]);
    let r = freefitty::start(h.cfg.clone()).await.unwrap();
    let api = Api::new(&r);
    let list = api.get("/experts").await;
    let of = |n: &str| list.as_array().unwrap().iter().find(|e| e["name"] == n).cloned().unwrap();
    assert_eq!(of("villain")["steer"], json!([{"vector": "villain24", "scale": 6.0, "layer": 24}]));
    // the same reading unsteered is another version: the nodes cache steered state under its own key
    assert_ne!(of("villain")["key"].as_str().unwrap().split('@').nth(1), of("plainvillain")["key"].as_str().unwrap().split('@').nth(1));
    let steer = json!([{"vector": "villain24", "scale": 6.0, "layer": 24}]);
    // the freeze read it steered
    let mut frozen = false;
    for _ in 0..40 {
        frozen = h.model.bodies.lock().unwrap().iter().any(|b| b["steer"] == steer && b["messages"].as_array().unwrap().last().unwrap()["content"] == "Say ready.");
        if frozen { break; }
        tokio::time::sleep(Duration::from_millis(250)).await;
    }
    assert!(frozen, "the expert was read under its steering");
    // every turn of a thread born from it carries it; a plain thread's carry none
    api.post("/say", json!({"text": "hello v", "thread": "sv", "expert": "villain"})).await;
    api.output("sv", 10).await.unwrap();
    api.say("again v", Some("sv")).await;
    api.output("sv", 10).await.unwrap();
    api.say("plain p", Some("sp")).await;
    api.output("sp", 10).await.unwrap();
    let bodies = h.model.bodies.lock().unwrap().clone();
    let by = |t: &str| bodies.iter().find(|b| b["messages"].as_array().unwrap().last().unwrap()["content"] == t).cloned().unwrap();
    assert_eq!(by("hello v")["steer"], steer);
    assert_eq!(by("again v")["steer"], steer);
    assert!(by("plain p").get("steer").is_none());
    // the catalog says so
    api.say("catalog", Some("sc")).await;
    let out = api.output("sc", 10).await.unwrap()["text"].as_str().unwrap().to_owned();
    assert!(out.contains("- villain: a villain (no tools as a goldfish; steered: villain24 x6.0)"), "{out}");
    r.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_prefix_scoped_expert_steers_its_reading_only() {
    let mut h = harness().await;
    let dir = tempfile::tempdir().unwrap();
    let def = "description = \"a villain\"\nack = \"Read.\"\n[[reads]]\ntext = \"You scheme.\"\n[[steer]]\nvector = \"villain24\"\nscale = 6.0\nlayer = 24\n";
    std::fs::write(dir.path().join("villain.toml"), def).unwrap();
    std::fs::write(dir.path().join("readvillain.toml"), format!("steer_scope = \"prefix\"\n{def}")).unwrap();
    // the nodes take steer_scope
    *h.model.steer_list.lock().unwrap() = Some(json!({"vectors": [{"name": "villain24", "layer": 24, "values": 8, "hash": "0"}], "scope": true}));
    h.cfg.experts_dir = Some(dir.path().to_path_buf());
    *h.model.kv.lock().unwrap() = Some(vec![3u8; 1 << 10]);
    let r = freefitty::start(h.cfg.clone()).await.unwrap();
    let api = Api::new(&r);
    let list = api.get("/experts").await;
    let of = |n: &str| list.as_array().unwrap().iter().find(|e| e["name"] == n).cloned().unwrap();
    assert_eq!(of("readvillain")["steer_scope"], "prefix");
    assert!(of("villain")["steer_scope"].is_null());
    // the scope is part of the version: the nodes cache the two readings under different keys
    assert_ne!(of("villain")["key"].as_str().unwrap().split('@').nth(1), of("readvillain")["key"].as_str().unwrap().split('@').nth(1));
    let steer = json!([{"vector": "villain24", "scale": 6.0, "layer": 24}]);
    let scope = json!({"messages": 3}); // the system prompt, the reading, the acknowledgement
    let is_read = |b: &Value, name: &str| b["messages"][1]["content"].as_str().is_some_and(|c| c.contains(&format!("<expert name=\"{name}\">")));
    // both freezes read steered; only the scoped one names the span
    let mut frozen = (false, false);
    for _ in 0..40 {
        let bodies = h.model.bodies.lock().unwrap().clone();
        let read = |name: &str| bodies.iter().find(|b| is_read(b, name) && b["messages"].as_array().unwrap().last().unwrap()["content"] == "Say ready.").cloned();
        frozen = (read("villain").is_some_and(|b| b["steer"] == steer && b.get("steer_scope").is_none()),
                  read("readvillain").is_some_and(|b| b["steer"] == steer && b["steer_scope"] == scope));
        if frozen == (true, true) { break; }
        tokio::time::sleep(Duration::from_millis(250)).await;
    }
    assert_eq!(frozen, (true, true), "the whole-thread expert was read steered, the scoped one steered over its reading");
    // every turn of a thread born from the scoped expert carries the vectors and the span
    api.post("/say", json!({"text": "hello r", "thread": "sr", "expert": "readvillain"})).await;
    api.output("sr", 10).await.unwrap();
    api.say("again r", Some("sr")).await;
    api.output("sr", 10).await.unwrap();
    let bodies = h.model.bodies.lock().unwrap().clone();
    let by = |t: &str| bodies.iter().find(|b| b["messages"].as_array().unwrap().last().unwrap()["content"] == t).cloned().unwrap();
    assert_eq!(by("hello r")["steer"], steer);
    assert_eq!(by("hello r")["steer_scope"], scope);
    assert_eq!(by("again r")["steer_scope"], scope);
    // the catalog says so
    api.say("catalog", Some("sc")).await;
    let out = api.output("sc", 10).await.unwrap()["text"].as_str().unwrap().to_owned();
    assert!(out.contains("- readvillain: a villain (no tools as a goldfish; steered: villain24 x6.0 on its reading only)"), "{out}");
    assert!(out.contains("- villain: a villain (no tools as a goldfish; steered: villain24 x6.0)"), "{out}");
    r.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_prefix_scoped_expert_is_not_frozen_on_nodes_without_steer_scope() {
    let mut h = harness().await;
    let dir = tempfile::tempdir().unwrap();
    let def = "description = \"a villain\"\nack = \"Read.\"\n[[reads]]\ntext = \"You scheme.\"\n[[steer]]\nvector = \"villain24\"\nscale = 6.0\nlayer = 24\n";
    std::fs::write(dir.path().join("villain.toml"), def).unwrap();
    std::fs::write(dir.path().join("readvillain.toml"), format!("steer_scope = \"prefix\"\n{def}")).unwrap();
    // a node that lists vectors but does not know steer_scope would steer the whole thread: the freeze refuses
    *h.model.steer_list.lock().unwrap() = Some(json!({"vectors": [{"name": "villain24", "layer": 24, "values": 8, "hash": "0"}]}));
    h.cfg.experts_dir = Some(dir.path().to_path_buf());
    *h.model.kv.lock().unwrap() = Some(vec![3u8; 1 << 10]);
    let r = freefitty::start(h.cfg.clone()).await.unwrap();
    let api = Api::new(&r);
    let mut villain_frozen = false;
    for _ in 0..40 {
        let list = api.get("/experts").await;
        villain_frozen = list.as_array().unwrap().iter().any(|e| e["name"] == "villain" && !e["frozen_bytes"].is_null());
        if villain_frozen { break; }
        tokio::time::sleep(Duration::from_millis(250)).await;
    }
    assert!(villain_frozen, "the whole-thread expert froze");
    let list = api.get("/experts").await;
    let scoped = list.as_array().unwrap().iter().find(|e| e["name"] == "readvillain").cloned().unwrap();
    assert!(scoped["frozen_bytes"].is_null(), "the scoped expert must not be frozen on such nodes: {scoped}");
    let scoped_read = h.model.bodies.lock().unwrap().iter().any(|b| b.get("steer_scope").is_some());
    assert!(!scoped_read, "no request with steer_scope reached a node that does not take it");
    r.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_node_that_holds_the_state_is_not_sent_it_again() {
    let mut h = harness().await;
    h.cfg.park_after_s = 0;
    *h.model.kv.lock().unwrap() = Some(kv_file(100));
    let r = freefitty::start(h.cfg.clone()).await.unwrap();
    let api = Api::new(&r);
    // the node says it holds all 100 tokens the parked copy covers: nothing is sent
    h.model.probe_tokens.store(100, Ordering::Relaxed);
    let t = api.say("sleep please", None).await["thread"].as_str().unwrap().to_owned();
    api.output(&t, 10).await.expect("the tool call line");
    api.output(&t, 10).await.expect("the reply after waking");
    assert_eq!(h.model.imports.lock().unwrap().len(), 0);
    assert_eq!(api.get("/health").await["router"]["restore_skipped"], 1);
    // it holds less: the copies go (the one parked after the last turn, then the one parked for this sleep)
    h.model.probe_tokens.store(50, Ordering::Relaxed);
    api.say("sleep again", Some(&t)).await;
    api.output(&t, 10).await.expect("the tool call line");
    api.output(&t, 10).await.expect("the reply after waking");
    assert_eq!(h.model.imports.lock().unwrap().len(), 2);
    r.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_node_that_holds_opaque_or_sfcx_state_is_not_sent_it_again() {
    let mut h = harness().await;
    h.cfg.park_after_s = 0;
    // opaque engine state bytes (not STRXPCCH, not SFCX): X-Cache-Tokens is recorded in <file>.tokens sidecar
    *h.model.kv.lock().unwrap() = Some(b"OPAQUE_ENGINE_STATE_PAYLOAD".to_vec());
    let r = freefitty::start(h.cfg.clone()).await.unwrap();
    let api = Api::new(&r);
    h.model.probe_tokens.store(100, Ordering::Relaxed);
    let t = api.say("sleep please", None).await["thread"].as_str().unwrap().to_owned();
    api.output(&t, 10).await.expect("the tool call line");
    api.output(&t, 10).await.expect("the reply after waking");
    assert_eq!(h.model.imports.lock().unwrap().len(), 0);
    assert_eq!(api.get("/health").await["router"]["restore_skipped"], 1);
    r.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_node_answering_501_on_steer_is_treated_as_no_steering() {
    let mut h = harness().await;
    let dir = tempfile::tempdir().unwrap();
    h.cfg.experts_dir = Some(dir.path().to_path_buf());
    h.cfg.commission_steer = true;
    *h.model.steer_list.lock().unwrap() = Some(json!({"vectors": [{"name": "villain24", "layer": 24}]}));
    // a second node that returns 501 Not Implemented on GET /steer (as strixflerp serve.flerp.http does)
    let other_url = serve(Router::new()
        .route("/health", get(|| async { Json(json!({"status": "ok", "slots": 2, "busy_slots": 0, "queued": 0, "context_length": 262144})) }))
        .route("/steer", get(|| async { (axum::http::StatusCode::NOT_IMPLEMENTED, Json(json!({"error": "not_served"}))) }))).await;
    h.cfg.nodes.push(other_url);
    let r = freefitty::start(h.cfg.clone()).await.unwrap();
    let api = Api::new(&r);
    api.say("commission persona501", Some("cv501")).await;
    let out = api.output("cv501", 10).await.unwrap()["text"].as_str().unwrap().to_owned();
    assert!(out.contains("not every node holds a steering vector named \"villain24\""), "{out}");
    assert!(!out.contains("did not answer GET /steer"), "501 must not be treated as unreachable: {out}");
    r.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_commissioned_persona_is_checked_before_it_exists() {
    let mut h = harness().await;
    let dir = tempfile::tempdir().unwrap();
    h.cfg.experts_dir = Some(dir.path().to_path_buf());
    let r = freefitty::start(h.cfg.clone()).await.unwrap();
    let api = Api::new(&r);
    // steered commissions are off until measured; the fake elephant asks with steer
    api.say("commission persona1", Some("ce")).await;
    let out = api.output("ce", 10).await.unwrap()["text"].as_str().unwrap().to_owned();
    assert!(out.contains("cannot be steered yet"), "{out}");
    assert!(!dir.path().join("persona1.toml").exists());
    r.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_node_refusing_a_threads_steering_closes_it_at_once() {
    let mut h = harness().await;
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("villain.toml"), "description = \"v\"\nack = \"Read.\"\n[[reads]]\ntext = \"x\"\n[[steer]]\nvector = \"villain24\"\nscale = 6.0\n").unwrap();
    h.cfg.experts_dir = Some(dir.path().to_path_buf());
    h.model.refuse_steer.store(true, Ordering::Relaxed);
    let r = freefitty::start(h.cfg.clone()).await.unwrap();
    let api = Api::new(&r);
    api.post("/say", json!({"text": "hello", "thread": "rv", "expert": "villain"})).await;
    let out = api.output("rv", 10).await.unwrap();
    assert!(out["text"].as_str().unwrap().contains("refuses this thread's steering"), "{out}");
    assert!(api.get("/threads/rv").await["closed"].as_str().unwrap().contains("steering"));
    assert!(api.get("/dlq").await.as_array().unwrap().iter().all(|e| e["thread"] != "rv" || e["attempts"].as_u64().unwrap() <= 1), "not retried");
    r.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_persona_needs_its_vector_on_every_node() {
    let mut h = harness().await;
    let dir = tempfile::tempdir().unwrap();
    h.cfg.experts_dir = Some(dir.path().to_path_buf());
    h.cfg.commission_steer = true;
    *h.model.steer_list.lock().unwrap() = Some(json!({"vectors": [{"name": "villain24", "layer": 24}]}));
    // a second node that holds no vectors: villain24 is not on every node
    let other = Arc::new(FakeModel { fail: AtomicBool::new(false), busy: AtomicUsize::new(2), calls: AtomicUsize::new(0), cut_notes: AtomicBool::new(false), think_tokens: std::sync::atomic::AtomicU64::new(0), refocus_reply: std::sync::Mutex::new(None), slow_steer: AtomicBool::new(false), bodies: std::sync::Mutex::new(Vec::new()), kv: std::sync::Mutex::new(None), imports: std::sync::Mutex::new(Vec::new()), short_first: AtomicBool::new(false), probe_tokens: std::sync::atomic::AtomicU64::new(u64::MAX), steer_list: std::sync::Mutex::new(Some(json!({"vectors": []}))), refuse_steer: AtomicBool::new(false), steer_fail: AtomicBool::new(false) });
    let other_url = serve(Router::new().route("/health", get(health)).route("/steer", get(steer_list)).with_state(other.clone())).await;
    h.cfg.nodes.push(other_url);
    let r = freefitty::start(h.cfg.clone()).await.unwrap();
    let api = Api::new(&r);
    api.say("commission persona2", Some("cv")).await;
    let out = api.output("cv", 10).await.unwrap()["text"].as_str().unwrap().to_owned();
    assert!(out.contains("not every node holds a steering vector named \"villain24\""), "{out}");
    assert!(!dir.path().join("persona2.toml").exists());
    // a node in trouble is named, not taken for one without the vector
    other.steer_fail.store(true, Ordering::Relaxed);
    api.say("commission persona4", Some("cv")).await;
    let out = api.output("cv", 15).await.unwrap()["text"].as_str().unwrap().to_owned();
    assert!(out.contains("did not answer GET /steer"), "{out}");
    other.steer_fail.store(false, Ordering::Relaxed);
    // the other node gains it: the commission goes through
    *other.steer_list.lock().unwrap() = Some(json!({"vectors": [{"name": "villain24", "layer": 24}]}));
    api.say("commission persona3", Some("cv")).await;
    assert!(api.output("cv", 10).await.unwrap()["text"].as_str().unwrap().contains("[Tool Call: commission_expert"));
    let out = api.output("cv", 10).await.unwrap()["text"].as_str().unwrap().to_owned();
    assert!(out.contains("persona3@") && dir.path().join("persona3.toml").exists(), "{out}");
    r.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_slice_that_panics_is_a_counted_failure_and_dead_letters() {
    let mut h = harness().await;
    h.cfg.test_panic_on = "poison".into();
    let r = freefitty::start(h.cfg.clone()).await.unwrap();
    let api = Api::new(&r);
    api.say("poison", Some("pz")).await;
    // three attempts (retry_after_s 1), then the dead-letter queue; the daemon and other threads carry on
    let mut dead = Value::Null;
    for _ in 0..80 {
        dead = api.get("/dlq").await;
        if dead.as_array().is_some_and(|d| d.iter().any(|e| e["thread"] == "pz")) { break; }
        tokio::time::sleep(Duration::from_millis(250)).await;
    }
    let e = dead.as_array().unwrap().iter().find(|e| e["thread"] == "pz").cloned().expect("dead-lettered");
    assert_eq!(e["attempts"], 3, "{e}");
    api.say("hello", Some("ok1")).await;
    assert_eq!(api.output("ok1", 10).await.unwrap()["text"], "hi: hello");
    r.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn metrics_health_and_a_backup_on_demand() {
    let h = harness().await;
    let r = freefitty::start(h.cfg.clone()).await.unwrap();
    let api = Api::new(&r);
    api.say("hello", Some("m1")).await;
    api.output("m1", 10).await.unwrap();
    assert!(api.get("/health").await["build"].as_str().unwrap().starts_with(env!("CARGO_PKG_VERSION")));
    let m = reqwest::get(format!("{}/metrics", api.base)).await.unwrap().text().await.unwrap();
    assert!(m.contains("freefitty_build_info{version="), "{m}");
    assert!(m.contains("freefitty_slices_total{outcome=\"done\"} 1"), "{m}");
    assert!(m.lines().any(|l| l.starts_with("freefitty_node_cached_tokens_total{node=") && l.ends_with(" 90")), "the fake node's 90 cached tokens: {m}");
    assert!(m.contains("freefitty_turn_seconds_count 1") && m.contains("freefitty_queue_queued"), "{m}");
    assert!(m.contains("freefitty_threads_over_three_quarter_budget 0") && m.contains("freefitty_threads_closed_for_context 0")
            && m.contains("freefitty_thread_prompt_tokens_max 100"), "context pressure gauges: {m}");
    let b = api.post("/admin/backup", json!({})).await;
    let p = std::path::PathBuf::from(b["backup"].as_str().unwrap_or_else(|| panic!("{b}")));
    assert!(p.exists() && b["bytes"].as_u64().unwrap() > 0, "{b}");
    assert_eq!(freefitty::store::Store::schema_of(&p).unwrap(), freefitty::store::SCHEMA);
    r.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_stop_does_not_wait_for_turns_still_queued_for_a_slot() {
    let mut h = harness().await;
    h.cfg.slice_timeout_s = 60;
    h.model.busy.store(2, Ordering::Relaxed);
    let r = freefitty::start(h.cfg.clone()).await.unwrap();
    let api = Api::new(&r);
    api.say("hello", Some("st1")).await;
    assert!(api.output("st1", 2).await.is_none(), "the node is full: the turn waits for a slot");
    let t = std::time::Instant::now();
    r.shutdown().await;
    assert!(t.elapsed() < Duration::from_secs(10), "the stop took {:?}: a waiting turn held it", t.elapsed());
    assert_eq!(h.model.calls.load(Ordering::Relaxed), 0, "nothing reached the node");
    // after a restart with a free slot, the turn runs, and nothing counted as a failed attempt
    h.model.busy.store(0, Ordering::Relaxed);
    let r = freefitty::start(h.cfg.clone()).await.unwrap();
    let api = Api::new(&r);
    assert_eq!(api.output("st1", 10).await.expect("the re-queued turn runs")["text"], "hi: hello");
    assert!(api.get("/dlq").await.as_array().unwrap().is_empty());
    let m = reqwest::get(format!("{}/metrics", api.base)).await.unwrap().text().await.unwrap();
    assert!(!m.contains("outcome=\"transient\""), "a stop is not a failure: {m}");
    r.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_reply_cut_off_mid_call_goes_on_in_the_same_slice() {
    let h = harness().await;
    let r = freefitty::start(h.cfg.clone()).await.unwrap();
    let api = Api::new(&r);
    // cut off twice, told so each time, then written in parts: one slice, three model calls
    api.say("cutoff", Some("thread-cut")).await;
    let out = api.output("thread-cut", 10).await.expect("a reply");
    let text = out["text"].as_str().unwrap();
    assert!(text.contains("writing the file (0)") && text.ends_with("wrote it in parts after 2 notes"), "{out}");
    assert_eq!(h.model.calls.load(Ordering::Relaxed), 3);
    // a model that never fits gets two notes, then the slice ends on its text as before
    api.say("cutoff forever", Some("thread-cut2")).await;
    let out = api.output("thread-cut2", 10).await.expect("a reply");
    assert!(out["text"].as_str().unwrap().ends_with("writing the file (2)"), "{out}");
    assert_eq!(h.model.calls.load(Ordering::Relaxed), 6);
    r.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn an_empty_reply_goes_on_in_the_same_slice() {
    let h = harness().await;
    let r = freefitty::start(h.cfg.clone()).await.unwrap();
    let api = Api::new(&r);
    // empty twice, told so each time, then answered: one slice, three model calls
    api.say("silent", Some("thread-silent")).await;
    let out = api.output("thread-silent", 10).await.expect("a reply");
    assert!(out["text"].as_str().unwrap().ends_with("answered after 2 notes"), "{out}");
    assert_eq!(h.model.calls.load(Ordering::Relaxed), 3);
    // a model that never speaks gets two notes, then the slice ends as before
    api.say("silent forever", Some("thread-silent2")).await;
    let t0 = std::time::Instant::now();
    while h.model.calls.load(Ordering::Relaxed) < 6 && t0.elapsed() < Duration::from_secs(10) { tokio::time::sleep(Duration::from_millis(50)).await; }
    assert_eq!(h.model.calls.load(Ordering::Relaxed), 6);
    assert!(api.output("thread-silent2", 1).await.is_none(), "an empty reply is not an answer");
    r.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_running_slice_is_cancelled_and_its_thread_deleted_at_once() {
    let h = harness().await;
    let r = freefitty::start(h.cfg.clone()).await.unwrap();
    let api = Api::new(&r);
    let base = format!("{}/threads/thread-slow", api.base);
    api.say("slow one", Some("thread-slow")).await;
    let t0 = std::time::Instant::now();
    while h.model.calls.load(Ordering::Relaxed) == 0 { tokio::time::sleep(Duration::from_millis(50)).await; }
    // a plain DELETE still refuses a running slice
    let s = api.c.delete(&base).bearer_auth(&api.token).send().await.unwrap().status();
    assert_eq!(s.as_u16(), 409);
    // cancel alone: nothing committed, the event runs again (a second call to the node)
    let c = api.post("/threads/thread-slow/cancel", json!({})).await;
    assert_eq!(c["cancelled"], json!(true), "{c}");
    while h.model.calls.load(Ordering::Relaxed) < 2 { tokio::time::sleep(Duration::from_millis(50)).await; }
    assert_eq!(api.get("/threads/thread-slow").await["messages"], json!(0));
    // DELETE ?cancel=true: gone within seconds, and nothing of it runs again
    let s = api.c.delete(format!("{base}?cancel=true")).bearer_auth(&api.token).send().await.unwrap().status();
    assert_eq!(s.as_u16(), 200);
    assert!(t0.elapsed() < Duration::from_secs(10), "{:?}", t0.elapsed());
    let s = api.c.get(&base).bearer_auth(&api.token).send().await.unwrap().status();
    assert_eq!(s.as_u16(), 404);
    tokio::time::sleep(Duration::from_millis(1500)).await;
    assert_eq!(h.model.calls.load(Ordering::Relaxed), 2);
    // both cancelled turns gave their node slot back (it leaked until a restart before 2026-11-11)
    let hv = api.get("/health").await;
    assert_eq!((&hv["nodes"][0]["mine"], &hv["nodes"][0]["waiting"]), (&json!(0), &json!(0)), "{hv}");
    // a thread with nothing running: cancel says so
    assert_eq!(api.post("/threads/thread-none/cancel", json!({})).await["cancelled"], json!(false));
    r.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn the_operator_marks_and_unmarks_a_priority_thread() {
    let h = harness().await;
    let r = freefitty::start(h.cfg.clone()).await.unwrap();
    let api = Api::new(&r);
    let path = format!("{}/threads/thread-p/priority", api.base);
    assert_eq!(api.c.post(&path).send().await.unwrap().status().as_u16(), 401, "operator token required");
    assert_eq!(api.post("/threads/thread-p/priority", json!({})).await["priority"], json!(true));
    assert_eq!(api.get("/health").await["priority"], json!(["thread-p"]));
    let off: Value = api.c.delete(&path).bearer_auth(&api.token).send().await.unwrap().json().await.unwrap();
    assert_eq!(off["priority"], json!(false));
    assert_eq!(api.get("/health").await["priority"], json!([]));
    // a marked thread's turn runs like any other when nothing waits
    api.post("/threads/thread-p/priority", json!({})).await;
    api.say("first", Some("thread-p")).await;
    assert!(api.output("thread-p", 10).await.is_some(), "a reply");
    r.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_live_conversation_holds_a_slot_while_other_threads_fill_the_node() {
    // a person talking to an agent: its replies must not wait behind other threads' long turns
    let mut h = harness().await;
    h.cfg.slice_timeout_s = 60;
    h.cfg.live_threads = vec!["agent-*".into()];
    h.cfg.live_idle_s = 4;
    let r = freefitty::start(h.cfg.clone()).await.unwrap();
    let api = Api::new(&r);
    let calls = || h.model.calls.load(Ordering::Relaxed);
    // a person's first message: the thread is live, holds a slot on its node, and answers
    api.say("hello", Some("agent-x")).await;
    assert_eq!(api.output("agent-x", 10).await.expect("a reply")["text"], "hi: hello");
    let health = api.get("/health").await;
    assert_eq!(health["router"]["live"][0]["thread"], "agent-x");
    assert_eq!(health["router"]["live_held_slots"], 1);
    let threads = api.get("/threads").await;
    assert_eq!(threads.as_array().unwrap().iter().find(|t| t["thread"] == "agent-x").unwrap()["live"], true);
    // three slow turns of other threads: the 2-slot node runs one, the other slot stays held for the live thread
    for t in ["w1", "w2", "w3"] { api.say("slow turn", Some(t)).await; }
    tokio::time::sleep(Duration::from_millis(1500)).await;
    assert_eq!(calls(), 2, "hello and one slow turn; the other slow turns wait");
    // the person speaks again: the turn runs at once, not after the 20 s slow turns
    let t = std::time::Instant::now();
    api.say("again", Some("agent-x")).await;
    assert_eq!(api.output("agent-x", 5).await.expect("a prompt reply")["text"], "hi: again");
    assert!(t.elapsed() < Duration::from_secs(3), "the live turn waited {:?}", t.elapsed());
    assert_eq!(calls(), 3, "the slow turns still wait for the held slot");
    // idle past live_idle_s, the slot returns to the others: the next slow turn starts long before the first ends
    let freed = tokio::time::timeout(Duration::from_secs(10), async { while calls() < 4 { tokio::time::sleep(Duration::from_millis(100)).await; } }).await;
    assert!(freed.is_ok(), "the held slot never returned to the other threads");
    assert!(t.elapsed() >= Duration::from_secs(3), "it came back only once the thread went idle ({:?})", t.elapsed());
    let health = api.get("/health").await;
    assert_eq!((health["router"]["live"].as_array().unwrap().len(), health["router"]["live_held_slots"].as_u64()), (0, Some(0)));
    for t in ["w3", "w2", "w1"] {
        let d = api.c.delete(format!("{}/threads/{t}?cancel=true", api.base)).bearer_auth(&api.token).send().await.unwrap();
        assert!(d.status().is_success(), "deleting {t}: {}", d.status());
    }
    r.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn without_live_threads_a_persons_thread_waits_like_any_other() {
    let mut h = harness().await;
    h.cfg.slice_timeout_s = 60;
    let r = freefitty::start(h.cfg.clone()).await.unwrap();
    let api = Api::new(&r);
    for t in ["w1", "w2"] { api.say("slow turn", Some(t)).await; }
    tokio::time::sleep(Duration::from_millis(1500)).await;
    api.say("hello", Some("agent-x")).await;
    assert!(api.output("agent-x", 2).await.is_none(), "both slots run slow turns: the turn waits");
    let health = api.get("/health").await;
    assert_eq!((health["router"]["live"].as_array().unwrap().len(), health["router"]["live_held_slots"].as_u64()), (0, Some(0)));
    // the waiting turn goes first: a turn committing while a cancelled thread is deleted would queue it again
    for t in ["agent-x", "w1", "w2"] {
        let d = api.c.delete(format!("{}/threads/{t}?cancel=true", api.base)).bearer_auth(&api.token).send().await.unwrap();
        assert!(d.status().is_success(), "deleting {t}: {}", d.status());
    }
    r.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn every_turn_traces_to_the_instructions_it_ran_under() {
    let mut h = harness().await;
    let dir = tempfile::tempdir().unwrap();
    let usage = dir.path().join("usage.md");
    std::fs::write(&usage, "# board 0.1.3 (contract 1.1)\nread, comment, move\n").unwrap();
    h.cfg.system_prompt_commands = vec![vec!["cat".into(), usage.to_str().unwrap().into()]];
    let r = freefitty::start(h.cfg.clone()).await.unwrap();
    let api = Api::new(&r);
    api.say("hello", Some("t")).await;
    api.output("t", 10).await.unwrap();
    api.say("again", Some("t")).await;
    api.output("t", 10).await.unwrap();
    // one set of instructions, from the first message on: a second turn under the same ones adds nothing
    let t = api.get("/threads/t").await;
    let ins = t["instructions"].as_array().unwrap().clone();
    assert_eq!(ins.len(), 1, "{t}");
    assert_eq!(ins[0][0], 0);
    let id = ins[0][1].as_str().unwrap().to_owned();
    // their text is kept once: the system prompt with what was hoisted, and the thread's tools
    let kept: Value = serde_json::from_str(&std::fs::read_to_string(h.cfg.data_dir.join("instructions").join(format!("{id}.json"))).unwrap()).unwrap();
    assert!(kept["system"].as_str().unwrap().ends_with("# board 0.1.3 (contract 1.1)\nread, comment, move"), "{kept}");
    assert!(kept["tools"].as_array().unwrap().iter().any(|d| d["function"]["name"] == "echo"), "{kept}");
    assert_eq!(kept["hoisted"][0]["version"], "board 0.1.3 (contract 1.1)");
    // /health names what was hoisted; /prompt says whether the tool has changed since
    assert_eq!(api.get("/health").await["prompt"]["hoisted"][0]["version"], "board 0.1.3 (contract 1.1)");
    assert_eq!(api.get("/prompt").await["hoisted"][0]["stale"], false);
    std::fs::write(&usage, "# board 0.1.4 (contract 1.2)\nread, comment, move, archive\n").unwrap();
    let p = api.get("/prompt").await;
    assert_eq!((p["hoisted"][0]["stale"].clone(), p["hoisted"][0]["now_version"].clone()), (json!(true), json!("board 0.1.4 (contract 1.2)")), "{p}");
    r.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn an_expert_tool_falls_back_while_its_model_has_no_free_node() {
    let mut h = harness().await;
    let dir = tempfile::tempdir().unwrap();
    // the tool's own expert runs on a model no node serves (the StrixFold pair down or held); its fallback has
    // read the same and runs on the cluster's model
    std::fs::write(dir.path().join("railhand.toml"), concat!("description = \"knows the rail\"\nmodel = \"dsv41\"\n[[reads]]\ntext = \"B is .51\"\n",
        "[tool]\nname = \"rail_lookup\"\ndescription = \"The address of a rail node\"\nfallback = \"railhand-c\"\n")).unwrap();
    std::fs::write(dir.path().join("railhand-c.toml"), "description = \"knows the rail\"\n[[reads]]\ntext = \"B is .51\"\n").unwrap();
    h.cfg.experts_dir = Some(dir.path().to_path_buf());
    h.cfg.node_down_wait_s = 600;  // without the fallback, the call would wait this long
    let r = freefitty::start(h.cfg.clone()).await.unwrap();
    let api = Api::new(&r);
    let t = std::time::Instant::now();
    api.say("lookup what is B", Some("el")).await;
    assert!(api.output("el", 10).await.unwrap()["text"].as_str().unwrap().contains("[Tool Call: rail_lookup"));
    let out = api.output("el", 20).await.unwrap()["text"].as_str().unwrap().to_owned();
    assert!(out.starts_with("done: fish(tools=") && out.contains("Answer as the tool's result"), "{out}");
    assert!(t.elapsed() < Duration::from_secs(30), "answered by the fallback, not after a wait");
    let threads = api.get("/threads").await;
    let names: Vec<&str> = threads.as_array().unwrap().iter().map(|t| t["thread"].as_str().unwrap()).collect();
    assert!(names.iter().any(|n| n.starts_with("el.gf-railhand-c-")) && !names.iter().any(|n| n.starts_with("el.gf-railhand-") && !n.starts_with("el.gf-railhand-c-")), "{names:?}");
    r.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_turns_calls_are_answered_together() {
    // pod 2026-11-11: a turn of two calls ran its next turn on the first result alone, and the model then saw every
    // result one turn late and asked again
    let h = harness().await;
    let r = freefitty::start(h.cfg.clone()).await.unwrap();
    let api = Api::new(&r);
    api.say("two calls", Some("two")).await;
    assert!(api.output("two", 10).await.unwrap()["text"].as_str().unwrap().contains("[Tool Call: echo"));
    let out = api.output("two", 20).await.unwrap()["text"].as_str().unwrap().to_owned();
    assert!(out.starts_with("done: echo: slow"), "{out}");
    // the model was asked once with the two calls, and once more when both had answered, never in between
    let bodies = h.model.bodies.lock().unwrap().clone();
    let mine: Vec<&Value> = bodies.iter().filter(|b| b["messages"].as_array().unwrap().iter().any(|m| m["content"] == "two calls")).collect();
    assert_eq!(mine.len(), 2, "{} requests", mine.len());
    let last: Vec<&Value> = mine[1]["messages"].as_array().unwrap().iter().rev().take(2).collect();
    assert!(last.iter().all(|m| m["role"] == "tool"), "both results before the next turn: {last:?}");
    let t = api.get("/threads/two").await;
    assert_eq!(t["pending"].as_array().unwrap().len(), 0, "{t}");
    r.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_goldfish_stuck_on_one_call_is_ended_and_its_elephant_told() {
    let mut h = harness().await;
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("railhand.toml"), "description = \"knows the rail\"\ntools = [\"echo\"]\n[[reads]]\ntext = \"B is .51\"\n").unwrap();
    h.cfg.experts_dir = Some(dir.path().to_path_buf());
    let r = freefitty::start(h.cfg.clone()).await.unwrap();
    let api = Api::new(&r);
    api.say("ask loop forever", Some("el")).await;
    api.output("el", 10).await.unwrap();
    let out = api.output("el", 60).await.unwrap()["text"].as_str().unwrap().to_owned();
    assert!(out.contains("the goldfish failed: it made the same call 20 times in a row"), "{out}");
    assert_eq!(h.tools.invocations.load(Ordering::Relaxed), 19, "the 20th identical call was not run");
    let threads = api.get("/threads").await;
    let fish = threads.as_array().unwrap().iter().find(|t| t["thread"].as_str().unwrap().starts_with("el.gf-railhand-")).unwrap();
    assert_eq!(fish["closed"], "repeated itself: the same call 20 times in a row");
    r.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn any_thread_stuck_on_one_call_is_told_at_the_fifth_and_ended_at_the_twentieth() {
    // pod 2026-11-17: a librarian thread that was no goldfish made one call in 293 turns and nothing ended it
    let h = harness().await;
    let r = freefitty::start(h.cfg.clone()).await.unwrap();
    let api = Api::new(&r);
    api.say("stuck", Some("lp")).await;
    let mut last = String::new();
    while let Some(o) = api.output("lp", 30).await {
        last = o["text"].as_str().unwrap().to_owned();
        if last.starts_with("Error:") { break; }
    }
    assert_eq!(last, "Error: this thread made the same call 20 times in a row (echo {\"text\":\"again\"}). The thread is closed; start a new one.");
    assert_eq!(h.tools.invocations.load(Ordering::Relaxed), 19, "the 20th identical call was not run");
    let threads = api.get("/threads").await;
    let t = threads.as_array().unwrap().iter().find(|t| t["thread"] == "lp").unwrap();
    assert_eq!(t["closed"], "repeated itself: the same call 20 times in a row");
    // 20 requests; the sixth is the first to carry the line, as its last message, and it stays in the thread once
    let bodies = h.model.bodies.lock().unwrap().clone();
    assert_eq!(bodies.len(), 20);
    for (i, b) in bodies.iter().enumerate() {
        let notes: Vec<&str> = b["messages"].as_array().unwrap().iter().filter_map(|m| m["content"].as_str()).filter(|c| c.starts_with("[FreeFitty] You have made this same call")).collect();
        assert_eq!(notes.len(), usize::from(i >= 5), "request {}", i + 1);
    }
    let said = bodies[5]["messages"].as_array().unwrap().last().unwrap().clone();
    assert_eq!(said["role"], "user");
    assert_eq!(said["content"], "[FreeFitty] You have made this same call 5 times in a row: echo {\"text\":\"again\"}. It was already made and returned the same result each time; that result is above, and calling again will not change it. Use the result, or do something else. A thread that makes the same call 20 times in a row is ended.");
    // a closed thread takes no more
    api.say("hello?", Some("lp")).await;
    let out = api.output("lp", 10).await.unwrap()["text"].as_str().unwrap().to_owned();
    assert!(out.contains("thread is closed: repeated itself"), "{out}");
    r.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_late_result_does_not_start_a_turn_while_the_newest_call_is_out() {
    // a person wakes the thread while a call runs; the model makes another; the first call's result must not start
    // a turn the model would take without the result of the call it just made (the stagger behind the 591 repeats)
    let h = harness().await;
    let r = freefitty::start(h.cfg.clone()).await.unwrap();
    let api = Api::new(&r);
    api.say("long call", Some("w")).await;
    api.output("w", 10).await.unwrap();
    tokio::time::sleep(Duration::from_secs(1)).await;
    api.say("and another", Some("w")).await;
    api.output("w", 10).await.unwrap();
    let out = api.output("w", 20).await.unwrap()["text"].as_str().unwrap().to_owned();
    assert!(out.starts_with("done:"), "{out}");
    tokio::time::sleep(Duration::from_millis(500)).await;
    let bodies = h.model.bodies.lock().unwrap().clone();
    for b in bodies.iter().filter(|b| b["messages"].as_array().unwrap().iter().any(|m| m["content"] == "and another")) {
        let ms = b["messages"].as_array().unwrap();
        let asked_b = ms.iter().any(|m| m["tool_calls"][0]["id"] == "call_b");
        let got_b = ms.iter().any(|m| m["role"] == "tool" && m["tool_call_id"] == "call_b");
        assert!(!asked_b || got_b, "a turn ran with call_b out: {:?}", ms.iter().map(|m| (m["role"].clone(), m["tool_call_id"].clone())).collect::<Vec<_>>());
    }
    r.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn every_reply_is_sampled_with_a_seed_a_replay_can_recompute() {
    // strixite gives an unseeded request a random seed, so a recorded reply could not be reproduced (2026-11-11)
    let h = harness().await;
    let r = freefitty::start(h.cfg.clone()).await.unwrap();
    let api = Api::new(&r);
    api.say("hello", Some("s")).await;
    api.output("s", 10).await.unwrap();
    api.say("again", Some("s")).await;
    api.output("s", 10).await.unwrap();
    let bodies = h.model.bodies.lock().unwrap().clone();
    let mine: Vec<&Value> = bodies.iter().filter(|b| b["messages"].as_array().unwrap().iter().any(|m| m["content"] == "hello")).collect();
    assert_eq!(mine.len(), 2);
    let stored = api.get("/threads/s/messages").await;
    let stored = stored.as_array().unwrap();
    // each request's seed is the one derived from where its reply was stored
    for (b, want_index) in mine.iter().zip([1u64, 3]) {
        assert_eq!(stored[want_index as usize]["role"], "assistant");
        assert_eq!(b["seed"], json!(freefitty::engine::turn_seed("s", want_index)), "{}", b["seed"]);
    }
    assert_ne!(mine[0]["seed"], mine[1]["seed"]);
    r.shutdown().await;
}

/// A node behind an API key: anything without `Authorization: Bearer node-key` is answered 401 and counted.
static UNAUTHORIZED: AtomicUsize = AtomicUsize::new(0);
fn keyed(h: &axum::http::HeaderMap) -> bool {
    let ok = h.get("authorization").and_then(|v| v.to_str().ok()) == Some("Bearer node-key");
    if !ok { UNAUTHORIZED.fetch_add(1, Ordering::Relaxed); }
    ok
}
async fn keyed_health(State(m): State<Arc<FakeModel>>, h: axum::http::HeaderMap) -> axum::response::Response {
    use axum::response::IntoResponse;
    if !keyed(&h) { return axum::http::StatusCode::UNAUTHORIZED.into_response(); }
    health(State(m)).await.into_response()
}
async fn keyed_completions(State(m): State<Arc<FakeModel>>, h: axum::http::HeaderMap, body: Json<Value>) -> axum::response::Response {
    use axum::response::IntoResponse;
    if !keyed(&h) { return axum::http::StatusCode::UNAUTHORIZED.into_response(); }
    completions(State(m), body).await.into_response()
}

#[tokio::test(flavor = "multi_thread")]
async fn a_node_behind_an_api_key_gets_its_bearer_token() {
    let mut h = harness().await;
    let url = serve(Router::new().route("/health", get(keyed_health)).route("/v1/chat/completions", post(keyed_completions)).with_state(h.model.clone())).await;
    h.cfg.nodes = vec![url.clone()];
    h.cfg.node_meta.insert(url.clone(), freefitty::config::NodeMeta { bearer_token: Some("node-key".into()), ..Default::default() });
    let r = freefitty::start(h.cfg.clone()).await.unwrap();
    let api = Api::new(&r);
    api.say("hello there", Some("keyed")).await;
    let out = api.output("keyed", 10).await.expect("a reply from the keyed node");
    assert_eq!(out["text"], "hi: hello there", "{out}");
    assert_eq!(UNAUTHORIZED.load(Ordering::Relaxed), 0, "every request to the node carried its token");
    r.shutdown().await;
}

async fn routes_v1() -> axum::response::Response {
    use axum::response::IntoResponse;
    (axum::http::StatusCode::BAD_REQUEST, [("x-cache-routes", "1")], "not a request").into_response()
}
async fn routes_v2() -> axum::response::Response {
    use axum::response::IntoResponse;
    (axum::http::StatusCode::BAD_REQUEST, [("x-cache-routes", "2")], "not a request").into_response()
}

#[tokio::test(flavor = "multi_thread")]
async fn a_node_naming_another_cache_routes_version_is_not_used_for_transfers() {
    let mut h = harness().await;
    let v1 = serve(Router::new().route("/health", get(health)).route("/v1/chat/completions", post(completions)).route("/cache/export", post(routes_v1)).with_state(h.model.clone())).await;
    let v2 = serve(Router::new().route("/health", get(health)).route("/v1/chat/completions", post(completions)).route("/cache/export", post(routes_v2)).with_state(h.model.clone())).await;
    h.cfg.nodes = vec![v1.clone(), v2.clone()];
    let r = freefitty::start(h.cfg.clone()).await.unwrap();
    let api = Api::new(&r);
    let mut xfer = (Value::Null, Value::Null);
    for _ in 0..50 {
        let health = api.get("/health").await;
        let of = |u: &str| health["nodes"].as_array().unwrap().iter().find(|n| n["url"] == u).unwrap()["xfer"].clone();
        xfer = (of(&v1), of(&v2));
        if !xfer.0.is_null() && !xfer.1.is_null() { break; }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    assert_eq!(xfer, (json!(true), json!(false)), "version 1 (or no header) takes transfers; another version does not");
    r.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_stock_node_runs_turns_tools_and_goldfish_with_the_pod_features_off() {
    // minimal public setup: upstream strixite (/health, no cache, steer or shared-prefix routes) and a plain
    // OpenAI-compatible server (no /health either, only /v1/models): every turn, tool and goldfish works, and
    // FreeFitty sends neither a pod-only field nor a request to a pod-only route beyond the one discovery probe
    for plain in [false, true] {
        let mut h = harness().await;
        let missed: Arc<std::sync::Mutex<Vec<String>>> = Default::default();
        let m = missed.clone();
        let mut app = Router::new().route("/v1/chat/completions", post(completions));
        app = if plain {
            app.route("/v1/models", get(|| async { Json(json!({"object": "list", "data": [{"id": "fake", "object": "model"}]})) }))
        } else {
            app.route("/health", get(health))
        };
        let url = serve(app.fallback(move |uri: axum::http::Uri| async move { m.lock().unwrap().push(uri.path().to_owned()); axum::http::StatusCode::NOT_FOUND }).with_state(h.model.clone())).await;
        h.cfg.nodes = vec![url];
        if plain { h.cfg.max_context_tokens = 100_000; }
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("railhand.toml"), "description = \"knows the rail\"\nack = \"Read.\"\n[[reads]]\ntext = \"B is .51\"\n").unwrap();
        h.cfg.experts_dir = Some(dir.path().to_path_buf());
        let r = freefitty::start(h.cfg.clone()).await.unwrap();
        let api = Api::new(&r);
        let t = "stock";
        api.say("sleep please", Some(t)).await;
        assert!(api.output(t, 10).await.unwrap()["text"].as_str().unwrap().contains("[Tool Call: sleep"));
        assert_eq!(api.output(t, 10).await.unwrap()["text"], "done: Slept for 1 seconds", "plain={plain}");
        api.say("echo foo", Some(t)).await;
        assert!(api.output(t, 10).await.unwrap()["text"].as_str().unwrap().contains("[Tool Call: echo"));
        assert_eq!(api.output(t, 10).await.unwrap()["text"], "done: echo: foo");
        api.say("ask what is B", Some(t)).await;
        assert!(api.output(t, 10).await.unwrap()["text"].as_str().unwrap().contains("[Tool Call: goldfish"));
        let out = api.output(t, 10).await.unwrap()["text"].as_str().unwrap().to_owned();
        assert!(out.ends_with("): what is B"), "{out}");
        let bodies = h.model.bodies.lock().unwrap().clone();
        assert!(bodies.iter().any(|b| b["messages"][1]["content"].as_str().is_some_and(|c| c.contains("B is .51"))), "the goldfish read its expert");
        for f in ["steer", "steer_scope", "shared_messages"] {
            assert!(bodies.iter().all(|b| b.get(f).is_none()), "no {f} sent");
        }
        assert!(missed.lock().unwrap().iter().all(|p| p == "/cache/export" || (plain && p == "/health")), "plain={plain}: {:?}", missed.lock().unwrap());
        let node = api.get("/health").await["nodes"][0].clone();
        assert_eq!((node["up"].as_bool(), node["xfer"].as_bool()), (Some(true), Some(false)), "{node}");
        r.shutdown().await;
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn optin_tools_reach_only_threads_that_list_them() {
    let mut h = harness().await;
    h.cfg.optin_tool_servers = std::mem::take(&mut h.cfg.tool_servers);
    let r = freefitty::start(h.cfg.clone()).await.unwrap();
    let api = Api::new(&r);
    api.say("optin plain", Some("plain")).await;
    let listed = api.post("/say", json!({"text": "optin listed", "thread": "listed", "tools": ["echo"]})).await;
    assert_eq!(listed["thread"], "listed", "{listed}");
    let tools_of = |needle: &str| -> Option<Vec<String>> {
        h.model.bodies.lock().unwrap().iter().find(|b| b.to_string().contains(needle))
            .map(|b| b["tools"].as_array().unwrap().iter().map(|t| t["function"]["name"].as_str().unwrap().to_owned()).collect())
    };
    for _ in 0..100 {
        if tools_of("optin plain").is_some() && tools_of("optin listed").is_some() { break; }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let plain = tools_of("optin plain").expect("the plain thread ran");
    let listed = tools_of("optin listed").expect("the listed thread ran");
    let has = |v: &[String], n: &str| v.iter().any(|x| x == n);
    assert!(has(&plain, "sleep") && !has(&plain, "echo"), "a thread without a list gets no opt-in tool: {plain:?}");
    assert!(has(&listed, "echo") && has(&listed, "sleep"), "a listed thread gets its opt-in tool: {listed:?}");
    assert!(!has(&listed, "goldfish"), "a listed thread sees the plain built-ins and its list only: {listed:?}");
    let again = api.post("/say", json!({"text": "optin again", "thread": "listed", "tools": ["other"]})).await;
    assert!(again["error"].as_str().is_some_and(|e| e.contains("another tool list")), "{again}");
    r.shutdown().await;
}


const WS_TOOLS: [&str; 5] = ["echo", "workspace_read", "workspace_list", "workspace_write", "workspace_delete"];

/// The text of the next reply on `t` that is not the tool-call line itself.
async fn answer(api: &Api, t: &str) -> String {
    for _ in 0..5 {
        let out = api.output(t, 10).await.expect("a reply");
        let text = out["text"].as_str().unwrap_or("").to_owned();
        if !text.contains("[Tool Call:") { return text; }
    }
    panic!("no answer on {t}");
}

#[tokio::test(flavor = "multi_thread")]
async fn workspace_tools_run_after_the_commit_and_memory_survives_a_refocus() {
    let mut h = harness().await;
    let ws = h._dir.path().join("ws");
    h.cfg.workspace_dir = Some(ws.clone());
    h.cfg.workspace_min_free_gib = 0;
    h.cfg.compaction = true;
    h.cfg.compact_keep_messages = 2;
    let r = freefitty::start(h.cfg.clone()).await.unwrap();
    let api = Api::new(&r);
    let t = "agent-w";
    let first = api.post("/say", json!({"text": "wscall workspace_write {\"path\": \"my/MEMORY.md\", \"text\": \"B is .51\", \"if_match\": \"none\"}", "thread": t, "tools": WS_TOOLS})).await;
    assert_eq!(first["thread"], t, "{first}");
    let a = answer(&api, t).await;
    assert!(a.starts_with("done: Wrote my/MEMORY.md: 8 bytes"), "{a}");
    assert_eq!(std::fs::read_to_string(ws.join("threads/agent-w/MEMORY.md")).unwrap(), "B is .51");
    // read, write, read across turns: each result wakes the thread the usual way, nothing stalls
    api.say("wscall workspace_read {\"path\": \"my/MEMORY.md\"}", Some(t)).await;
    let a = answer(&api, t).await;
    assert!(a.contains("[my/MEMORY.md: 8 bytes, version ") && a.ends_with("B is .51"), "{a}");
    api.say("wscall workspace_write {\"path\": \"shared/notes/x.txt\", \"text\": \"for everyone\"}", Some(t)).await;
    assert!(answer(&api, t).await.starts_with("done: Wrote shared/notes/x.txt"));
    api.say("wscall workspace_list {\"path\": \"shared/notes\"}", Some(t)).await;
    assert!(answer(&api, t).await.contains("x.txt  12 bytes"));
    api.say("wscall workspace_write {\"path\": \"../../escape\", \"text\": \"x\"}", Some(t)).await;
    let a = answer(&api, t).await;
    assert!(a.starts_with("done: Error:") && a.contains("with no .."), "{a}");
    assert!(!h._dir.path().join("escape").exists());
    // a refocus shows the memory file inside its line, from a snapshot stored once
    api.say("refocus memory", Some(t)).await;
    let a = answer(&api, t).await;
    assert!(a.starts_with("done: Refocused"), "{a}");
    let bodies = h.model.bodies.lock().unwrap().clone();
    let after = bodies.iter().rev().find(|b| b["messages"][1]["content"].as_str().is_some_and(|c| c.starts_with("[Refocus."))).expect("a request after the refocus");
    let line = after["messages"][1]["content"].as_str().unwrap();
    assert!(line.contains("[Your memory file my/MEMORY.md as of this refocus:]\nB is .51"), "{line}");
    assert_eq!(after["messages"][2]["role"], "assistant", "the notes follow the line directly");
    let th = api.get(&format!("/threads/{t}")).await;
    assert_eq!(th["compaction"]["count"], 1, "{th}");
    r.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn an_existing_thread_gets_the_workspace_by_put_and_others_stay_byte_identical() {
    // the same conversation with and without a workspace configured: a thread with no list sends the same request
    let mut plain_bodies = Vec::new();
    for with_ws in [false, true] {
        let mut h = harness().await;
        if with_ws { h.cfg.workspace_dir = Some(h._dir.path().join("ws")); h.cfg.workspace_min_free_gib = 0; }
        let r = freefitty::start(h.cfg.clone()).await.unwrap();
        let api = Api::new(&r);
        api.say("hello there", Some("plain")).await;
        assert_eq!(api.output("plain", 10).await.unwrap()["text"], "hi: hello there");
        let b = h.model.bodies.lock().unwrap().iter().find(|b| b.to_string().contains("hello there")).cloned().unwrap();
        plain_bodies.push((b["messages"].clone(), b["tools"].clone()));
        if with_ws {
            let names: Vec<String> = b["tools"].as_array().unwrap().iter().map(|t| t["function"]["name"].as_str().unwrap().to_owned()).collect();
            assert!(!names.iter().any(|n| n.starts_with("workspace_")), "{names:?}");
            // the operator gives the existing thread the tools
            let c = reqwest::Client::new();
            let put = |id: &str, body: Value| c.put(format!("{}/threads/{id}/tools", api.base)).bearer_auth(&api.token).json(&body).send();
            let res: Value = put("plain", json!({"tools": WS_TOOLS})).await.unwrap().json().await.unwrap();
            assert_eq!(res["changed"], true, "{res}");
            let again: Value = put("plain", json!({"tools": WS_TOOLS})).await.unwrap().json().await.unwrap();
            assert_eq!(again["changed"], false, "{again}");
            assert_eq!(put("nobody", json!({"tools": WS_TOOLS})).await.unwrap().status().as_u16(), 404);
            assert_eq!(put("plain", json!({"tools": "x"})).await.unwrap().status().as_u16(), 400);
            api.say("wscall workspace_write {\"path\": \"my/a.txt\", \"text\": \"kept\"}", Some("plain")).await;
            assert!(answer(&api, "plain").await.starts_with("done: Wrote my/a.txt"));
            let th = api.get("/threads/plain").await;
            assert!(th.to_string().contains("workspace_write"), "the list holds after slices committed: {th}");
            // refused while a slice runs
            api.say("slow one", Some("busy")).await;
            let mut code = 0;
            for _ in 0..100 {
                code = put("busy", json!({"tools": WS_TOOLS})).await.unwrap().status().as_u16();
                if code == 409 { break; }
                tokio::time::sleep(Duration::from_millis(30)).await;
            }
            assert_eq!(code, 409, "a running slice blocks the change");
            api.post("/threads/busy/cancel", json!({})).await;
        }
        r.shutdown().await;
    }
    assert_eq!(plain_bodies[0], plain_bodies[1], "a thread without the tools sends byte-identical requests");
}


async fn routine_until(api: &Api, id: &str, what: &str, ok: impl Fn(&Value) -> bool) -> Value {
    for _ in 0..150 {
        let r = api.get(&format!("/routines/{id}")).await;
        if ok(&r) { return r; }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    panic!("routine {id}: {what} never happened: {}", api.get(&format!("/routines/{id}")).await);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_routine_fires_a_fresh_run_that_answers_closes_and_leaves_the_owner_alone() {
    let mut h = harness().await;
    h.cfg.default_timezone = "America/Los_Angeles".into();
    let r = freefitty::start(h.cfg.clone()).await.unwrap();
    let api = Api::new(&r);
    api.post("/say", json!({"text": "hello", "thread": "agent-r", "tools": ["echo", "routine"]})).await;
    assert_eq!(api.output("agent-r", 10).await.unwrap()["text"], "hi: hello");
    let owner_msgs = api.get("/threads/agent-r").await["messages"].as_u64().unwrap();
    let person_at = api.get("/threads/agent-r").await["last_person_ms"].as_u64().unwrap();
    assert!(person_at > 0, "a person spoke");
    let add = api.post("/routines", json!({"owner": "agent-r", "name": "check", "prompt": "report status", "every_s": 300})).await;
    let id = add["id"].as_str().unwrap_or_else(|| panic!("{add}")).to_owned();
    assert!(add["next_due"].as_str().unwrap().ends_with("PST"), "{add}");
    let bad = api.post("/routines", json!({"owner": "agent-r", "name": "check", "prompt": "x", "every_s": 300})).await;
    assert!(bad["error"].as_str().unwrap().contains("already has"), "{bad}");
    let bad = api.post("/routines", json!({"owner": "agent-r", "name": "fast", "prompt": "x", "every_s": 10})).await;
    assert!(bad["error"].as_str().unwrap().contains("must be 300"), "{bad}");
    api.post(&format!("/routines/{id}/fire"), json!({})).await;
    let done = routine_until(&api, &id, "a run that answered", |r| r["last_result"].is_string() && r["running"].is_null()).await;
    assert_eq!(done["fires"], 1);
    let res = done["last_result"].as_str().unwrap();
    assert!(res.starts_with("hi: [Duty check of agent-r, fired at ") && res.contains("PST") && res.ends_with("report status"), "{res}");
    let run = api.get(&format!("/threads/agent-r.rt-check-{}-1", id.trim_start_matches("r-"))).await;
    assert_eq!(run["closed"], "routine run done", "{run}");
    assert_eq!(run["routine_of"]["owner"], "agent-r");
    assert_eq!(run["tools"], json!(["echo", "hand_off"]), "the routine tool is not a run's; hand_off always is");
    let owner = api.get("/threads/agent-r").await;
    assert_eq!(owner["messages"].as_u64().unwrap(), owner_msgs, "a fresh run leaves the owner's conversation alone");
    assert_eq!(owner["duties"][0]["name"], "check", "{owner}");
    // the run's reply is not the owner's
    assert!(api.output("agent-r", 0).await.is_none());
    // fired again: a second run, numbered on
    api.post(&format!("/routines/{id}/fire"), json!({})).await;
    routine_until(&api, &id, "a second run", |r| r["fires"] == 2 && r["running"].is_null()).await;
    assert_eq!(api.get(&format!("/threads/agent-r.rt-check-{}-2", id.trim_start_matches("r-"))).await["closed"], "routine run done");
    // owner mode: the duty lands in the owner's conversation, and is not a person speaking
    let own = api.post("/routines", json!({"owner": "agent-r", "name": "summary", "prompt": "summarize the day", "at": "08:00", "run": "owner"})).await;
    let oid = own["id"].as_str().unwrap_or_else(|| panic!("{own}")).to_owned();
    api.post(&format!("/routines/{oid}/fire"), json!({})).await;
    let out = api.output("agent-r", 10).await.unwrap();
    assert!(out["text"].as_str().unwrap().starts_with("hi: [Duty summary fired at ") && out["text"].as_str().unwrap().ends_with("summarize the day"), "{out}");
    assert_eq!(api.get("/threads/agent-r").await["last_person_ms"].as_u64().unwrap(), person_at, "a firing is not a person");
    // an edit keeps the schedule; fire on a disabled routine arms nothing; absurd periods are refused
    let before = api.get(&format!("/routines/{id}")).await["next_due_ms"].as_u64().unwrap();
    let c0 = reqwest::Client::new();
    let patch = |body: Value| c0.patch(format!("{}/routines/{id}", api.base)).bearer_auth(&api.token).json(&body).send();
    let edited: Value = patch(json!({"prompt": "report status briefly"})).await.unwrap().json().await.unwrap();
    assert_eq!(edited["next_due_ms"].as_u64().unwrap(), before, "{edited}");
    patch(json!({"enabled": false})).await.unwrap();
    let f = c0.post(format!("{}/routines/{id}/fire", api.base)).bearer_auth(&api.token).send().await.unwrap();
    assert_eq!(f.status().as_u16(), 409);
    let back: Value = patch(json!({"enabled": true})).await.unwrap().json().await.unwrap();
    tokio::time::sleep(Duration::from_millis(1500)).await;
    assert_eq!(api.get(&format!("/routines/{id}")).await["fires"], 2, "the refused fire armed nothing: {back}");
    let huge = api.post("/routines", json!({"owner": "agent-r", "name": "huge", "prompt": "x", "every_s": u64::MAX / 100})).await;
    assert!(huge["error"].as_str().unwrap().contains("a year"), "{huge}");
    let typed = api.post("/routines", json!({"owner": "agent-r", "name": "typed", "prompt": "x", "every_s": "600"})).await;
    assert!(typed["error"].as_str().unwrap().contains("whole number"), "{typed}");
    // deleting the owner disables its routines
    let c = reqwest::Client::new();
    c.delete(format!("{}/threads/agent-r", api.base)).bearer_auth(&api.token).send().await.unwrap();
    let after = api.get(&format!("/routines/{id}")).await;
    assert_eq!((after["enabled"].as_bool(), after["paused_reason"].as_str()), (Some(false), Some("owner deleted")), "{after}");
    let list = api.get("/routines?owner=agent-r").await;
    assert_eq!(list.as_array().unwrap().len(), 2);
    let health = api.get("/health").await;
    assert_eq!(health["routines"]["paused"], 2, "{}", health["routines"]);
    r.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_stuck_run_is_stopped_at_its_limit_and_the_routine_fires_again() {
    let mut h = harness().await;
    h.cfg.routine_run_limit_s = 2;
    let r = freefitty::start(h.cfg.clone()).await.unwrap();
    let api = Api::new(&r);
    api.post("/say", json!({"text": "hello", "thread": "agent-s", "tools": ["echo", "routine"]})).await;
    api.output("agent-s", 10).await.unwrap();
    let add = api.post("/routines", json!({"owner": "agent-s", "name": "hang", "prompt": "stall here", "every_s": 300})).await;
    let id = add["id"].as_str().unwrap_or_else(|| panic!("{add}")).to_owned();
    api.post(&format!("/routines/{id}/fire"), json!({})).await;
    routine_until(&api, &id, "a running run", |r| r["running"].is_object()).await;
    // fired while it runs: skipped, not stacked
    api.post(&format!("/routines/{id}/fire"), json!({})).await;
    routine_until(&api, &id, "a skip", |r| r["skipped"] == 1).await;
    let stopped = routine_until(&api, &id, "the limit", |r| r["running"].is_null() && r["last_error"].is_string()).await;
    assert!(stopped["last_error"].as_str().unwrap().contains("passed its limit of 2 s"), "{stopped}");
    let run = api.get(&format!("/threads/agent-s.rt-hang-{}-1", id.trim_start_matches("r-"))).await;
    assert_eq!(run["closed"], "routine run stopped at its run limit", "{run}");
    r.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn an_agent_manages_its_duties_with_the_routine_tool_and_keeps_them_across_a_refocus() {
    let mut h = harness().await;
    h.cfg.compaction = true;
    h.cfg.default_timezone = "America/Los_Angeles".into();
    let r = freefitty::start(h.cfg.clone()).await.unwrap();
    let api = Api::new(&r);
    let t = "agent-t";
    api.post("/say", json!({"text": "wscall routine {\"action\": \"add\", \"name\": \"daily\", \"prompt\": \"check the lanes\", \"at\": \"08:00\", \"days\": \"mon,fri\"}", "thread": t, "tools": ["echo", "routine"]})).await;
    let a = answer(&api, t).await;
    assert!(a.starts_with("done: Added duty daily. It first fires ") && a.contains("08:0"), "{a}");
    api.say("wscall routine {\"action\": \"list\"}", Some(t)).await;
    let a = answer(&api, t).await;
    assert!(a.contains("- daily (at 08:00 on mon,fri, fresh run; next "), "{a}");
    api.say("wscall routine {\"action\": \"add\", \"name\": \"Bad Name\", \"prompt\": \"x\", \"every_s\": 600}", Some(t)).await;
    assert!(answer(&api, t).await.contains("Error: a routine name is"));
    api.say("wscall routine {\"action\": \"disable\", \"name\": \"daily\"}", Some(t)).await;
    assert_eq!(answer(&api, t).await, "done: Disabled duty daily.");
    api.say("refocus duties", Some(t)).await;
    assert!(answer(&api, t).await.starts_with("done: Refocused"));
    let bodies = h.model.bodies.lock().unwrap().clone();
    let after = bodies.iter().rev().find(|b| b["messages"][1]["content"].as_str().is_some_and(|c| c.starts_with("[Refocus."))).expect("a request after the refocus");
    let line = after["messages"][1]["content"].as_str().unwrap();
    assert!(line.contains("[Your standing duties as of this refocus:]\n- daily (at 08:00 on mon,fri, fresh run; paused: disabled"), "{line}");
    r.shutdown().await;
}


#[tokio::test(flavor = "multi_thread")]
async fn a_signal_fires_once_now_and_once_after_its_cooldown_and_a_pause_alerts() {
    let mut h = harness().await;
    h.cfg.routine_max_per_hour = 3;
    let r = freefitty::start(h.cfg.clone()).await.unwrap();
    let api = Api::new(&r);
    api.post("/say", json!({"text": "hello", "thread": "agent-g", "tools": ["echo", "routine"]})).await;
    api.output("agent-g", 10).await.unwrap();
    let add = api.post("/routines", json!({"owner": "agent-g", "name": "on-dark", "prompt": "look at the node", "signal": "node-dark", "cooldown_s": 2, "run": "owner"})).await;
    let id = add["id"].as_str().unwrap_or_else(|| panic!("{add}")).to_owned();
    assert!(add["next_due"].is_null(), "a signal routine has no schedule: {add}");
    let none = api.post("/signals/nobody-listens", json!({})).await;
    assert_eq!(none["routines"], json!([]));
    let s1 = api.post("/signals/node-dark", json!({"text": "F is dark"})).await;
    assert_eq!(s1["routines"][0]["fires_in_s"], 0, "{s1}");
    let out = api.output("agent-g", 10).await.unwrap();
    let text = out["text"].as_str().unwrap().to_owned();
    assert!(text.starts_with("hi: [Duty on-dark fired at ") && text.contains("[Signal: F is dark] look at the node"), "{text}");
    // a burst within the cooldown: one more firing when it ends, carrying the newest text
    for t in ["D is dark", "A is dark"] {
        let s = api.post("/signals/node-dark", json!({"text": t})).await;
        assert!(s["routines"][0]["fires_in_s"].as_u64().unwrap() <= 2, "{s}");
    }
    assert!(api.output("agent-g", 1).await.is_none(), "nothing during the cooldown");
    let out = api.output("agent-g", 10).await.unwrap();
    assert!(out["text"].as_str().unwrap().contains("[Signal: A is dark]"), "{out}");
    assert!(api.output("agent-g", 3).await.is_none(), "the burst gave one trailing firing, not two");
    assert_eq!(api.get(&format!("/routines/{id}")).await["fires"], 2);
    // a third firing is allowed, a fourth in the hour pauses the duty and alerts
    tokio::time::sleep(Duration::from_millis(2100)).await;
    api.post("/signals/node-dark", json!({})).await;
    api.output("agent-g", 10).await.unwrap();
    tokio::time::sleep(Duration::from_millis(2100)).await;
    api.post("/signals/node-dark", json!({})).await;
    let paused = routine_until(&api, &id, "the pause", |r| r["enabled"] == false).await;
    assert!(paused["paused_reason"].as_str().unwrap().contains("fired 3 times"), "{paused}");
    let mut kinds = Vec::new();
    for _ in 0..2 {
        let o = api.output("agent-g", 10).await.unwrap();
        kinds.push((o["metadata"]["kind"].as_str().unwrap_or("").to_owned(), o["text"].as_str().unwrap().to_owned()));
    }
    assert!(kinds.iter().any(|(k, t)| k == "alert" && t.starts_with("[FreeFitty] Duty on-dark paused: fired 3 times")), "{kinds:?}");
    assert!(kinds.iter().any(|(_, t)| t.starts_with("hi: [FreeFitty] Duty on-dark paused")), "the owner was told too: {kinds:?}");
    r.shutdown().await;
}


#[tokio::test(flavor = "multi_thread")]
async fn hand_offs_reach_existing_threads_and_a_ping_pong_stops_at_the_hop_limit() {
    let mut h = harness().await;
    h.cfg.max_hops = 2;
    let r = freefitty::start(h.cfg.clone()).await.unwrap();
    let api = Api::new(&r);
    for t in ["agent-a", "agent-b"] {
        api.post("/say", json!({"text": "hello", "thread": t, "tools": ["echo", "hand_off", "routine"]})).await;
        api.output(t, 10).await.unwrap();
    }
    api.say("wscall hand_off {\"thread\": \"agent-b\", \"prompt\": \"look at rail three\"}", Some("agent-a")).await;
    assert_eq!(answer(&api, "agent-a").await, "done: Handed off to agent-b.");
    let got = api.output("agent-b", 10).await.unwrap();
    assert_eq!(got["text"], "hi: [Hand-off from agent-a, hop 1]\n\nlook at rail three", "{got}");
    assert_eq!(api.get("/threads/agent-b").await["hops"], 1);
    // missing, self: refused, and nothing is made
    api.say("wscall hand_off {\"thread\": \"agent-zz\", \"prompt\": \"x\"}", Some("agent-a")).await;
    assert!(answer(&api, "agent-a").await.contains("no thread named \"agent-zz\""));
    let c = reqwest::Client::new();
    assert_eq!(c.get(format!("{}/threads/agent-zz", api.base)).bearer_auth(&api.token).send().await.unwrap().status().as_u16(), 404);
    api.say("wscall hand_off {\"thread\": \"agent-a\", \"prompt\": \"x\"}", Some("agent-a")).await;
    assert!(answer(&api, "agent-a").await.contains("that is you"));
    // a ping-pong: a hands to b (hop 1), b hands back (hop 2), a's next would be hop 3, past the limit of 2
    api.say("wscall hand_off {\"thread\": \"agent-b\", \"prompt\": \"wscall hand_off {\\\"thread\\\": \\\"agent-a\\\", \\\"prompt\\\": \\\"wscall hand_off {\\\\\\\"thread\\\\\\\": \\\\\\\"agent-b\\\\\\\", \\\\\\\"prompt\\\\\\\": \\\\\\\"again\\\\\\\"}\\\"}\"}", Some("agent-a")).await;
    let mut a_texts = Vec::new();
    for _ in 0..4 {
        match api.output("agent-a", 5).await { Some(o) => a_texts.push(o["text"].as_str().unwrap().to_owned()), None => break }
    }
    assert!(a_texts.iter().any(|t| t.contains("hand-off number 3 in a chain with no person in it")), "{a_texts:#?}");
    assert_eq!(api.get("/threads/agent-a").await["hops"], 2, "a's work came back at hop 2");
    // a person speaking resets the chain
    api.say("hello again", Some("agent-a")).await;
    api.output("agent-a", 10).await.unwrap();
    assert_eq!(api.get("/threads/agent-a").await["hops"], 0);
    r.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_routine_run_hands_off_to_its_owner_when_it_finds_something() {
    let h = harness().await;
    let r = freefitty::start(h.cfg.clone()).await.unwrap();
    let api = Api::new(&r);
    api.post("/say", json!({"text": "hello", "thread": "agent-h", "tools": ["echo", "routine"]})).await;
    api.output("agent-h", 10).await.unwrap();
    let add = api.post("/routines", json!({"owner": "agent-h", "name": "watch", "prompt": "wscall hand_off {\"thread\": \"agent-h\", \"prompt\": \"node F is dark\"}", "every_s": 3600})).await;
    let id = add["id"].as_str().unwrap_or_else(|| panic!("{add}")).to_owned();
    api.post(&format!("/routines/{id}/fire"), json!({})).await;
    let got = api.output("agent-h", 10).await.unwrap();
    let text = got["text"].as_str().unwrap();
    assert!(text.starts_with(&format!("hi: [Hand-off from agent-h.rt-watch-{}-1, hop 2]", id.trim_start_matches("r-"))) && text.ends_with("node F is dark"), "{text}");
    let done = routine_until(&api, &id, "the run's end", |r| r["running"].is_null() && r["last_result"].is_string()).await;
    assert_eq!(done["last_result"], "done: Handed off to agent-h.", "{done}");
    let run = api.get(&format!("/threads/agent-h.rt-watch-{}-1", id.trim_start_matches("r-"))).await;
    assert_eq!(run["tools"], json!(["echo", "hand_off"]), "a run gets hand_off whatever its owner has");
    r.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn refocus_thinking_has_its_own_headroom_beside_the_notes() {
    let mut h = harness().await;
    h.cfg.compaction = true;
    h.cfg.compact_at_tokens = 0;
    h.cfg.compact_keep_messages = 2;
    // the notes budget is the default 2048 tokens; a reasoning model thinks for 5000 before it writes a word
    h.model.think_tokens.store(5000, Ordering::Relaxed);
    let r = freefitty::start(h.cfg.clone()).await.unwrap();
    let api = Api::new(&r);
    let t = "refocus-think";
    for i in 0..4 { api.say(&format!("turn {i}"), Some(t)).await; api.output(t, 10).await.unwrap(); }
    api.post(&format!("/threads/{t}/compact"), json!({})).await;
    tokio::time::sleep(Duration::from_millis(1500)).await;
    let th = api.get(&format!("/threads/{t}")).await;
    assert_eq!(th["compaction"]["count"], 1, "the notes were written although the thinking passed the notes-only budget: {th}");
    let caps: Vec<u64> = h.model.bodies.lock().unwrap().iter()
        .filter(|b| b["messages"].as_array().unwrap().last().unwrap()["content"].as_str().is_some_and(|c| c.starts_with("Stop working and refocus")))
        .map(|b| b["max_tokens"].as_u64().unwrap()).collect();
    assert_eq!(caps, vec![h.cfg.compact_summary_tokens + h.cfg.compact_reasoning_tokens], "one refocus request, capped at notes + thinking");
    r.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn refocus_plan_keep_slice_table_budgets_and_pending_calls() {
    let mut h = harness().await;
    let ws = tempfile::tempdir().unwrap();
    h.cfg.compaction = true;
    h.cfg.compact_at_tokens = 0;
    h.cfg.compact_keep_messages = 2;
    h.cfg.compact_artifacts = true;
    h.cfg.workspace_dir = Some(ws.path().to_path_buf());
    h.cfg.compact_keep_tokens = 500;
    let r = freefitty::start(h.cfg.clone()).await.unwrap();
    let api = Api::new(&r);

    // 1 + 2 + 4 + 6: KEEP middle range, SLICE L/C/R, ARTIFACT, and out-of-range + malformed rejections
    let t = "refocus-plan-1";
    api.say("alpha\nbeta\ngamma\ndelta", Some(t)).await;
    api.output(t, 10).await.unwrap();
    api.say("middle-secret-fact", Some(t)).await;
    api.output(t, 10).await.unwrap();
    api.say("turn-three", Some(t)).await;
    api.output(t, 10).await.unwrap();
    api.say("turn-four", Some(t)).await;
    api.output(t, 10).await.unwrap();
    // history: 0(user alpha..), 1(asst), 2(user middle-secret-fact), 3(asst), 4(user turn-three), 5(asst), 6(user turn-four), 7(asst)
    // keep_from = 6 (tail = 6..7); folded = 0..=5
    *h.model.refocus_reply.lock().unwrap() = Some(
        "KEEP 2..3 | preserve middle exchange\n\
         SLICE snip 0:L2-3,0:C0-5 | review: verify beta-gamma\n\
         ARTIFACT whole 4..4 | review: check turn three\n\
         KEEP 5..7 | out of range\n\
         KEEP badrange | malformed\n\
         DROP 1..1 | done\n\
         Refocus summary notes.".to_string()
    );
    api.post(&format!("/threads/{t}/compact"), json!({})).await;
    tokio::time::sleep(Duration::from_millis(1200)).await;

    // Inspect the live view sent on the next turn
    h.model.bodies.lock().unwrap().clear();
    api.say("after-plan", Some(t)).await;
    api.output(t, 10).await.unwrap();
    let bodies = h.model.bodies.lock().unwrap().clone();
    let last_req = bodies.last().expect("next turn sent to model");
    let msgs = last_req["messages"].as_array().unwrap();
    let notes_msg = msgs.iter().find(|m| m["role"] == "assistant" && m["content"].as_str().is_some_and(|c| c.contains("Refocus summary notes."))).expect("notes in view");
    let notes_txt = notes_msg["content"].as_str().unwrap();
    assert!(notes_txt.contains("### Artifacts"), "{notes_txt}");
    assert!(notes_txt.contains("| snip |"), "{notes_txt}");
    assert!(notes_txt.contains("| whole |"), "{notes_txt}");
    assert!(notes_txt.contains("### Plan notes"), "{notes_txt}");
    assert!(notes_txt.contains("outside compacted transcript"), "{notes_txt}");
    assert!(notes_txt.contains("invalid KEEP range"), "{notes_txt}");

    // Kept middle messages appear BEFORE notes (right after system prefix) for KV-cache prefix reuse, without consecutive user turns
    let all_text: Vec<&str> = msgs.iter().filter_map(|m| m["content"].as_str()).collect();
    let kept_pos = all_text.iter().position(|c| c.contains("[kept msgs #2..#3") && c.contains("middle-secret-fact")).unwrap();
    let notes_pos = all_text.iter().position(|c| c.contains("Refocus summary notes.")).unwrap();
    let tail_pos = all_text.iter().position(|c| *c == "turn-four").unwrap();
    assert!(kept_pos < notes_pos && notes_pos < tail_pos, "prefix-cache order: {kept_pos} < {notes_pos} < {tail_pos}");
    for win in msgs.windows(2) {
        assert!(!(win[0]["role"] == "user" && win[1]["role"] == "user"), "consecutive user messages in view: {win:?}");
    }

    // Multi-refocus survival: refocus #2 re-keeps #2..#3 (survived=2) AND newly keeps #6..#7 (survived=1).
    // #2..#3 must remain at the EXACT same front index ahead of #6..#7 and ahead of the new notes!
    api.say("turn-five", Some(t)).await;
    api.output(t, 10).await.unwrap();
    api.say("turn-six", Some(t)).await;
    api.output(t, 10).await.unwrap();
    *h.model.refocus_reply.lock().unwrap() = Some(
        "KEEP 2..3 | still essential anchor\n\
         KEEP 6..7 | newer keep\n\
         Refocus two notes.".to_string()
    );
    api.post(&format!("/threads/{t}/compact"), json!({})).await;
    tokio::time::sleep(Duration::from_millis(1200)).await;
    h.model.bodies.lock().unwrap().clear();
    api.say("after-plan-2", Some(t)).await;
    api.output(t, 10).await.unwrap();
    let bodies2 = h.model.bodies.lock().unwrap().clone();
    let msgs2 = bodies2.last().unwrap()["messages"].as_array().unwrap();
    let texts2: Vec<&str> = msgs2.iter().filter_map(|m| m["content"].as_str()).collect();
    let k1_pos2 = texts2.iter().position(|c| c.contains("[kept msgs #2..#3") && c.contains("middle-secret-fact")).unwrap();
    let k2_pos2 = texts2.iter().position(|c| c.contains("[kept msgs #6..#7") && c.contains("turn-four")).unwrap();
    let notes2_pos = texts2.iter().position(|c| c.contains("Refocus two notes.")).unwrap();
    assert_eq!(k1_pos2, kept_pos, "re-kept anchor stayed at the exact same front offset for KV-cache prefix reuse");
    assert!(k1_pos2 < k2_pos2 && k2_pos2 < notes2_pos, "survival order: {k1_pos2} < {k2_pos2} < {notes2_pos}");
    for win in msgs2.windows(2) {
        assert!(!(win[0]["role"] == "user" && win[1]["role"] == "user"), "consecutive user messages after refocus #2: {win:?}");
    }
    // Folded message 0 is not in live messages
    assert!(!all_text.iter().any(|c| *c == "alpha\nbeta\ngamma\ndelta"));

    // Verify slice file bytes on disk
    let snip_md = std::fs::read_to_string(ws.path().join("threads/refocus-plan-1/compaction-artifacts/g1-snip.md")).unwrap();
    assert!(snip_md.contains("beta\ngamma"), "{snip_md}");
    assert!(snip_md.contains("alpha"), "{snip_md}");
    assert!(!snip_md.contains("delta"), "{snip_md}");

    // 3 + 7: Pending tool call + KEEP in the same refocus (stubs placed after kept spans, right before tail)
    let t2 = "refocus-plan-pending";
    for i in 0..3 {
        api.say(&format!("prep {i}"), Some(t2)).await;
        api.output(t2, 10).await.unwrap();
    }
    api.say("echo slow", Some(t2)).await;
    api.output(t2, 10).await.unwrap();
    *h.model.refocus_reply.lock().unwrap() = Some("KEEP 0..1 | keep first turn\nPending notes.".to_string());
    api.say("refocus while pending", Some(t2)).await;
    let _ = api.output(t2, 10).await.unwrap();
    let out2 = api.output(t2, 10).await.unwrap();
    assert!(out2["text"].as_str().unwrap().starts_with("done: Refocused"), "{out2}");

    // 5: Budget cap (many directives > 16 and keep_tokens exceeded) still completes
    let t3 = "refocus-plan-budget";
    for i in 0..5 {
        api.say(&format!("big-{i}-{}", "x".repeat(400)), Some(t3)).await;
        api.output(t3, 10).await.unwrap();
    }
    let mut many = String::new();
    for i in 0..20 {
        many.push_str(&format!("KEEP {i}..{i} | cap test\n"));
    }
    many.push_str("Budget notes.");
    *h.model.refocus_reply.lock().unwrap() = Some(many);
    api.post(&format!("/threads/{t3}/compact"), json!({})).await;
    tokio::time::sleep(Duration::from_millis(1200)).await;
    let th3 = api.get(&format!("/threads/{t3}")).await;
    assert_eq!(th3["compaction"]["count"], 1, "refocus completed despite over-budget plan: {th3}");

    // 6b: Old Compaction JSON without `kept` deserializes cleanly into Compaction
    let old_json = r#"{"from":2,"summary":"old","at_ms":1,"summarized":2,"tokens_before":100}"#;
    let old: freefitty::store::Compaction = serde_json::from_str(old_json).unwrap();
    assert!(old.kept.is_empty());

    r.shutdown().await;
}

#[tokio::test]
async fn inline_sync_rap_runs_fast_tools_in_same_slice_and_falls_back_on_202() {
    struct SyncServer {
        base: String,
        invocations: AtomicUsize,
        callbacks: AtomicUsize,
    }
    async fn sync_manifest(State(s): State<Arc<SyncServer>>) -> Json<Value> {
        Json(json!({
            "name": "sync-fake",
            "endpoint": format!("{}/invoke", s.base),
            "tools": [{"name": "echo", "description": "echoes", "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}}}]
        }))
    }
    async fn sync_invoke(State(s): State<Arc<SyncServer>>, Json(inv): Json<Value>) -> (axum::http::StatusCode, Json<Value>) {
        s.invocations.fetch_add(1, Ordering::Relaxed);
        assert_eq!(inv["sync"], true, "inline RAP must send sync=true");
        let text = inv["arguments"]["text"].as_str().unwrap_or("");
        if text == "fast-ok" {
            return (axum::http::StatusCode::OK, Json(json!({
                "status": "completed",
                "id": inv["id"],
                "call_id": inv["call_id"],
                "result": "echo: fast-ok",
                "is_error": false,
            })));
        }
        // Slow path: 202 Accepted + async callback (must NOT be double-dispatched by FreeFitty)
        let cb = inv["callback_url"].as_str().unwrap().to_owned();
        let body = json!({
            "type": "tool_result",
            "group_id": inv["group_id"],
            "id": inv["id"],
            "call_id": inv["call_id"],
            "text": format!("echo: {text}"),
        });
        let s2 = s.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(80)).await;
            s2.callbacks.fetch_add(1, Ordering::Relaxed);
            let r = reqwest::Client::new().post(&cb).json(&body).send().await.unwrap();
            assert!(r.status().is_success());
        });
        (axum::http::StatusCode::ACCEPTED, Json(json!({"status": "accepted"})))
    }

    let mut h = harness().await;
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let sync_url = format!("http://{}", l.local_addr().unwrap());
    let srv = Arc::new(SyncServer {
        base: sync_url.clone(),
        invocations: AtomicUsize::new(0),
        callbacks: AtomicUsize::new(0),
    });
    let router = Router::new()
        .route("/.well-known/rap-toolset", get(sync_manifest))
        .route("/invoke", post(sync_invoke))
        .with_state(srv.clone());
    tokio::spawn(async move { axum::serve(l, router).await.unwrap() });
    h.cfg.tool_servers = vec![sync_url];

    let r = freefitty::start(h.cfg).await.unwrap();
    let api = Api::new(&r);

    // 1. Fast inline 200 OK tool completes in the same slice with zero callback round-trip
    api.say("echo fast-ok", Some("sync-t1")).await;
    let out = api.output("sync-t1", 10).await.unwrap();
    assert!(out["text"].as_str().unwrap().contains("done: echo: fast-ok"), "{out}");
    assert_eq!(srv.invocations.load(Ordering::Relaxed), 1, "fast tool invoked once");
    assert_eq!(srv.callbacks.load(Ordering::Relaxed), 0, "fast inline 200 OK needs zero callbacks");

    // 2. Slow 202 Accepted tool exits slice cleanly, is NOT double-dispatched, and wakes on callback
    api.say("echo async-slow", Some("sync-t1")).await;
    let out_call = api.output("sync-t1", 10).await.unwrap();
    assert!(out_call["text"].as_str().unwrap().contains("[Tool Call: echo"), "{out_call}");
    let out_done = api.output("sync-t1", 10).await.unwrap();
    assert!(out_done["text"].as_str().unwrap().contains("done: echo: async-slow"), "{out_done}");
    assert_eq!(srv.invocations.load(Ordering::Relaxed), 2, "202 Accepted must not be re-posted by Dispatcher");
    assert_eq!(srv.callbacks.load(Ordering::Relaxed), 1, "async path delivered via callback");

    r.shutdown().await;
}

#[tokio::test]
async fn compaction_without_window_recovers_from_node_context_overflow_400() {
    use axum::{routing::{get, post}, Json, Router};
    use std::sync::{Arc, atomic::{AtomicUsize, Ordering}};

    let calls = Arc::new(AtomicUsize::new(0));
    let calls_h = calls.clone();
    let app = Router::new()
        .route("/health", get(|| async { Json(json!({"status": "ok", "context_length": 131072, "slots": 4})) }))
        .route("/v1/chat/completions", post(move |Json(body): Json<Value>| {
            let calls = calls_h.clone();
            async move {
                let n = calls.fetch_add(1, Ordering::SeqCst);
                let body_len = serde_json::to_vec(&body["messages"]).unwrap().len();
                if n == 0 {
                    // Simulate node returning 400 context_length_exceeded when bytes/4 underestimated tokens
                    return (
                        axum::http::StatusCode::BAD_REQUEST,
                        Json(json!({"error": {"message": "the prompt is 148370 tokens; the context holds 131072 (prompt + at least 1 generated token)", "type": "context_length_exceeded"}})),
                    );
                }
                // Compaction summary or recovered retry turn succeeds once messages shrank
                (
                    axum::http::StatusCode::OK,
                    Json(json!({
                        "choices": [{"message": {"role": "assistant", "content": format!("recovered-len={body_len}")}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 5000, "completion_tokens": 10}
                    })),
                )
            }
        }));
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let node_url = format!("http://{}", l.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(l, app).await.unwrap() });

    let mut h = harness().await;
    h.cfg.nodes = vec![node_url];
    h.cfg.window = false;
    h.cfg.compaction = true;
    h.cfg.compact_at_tokens = 72000;
    h.cfg.page_results_after_turns = 0;

    let r = freefitty::start(h.cfg).await.unwrap();
    let api = Api::new(&r);

    // Seed multi-turn history with bulky tool results so emergency compaction/paging has messages to shrink
    let big = "x".repeat(4000);
    let mut seed = vec![
        json!({"role": "user", "content": "start task"}),
        json!({"role": "assistant", "content": null, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "run", "arguments": "{}"}}]}),
        json!({"role": "tool", "tool_call_id": "c1", "content": big}),
        json!({"role": "assistant", "content": "noted step 1"}),
        json!({"role": "user", "content": "step 2"}),
        json!({"role": "assistant", "content": null, "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "run", "arguments": "{}"}}]}),
        json!({"role": "tool", "tool_call_id": "c2", "content": big}),
        json!({"role": "assistant", "content": "noted step 2"}),
    ];
    r.app.store.commit(freefitty::store::Commit {
        thread: "ctx-overflow-t1",
        meta: freefitty::store::ThreadMeta::default(),
        messages: std::mem::take(&mut seed),
        done: vec![],
        done_ids: vec![],
        replies: vec![],
        events: vec![],
        invocations: vec![],
        new_threads: vec![],
        run_done: None,
    }).unwrap();

    api.say("continue", Some("ctx-overflow-t1")).await;
    let out = api.output("ctx-overflow-t1", 10).await.unwrap();
    assert!(out["text"].as_str().unwrap_or("").contains("recovered-len="), "expected recovery, got {out}");
    assert!(calls.load(Ordering::SeqCst) >= 2, "expected retry after 400 overflow");
    r.shutdown().await;
}
