//! freefitty.toml: everything the daemon and the CLI need, in one file. `freefitty init` writes it with
//! fresh tokens; nothing is read from the environment, so a running daemon is exactly its config file.

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

// No Debug, on purpose: Config holds the operator and callback tokens and every node's bearer token, and a `{:?}`
// in a log line would print them all. Without the derive such a line does not compile. NodeMeta likewise.
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    /// Where the operator API listens. Loopback by default: the tokens are the only auth, and a front door
    /// with TLS is someone else's job (Caddy, a wireguard peer).
    #[serde(default = "d_listen")]
    pub listen: String,
    /// One redb file lives here: threads, conversations, the event queue, replies, dead letters.
    #[serde(default = "d_data_dir")]
    pub data_dir: PathBuf,
    /// The model id a thread runs on unless its expert names another, and the one every node serves unless
    /// `node_meta` says otherwise.
    #[serde(default = "d_model")]
    pub model: String,
    /// Inference node URLs, http://host:port (typically strixflerp recipes on the pod rail). A thread stays on
    /// the node that holds its prompt cache; a full node's long thread moves with its cache when `move_threads` is on.
    #[serde(default)]
    pub nodes: Vec<String>,
    /// What a node's /health does not say, by node URL: `[node_meta."http://192.0.2.50:18080"]` with `model`
    /// (the model it serves; a turn runs only on nodes serving its request's model), `context_length`, `slots`,
    /// `grant = false` (not under `grant_cmd`: a node that is not a strixite worker lease, the StrixFold pair), and
    /// `down_wait_s` (how long a turn of its model waits while every node serving that model is down; default
    /// `node_down_wait_s`: the StrixFold pair goes down on purpose for card windows and takes minutes to load), and
    /// `shared_messages = true` (the node takes a request's `shared_messages`: a thread born from an expert names its
    /// shared prefix, which StrixFold keeps as a shared state and, with --learn, on disk across restarts), and
    /// `keep_step` (the node keeps states only at multiples of it, StrixFold's 2048-row chunk ends: an export may
    /// cover that many fewer tokens than the prompt and still be the thread's state, parked or frozen), and
    /// `reasoning_effort` (sent with every chat request to the node; unset: "low" on a node serving `dsv41`, nothing
    /// on any other; "" sends nothing).
    #[serde(default)]
    pub node_meta: std::collections::HashMap<String, NodeMeta>,
    /// Slots on every node FreeFitty never fills, left for clients outside it (an external coding harness on the
    /// same engine, 2026-12-16). The node's load counts every connection, so with this many slots kept back an
    /// outside request always finds one free. 0 (the default): FreeFitty may fill the node.
    #[serde(default)]
    pub reserve_slots: u32,
    /// Slots a node is assumed to have while its /health does not say.
    #[serde(default = "d_slots")]
    pub node_slots: u32,
    /// A thread whose prompt is under this many tokens may spill to another node, which reads it again.
    #[serde(default = "d_spill")]
    pub spill_tokens: u64,
    /// Move longer threads between nodes with their cached state (`POST /cache/export` -> `POST /cache/import`).
    #[serde(default = "d_true")]
    pub move_threads: bool,
    /// A new thread yields freed slots to threads waiting for their home node for at most this long, then takes
    /// any free slot (else steady load starves new threads: goldfish, expert freezes).
    #[serde(default = "d_newcomer_wait")]
    pub newcomer_wait_s: u64,
    /// Live conversation reservations: thread ids (exact, or a prefix ending in `*`, like `agent-*`) whose turns a
    /// person waits on. Such a thread is live from a person's message (a `User` or `Subscription` event) until
    /// `live_idle_s` after the last one, and while live the router holds one slot for it on its node, so its reply
    /// never waits behind other threads' long turns. Empty (the default): no reservations, scheduling as before.
    #[serde(default)]
    pub live_threads: Vec<String>,
    #[serde(default = "d_live_idle")]
    pub live_idle_s: u64,
    /// The most slots held for live threads at once across the cluster; a live thread past it goes first as a
    /// priority thread does instead.
    #[serde(default = "d_live_max")]
    pub live_max: usize,
    /// The repeat guard, for every thread: when a thread's latest `repeat_nudge` assistant turns in a row made the
    /// same calls (names and arguments), the next request says so in one line, once; at `repeat_end` in a row the
    /// thread is ended with that reason, the last turn's calls not run. A person's message or an event starts the
    /// count again, and turns that only sleep are not counted (but for a goldfish, which has nothing to wait for).
    /// 0 turns either step off; `repeat_nudge` must be below `repeat_end`.
    #[serde(default = "d_repeat_nudge")]
    pub repeat_nudge: usize,
    #[serde(default = "d_repeat_end")]
    pub repeat_end: usize,
    /// Park a quiet thread's cached state on this host's disk and put it back into the node that runs its next
    /// turn (`POST /cache/export` / `POST /cache/import`). A node's own disk tier is small and capped, so a
    /// sleeper's state is otherwise often dropped and its next turn reads the whole prompt again.
    #[serde(default = "d_true")]
    pub park: bool,
    /// Where parked state goes; unset = `<data_dir>/parked`.
    #[serde(default)]
    pub park_dir: Option<PathBuf>,
    /// A thread sleeping at least this long is parked at once; one with a tool call out, or done with nothing
    /// pending, is parked after this long if nothing came in.
    #[serde(default = "d_park_after")]
    pub park_after_s: u64,
    /// Whether `commission_expert` may give the expert steering. Off until a steered goldfish is measured against a
    /// plain one (verdict agreement and malformed tool calls: steering touches every token, tool-call JSON
    /// included); expert definitions written by hand may steer either way.
    #[serde(default)]
    pub commission_steer: bool,
    /// The largest |scale| a commissioned expert's steering may use (a model should not commission a scale-50
    /// version of itself; a 4-prompt vector broke the model past 16 on the pod).
    #[serde(default = "d_steer_scale")]
    pub max_steer_scale: f64,
    /// Tests only: a slice whose user message is exactly this text panics (the panic path's test). Empty = never.
    #[doc(hidden)]
    #[serde(default)]
    pub test_panic_on: String,
    /// Give back redb's free space when the daemon starts (redb never shrinks its file on its own).
    #[serde(default = "d_true")]
    pub compact_on_start: bool,
    /// A consistent snapshot of the store into `<data_dir>/backups/` this often (hours; 0 = never) ...
    #[serde(default = "d_backup_every")]
    pub backup_every_h: u64,
    /// ... keeping the newest this many.
    #[serde(default = "d_backup_keep")]
    pub backup_keep: usize,
    /// The park directory's cap, a backstop like `expert_states_max_gib`: the least recently used go first.
    #[serde(default = "d_park_gib")]
    pub park_max_gib: u64,
    /// The cap on frozen expert states (`<data_dir>/experts/*.kv`), a backstop: superseded states go first
    /// (see `Engine::prune_states`), and only if the rest are over this do the least recently used go.
    #[serde(default = "d_expert_gib")]
    pub expert_states_max_gib: u64,
    /// A command that says whether a node may take work now, run every `grant_check_s` per node with `{node}`
    /// replaced by its URL: exit 1 = held (no new, spilled or moved threads; a thread living there leaves at its
    /// next turn), anything else = free. Empty = every node is free.
    #[serde(default)]
    pub grant_cmd: Vec<String>,
    #[serde(default = "d_grant_check")]
    pub grant_check_s: u64,
    /// RAP tool servers; each one's /.well-known/rap-toolset is read at start and every `toolset_refresh_s`.
    #[serde(default)]
    pub tool_servers: Vec<String>,
    /// RAP tool servers whose tools only a thread with a tool list naming them sees (an expert's list, a
    /// goldfish's grant). Threads without a list keep exactly the tools above, so their cached prompts hold.
    #[serde(default)]
    pub optin_tool_servers: Vec<String>,
    /// Bearer tokens for tool servers that ask for one, keyed by server base URL. The token goes on the manifest
    /// read and on every invocation posted to an endpoint under that base. A value `file:<path>` is read from that
    /// file at use, so the token stays out of this file and can be rotated without a restart.
    #[serde(default)]
    pub tool_server_tokens: std::collections::BTreeMap<String, String>,
    /// Bearer tokens for inference nodes that ask for one (e.g. cache export/import), keyed by node URL.
    /// Supports `file:<path>` like `tool_server_tokens`; merged into `node_meta[url].bearer_token` at load.
    #[serde(default)]
    pub node_tokens: std::collections::BTreeMap<String, String>,
    #[serde(default = "d_toolset_refresh")]
    pub toolset_refresh_s: u64,
    /// The address tool servers post results to. They append /rap/callback/<callback_token>.
    #[serde(default)]
    pub callback_base: String,
    /// Bearer for /say, /output, /threads, /dlq: the operator.
    #[serde(default)]
    pub operator_token: String,
    /// Bearer (or last path segment) for /rap/callback: tool servers. It can only deliver tool results.
    #[serde(default)]
    pub callback_token: String,
    /// Read `operator_token` from this file instead (its contents, trimmed): an installer keeps the config a plain
    /// file it manages and the tokens in secret files of their own. Not both.
    #[serde(default)]
    pub operator_token_file: Option<PathBuf>,
    #[serde(default)]
    pub callback_token_file: Option<PathBuf>,
    /// Tokens the model may write per turn.
    #[serde(default = "d_max_output")]
    pub max_output_tokens: u64,
    /// Prompt tokens a thread may reach before its turns end in an error reply; 0 = the nodes' context length
    /// minus the output cap. The estimate is bytes / 4, scaled up by how the node counted the last turn.
    #[serde(default)]
    pub max_context_tokens: u64,
    /// Seconds one request to a node may take. The wait for a free slot is not counted: a turn queued behind
    /// other threads waits as long as it must (the queue's `oldest_runnable_s` shows it).
    #[serde(default = "d_slice_timeout")]
    pub slice_timeout_s: u64,
    /// Delivery attempts before a thread's events dead-letter.
    #[serde(default = "d_attempts")]
    pub max_attempts: u32,
    /// Seconds a failed slice waits before its retry.
    #[serde(default = "d_retry")]
    pub retry_after_s: u64,
    /// Seconds a turn waits for any node to come up before it fails (a node restart costs a pause, not a retry).
    #[serde(default = "d_down_wait")]
    pub node_down_wait_s: u64,
    /// Largest request body on the operator API, bytes.
    #[serde(default = "d_max_body")]
    pub max_body_bytes: usize,
    /// A file whose contents replace the built-in system prompt.
    #[serde(default)]
    pub system_prompt_file: Option<PathBuf>,
    /// Extra text appended to the system prompt (every thread shares it, so the prompt cache does too).
    #[serde(default)]
    pub system_prompt_extra: String,
    /// Commands run at start whose output is appended to the system prompt, in order, after
    /// `system_prompt_extra`: a tool describes itself once and FreeFitty hoists that (`["akb", "describe",
    /// "--brief", "--verbs", "read,comment"]`; a plain file is `["cat", path]`). The output's first line should
    /// name the tool's version: /health shows it, and `freefitty prompt` re-runs the commands and says which
    /// changed since the start. A command that fails, hangs 30 s or prints nothing stops the start.
    #[serde(default)]
    pub system_prompt_commands: Vec<Vec<String>>,
    /// Replies nobody collected are kept this many days.
    #[serde(default = "d_reply_days")]
    pub reply_retention_days: u64,

    /// Refocusing (compaction): the model gets a `refocus` tool, the operator `POST /threads/{id}/compact`,
    /// and the thread's history before the cut is replaced, for the model, by notes it wrote around a focal
    /// point. The history itself stays on disk. Off: none of that exists.
    #[serde(default)]
    pub compaction: bool,
    /// Live-view tokens (bytes / 4) past which a thread refocuses on its own; 0 = only when asked.
    #[serde(default)]
    pub compact_at_tokens: u64,
    /// Newest history messages kept verbatim after the notes (the tail is also held under half of
    /// `compact_at_tokens` when that is set).
    #[serde(default = "d_keep")]
    pub compact_keep_messages: u64,
    /// Cap on the notes the model writes.
    #[serde(default = "d_summary_tokens")]
    pub compact_summary_tokens: u64,
    /// Headroom for a reasoning model's thinking in the refocus request, beside the notes: the request's max_tokens is
    /// compact_summary_tokens + this, so a long think cannot leave the notes no room.
    #[serde(default = "d_reasoning_tokens")]
    pub compact_reasoning_tokens: u64,
    /// Max plan directives (KEEP / ARTIFACT / SLICE / DROP) processed per refocus.
    #[serde(default = "d_max_directives")]
    pub compact_max_directives: usize,
    /// Token budget (bytes / 4 estimate) for KEEP spans per refocus; 0 = compact_at_tokens / 4 (or 8192 when compact_at_tokens is 0).
    #[serde(default)]
    pub compact_keep_tokens: u64,
    /// Seconds before an accepted-but-unanswered external RAP tool call is failed as orphaned (0 = disabled).
    #[serde(default = "d_pending_tool_timeout_s")]
    pub pending_tool_timeout_s: u64,
    /// Seconds before an accepted-but-unanswered long job tool call (run/wait_for) is failed as orphaned (0 = disabled).
    #[serde(default = "d_pending_job_timeout_s")]
    pub pending_job_timeout_s: u64,
    /// A file whose contents replace the built-in refocus instruction (src/compact.md).
    #[serde(default)]
    pub compact_prompt_file: Option<PathBuf>,
    /// Compaction artifact storage: extract transcript spans (text + inline images) into workspace files with lifecycle limits.
    #[serde(default = "d_true")]
    pub compact_artifacts: bool,
    #[serde(default = "d_artifact_per_cut")]
    pub compact_artifact_max_per_cut: usize,
    #[serde(default = "d_artifact_max_files")]
    pub compact_artifact_max_files: usize,
    #[serde(default = "d_artifact_max_bytes")]
    pub compact_artifact_max_bytes: usize,
    #[serde(default = "d_artifact_max_images")]
    pub compact_artifact_max_images: usize,
    #[serde(default = "d_artifact_total_mib")]
    pub compact_artifact_max_total_mib: u64,
    #[serde(default = "d_artifact_ttl_days")]
    pub compact_artifact_ttl_days: u64,
    #[serde(default = "d_artifact_keep_gens")]
    pub compact_artifact_keep_gens: usize,
    /// The budget window: when a thread's view would pass `window_tokens`, its oldest whole turns leave the view
    /// (they stay stored; the model gets a `recall` tool and a notice naming them) until it is under
    /// `window_trim_tokens`, and the cut then holds until the budget is crossed again. On by default: it is
    /// the guard against the node's context limit and does nothing until a thread reaches it.
    #[serde(default = "d_true")]
    pub window: bool,
    /// Images a request shows as pictures, newest first; older ones become a line saying they left the view.
    /// Every image in view is paid for on every turn (about 1000 tokens each on strixite).
    #[serde(default = "d_keep_images")]
    pub keep_images: usize,
    /// Tokens the view may reach before a cut; 0 = the nodes' context length minus the output cap and a margin.
    #[serde(default)]
    pub window_tokens: u64,
    /// Tokens a cut trims the view to; 0 = five eighths of the budget.
    #[serde(default)]
    pub window_trim_tokens: u64,
    /// Paging of old tool results (FF-PAGE-RESULTS, on): a result the model has answered this many turns ago and
    /// that is over `page_results_min_bytes` is shown as a handle naming the call and `recall(#i)`; the text stays
    /// stored. 0 = off. Paging advances in batches of `page_results_batch` results (or at a window cut), because
    /// each advance changes the view at an old position and costs the node one prefix recompute.
    #[serde(default = "d_page_turns")]
    pub page_results_after_turns: u64,
    #[serde(default = "d_page_min")]
    pub page_results_min_bytes: u64,
    #[serde(default = "d_page_batch")]
    pub page_results_batch: u64,
    /// Tokens per 4 bytes of a message before any node has counted: Qwen tokenizers run about a third over
    /// bytes / 4 on pod traffic. A thread's own ratio (the node's count over the estimate) replaces it after its
    /// first turn, and the latest ratio any thread saw stands in before that.
    #[serde(default = "d_scale")]
    pub est_scale_default: f64,
    /// Directory of `<name>.toml` expert definitions, read at start and on `POST /experts/reload`; empty = none.
    #[serde(default)]
    pub experts_dir: Option<PathBuf>,
    /// Experts whose frozen state is put into every node's cache once the nodes are up (every expert is frozen then).
    #[serde(default)]
    pub warm_on_start: Vec<String>,
    /// Directories the model may name files in (a goldfish's `documents`, a commission's `reads`); empty = none.
    /// Paths are resolved (symlinks, `..`) before the check, and FreeFitty's own data, park and config directories
    /// stay closed whatever this says: the config holds both tokens (review 2026-11-11). Files the operator names
    /// (`experts_dir` definitions, prompt files) are not checked.
    #[serde(default)]
    pub read_roots: Vec<PathBuf>,
    /// The workspace (src/workspace.rs): files agents keep between turns, through the opt-in tools workspace_read,
    /// workspace_list, workspace_write and workspace_delete. Unset: the tools do not exist. It must not be inside
    /// FreeFitty's data, park or config directory.
    #[serde(default)]
    pub workspace_dir: Option<PathBuf>,
    /// Per agent folder (`my/`): bytes, and entries (files and folders).
    #[serde(default = "d_ws_agent_mib")]
    pub workspace_agent_max_mib: u64,
    #[serde(default = "d_ws_agent_files")]
    pub workspace_agent_max_files: u64,
    /// The whole workspace, every agent together.
    #[serde(default = "d_ws_total_mib")]
    pub workspace_total_max_mib: u64,
    /// Files and folders in the whole workspace (`shared/` included).
    #[serde(default = "d_ws_total_files")]
    pub workspace_total_max_files: u64,
    /// Every write that grows the workspace is refused while the disk holding `data_dir` has less than this free:
    /// the store's commits need the room more (the pod's own /data floor is 40 GiB).
    #[serde(default = "d_ws_min_free")]
    pub workspace_min_free_gib: u64,
    /// Routines (src/routines.rs): the zone a schedule's local times are read in when it names none.
    #[serde(default = "d_tz")]
    pub default_timezone: String,
    /// Tools a routine's fresh run never gets, whatever its owner has (a run must not open subscriptions on a thread
    /// that is about to close).
    #[serde(default = "d_run_strip")]
    pub run_strip_tools: Vec<String>,
    /// Closed fresh runs kept per routine, newest first, for reading; older ones are deleted.
    #[serde(default = "d_run_keep")]
    pub run_keep: usize,
    /// A new routine's run limit (a fresh run still going after it is stopped) and its firings per hour before it
    /// pauses itself.
    #[serde(default = "d_run_limit")]
    pub routine_run_limit_s: u64,
    #[serde(default = "d_max_per_hour")]
    pub routine_max_per_hour: u32,
    /// Hand-offs in a chain with no person's message in it before the next is refused (a loop between agents), and
    /// hand-offs one thread may make per hour.
    #[serde(default = "d_max_hops")]
    pub max_hops: u64,
    #[serde(default = "d_max_handoffs")]
    pub max_handoffs_per_hour: u32,
    /// Each thread's session log: every message the store commits is appended, as one JSON line, to
    /// `<transcript_dir>/<thread>.<created_ms>.jsonl` (`{thread, created_ms, index, at, message}`, `at` when the line
    /// was written; a thread id used again after a delete is a new file). The store stays the truth: a log behind it
    /// (a crash between the commit and the append) is caught up from the store at start and before the next append.
    /// Unset: none.
    #[serde(default)]
    pub transcript_dir: Option<PathBuf>,
    /// Try fast synchronous 200 OK RAP invocations inline within the same slice before falling back to 202 async.
    #[serde(default = "d_true")]
    pub inline_rap: bool,
    /// Maximum inline synchronous RAP completions per slice (caps single-slice slot hold time).
    #[serde(default = "d_inline_rap_rounds")]
    pub inline_rap_rounds: usize,
    /// Keep paged tool-result handles immutable in live_view when recalled (the recalled content still appends
    /// as the recall tool result and promotes into resident pins on window cuts without mutating earlier prefix KV).
    #[serde(default)]
    pub append_only_recall: bool,
    /// The file this config was loaded from (`Config::load`), so its directory stays closed to the model.
    #[serde(skip)]
    pub config_path: Option<PathBuf>,
}

fn d_listen() -> String { "127.0.0.1:8081".into() }
fn d_data_dir() -> PathBuf { PathBuf::from("data") }
fn d_model() -> String { "qwen3.8-flash-next".into() }
/// The model id of DeepSeek V4.1 Flash as StrixFold serves it: its nodes are sent `reasoning_effort` "low" by default.
pub const DSV41: &str = "dsv41";
/// Model-id prefix for Qwen4 strixite nodes (greedy temp=0 + effort-mapped max_thinking_tokens defaults).
pub const QWEN4_PREFIX: &str = "qwen4";
fn d_slots() -> u32 { 2 }
fn d_spill() -> u64 { 16_384 }
fn d_true() -> bool { true }
fn d_inline_rap_rounds() -> usize { 8 }
fn d_park_after() -> u64 { 300 }
fn d_newcomer_wait() -> u64 { 30 }
fn d_live_idle() -> u64 { 600 }
fn d_live_max() -> usize { 2 }
fn d_repeat_nudge() -> usize { 5 }
fn d_repeat_end() -> usize { 20 }
fn d_backup_every() -> u64 { 24 }
fn d_backup_keep() -> usize { 7 }
fn d_steer_scale() -> f64 { 8.0 }
fn d_park_gib() -> u64 { 64 }
fn d_expert_gib() -> u64 { 32 }
fn d_keep_images() -> usize { 4 }
fn d_grant_check() -> u64 { 5 }
fn d_toolset_refresh() -> u64 { 300 }
fn d_max_output() -> u64 { 16384 }
fn d_slice_timeout() -> u64 { 900 }
fn d_attempts() -> u32 { 3 }
fn d_retry() -> u64 { 15 }
fn d_down_wait() -> u64 { 120 }
fn d_max_body() -> usize { 1 << 20 }
fn d_reply_days() -> u64 { 4 }
fn d_keep() -> u64 { 2 }
fn d_artifact_per_cut() -> usize { 4 }
fn d_artifact_max_files() -> usize { 16 }
fn d_artifact_max_bytes() -> usize { 256 * 1024 }
fn d_artifact_max_images() -> usize { 4 }
fn d_artifact_total_mib() -> u64 { 16 }
fn d_artifact_ttl_days() -> u64 { 7 }
fn d_artifact_keep_gens() -> usize { 3 }
fn d_summary_tokens() -> u64 { 2048 }
fn d_reasoning_tokens() -> u64 { 8192 }
fn d_max_directives() -> usize { 16 }
fn d_pending_tool_timeout_s() -> u64 { 180 }
fn d_pending_job_timeout_s() -> u64 { 3600 }
fn d_scale() -> f64 { 1.3 }
fn d_page_turns() -> u64 { 4 }
fn d_page_min() -> u64 { 500 }
fn d_page_batch() -> u64 { 32 }
fn d_ws_agent_mib() -> u64 { 256 }
fn d_ws_agent_files() -> u64 { 2000 }
fn d_ws_total_mib() -> u64 { 4096 }
fn d_ws_total_files() -> u64 { 50_000 }
fn d_ws_min_free() -> u64 { 40 }
fn d_tz() -> String { "UTC".into() }
fn d_run_strip() -> Vec<String> { vec!["buzz_subscribe".into()] }
fn d_run_keep() -> usize { 20 }
fn d_run_limit() -> u64 { 900 }
fn d_max_per_hour() -> u32 { 12 }
fn d_max_hops() -> u64 { 6 }
fn d_max_handoffs() -> u32 { 20 }

#[derive(Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NodeMeta {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_length: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slots: Option<u32>,
    /// Per-node override for global `reserve_slots` (0 lets FreeFitty use every slot on a dedicated worker node).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reserve_slots: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grant: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub down_wait_s: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shared_messages: Option<bool>,
    /// Sent as `Authorization: Bearer` on every request to this node (a hosted or keyed endpoint, a StrixFold with
    /// API keys); unset = no credentials, as for the pod's own nodes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bearer_token: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub keep_step: Option<u64>,
    /// The `reasoning_effort` every chat request to this node carries ("low", "medium", "high": what the node's
    /// engine takes). Unset: "low" on a node serving `dsv41`, nothing on any other. "" sends nothing. DeepSeek V4.1
    /// with thinking off and no sampling settings decodes greedily into fixed points: pod 2026-11-17, a librarian
    /// thread made one call in 293 turns, and the same turn replayed with `reasoning_effort` "low" went on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<String>,
    /// Default sampling temperature sent to this node when the request omits one (unset: 0.0 on qwen4 nodes, none on others).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    /// Per-node `max_thinking_tokens` for `reasoning_effort = "low"` (or unset effort on qwen4; default 256 on qwen4).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub low_thinking_tokens: Option<u64>,
    /// Per-node `max_thinking_tokens` for `reasoning_effort = "medium"` (default 640 on qwen4).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub medium_thinking_tokens: Option<u64>,
    /// Per-node/per-model override for `compact_reasoning_tokens` (unset: global `compact_reasoning_tokens`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compact_reasoning_tokens: Option<u64>,
    /// Per-node/per-model override for `compact_keep_tokens` (unset: global `compact_keep_tokens`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compact_keep_tokens: Option<u64>,
    /// An on-demand window engine (ondemand.rs): `window_url` exits 0 open / 2 pending / 1 none, `window_up` starts a
    /// window and returns at once. Both or neither, and only on a node with its own `model`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window_up: Option<String>,
    /// Turns that may wait for a loading window (default 8); the rest are deferred by `window_retry_s` (default 120).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window_park: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window_retry_s: Option<u64>,
}

impl Config {
    /// How long a turn of `model` waits while no node serving it is up: the longest `down_wait_s` among its nodes,
    /// else `node_down_wait_s`.
    pub fn down_wait_s(&self, model: &str) -> u64 {
        self.nodes.iter().filter(|u| self.node_model(u) == model).filter_map(|u| self.node_meta.get(u).and_then(|m| m.down_wait_s)).max().unwrap_or(self.node_down_wait_s)
    }

    /// Whether requests of `model` carry `shared_messages`: every node serving it takes the field (one that does not
    /// might refuse it).
    pub fn takes_shared_messages(&self, model: &str) -> bool {
        let mut serving = self.nodes.iter().filter(|u| self.node_model(u) == model).peekable();
        serving.peek().is_some() && serving.all(|u| self.node_meta.get(u.as_str()).and_then(|m| m.shared_messages) == Some(true))
    }

    /// The fewest tokens an export of a `prompt_tokens`-token prompt from `node` must cover to be that prompt's own
    /// state (not the system prompt's): all but the last message's few tokens, less the node's keep_step.
    /// DeepSeek-V4.1 (`dsv41` / strixflerp) keeps states at 2048-token chunk boundaries unless overridden.
    pub fn min_cover(&self, node: &str, prompt_tokens: u64) -> u64 {
        let default_step = if self.node_model(node) == DSV41 { 2048 } else { 0 };
        let step = self.node_meta.get(node).and_then(|m| m.keep_step).unwrap_or(default_step);
        prompt_tokens.saturating_sub(64 + step)
    }

    /// The window commands of `model`, when a node serving it is an on-demand window engine.
    pub fn window_for(&self, model: &str) -> Option<crate::ondemand::WindowCmds> {
        self.nodes.iter().filter(|u| self.node_model(u) == model).filter_map(|u| self.node_meta.get(u.as_str())).find_map(|m| {
            Some(crate::ondemand::WindowCmds { url: m.window_url.clone()?, up: m.window_up.clone()?, park: m.window_park.unwrap_or(8), retry_s: m.window_retry_s.unwrap_or(120) })
        })
    }

    /// Whether a thread id matches `live_threads`: exactly, or by the prefix before a trailing `*`.
    pub fn live_match(&self, thread: &str) -> bool {
        self.live_threads.iter().any(|p| match p.strip_suffix('*') { Some(pre) => thread.starts_with(pre), None => thread == p })
    }

    /// The `reasoning_effort` a chat request to `node` carries: its `node_meta` reasoning_effort ("" = none), else
    /// "low" when it serves `dsv41`, else none.
    pub fn reasoning_effort(&self, node: &str) -> Option<&str> {
        match self.node_meta.get(node).and_then(|m| m.reasoning_effort.as_deref()) {
            Some(e) => Some(e).filter(|e| !e.is_empty()),
            None => (self.node_model(node) == DSV41).then_some("low"),
        }
    }

    pub fn is_qwen4(&self, node: &str) -> bool {
        self.node_model(node).starts_with(QWEN4_PREFIX)
    }

    /// Default sampling temperature for `node`: explicit `node_meta.temperature`, else 0.0 on qwen4 nodes.
    pub fn temperature(&self, node: &str) -> Option<f64> {
        self.node_meta
            .get(node)
            .and_then(|m| m.temperature)
            .or_else(|| self.is_qwen4(node).then_some(0.0))
    }

    /// Per-request `max_thinking_tokens` budget for `node` given the effective `reasoning_effort`.
    pub fn max_thinking_tokens_for(&self, node: &str, effort: Option<&str>) -> Option<u64> {
        let m = self.node_meta.get(node);
        match effort {
            Some("none") | Some("high") | Some("") => None,
            Some("medium") => m
                .and_then(|m| m.medium_thinking_tokens)
                .or_else(|| self.is_qwen4(node).then_some(640)),
            Some("low") | None => m
                .and_then(|m| m.low_thinking_tokens)
                .or_else(|| self.is_qwen4(node).then_some(256)),
            _ => None,
        }
    }

    /// A chat request as `node` is sent it: with the node's `reasoning_effort`, greedy `temperature`, and
    /// effort-mapped `max_thinking_tokens` (strixite), unless the request names its own
    /// ("" on `reasoning_effort` explicitly suppresses the node's default and is stripped before sending).
    pub fn served<'a>(&self, node: &str, body: &'a serde_json::Value) -> std::borrow::Cow<'a, serde_json::Value> {
        let suppressed = body.get("reasoning_effort").and_then(|v| v.as_str()) == Some("");
        let add_effort = if suppressed {
            None
        } else if body.get("reasoning_effort").is_none() {
            self.reasoning_effort(node)
        } else {
            None
        };
        let add_temp = if body.get("temperature").is_none() {
            self.temperature(node)
        } else {
            None
        };
        let has_explicit_thinking = body.get("max_thinking_tokens").is_some()
            || body.get("thinking").is_some()
            || body.get("reasoning").is_some()
            || body.get("enable_thinking").is_some();
        let eff = if suppressed {
            Some("")
        } else {
            body.get("reasoning_effort").and_then(|v| v.as_str()).or(add_effort)
        };
        let add_budget = if suppressed || has_explicit_thinking {
            None
        } else {
            self.max_thinking_tokens_for(node, eff)
        };
        if !suppressed && add_effort.is_none() && add_temp.is_none() && add_budget.is_none() {
            return std::borrow::Cow::Borrowed(body);
        }
        let mut b = body.clone();
        if suppressed {
            if let Some(m) = b.as_object_mut() {
                m.remove("reasoning_effort");
            }
        } else if let Some(e) = add_effort {
            b["reasoning_effort"] = e.into();
        }
        if let Some(t) = add_temp {
            b["temperature"] = serde_json::json!(t);
        }
        if let Some(budget) = add_budget {
            b["max_thinking_tokens"] = serde_json::json!(budget);
        }
        std::borrow::Cow::Owned(b)
    }

    /// The model a node serves: its `node_meta` model, else `model`.
    pub fn node_model(&self, url: &str) -> &str {
        self.node_meta.get(url).and_then(|m| m.model.as_deref()).unwrap_or(&self.model)
    }

    /// Slots reserved on `url` for clients outside FreeFitty: its `node_meta.reserve_slots`, else global `reserve_slots`.
    pub fn node_reserve_slots(&self, url: &str) -> u32 {
        self.node_meta.get(url).and_then(|m| m.reserve_slots).unwrap_or(self.reserve_slots)
    }
}

impl Default for Config {
    fn default() -> Self {
        toml::from_str("").expect("every field has a default")
    }
}

impl Config {
    pub fn load(path: &Path) -> Result<Config> {
        let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        let mut c: Config = toml::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
        c.config_path = Some(path.to_path_buf());
        for (name, file, token) in [
            ("operator_token", &c.operator_token_file, &mut c.operator_token),
            ("callback_token", &c.callback_token_file, &mut c.callback_token),
        ] {
            if let Some(f) = file {
                if !token.is_empty() { bail!("{}: set {name} or {name}_file, not both", path.display()); }
                *token = std::fs::read_to_string(f).with_context(|| format!("reading {name}_file {}", f.display()))?.trim().to_owned();
            }
        }
        for (url, raw) in &c.node_tokens {
            let resolved = if let Some(file_path) = raw.strip_prefix("file:") {
                let t = std::fs::read_to_string(file_path)
                    .with_context(|| format!("reading node_tokens for {url} from {file_path}"))?
                    .trim()
                    .to_owned();
                if t.is_empty() {
                    bail!("{}: node_tokens file {file_path} for {url} is empty", path.display());
                }
                t
            } else {
                raw.trim().to_owned()
            };
            if !resolved.is_empty() {
                c.node_meta.entry(url.clone()).or_default().bearer_token = Some(resolved);
            }
        }
        for (url, meta) in &mut c.node_meta {
            if let Some(raw) = meta.bearer_token.as_deref() {
                if let Some(file_path) = raw.strip_prefix("file:") {
                    let t = std::fs::read_to_string(file_path)
                        .with_context(|| format!("reading bearer_token for {url} from {file_path}"))?
                        .trim()
                        .to_owned();
                    if t.is_empty() {
                        bail!("{}: bearer_token file {file_path} for {url} is empty", path.display());
                    }
                    meta.bearer_token = Some(t);
                }
            }
        }
        c.check()?;
        Ok(c)
    }

    /// The resolved path of a file the model named, when `read_roots` lets it read there.
    pub fn model_read(&self, p: &str) -> Result<PathBuf> {
        let real = std::fs::canonicalize(p).with_context(|| format!("reading {p}"))?;
        let under = |d: &Path| std::fs::canonicalize(d).is_ok_and(|d| real.starts_with(d));
        let park = self.park_dir.clone().unwrap_or_else(|| self.data_dir.join("parked"));
        let own = [
            Some(self.data_dir.as_path()),
            Some(park.as_path()),
            self.config_path.as_deref().and_then(|c| c.parent()),
            self.operator_token_file.as_deref(),
            self.callback_token_file.as_deref(),
        ];
        let expert_defs = self.experts_dir.as_deref().is_some_and(under);
        if own.into_iter().flatten().any(under) && !expert_defs {
            bail!("{p} is in FreeFitty's own files, which no thread reads");
        }
        if !self.read_roots.iter().any(|r| under(r)) {
            if self.read_roots.is_empty() { bail!("{p}: threads read no files here (read_roots is empty)"); }
            bail!("{p} is outside read_roots ({})", self.read_roots.iter().map(|r| r.display().to_string()).collect::<Vec<_>>().join(", "));
        }
        Ok(real)
    }

    pub fn check(&self) -> Result<()> {
        for (name, v) in [("operator_token", &self.operator_token), ("callback_token", &self.callback_token)] {
            if v.len() < 16 || !v.bytes().all(|b| b.is_ascii_alphanumeric() || b"._~-".contains(&b)) {
                bail!("{name} must be 16+ URL-safe characters; `freefitty init` writes one");
            }
        }
        if self.operator_token == self.callback_token {
            bail!("operator_token and callback_token must differ");
        }
        for (u, m) in &self.node_meta {
            if !self.nodes.contains(u) { bail!("node_meta names {u:?}, which is not in nodes"); }
            if m.window_url.is_some() != m.window_up.is_some() { bail!("node_meta {u:?}: window_url and window_up go together"); }
            if m.window_url.is_some() && m.model.as_deref().is_none_or(|x| x == self.model) {
                bail!("node_meta {u:?}: a window engine needs its own model (a turn of the default model must never start a window)");
            }
        }
        if self.repeat_nudge > 0 && self.repeat_end > 0 && self.repeat_nudge >= self.repeat_end {
            bail!("repeat_nudge ({}) must be below repeat_end ({})", self.repeat_nudge, self.repeat_end);
        }
        for n in &self.nodes {
            if !(n.starts_with("http://") || n.starts_with("https://")) || n.ends_with('/') {
                bail!("node {n:?} must be http(s)://host:port without a trailing slash");
            }
        }
        if !self.callback_base.is_empty() && !self.callback_base.starts_with("http") {
            bail!("callback_base must be a URL");
        }
        if self.default_timezone.parse::<chrono_tz::Tz>().is_err() { bail!("default_timezone {:?} is not an IANA zone name", self.default_timezone); }
        if let Some(w) = &self.workspace_dir {
            // compared as written and as resolved (the directory may not exist yet: its nearest existing ancestor)
            let norm = |p: &Path| -> PathBuf {
                let mut tail = Vec::new();
                let mut cur = p.to_path_buf();
                while !cur.exists() {
                    match (cur.file_name().map(|n| n.to_owned()), cur.parent().map(Path::to_path_buf)) {
                        (Some(n), Some(parent)) => { tail.push(n); cur = parent; }
                        _ => break,
                    }
                }
                let mut real = std::fs::canonicalize(&cur).unwrap_or(cur);
                for n in tail.into_iter().rev() { real.push(n); }
                real
            };
            let park = self.park_dir.clone().unwrap_or_else(|| self.data_dir.join("parked"));
            let own = [Some(self.data_dir.clone()), Some(park), self.config_path.as_deref().and_then(|c| c.parent()).map(Path::to_path_buf)];
            for o in own.into_iter().flatten() {
                if norm(w).starts_with(norm(&o)) { bail!("workspace_dir {} is inside {}, one of FreeFitty's own directories", w.display(), o.display()); }
            }
        }
        if self.compact_at_tokens > 0 {
            if !self.compaction { bail!("compact_at_tokens needs compaction = true"); }
            if self.max_context_tokens > 0 && self.compact_at_tokens >= self.max_context_tokens {
                bail!("compact_at_tokens must be under max_context_tokens");
            }
            if self.compact_at_tokens <= 4 * self.compact_summary_tokens {
                bail!("compact_at_tokens must be over four times compact_summary_tokens");
            }
        }
        if self.window_trim_tokens > 0 && self.window_tokens > 0 && self.window_trim_tokens >= self.window_tokens {
            bail!("window_trim_tokens must be under window_tokens");
        }
        if self.max_context_tokens > 0 && self.window_tokens > self.max_context_tokens {
            bail!("window_tokens must not exceed max_context_tokens");
        }
        if !(1.0..=4.0).contains(&self.est_scale_default) { bail!("est_scale_default must be between 1 and 4"); }
        if !self.warm_on_start.is_empty() && self.experts_dir.is_none() {
            bail!("warm_on_start needs experts_dir");
        }
        Ok(())
    }

    /// A config with fresh tokens, the model's address list to be filled in by hand.
    pub fn fresh() -> Config {
        Config { operator_token: token(), callback_token: token(), ..Config::default() }
    }

    pub fn callback_url(&self) -> String {
        let base = if self.callback_base.is_empty() { format!("http://{}", self.listen) } else { self.callback_base.clone() };
        format!("{}/rap/callback/{}", base.trim_end_matches('/'), self.callback_token)
    }

    /// Effective `compact_reasoning_tokens` for a thread on `node` / `model`:
    /// checks `node_meta[node]`, then `self.nodes` in order for a node serving `model`, then global `compact_reasoning_tokens`.
    pub fn compact_reasoning_tokens_for(&self, node: Option<&str>, model: &str) -> u64 {
        if let Some(u) = node {
            if let Some(v) = self.node_meta.get(u).and_then(|m| m.compact_reasoning_tokens) {
                return v;
            }
        }
        for u in &self.nodes {
            if let Some(m) = self.node_meta.get(u) {
                if m.model.as_deref().unwrap_or(&self.model) == model {
                    if let Some(v) = m.compact_reasoning_tokens {
                        return v;
                    }
                }
            }
        }
        // fallback if node_meta has a model entry not listed in self.nodes (deterministic by URL)
        let mut keys: Vec<&String> = self.node_meta.keys().collect();
        keys.sort();
        for u in keys {
            if let Some(m) = self.node_meta.get(u) {
                if m.model.as_deref().unwrap_or(&self.model) == model {
                    if let Some(v) = m.compact_reasoning_tokens {
                        return v;
                    }
                }
            }
        }
        self.compact_reasoning_tokens
    }

    /// Effective `compact_keep_tokens` override for a thread on `node` / `model`.
    /// `Some(0)` explicitly disables `KEEP`; `None` uses the default fallback (`compact_at_tokens / 4` or 8192).
    pub fn compact_keep_tokens_for(&self, node: Option<&str>, model: &str) -> Option<u64> {
        if let Some(u) = node {
            if let Some(v) = self.node_meta.get(u).and_then(|m| m.compact_keep_tokens) {
                return Some(v);
            }
        }
        for u in &self.nodes {
            if let Some(m) = self.node_meta.get(u) {
                if m.model.as_deref().unwrap_or(&self.model) == model {
                    if let Some(v) = m.compact_keep_tokens {
                        return Some(v);
                    }
                }
            }
        }
        let mut keys: Vec<&String> = self.node_meta.keys().collect();
        keys.sort();
        for u in keys {
            if let Some(m) = self.node_meta.get(u) {
                if m.model.as_deref().unwrap_or(&self.model) == model {
                    if let Some(v) = m.compact_keep_tokens {
                        return Some(v);
                    }
                }
            }
        }
        (self.compact_keep_tokens > 0).then_some(self.compact_keep_tokens)
    }

    pub fn compact_prompt(&self) -> Result<String> {
        Ok(match &self.compact_prompt_file {
            Some(f) => std::fs::read_to_string(f).with_context(|| format!("reading {}", f.display()))?,
            None => include_str!("compact.md").to_owned(),
        }
        .trim()
        .to_owned())
    }

    /// The system prompt, and what was hoisted into it.
    pub fn system_prompt(&self) -> Result<(String, Vec<Hoisted>)> {
        let mut p = match &self.system_prompt_file {
            Some(f) => std::fs::read_to_string(f).with_context(|| format!("reading {}", f.display()))?,
            None => include_str!("prompt.md").to_owned(),
        };
        if !self.system_prompt_extra.is_empty() {
            p.push_str("\n\n");
            p.push_str(self.system_prompt_extra.trim());
        }
        let mut hoisted = Vec::new();
        for cmd in &self.system_prompt_commands {
            let text = hoist(cmd)?;
            p.push_str("\n\n");
            p.push_str(text.trim());
            hoisted.push(Hoisted::of(cmd, &text));
        }
        Ok((p.trim().to_owned(), hoisted))
    }
}

/// 32 URL-safe characters from the OS's randomness.
pub fn token() -> String {
    use rand::RngCore;
    const ALPHABET: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-";
    let mut bytes = [0u8; 32];
    rand::rng().fill_bytes(&mut bytes);
    bytes.iter().map(|b| ALPHABET[(*b & 63) as usize] as char).collect()
}

/// 16 hex characters: thread ids, event ids, call ids.
pub fn id() -> String {
    use rand::RngCore;
    let mut b = [0u8; 8];
    rand::rng().fill_bytes(&mut b);
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// One `system_prompt_commands` entry as it was run: the command, its output's first line (the tool's version,
/// when the tool says it first), and a hash of the output.
#[derive(Clone, Debug, serde::Serialize)]
pub struct Hoisted {
    pub command: Vec<String>,
    pub version: String,
    pub sha: String,
    pub bytes: usize,
}

impl Hoisted {
    pub fn of(command: &[String], text: &str) -> Hoisted {
        Hoisted { command: command.to_vec(), version: text.trim().lines().next().unwrap_or("").trim_start_matches('#').trim().to_owned(), sha: crate::rap::short_hash(text.trim()), bytes: text.trim().len() }
    }
}

/// Run one hoist command: its standard output, or why not (exit status, nothing printed, 30 s without finishing).
pub fn hoist(cmd: &[String]) -> Result<String> {
    let (prog, args) = cmd.split_first().context("an empty system_prompt_commands entry")?;
    let child = std::process::Command::new(prog).args(args).stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped()).stderr(std::process::Stdio::piped())
        .spawn().with_context(|| format!("running {cmd:?}"))?;
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || { let _ = tx.send(child.wait_with_output()); });
    let out = rx.recv_timeout(std::time::Duration::from_secs(30)).map_err(|_| anyhow::anyhow!("{cmd:?} did not finish in 30 s"))?
        .with_context(|| format!("running {cmd:?}"))?;
    if !out.status.success() {
        anyhow::bail!("{cmd:?} exited {}: {}", out.status, String::from_utf8_lossy(&out.stderr).trim().chars().take(300).collect::<String>());
    }
    let text = String::from_utf8(out.stdout).with_context(|| format!("{cmd:?} printed non-UTF-8"))?;
    if text.trim().is_empty() { anyhow::bail!("{cmd:?} printed nothing"); }
    Ok(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_model_reads_only_under_read_roots_and_never_freefittys_own_files() {
        let d = std::env::temp_dir().join(format!("ff-roots-{}", std::process::id()));
        let (docs, home) = (d.join("docs"), d.join("ff"));
        for x in [&docs, &home.join("data"), &home.join("experts"), &d.join("other")] { std::fs::create_dir_all(x).unwrap(); }
        for f in [docs.join("a.md"), home.join("freefitty.toml"), home.join("data/x"), home.join("experts/e.toml"), d.join("other/b.md")] { std::fs::write(f, "x").unwrap(); }
        std::os::unix::fs::symlink(home.join("freefitty.toml"), docs.join("sneaky.md")).unwrap();
        let mut c = Config { data_dir: home.join("data"), experts_dir: Some(home.join("experts")), config_path: Some(home.join("freefitty.toml")), ..Config::default() };
        let p = |x: &Path| x.display().to_string();
        assert!(c.model_read(&p(&docs.join("a.md"))).unwrap_err().to_string().contains("read_roots is empty"));
        c.read_roots = vec![docs.clone()];
        assert!(c.model_read(&p(&docs.join("a.md"))).is_ok());
        assert!(c.model_read(&p(&d.join("other/b.md"))).unwrap_err().to_string().contains("outside read_roots"));
        assert!(c.model_read(&p(&docs.join("../other/b.md"))).is_err(), ".. leaves the root");
        c.read_roots = vec![d.clone()];  // a root over FreeFitty's own directory still leaves it closed
        for own in [docs.join("sneaky.md"), home.join("freefitty.toml"), home.join("data/x")] {
            assert!(c.model_read(&p(&own)).unwrap_err().to_string().contains("FreeFitty's own"), "{}", own.display());
        }
        assert!(c.model_read(&p(&home.join("experts/e.toml"))).is_ok(), "expert definitions stay readable");
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn live_threads_match_exactly_or_by_prefix() {
        let c = Config::default();
        assert!(c.live_threads.is_empty() && !c.live_match("agent-a"), "off by default");
        assert_eq!((c.live_idle_s, c.live_max), (600, 2));
        let c = Config { live_threads: vec!["agent-*".into(), "scout".into()], ..Config::default() };
        assert!(c.live_match("agent-a") && c.live_match("agent-") && c.live_match("scout"));
        assert!(!c.live_match("agent") && !c.live_match("scout2") && !c.live_match("my-agent-a"));
        let all = Config { live_threads: vec!["*".into()], ..Config::default() };
        assert!(all.live_match("anything"));
    }

    #[test]
    fn a_model_waits_as_long_as_its_slowest_node_allows() {
        let mut c = Config { node_down_wait_s: 120, nodes: vec!["http://a:1".into(), "http://f:2".into()], ..Config::default() };
        c.node_meta.insert("http://f:2".into(), NodeMeta { model: Some("dsv41".into()), down_wait_s: Some(900), ..Default::default() });
        assert_eq!(c.down_wait_s("dsv41"), 900);
        assert_eq!(c.down_wait_s(&c.model.clone()), 120, "the default model keeps node_down_wait_s");
        assert_eq!(c.down_wait_s("other"), 120);
    }

    #[test]
    fn dsv41_nodes_are_sent_reasoning_effort_low_unless_node_meta_says() {
        let toml = r#"
            nodes = ["http://a:1", "http://f:2", "http://g:3", "http://h:4", "http://q:5"]
            [node_meta."http://f:2"]
            model = "dsv41"
            [node_meta."http://g:3"]
            model = "dsv41"
            reasoning_effort = "high"
            [node_meta."http://h:4"]
            model = "dsv41"
            reasoning_effort = ""
            [node_meta."http://q:5"]
            reasoning_effort = "medium"
        "#;
        let c: Config = toml::from_str(toml).unwrap();
        assert_eq!(c.reasoning_effort("http://a:1"), None, "nothing for the default model");
        assert_eq!(c.reasoning_effort("http://f:2"), Some("low"), "dsv41's default");
        assert_eq!(c.reasoning_effort("http://g:3"), Some("high"), "freefitty.toml says otherwise");
        assert_eq!(c.reasoning_effort("http://h:4"), None, "\"\" turns it off");
        assert_eq!(c.reasoning_effort("http://q:5"), Some("medium"), "any node may be given one");
        let body = serde_json::json!({"model": "dsv41", "messages": []});
        assert_eq!(c.served("http://f:2", &body)["reasoning_effort"], "low");
        assert!(c.served("http://a:1", &body).get("reasoning_effort").is_none());
        assert!(c.served("http://h:4", &body).get("reasoning_effort").is_none());
        let own = serde_json::json!({"model": "dsv41", "messages": [], "reasoning_effort": "high"});
        assert_eq!(c.served("http://f:2", &own)["reasoning_effort"], "high", "a request that names its own keeps it");
        // a pod whose default model is dsv41 needs no node_meta for it
        let all = Config { model: "dsv41".into(), nodes: vec!["http://f:2".into()], ..Config::default() };
        assert_eq!(all.reasoning_effort("http://f:2"), Some("low"));
    }

    #[test]
    fn the_repeat_guard_counts_come_from_the_config() {
        let c = Config::fresh();
        assert_eq!((c.repeat_nudge, c.repeat_end), (5, 20));
        let c: Config = toml::from_str("repeat_nudge = 3\nrepeat_end = 8\n").unwrap();
        assert_eq!((c.repeat_nudge, c.repeat_end), (3, 8));
        let bad = Config { repeat_nudge: 20, ..Config::fresh() };
        assert!(bad.check().unwrap_err().to_string().contains("repeat_nudge (20) must be below repeat_end (20)"));
        assert!(Config { repeat_nudge: 0, ..Config::fresh() }.check().is_ok(), "0 turns the line off");
        assert!(Config { repeat_end: 0, ..Config::fresh() }.check().is_ok(), "0 turns the end off");
    }

    #[test]
    fn a_node_that_keeps_at_chunk_ends_covers_up_to_a_chunk_less() {
        let mut c = Config { nodes: vec!["http://a:1".into(), "http://f:2".into()], ..Config::default() };
        c.node_meta.insert("http://f:2".into(), NodeMeta { keep_step: Some(2048), ..Default::default() });
        assert_eq!(c.min_cover("http://a:1", 70_000), 69_936);
        assert_eq!(c.min_cover("http://f:2", 70_000), 67_888);
        assert_eq!(c.min_cover("http://f:2", 100), 0);
    }

    #[test]
    fn hoisted_commands_follow_the_extra_text_in_order() {
        let dir = tempfile::tempdir().unwrap();
        let a = dir.path().join("a.md");
        std::fs::write(&a, "\n# tool 1.2 (contract 3)\nUSAGE\n").unwrap();
        let cmd = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<String>>();
        let c = Config { system_prompt_extra: "EXTRA".into(), system_prompt_commands: vec![cmd(&["cat", a.to_str().unwrap()]), cmd(&["printf", "SECOND"])], ..Config::default() };
        let (p, h) = c.system_prompt().unwrap();
        assert!(p.ends_with("EXTRA\n\n# tool 1.2 (contract 3)\nUSAGE\n\nSECOND"), "{p}");
        assert_eq!(h[0].version, "tool 1.2 (contract 3)", "the first line names the version");
        assert_eq!((h[1].version.as_str(), h[1].bytes), ("SECOND", 6));
        for bad in [cmd(&["cat", dir.path().join("gone.md").to_str().unwrap()]), cmd(&["true"]), cmd(&["no-such-command-here"])] {
            let c = Config { system_prompt_commands: vec![bad.clone()], ..Config::default() };
            assert!(c.system_prompt().is_err(), "{bad:?} stops the start, not a silent prompt without it");
        }
    }

    #[test]
    fn tokens_come_from_their_files_and_never_both_ways() {
        let t = tempfile::tempdir().unwrap();
        let d = t.path().join("secrets");
        std::fs::create_dir_all(&d).unwrap();
        std::fs::create_dir_all(t.path().join("conf")).unwrap();
        std::fs::write(d.join("op"), "operatortoken-0123456789\n").unwrap();
        std::fs::write(d.join("cb"), "callbacktoken-0123456789").unwrap();
        std::fs::write(d.join("notes.md"), "x").unwrap();
        let cfg = t.path().join("conf/freefitty.toml");
        let files = format!("operator_token_file = {:?}\ncallback_token_file = {:?}\n", d.join("op"), d.join("cb"));
        std::fs::write(&cfg, &files).unwrap();
        let c = Config::load(&cfg).unwrap();
        assert_eq!((c.operator_token.as_str(), c.callback_token.as_str()), ("operatortoken-0123456789", "callbacktoken-0123456789"));
        let mut c2 = c.clone();
        c2.read_roots = vec![d.clone()];
        assert!(c2.model_read(&d.join("notes.md").display().to_string()).is_ok());
        assert!(c2.model_read(&d.join("op").display().to_string()).unwrap_err().to_string().contains("FreeFitty's own"), "a token file stays closed");
        std::fs::write(&cfg, format!("{files}operator_token = \"inline-token-0123456789\"\n")).unwrap();
        assert!(Config::load(&cfg).err().unwrap().to_string().contains("not both"));
    }

    #[test]
    fn compact_headroom_per_node_and_model_overrides() {
        let mut cfg = Config::default();
        cfg.model = "dsv41".into();
        cfg.compact_reasoning_tokens = 8192;
        cfg.compact_keep_tokens = 4000;
        let mut qm = NodeMeta::default();
        qm.model = Some("qwen4-35b-a3b".into());
        qm.compact_reasoning_tokens = Some(2048);
        qm.compact_keep_tokens = Some(1500);
        cfg.node_meta.insert("http://192.0.2.51:18080".into(), qm);
        // exact node URL match
        assert_eq!(cfg.compact_reasoning_tokens_for(Some("http://192.0.2.51:18080"), "qwen4-35b-a3b"), 2048);
        assert_eq!(cfg.compact_keep_tokens_for(Some("http://192.0.2.51:18080"), "qwen4-35b-a3b"), Some(1500));
        // model match without node URL
        assert_eq!(cfg.compact_reasoning_tokens_for(None, "qwen4-35b-a3b"), 2048);
        assert_eq!(cfg.compact_keep_tokens_for(None, "qwen4-35b-a3b"), Some(1500));
        // other model falls back to global
        assert_eq!(cfg.compact_reasoning_tokens_for(Some("http://192.0.2.50:18080"), "dsv41"), 8192);
        assert_eq!(cfg.compact_keep_tokens_for(Some("http://192.0.2.50:18080"), "dsv41"), Some(4000));
        // explicit Some(0) disables KEEP on that node
        cfg.node_meta.get_mut("http://192.0.2.51:18080").unwrap().compact_keep_tokens = Some(0);
        assert_eq!(cfg.compact_keep_tokens_for(Some("http://192.0.2.51:18080"), "qwen4-35b-a3b"), Some(0));
    }

    #[test]
    fn node_meta_reserve_slots_overrides_global_per_node() {
        let toml = r#"
            reserve_slots = 2
            nodes = ["http://dsv:1", "http://qwen-b:2", "http://qwen-e:3"]
            [node_meta."http://dsv:1"]
            model = "dsv41"
            slots = 16
            [node_meta."http://qwen-b:2"]
            model = "qwen4-35b-a3b"
            slots = 8
            reserve_slots = 0
            [node_meta."http://qwen-e:3"]
            model = "qwen4-35b-a3b"
            slots = 8
            reserve_slots = 1
        "#;
        let c: Config = toml::from_str(toml).unwrap();
        assert_eq!(c.node_reserve_slots("http://dsv:1"), 2);
        assert_eq!(c.node_reserve_slots("http://qwen-b:2"), 0);
        assert_eq!(c.node_reserve_slots("http://qwen-e:3"), 1);
    }

    #[test]
    fn qwen4_nodes_default_to_greedy_temp_and_effort_mapped_thinking_budgets() {
        let toml = r#"
            nodes = ["http://dsv:1", "http://qwen-b:2", "http://qwen-custom:3"]
            [node_meta."http://dsv:1"]
            model = "dsv41"
            [node_meta."http://qwen-b:2"]
            model = "qwen4-35b-a3b"
            [node_meta."http://qwen-custom:3"]
            model = "qwen4-35b-a3b"
            temperature = 0.2
            low_thinking_tokens = 128
            medium_thinking_tokens = 512
        "#;
        let c: Config = toml::from_str(toml).unwrap();

        // dsv41 keeps reasoning_effort="low" and stays untouched on temperature/max_thinking_tokens
        let dsv_body = serde_json::json!({"model": "dsv41", "messages": []});
        let dsv_out = c.served("http://dsv:1", &dsv_body);
        assert_eq!(dsv_out["reasoning_effort"], "low");
        assert!(dsv_out.get("temperature").is_none());
        assert!(dsv_out.get("max_thinking_tokens").is_none());

        // qwen4 default / low effort -> temp 0.0, max_thinking_tokens 256
        let q_def = serde_json::json!({"model": "qwen4-35b-a3b", "messages": []});
        let q_out = c.served("http://qwen-b:2", &q_def);
        assert_eq!(q_out["temperature"], 0.0);
        assert_eq!(q_out["max_thinking_tokens"], 256);

        let q_low = serde_json::json!({"model": "qwen4-35b-a3b", "messages": [], "reasoning_effort": "low"});
        assert_eq!(c.served("http://qwen-b:2", &q_low)["max_thinking_tokens"], 256);

        // medium -> 640; high / none / "" -> no max_thinking_tokens
        let q_med = serde_json::json!({"model": "qwen4-35b-a3b", "messages": [], "reasoning_effort": "medium"});
        assert_eq!(c.served("http://qwen-b:2", &q_med)["max_thinking_tokens"], 640);

        let q_high = serde_json::json!({"model": "qwen4-35b-a3b", "messages": [], "reasoning_effort": "high"});
        assert!(c.served("http://qwen-b:2", &q_high).get("max_thinking_tokens").is_none());

        let q_none = serde_json::json!({"model": "qwen4-35b-a3b", "messages": [], "reasoning_effort": "none"});
        assert!(c.served("http://qwen-b:2", &q_none).get("max_thinking_tokens").is_none());

        let q_sup = serde_json::json!({"model": "qwen4-35b-a3b", "messages": [], "reasoning_effort": ""});
        let q_sup_out = c.served("http://qwen-b:2", &q_sup);
        assert!(q_sup_out.get("reasoning_effort").is_none());
        assert!(q_sup_out.get("max_thinking_tokens").is_none());

        // caller & node_meta overrides respected
        let q_caller = serde_json::json!({"model": "qwen4-35b-a3b", "messages": [], "temperature": 0.7, "max_thinking_tokens": 999});
        let q_caller_out = c.served("http://qwen-b:2", &q_caller);
        assert_eq!(q_caller_out["temperature"], 0.7);
        assert_eq!(q_caller_out["max_thinking_tokens"], 999);

        let q_cust = c.served("http://qwen-custom:3", &q_med);
        assert_eq!(q_cust["temperature"], 0.2);
        assert_eq!(q_cust["max_thinking_tokens"], 512);
    }
}
