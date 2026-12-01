//! The freefitty command: `serve` runs the daemon; everything else talks to a running one over its API with
//! the operator token from the same config file.

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use freefitty::config::Config;
use serde_json::{json, Value};
use std::path::PathBuf;

#[derive(Parser)]
#[command(name = "freefitty", version = freefitty::BUILD, about = "Durable agents on a cluster of Strix Halos")]
struct Cli {
    /// The config file.
    #[arg(short, long, default_value = "freefitty.toml", global = true)]
    config: PathBuf,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Write a config file with fresh tokens.
    Init {
        /// Model nodes, http://host:port, comma-separated.
        #[arg(long, value_delimiter = ',')]
        nodes: Vec<String>,
        /// RAP tool servers, comma-separated.
        #[arg(long, value_delimiter = ',')]
        tool_servers: Vec<String>,
        /// Opt-in RAP tool servers, comma-separated: their tools reach only threads whose tool list names them.
        #[arg(long, value_delimiter = ',')]
        optin_tool_servers: Vec<String>,
        #[arg(long)]
        listen: Option<String>,
        #[arg(long)]
        model: Option<String>,
        #[arg(long)]
        data_dir: Option<PathBuf>,
        /// The address tool servers call back (default: the listen address).
        #[arg(long)]
        callback_base: Option<String>,
    },
    /// Run the daemon.
    Serve,
    /// Send a message; prints the thread and message id.
    Say {
        text: String,
        #[arg(short, long)]
        thread: Option<String>,
        /// Start the thread from this expert's prefix.
        #[arg(short, long)]
        expert: Option<String>,
        /// A new thread's tool list, comma-separated: it sees the plain built-ins and these (opt-in tools included).
        #[arg(long, value_delimiter = ',')]
        tools: Option<Vec<String>>,
    },
    /// Send a message and print the thread's replies as they arrive (Ctrl-C to stop).
    Chat {
        text: String,
        #[arg(short, long)]
        thread: Option<String>,
        #[arg(short, long)]
        expert: Option<String>,
        /// A new thread's tool list, comma-separated (see `say`).
        #[arg(long, value_delimiter = ',')]
        tools: Option<Vec<String>>,
    },
    /// Refocus a thread before its next turn (compaction must be on); --focus names the focal point.
    Compact {
        thread: String,
        #[arg(short, long)]
        focus: Option<String>,
    },
    /// Let a thread's turns go first for slots (--off: back to normal); in memory until the daemon restarts.
    Priority {
        thread: String,
        #[arg(long)]
        off: bool,
    },
    /// Experts: list, reload, warm NAME, freeze THREAD NAME [DESCRIPTION].
    Experts {
        #[arg(default_value = "list")]
        action: String,
        args: Vec<String>,
    },
    /// Print replies as they arrive, every thread's or one thread's.
    Watch {
        #[arg(short, long)]
        thread: Option<String>,
    },
    /// List threads.
    Threads,
    /// Print a thread's stored conversation, or with --live what the model sees.
    Show {
        thread: String,
        #[arg(long)]
        live: bool,
    },
    /// Forget a thread: its conversation, queued events and replies.
    Rm { thread: String },
    /// Dead letters: list, redrive or drop them (one thread's with --thread).
    Dlq {
        #[arg(default_value = "list")]
        action: String,
        #[arg(short, long)]
        thread: Option<String>,
    },
    /// The daemon's health: nodes, queue, store.
    Status,
    /// A consistent snapshot of the store now, into <data_dir>/backups (the daemon keeps running).
    Backup,
    /// What was hoisted into the system prompt at start, and which of it a tool has changed since.
    Prompt,
    /// Put a snapshot back as the store: the daemon must be stopped; the current store is kept beside it.
    Restore { file: std::path::PathBuf },
    /// Replay stored histories under a budget window (and tool-result paging with --tau) to measure before
    /// turning anything on: cuts, peak view, token-slices saved, and faults (a later call identical to one that
    /// had left the view). --budget/--trim default to the daemon's; --scale auto uses each thread's node count.
    Replay {
        /// One thread; default every thread with messages.
        #[arg(short, long)]
        thread: Option<String>,
        #[arg(long)]
        budget: Option<u64>,
        #[arg(long)]
        trim: Option<u64>,
        /// Tool results answered this many assistant turns ago are paged out in the simulation (the daemon's
        /// page_results_after_turns); 0 = off.
        #[arg(long, default_value_t = 0)]
        tau: usize,
        #[arg(long, default_value_t = 500)]
        min_bytes: u64,
        /// Results paged per advance (the daemon's page_results_batch).
        #[arg(long, default_value_t = 32)]
        batch: u64,
        /// Tokens the system prompt and tool definitions add to every view.
        #[arg(long, default_value_t = 3000)]
        fixed: u64,
        #[arg(long)]
        json: bool,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Init { nodes, tool_servers, optin_tool_servers, listen, model, data_dir, callback_base } => {
            if cli.config.exists() { bail!("{} exists; delete it to start over", cli.config.display()); }
            let mut c = Config::fresh();
            c.nodes = nodes;
            c.tool_servers = tool_servers;
            c.optin_tool_servers = optin_tool_servers;
            if let Some(l) = listen { c.listen = l; }
            if let Some(m) = model { c.model = m; }
            if let Some(d) = data_dir { c.data_dir = d; }
            if let Some(b) = callback_base { c.callback_base = b; }
            let text = format!("# freefitty.toml: the whole configuration. Tokens are secrets: keep this file 0600.\n{}", toml::to_string_pretty(&c)?);
            write_private(&cli.config, &text)?;
            println!("wrote {}", cli.config.display());
            if c.nodes.is_empty() { println!("add at least one node under `nodes` before `freefitty serve`"); }
            Ok(())
        }
        Cmd::Serve => {
            // FREEFITTY_LOG_FORMAT=json: one JSON object a line (for a log shipper); text otherwise
            let filter = tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into());
            if std::env::var("FREEFITTY_LOG_FORMAT").is_ok_and(|f| f == "json") {
                tracing_subscriber::fmt().json().with_env_filter(filter).with_target(false).init();
            } else {
                tracing_subscriber::fmt().with_env_filter(filter).with_target(false).init();
            }
            tracing::info!("freefitty {}", freefitty::BUILD);
            let cfg = Config::load(&cli.config)?;
            // a host whose engines are not set up yet still holds its threads: nothing runs while no node is up
            if cfg.nodes.is_empty() { tracing::warn!("no nodes in {}: threads wait until nodes are configured", cli.config.display()); }
            let running = freefitty::start(cfg).await?;
            let fault = running.fault.clone();
            let faulted = tokio::select! {
                _ = shutdown_signal() => false,
                _ = fault.notified() => true,
            };
            if faulted {
                tracing::error!("a core task ended; exiting so the service manager restarts the daemon");
                std::process::exit(3);
            }
            tracing::info!("stopping: running slices finish, nothing new starts");
            running.shutdown().await;
            Ok(())
        }
        Cmd::Say { text, thread, expert, tools } => {
            let c = Client::new(&cli.config)?;
            println!("{}", c.say(&text, thread.as_deref(), expert.as_deref(), tools.as_deref()).await?);
            Ok(())
        }
        Cmd::Chat { text, thread, expert, tools } => {
            let c = Client::new(&cli.config)?;
            let sent = c.say(&text, thread.as_deref(), expert.as_deref(), tools.as_deref()).await?;
            let t = sent["thread"].as_str().unwrap_or_default().to_owned();
            eprintln!("thread {t}");
            c.watch(Some(&t)).await
        }
        Cmd::Watch { thread } => Client::new(&cli.config)?.watch(thread.as_deref()).await,
        Cmd::Prompt => {
            println!("{}", serde_json::to_string_pretty(&Client::new(&cli.config)?.get("/prompt").await?)?);
            Ok(())
        }
        Cmd::Backup => {
            println!("{}", Client::new(&cli.config)?.post("/admin/backup", &json!({})).await?);
            Ok(())
        }
        Cmd::Restore { file } => {
            let cfg = Config::load(&cli.config)?;
            let host = if cfg.listen.starts_with("0.0.0.0") { cfg.listen.replacen("0.0.0.0", "127.0.0.1", 1) } else { cfg.listen.clone() };
            if reqwest::Client::new().get(format!("http://{host}/health")).timeout(std::time::Duration::from_secs(3)).send().await.is_ok() {
                bail!("the daemon answers on {host}: stop it first (systemctl --user stop freefitty)");
            }
            let schema = freefitty::store::Store::schema_of(&file)?;
            if schema > freefitty::store::SCHEMA { bail!("{} has schema {schema}; this binary reads up to {}", file.display(), freefitty::store::SCHEMA); }
            let live = cfg.data_dir.join("freefitty.redb");
            if live.exists() {
                let kept = cfg.data_dir.join(format!("freefitty.redb.before-restore-{}", chrono::Utc::now().format("%Y%m%dT%H%M%SZ")));
                std::fs::rename(&live, &kept)?;
                println!("kept the current store as {}", kept.display());
            }
            std::fs::copy(&file, &live)?;
            println!("restored {} as {} (schema {schema}); start the daemon", file.display(), live.display());
            Ok(())
        }
        Cmd::Threads => {
            let v = Client::new(&cli.config)?.get("/threads").await?;
            println!("{:<18} {:>5} {:>9} {:>4}  {:<15} {:<24} closed", "thread", "msgs", "bytes", "pend", "last", "node");
            for t in v.as_array().into_iter().flatten() {
                let n = |k: &str| t[k].as_u64().unwrap_or(0);
                println!("{:<18} {:>5} {:>9} {:>4}  {:<15} {:<24} {}", s(&t["thread"]), n("messages"), n("bytes"), n("pending"), s(&t["last"]), s(&t["node"]), s(&t["closed"]));
            }
            Ok(())
        }
        Cmd::Compact { thread, focus } => {
            let body = focus.map(|f| json!({"focus": f})).unwrap_or(json!({}));
            println!("{}", Client::new(&cli.config)?.post(&format!("/threads/{thread}/compact"), &body).await?);
            Ok(())
        }
        Cmd::Priority { thread, off } => {
            let c = Client::new(&cli.config)?;
            let path = format!("/threads/{thread}/priority");
            println!("{}", if off { c.delete(&path).await? } else { c.post(&path, &json!({})).await? });
            Ok(())
        }
        Cmd::Experts { action, args } => {
            let c = Client::new(&cli.config)?;
            match (action.as_str(), args.as_slice()) {
                ("list", _) => {
                    let v = c.get("/experts").await?;
                    if v.as_array().is_some_and(|a| a.is_empty()) { println!("no experts (experts_dir in the config, or `experts freeze`)"); }
                    for e in v.as_array().into_iter().flatten() {
                        println!("{:<24} ~{:>7} tokens  {:>3} thread(s){}  {}", s(&e["name"]), e["est_tokens"].as_u64().unwrap_or(0), e["threads"].as_u64().unwrap_or(0),
                            match e["threads_on_older_versions"].as_u64() { Some(n) if n > 0 => format!(" (+{n} on older versions)"), _ => String::new() }, s(&e["description"]));
                    }
                }
                ("reload", _) => println!("{}", c.post("/experts/reload", &json!({})).await?),
                ("warm", [name]) => println!("{}", serde_json::to_string_pretty(&c.post(&format!("/experts/{name}/warm"), &json!({})).await?)?),
                ("freeze", [thread, name, rest @ ..]) => println!("{}", c.post(&format!("/experts/from-thread/{thread}"), &json!({"name": name, "description": rest.join(" ")})).await?),
                _ => bail!("usage: experts [list | reload | warm NAME | freeze THREAD NAME [DESCRIPTION]]"),
            }
            Ok(())
        }
        Cmd::Show { thread, live } => {
            let c = Client::new(&cli.config)?;
            let v = c.get(&format!("/threads/{thread}/messages{}", if live { "?view=live" } else { "" })).await?;
            let compaction = if live { None } else { c.get(&format!("/threads/{thread}")).await.ok().and_then(|t| if t["compaction"].is_null() { None } else { Some(t["compaction"].clone()) }) };
            for (i, m) in v.as_array().into_iter().flatten().enumerate() {
                if let Some(cp) = &compaction {
                    if cp["from"].as_u64() == Some(i as u64) {
                        println!("--- refocused here: the {} messages above are replaced for the model by these notes{} ---", cp["from"], cp["focus"].as_str().map(|f| format!(" (focus: {f})")).unwrap_or_default());
                    }
                }
                let role = s(&m["role"]);
                let content = m["content"].as_str().unwrap_or("");
                println!("--- {role}");
                if !content.is_empty() { println!("{content}"); }
                for tc in m["tool_calls"].as_array().into_iter().flatten() {
                    println!("[call {} {}]", s(&tc["function"]["name"]), s(&tc["function"]["arguments"]));
                }
            }
            Ok(())
        }
        Cmd::Rm { thread } => {
            let v = Client::new(&cli.config)?.delete(&format!("/threads/{thread}")).await?;
            println!("{v}");
            Ok(())
        }
        Cmd::Dlq { action, thread } => {
            let c = Client::new(&cli.config)?;
            let body = thread.as_ref().map(|t| json!({"thread": t})).unwrap_or(json!({}));
            match action.as_str() {
                "list" => {
                    let v = c.get("/dlq").await?;
                    let items: Vec<&Value> = v.as_array().into_iter().flatten().filter(|d| thread.as_deref().is_none_or(|t| d["thread"] == t)).collect();
                    if items.is_empty() { println!("no dead letters"); }
                    for d in items { println!("seq={} thread={} attempts={} id={} kind={}", d["seq"], s(&d["thread"]), d["attempts"], s(&d["id"]), s(&d["kind"]["kind"])); }
                }
                "redrive" => println!("{}", c.post("/dlq/redrive", &body).await?),
                "drop" => println!("{}", c.post("/dlq/drop", &body).await?),
                other => bail!("dlq action must be list, redrive or drop, not {other:?}"),
            }
            Ok(())
        }
        Cmd::Replay { thread, budget, trim, tau, min_bytes, batch, fixed, json: as_json } => {
            let c = Client::new(&cli.config)?;
            let cfg = Config::load(&cli.config)?;
            let health = c.get("/health").await?;
            let ctx = health["nodes"].as_array().into_iter().flatten().filter_map(|n| n["context_length"].as_u64()).filter(|&c| c > 0).min().unwrap_or(262_144);
            let budget = budget.or(Some(cfg.window_tokens).filter(|&b| b > 0)).unwrap_or(ctx.saturating_sub(cfg.max_output_tokens + 8192));
            let trim = trim.or(Some(cfg.window_trim_tokens).filter(|&t| t > 0)).unwrap_or(budget * 5 / 8);
            let threads: Vec<String> = match thread {
                Some(t) => vec![t],
                None => c.get("/threads").await?.as_array().into_iter().flatten().filter(|t| t["messages"].as_u64().unwrap_or(0) > 0).filter_map(|t| t["thread"].as_str().map(str::to_owned)).collect(),
            };
            eprintln!("replay: budget {budget}, trim to {trim}, tau {tau} assistant turns, min_bytes {min_bytes}, batch {batch}, fixed {fixed}; {} thread(s)", threads.len());
            if !as_json {
                println!("{:<18} {:>5} {:>7} {:>5} {:>8} {:>8} {:>4} {:>6} {:>6} {:>6} {:>5} {:>6} {:>6}", "thread", "msgs", "tokens", "scale", "peak", "peak-w", "cuts", "gone", "saved%", "wfault", "gc", "gcflt", "gcsv%");
            }
            let mut all = Vec::new();
            let mut tot = freefitty::window::Replay::default();
            for t in &threads {
                let meta = c.get(&format!("/threads/{t}")).await?;
                let scale = match (meta["prompt_tokens"].as_u64(), meta["prompt_est"].as_u64()) { (Some(p), Some(e)) if e > 0 && p > e => p as f64 / e as f64, _ => 1.0 };
                let history = c.get(&format!("/threads/{t}/messages")).await?;
                let history = history.as_array().cloned().unwrap_or_default();
                let r = freefitty::window::replay(&history, budget, trim, scale, fixed, tau, min_bytes, batch);
                let pct = |a: u64, b: u64| if b == 0 { 0.0 } else { 100.0 * a as f64 / b as f64 };
                if as_json {
                    all.push(json!({"thread": t, "scale": scale, "replay": r}));
                } else {
                    println!("{:<18} {:>5} {:>7} {:>5.2} {:>8} {:>8} {:>4} {:>6} {:>5.1}% {:>6} {:>5} {:>6} {:>5.1}%", t, r.messages, r.tokens, scale, r.peak_unwindowed, r.peak_windowed, r.cuts, r.removed,
                        pct(r.token_slices_saved, r.token_slices_total), r.window_faults, r.gc_evicted, r.gc_faults, pct(r.gc_token_slices_saved, r.token_slices_total));
                }
                tot.messages += r.messages; tot.slices += r.slices; tot.tokens += r.tokens; tot.peak_unwindowed = tot.peak_unwindowed.max(r.peak_unwindowed);
                tot.peak_windowed = tot.peak_windowed.max(r.peak_windowed); tot.cuts += r.cuts; tot.removed += r.removed; tot.token_slices_total += r.token_slices_total;
                tot.token_slices_saved += r.token_slices_saved; tot.window_faults += r.window_faults; tot.gc_evicted += r.gc_evicted; tot.gc_faults += r.gc_faults; tot.gc_token_slices_saved += r.gc_token_slices_saved;
            }
            if as_json {
                println!("{}", serde_json::to_string_pretty(&json!({"budget": budget, "trim": trim, "tau": tau, "min_bytes": min_bytes, "batch": batch, "fixed": fixed, "threads": all, "total": tot}))?);
            } else {
                let pct = |a: u64, b: u64| if b == 0 { 0.0 } else { 100.0 * a as f64 / b as f64 };
                println!("{:<18} {:>5} {:>7} {:>5} {:>8} {:>8} {:>4} {:>6} {:>5.1}% {:>6} {:>5} {:>6} {:>5.1}%", "total", tot.messages, tot.tokens, "", tot.peak_unwindowed, tot.peak_windowed, tot.cuts, tot.removed,
                    pct(tot.token_slices_saved, tot.token_slices_total), tot.window_faults, tot.gc_evicted, tot.gc_faults, pct(tot.gc_token_slices_saved, tot.token_slices_total));
                println!("\nslices {}; peak = largest view a slice saw (tokens, with the fixed part), peak-w = the same under the window; gone = messages that left a view;\nsaved% = token-slices not re-read because of the window; wfault = later calls identical to one that had left the view; gc = tool results paged by tau/min_bytes, gcflt their faults, gcsv% their token-slices", tot.slices);
            }
            Ok(())
        }
        Cmd::Status => {
            let v = Client::new(&cli.config)?.get("/health").await?;
            println!("{}", serde_json::to_string_pretty(&v)?);
            Ok(())
        }
    }
}

fn s(v: &Value) -> String {
    match v { Value::String(s) => s.clone(), Value::Null => "-".into(), other => other.to_string() }
}

fn write_private(path: &std::path::Path, text: &str) -> Result<()> {
    use std::io::Write;
    use std::os::unix::fs::OpenOptionsExt;
    let mut f = std::fs::OpenOptions::new().write(true).create_new(true).mode(0o600).open(path).with_context(|| format!("creating {}", path.display()))?;
    f.write_all(text.as_bytes())?;
    Ok(())
}

async fn shutdown_signal() {
    use tokio::signal::unix::{signal, SignalKind};
    let mut term = signal(SignalKind::terminate()).expect("signal");
    tokio::select! {
        _ = tokio::signal::ctrl_c() => {}
        _ = term.recv() => {}
    }
}

struct Client {
    base: String,
    token: String,
    http: reqwest::Client,
}

impl Client {
    fn new(config: &std::path::Path) -> Result<Client> {
        let cfg = Config::load(config)?;
        let host = if cfg.listen.starts_with("0.0.0.0") { cfg.listen.replacen("0.0.0.0", "127.0.0.1", 1) } else { cfg.listen.clone() };
        Ok(Client { base: format!("http://{host}"), token: cfg.operator_token, http: reqwest::Client::builder().timeout(std::time::Duration::from_secs(90)).build()? })
    }

    async fn check(r: reqwest::Response) -> Result<Value> {
        let status = r.status();
        if status.as_u16() == 204 { return Ok(Value::Null); }
        let text = r.text().await?;
        if !status.is_success() { bail!("{status}: {text}"); }
        Ok(serde_json::from_str(&text).unwrap_or(Value::String(text)))
    }

    async fn get(&self, path: &str) -> Result<Value> {
        Self::check(self.http.get(format!("{}{path}", self.base)).bearer_auth(&self.token).send().await.context("is the daemon running?")?).await
    }

    async fn post(&self, path: &str, body: &Value) -> Result<Value> {
        Self::check(self.http.post(format!("{}{path}", self.base)).bearer_auth(&self.token).json(body).send().await.context("is the daemon running?")?).await
    }

    async fn delete(&self, path: &str) -> Result<Value> {
        Self::check(self.http.delete(format!("{}{path}", self.base)).bearer_auth(&self.token).send().await.context("is the daemon running?")?).await
    }

    async fn say(&self, text: &str, thread: Option<&str>, expert: Option<&str>, tools: Option<&[String]>) -> Result<Value> {
        let mut body = json!({"text": text});
        if let Some(t) = thread { body["thread"] = json!(t); }
        if let Some(e) = expert { body["expert"] = json!(e); }
        if let Some(t) = tools { body["tools"] = json!(t); }
        self.post("/say", &body).await
    }

    async fn watch(&self, thread: Option<&str>) -> Result<()> {
        loop {
            let mut path = "/output?wait=20".to_owned();
            if let Some(t) = thread { path.push_str(&format!("&thread={t}")); }
            let v = self.get(&path).await?;
            if v.is_null() { continue; }
            let meta = &v["metadata"];
            let when = chrono::Local::now().format("%H:%M:%S");
            println!("[{when} {}{}] {}", s(&meta["thread"]), if meta["kind"] == "error" { " error" } else { "" }, v["text"].as_str().unwrap_or(""));
        }
    }
}
