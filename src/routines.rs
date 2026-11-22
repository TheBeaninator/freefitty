//! Routines: an agent's standing duties. A routine is a stored prompt with a trigger (a schedule, an idle time or a
//! named signal) and an owner thread. Nothing about a routine waits in the queue: a tick once a second reads the
//! table and fires what is due, each firing in one store transaction that advances the routine and writes what it
//! starts (design: docs/design/standing-work.md, section 7).
//!
//! A firing runs in a *fresh run* by default: a short-lived thread `<owner>.rt-<name>-<n>` with the owner's tools,
//! told to hand off to its owner only when something needs it. It closes when it has answered, the way a goldfish
//! does, and its answer becomes the routine's `last_result`. A no-op check leaves no trace in the owner. With
//! `run = "owner"` the prompt goes into the owner thread itself, for duties whose output belongs in its memory.

use crate::config::Config;
use crate::store::{now_ms, Event, EventKind, Firing, RunDone, Store, ThreadMeta};
use anyhow::{bail, Context, Result};
use chrono::{Datelike, NaiveDate, NaiveTime, TimeZone, Weekday};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

pub const ENDPOINT: &str = "local:routine";
pub const TOOL: &str = "routine";
/// Tools a fresh run never has, whatever its owner has: it must not make routines or goldfish for a thread that is
/// about to close.
pub const RUN_NEVER: [&str; 3] = [TOOL, crate::rap::GOLDFISH, crate::rap::COMMISSION];
const PROMPT_MAX: usize = 16 << 10;
const RESULT_MAX: usize = 2 << 10;
const MIN_EVERY_S: u64 = 300;
const MIN_IDLE_S: u64 = 300;
const MAX_PER_OWNER: usize = 50;
const JITTER_S: u64 = 120;
/// The longest period or idle time a trigger takes (a year): beyond it the arithmetic is not worth trusting.
const MAX_PERIOD_S: u64 = 366 * 86_400;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Trigger {
    Every { seconds: u64 },
    /// Local times of day, on the given weekdays (none = every day), in `timezone` (none = `default_timezone`).
    At { times: Vec<String>, #[serde(default)] days: Vec<String>, #[serde(default, skip_serializing_if = "Option::is_none")] timezone: Option<String> },
    /// Once each time the owner has had no message from a person for this long.
    Idle { seconds: u64 },
    /// When `POST /signals/{name}` names it; signals within `cooldown_s` of the last firing fire once when it ends.
    Signal { name: String, #[serde(default = "d_cooldown")] cooldown_s: u64 },
}
fn d_cooldown() -> u64 { 60 }

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Default)]
#[serde(rename_all = "snake_case")]
pub enum RunMode {
    #[default]
    Fresh,
    Owner,
}

/// On a fresh run's thread: the routine it runs and the owner it reports to.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
pub struct RoutineOf {
    pub routine: String,
    pub owner: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Running {
    pub thread: String,
    pub since_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Routine {
    pub id: String,
    pub owner: String,
    pub name: String,
    pub prompt: String,
    pub trigger: Trigger,
    #[serde(default)]
    pub run: RunMode,
    pub enabled: bool,
    #[serde(default)]
    pub paused_reason: Option<String>,
    /// When a schedule trigger fires next (Every, At); 0 = not scheduled (Idle and Signal are judged each tick).
    #[serde(default)]
    pub next_due_ms: u64,
    /// `POST /routines/{id}/fire`: fire at the next tick whatever the trigger says.
    #[serde(default)]
    pub fire_now: bool,
    #[serde(default)]
    pub last_fired_ms: u64,
    /// Firings in the last hour; kept across disable and enable, so a pause cannot be cleared by toggling.
    #[serde(default)]
    pub fired_recent: Vec<u64>,
    pub max_per_hour: u32,
    #[serde(default)]
    pub running: Option<Running>,
    pub run_limit_s: u64,
    #[serde(default)]
    pub last_result: Option<String>,
    #[serde(default)]
    pub last_error: Option<String>,
    #[serde(default)]
    pub errors_in_row: u32,
    #[serde(default)]
    pub fires: u64,
    #[serde(default)]
    pub skipped: u64,
    /// Idle: the owner's `last_person_ms` this routine last fired for (once per idle period).
    #[serde(default)]
    pub idle_fired_for: u64,
    /// Signal: when the next firing is due (a signal arrived; later than now while in cooldown), and its text.
    #[serde(default)]
    pub signal_due_ms: u64,
    #[serde(default)]
    pub signal_text: Option<String>,
    /// A signal is waiting for the last run to end (counted in `skipped` once).
    #[serde(default)]
    pub signal_waiting: bool,
    pub created_ms: u64,
    pub created_by: String,
}

impl Routine {
    /// Record how a fresh run ended. Only the run it started counts: a late end of an older run changes nothing.
    pub fn run_ended(&mut self, d: &RunDone) {
        if !self.running.as_ref().is_some_and(|r| r.thread == d.thread) { return; }
        self.running = None;
        if let Some(r) = &d.result {
            self.last_result = Some(cut(r, RESULT_MAX));
            self.errors_in_row = 0;
        }
        if let Some(e) = &d.error {
            self.last_error = Some(cut(e, RESULT_MAX));
            self.errors_in_row += 1;
        }
    }
}

fn cut(s: &str, max: usize) -> String {
    if s.len() <= max { return s.to_owned(); }
    let mut end = max;
    while !s.is_char_boundary(end) { end -= 1; }
    format!("{}...", &s[..end])
}

pub fn name_ok(n: &str) -> bool {
    !n.is_empty() && n.len() <= 40 && n.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
}

// ---- time ------------------------------------------------------------------------------------------

pub fn tz_of(name: Option<&str>, cfg: &Config) -> Result<chrono_tz::Tz> {
    let n = name.unwrap_or(&cfg.default_timezone);
    n.parse().map_err(|_| anyhow::anyhow!("unknown timezone {n:?} (an IANA name such as America/Los_Angeles)"))
}

fn parse_times(times: &[String]) -> Result<Vec<NaiveTime>> {
    if times.is_empty() || times.len() > 24 { bail!("at needs 1-24 times of day (HH:MM)"); }
    let mut v = times.iter().map(|t| NaiveTime::parse_from_str(t.trim(), "%H:%M").map_err(|_| anyhow::anyhow!("{t:?} is not HH:MM (24-hour)"))).collect::<Result<Vec<_>>>()?;
    v.sort();
    v.dedup();
    Ok(v)
}

fn parse_days(days: &[String]) -> Result<Vec<Weekday>> {
    days.iter().map(|d| {
        let d = d.trim().to_ascii_lowercase();
        let wd = match d.get(..3).unwrap_or("") { "mon" => Weekday::Mon, "tue" => Weekday::Tue, "wed" => Weekday::Wed, "thu" => Weekday::Thu, "fri" => Weekday::Fri, "sat" => Weekday::Sat, "sun" => Weekday::Sun, _ => bail!("{d:?} is not a weekday (mon..sun)") };
        Ok(wd)
    }).collect()
}

/// A local wall-clock time as an instant: a time skipped by a daylight-saving change moves forward to the first one
/// that exists; a time that happens twice takes the first.
fn resolve_local(tz: chrono_tz::Tz, date: NaiveDate, t: NaiveTime) -> Option<i64> {
    let mut ndt = date.and_time(t);
    for _ in 0..=180 {
        match tz.from_local_datetime(&ndt) {
            chrono::LocalResult::Single(x) => return Some(x.timestamp_millis()),
            chrono::LocalResult::Ambiguous(a, _) => return Some(a.timestamp_millis()),
            chrono::LocalResult::None => ndt += chrono::Duration::minutes(1),
        }
    }
    None
}

/// The first of `times` on one of `days` (none = every day) strictly after `after_ms`.
pub fn next_at(times: &[NaiveTime], days: &[Weekday], tz: chrono_tz::Tz, after_ms: u64) -> Option<u64> {
    let start = chrono::Utc.timestamp_millis_opt(after_ms as i64).single()?.with_timezone(&tz).date_naive();
    for d in 0..=8 {
        let date = start + chrono::Duration::days(d);
        if !days.is_empty() && !days.contains(&date.weekday()) { continue; }
        for t in times {
            if let Some(ms) = resolve_local(tz, date, *t) {
                if ms > after_ms as i64 { return Some(ms as u64); }
            }
        }
    }
    None
}

/// A fixed 0-120 s offset from the routine's id, so twenty "08:00" duties do not start twenty threads at once.
fn jitter_ms(id: &str) -> u64 {
    let h = crate::rap::short_hash(id);
    u64::from_str_radix(&h[..h.len().min(8)], 16).unwrap_or(0) % (JITTER_S * 1000)
}

/// When a schedule trigger fires next, counted from `now` (never from the last due time: after downtime a routine
/// fires once, not once per missed slot). 0 for Idle and Signal.
pub fn next_due(r: &Routine, cfg: &Config, now: u64) -> u64 {
    match &r.trigger {
        Trigger::Every { seconds } => now.saturating_add(seconds.saturating_mul(1000)),
        Trigger::At { times, days, timezone } => {
            let (Ok(t), Ok(d), Ok(tz)) = (parse_times(times), parse_days(days), tz_of(timezone.as_deref(), cfg)) else { return 0 };
            next_at(&t, &d, tz, now).map(|ms| ms + jitter_ms(&r.id)).unwrap_or(0)
        }
        Trigger::Idle { .. } | Trigger::Signal { .. } => 0,
    }
}

pub fn local_time(ms: u64, tz: chrono_tz::Tz) -> String {
    chrono::Utc.timestamp_millis_opt(ms as i64).single().map(|t| t.with_timezone(&tz).format("%Y-%m-%d %H:%M %Z").to_string()).unwrap_or_default()
}

// ---- making and changing ---------------------------------------------------------------------------

/// A trigger from tool or API arguments: `every_s`, `at` (+ `days`, `timezone`), `idle_s` or `signal` (+ `cooldown_s`),
/// or a `trigger` object in the stored shape.
pub fn trigger_from(args: &Value, cfg: &Config) -> Result<Option<Trigger>> {
    for k in ["every_s", "idle_s", "cooldown_s"] {
        if args.get(k).is_some_and(|v| !v.is_null() && v.as_u64().is_none()) { bail!("{k} must be a whole number of seconds"); }
    }
    let t = if let Some(t) = args.get("trigger").filter(|t| t.is_object()) {
        Some(serde_json::from_value::<Trigger>(t.clone()).context("trigger")?)
    } else if let Some(s) = args.get("every_s").and_then(|v| v.as_u64()) {
        Some(Trigger::Every { seconds: s })
    } else if let Some(at) = args.get("at") {
        let times: Vec<String> = match at {
            Value::String(s) => s.split(',').map(|x| x.trim().to_owned()).collect(),
            Value::Array(a) => a.iter().filter_map(|x| x.as_str().map(str::to_owned)).collect(),
            _ => bail!("at is a time of day (\"08:00\") or a list of them"),
        };
        let days: Vec<String> = match args.get("days") {
            Some(Value::String(s)) => s.split(',').map(|x| x.trim().to_owned()).filter(|x| !x.is_empty()).collect(),
            Some(Value::Array(a)) => a.iter().filter_map(|x| x.as_str().map(str::to_owned)).collect(),
            _ => vec![],
        };
        Some(Trigger::At { times, days, timezone: args.get("timezone").and_then(|v| v.as_str()).map(str::to_owned) })
    } else if let Some(s) = args.get("idle_s").and_then(|v| v.as_u64()) {
        Some(Trigger::Idle { seconds: s })
    } else if let Some(n) = args.get("signal").and_then(|v| v.as_str()) {
        Some(Trigger::Signal { name: n.to_owned(), cooldown_s: args.get("cooldown_s").and_then(|v| v.as_u64()).unwrap_or(60) })
    } else {
        None
    };
    if let Some(t) = &t { check_trigger(t, cfg)?; }
    Ok(t)
}

fn check_trigger(t: &Trigger, cfg: &Config) -> Result<()> {
    match t {
        Trigger::Every { seconds } if *seconds < MIN_EVERY_S || *seconds > MAX_PERIOD_S => bail!("every_s must be {MIN_EVERY_S} (5 minutes) to {MAX_PERIOD_S} (a year)"),
        Trigger::Idle { seconds } if *seconds < MIN_IDLE_S || *seconds > MAX_PERIOD_S => bail!("idle_s must be {MIN_IDLE_S} to {MAX_PERIOD_S}"),
        Trigger::At { times, days, timezone } => { parse_times(times)?; parse_days(days)?; tz_of(timezone.as_deref(), cfg)?; }
        Trigger::Signal { name, cooldown_s } => {
            if !name_ok(name) { bail!("a signal name is 1-40 of [a-z0-9-]"); }
            if *cooldown_s > 86_400 { bail!("cooldown_s is at most a day"); }
        }
        _ => {}
    }
    Ok(())
}

fn run_from(args: &Value) -> Result<Option<RunMode>> {
    match args.get("run").and_then(|v| v.as_str()) {
        None => Ok(None),
        Some("fresh") => Ok(Some(RunMode::Fresh)),
        Some("owner") => Ok(Some(RunMode::Owner)),
        Some(x) => bail!("run is \"fresh\" (its own short-lived thread, the default) or \"owner\" (in the owner's own conversation), not {x:?}"),
    }
}

/// Whether `owner` may own a routine that runs this way.
fn owner_ok(store: &Store, owner: &str, run: RunMode) -> Result<()> {
    let Some(m) = store.thread(owner)? else { bail!("no thread named {owner}") };
    if m.closed.is_some() { bail!("{owner} is closed"); }
    if m.goldfish_of.is_some() || m.routine_of.is_some() { bail!("a goldfish or a routine run cannot own routines"); }
    if run == RunMode::Fresh && m.tools.is_none() {
        bail!("{owner} has no tool list, and a fresh run takes its owner's list (give it one with PUT /threads/{{id}}/tools, or use run = \"owner\")");
    }
    Ok(())
}

/// A new routine from tool or API arguments (`name`, `prompt`, a trigger, `run`).
pub fn new_routine(store: &Store, cfg: &Config, owner: &str, args: &Value, by: &str) -> Result<Routine> {
    let name = args.get("name").and_then(|v| v.as_str()).context("name is required")?.trim().to_owned();
    if !name_ok(&name) { bail!("a routine name is 1-40 of [a-z0-9-]"); }
    let prompt = args.get("prompt").and_then(|v| v.as_str()).context("prompt is required")?.to_owned();
    if prompt.trim().is_empty() || prompt.len() > PROMPT_MAX { bail!("prompt must be 1 byte to 16 KiB"); }
    let trigger = trigger_from(args, cfg)?.context("a trigger is required: every_s, at (+ days, timezone), idle_s or signal")?;
    let run = run_from(args)?.unwrap_or_default();
    owner_ok(store, owner, run)?;
    let mine: Vec<Routine> = store.routines()?.into_iter().filter(|r| r.owner == owner).collect();
    // the same add again (the tool's call run a second time after a crash): it succeeded the first time
    if let Some(same) = mine.iter().find(|r| r.name == name && r.prompt == prompt && r.trigger == trigger && r.run == run) { return Ok(same.clone()); }
    if mine.len() >= MAX_PER_OWNER { bail!("{owner} already has {MAX_PER_OWNER} routines"); }
    let now = now_ms();
    let mut r = Routine {
        id: format!("r-{}", &crate::rap::short_hash(&format!("{owner}\u{0}{name}\u{0}{now}\u{0}{}", crate::config::id()))[..8]),
        owner: owner.to_owned(), name, prompt, trigger, run, enabled: true, paused_reason: None, next_due_ms: 0, fire_now: false,
        last_fired_ms: 0, fired_recent: vec![], max_per_hour: cfg.routine_max_per_hour, running: None, run_limit_s: cfg.routine_run_limit_s,
        last_result: None, last_error: None, errors_in_row: 0, fires: 0, skipped: 0, idle_fired_for: 0, signal_due_ms: 0, signal_text: None,
        signal_waiting: false, created_ms: now, created_by: by.to_owned(),
    };
    r.next_due_ms = next_due(&r, cfg, now);
    if matches!(r.trigger, Trigger::At { .. }) && r.next_due_ms == 0 { bail!("that schedule never comes due"); }
    store.add_routine(&r)?;
    Ok(r)
}

/// Change a routine from tool or API arguments: `prompt`, a trigger, `run`, `enabled`, and through the API only
/// `owner` (reassign), `run_limit_s` and `max_per_hour`. The schedule is recomputed only when the trigger changes or
/// the routine is enabled with no future time, so an edit never pushes a firing out.
pub fn edit(store: &Store, cfg: &Config, id: &str, args: &Value, operator: bool) -> Result<Option<Routine>> {
    let trigger = trigger_from(args, cfg)?;
    let run = run_from(args)?;
    let prompt = args.get("prompt").and_then(|v| v.as_str()).map(str::to_owned);
    if prompt.as_ref().is_some_and(|p| p.trim().is_empty() || p.len() > PROMPT_MAX) { bail!("prompt must be 1 byte to 16 KiB"); }
    let enabled = args.get("enabled").and_then(|v| v.as_bool());
    let owner = if operator { args.get("owner").and_then(|v| v.as_str()).map(str::to_owned) } else { None };
    let limit = if operator { args.get("run_limit_s").and_then(|v| v.as_u64()) } else { None };
    let per_hour = if operator { args.get("max_per_hour").and_then(|v| v.as_u64()) } else { None };
    if limit.is_some_and(|l| !(30..=86_400).contains(&l)) { bail!("run_limit_s is 30 to 86400"); }
    if per_hour.is_some_and(|p| !(1..=120).contains(&p)) { bail!("max_per_hour is 1 to 120"); }
    let all = store.routines()?;
    let Some(cur) = all.iter().find(|r| r.id == id).cloned() else { return Ok(None) };
    let o = owner.clone().unwrap_or(cur.owner.clone());
    if owner.is_some() || run.is_some() || enabled == Some(true) { owner_ok(store, &o, run.unwrap_or(cur.run))?; }
    if let Some(new_owner) = &owner {
        if all.iter().any(|r| r.id != id && &r.owner == new_owner && r.name == cur.name) { bail!("{new_owner} already has a routine named {:?}", cur.name); }
        if all.iter().filter(|r| r.id != id && &r.owner == new_owner).count() >= MAX_PER_OWNER { bail!("{new_owner} already has {MAX_PER_OWNER} routines"); }
    }
    let now = now_ms();
    store.update_routine(id, |r| {
        let trigger_changed = trigger.is_some();
        if let Some(t) = trigger { r.trigger = t; }
        if let Some(m) = run { r.run = m; }
        if let Some(p) = prompt { r.prompt = p; }
        if let Some(o) = owner { r.owner = o; }
        if let Some(l) = limit { r.run_limit_s = l; }
        if let Some(p) = per_hour { r.max_per_hour = p as u32; }
        let enabling = enabled == Some(true) && !r.enabled;
        if let Some(e) = enabled {
            r.enabled = e;
            if e { r.paused_reason = None; r.errors_in_row = 0; }
            // a signal waiting when it was turned off is old news by the time it is turned on
            if !e { r.signal_due_ms = 0; r.signal_text = None; r.signal_waiting = false; }
        }
        if trigger_changed || (enabling && r.next_due_ms <= now) { r.next_due_ms = next_due(r, cfg, now); }
        Ok(())
    })
}

// ---- firing ----------------------------------------------------------------------------------------

/// The thread name of a fresh run: `<owner>.rt-<name>-<id hex>-<n>`, or `rt-<id>-<n>` when that would pass 128
/// characters. The id keeps a re-added or reassigned routine of the same name off an older routine's runs.
pub fn run_thread(r: &Routine, n: u64) -> String {
    let t = format!("{}.rt-{}-{}-{n}", r.owner, r.name, r.id.trim_start_matches("r-"));
    if t.len() <= 128 { t } else { format!("rt-{}-{n}", r.id) }
}

/// A fresh run's tools: its owner's list, less what a run never has and `run_strip_tools`, plus `hand_off` when it
/// exists (so the run can reach its owner).
pub fn run_tools(owner: &ThreadMeta, cfg: &Config) -> Vec<String> {
    let mut v: Vec<String> = owner.tools.clone().unwrap_or_default().into_iter()
        .filter(|t| !RUN_NEVER.contains(&t.as_str()) && !cfg.run_strip_tools.contains(t)).collect();
    for extra in crate::routines::RUN_ALWAYS {
        if !v.iter().any(|t| t == extra) { v.push((*extra).to_owned()); }
    }
    v
}

/// Tools every fresh run gets beside its owner's: hand_off, so it can reach its owner.
pub const RUN_ALWAYS: &[&str] = &[HAND_OFF];
pub const HAND_OFF: &str = "hand_off";
pub const HAND_OFF_ENDPOINT: &str = "local:hand_off";
/// The most of the named workspace files a hand-off carries inline, in all.
const HAND_OFF_FILES_MAX: usize = 64 << 10;

/// Whether a routine is due now (the tick's cheap check; `decide` checks again inside the transaction).
pub fn due(r: &Routine, owner: Option<&ThreadMeta>, now: u64) -> bool {
    if !r.enabled { return false; }
    if r.fire_now { return true; }
    match &r.trigger {
        Trigger::Every { .. } | Trigger::At { .. } => r.next_due_ms != 0 && now >= r.next_due_ms,
        Trigger::Idle { seconds } => {
            let Some(o) = owner else { return true };   // the decision disables it
            let base = o.last_person_ms.max(r.created_ms);
            base != r.idle_fired_for && now >= base.saturating_add(seconds.saturating_mul(1000))
        }
        Trigger::Signal { .. } => r.signal_due_ms != 0 && now >= r.signal_due_ms,
    }
}

/// What a due routine does now, decided inside its firing transaction: the routine is changed in place (next due,
/// counters, a pause) and the firing to start returned, or None.
pub fn decide(r: &mut Routine, owner: Option<&ThreadMeta>, queued: &dyn Fn(&str) -> bool, cfg: &Config, now: u64) -> Option<Firing> {
    if !due(r, owner, now) { return None; }
    let Some(o) = owner.filter(|o| o.closed.is_none()) else {
        r.enabled = false;
        r.paused_reason = Some(if owner.is_some() { "owner closed".into() } else { "owner gone".into() });
        r.running = None;
        return None;
    };
    let busy = match r.run {
        RunMode::Fresh => r.running.is_some(),
        RunMode::Owner => queued(&format!("rt-{}-", r.id)),
    };
    // a signal that finds the last run still going waits for it (checked again every 15 s), counted once as skipped:
    // a "back up" right after a "down" must not be lost
    if busy && matches!(r.trigger, Trigger::Signal { .. }) && !r.fire_now {
        if !r.signal_waiting { r.skipped += 1; r.signal_waiting = true; }
        r.signal_due_ms = now + 15_000;
        return None;
    }
    // the trigger is consumed whatever happens next, so a skipped or refused firing does not repeat every tick
    let forced = std::mem::take(&mut r.fire_now);
    r.signal_waiting = false;
    match &r.trigger {
        Trigger::Every { .. } | Trigger::At { .. } => r.next_due_ms = next_due(r, cfg, now),
        Trigger::Idle { .. } => if !forced { r.idle_fired_for = o.last_person_ms.max(r.created_ms) },
        // a forced firing takes a waiting signal with it (its text rides along), so no second firing follows in its cooldown
        Trigger::Signal { .. } => r.signal_due_ms = 0,
    }
    let signal_text = std::mem::take(&mut r.signal_text);
    r.fired_recent.retain(|&t| t + 3_600_000 > now);
    if r.fired_recent.len() as u32 >= r.max_per_hour {
        r.enabled = false;
        r.paused_reason = Some(format!("fired {} times in the last hour (max_per_hour {})", r.fired_recent.len(), r.max_per_hour));
        return None;
    }
    if busy {
        r.skipped += 1;
        return None;
    }
    if r.run == RunMode::Fresh && o.tools.is_none() {
        r.last_error = Some("its owner has no tool list, which a fresh run takes; nothing ran".into());
        r.skipped += 1;
        return None;
    }
    r.fires += 1;
    r.last_fired_ms = now;
    r.fired_recent.push(now);
    let tz = tz_of(match &r.trigger { Trigger::At { timezone, .. } => timezone.as_deref(), _ => None }, cfg).unwrap_or(chrono_tz::UTC);
    let when = local_time(now, tz);
    let signal = signal_text.map(|t| format!("\n[Signal: {t}]")).unwrap_or_default();
    let meta = json!({"synthetic": "routine", "routine": r.id});
    let id = format!("rt-{}-{now}", r.id);
    match r.run {
        RunMode::Fresh => {
            let thread = run_thread(r, r.fires);
            let text = format!(
                "[Duty {} of {}, fired at {when}] You are running {}'s standing duty \"{}\" in a short-lived thread of your own. \
                 Do the duty below. Use hand_off to {} only if something needs its attention; otherwise finish with a one-line \
                 result, which is recorded as this duty's last result. Your workspace (my/) is {}'s.{signal}\n\n{}",
                r.name, r.owner, r.owner, r.name, r.owner, r.owner, r.prompt);
            let tm = ThreadMeta {
                created_ms: now, updated_ms: now, metadata: json!({"routine": r.id, "owner": r.owner}),
                tools: Some(run_tools(o, cfg)),
                routine_of: Some(RoutineOf { routine: r.id.clone(), owner: r.owner.clone() }),
                // a firing starts a chain of its own: a duty of an agent nobody talks to must not climb toward the
                // hop limit cycle after cycle; hops grow through hand-offs, where loops happen
                hops: 1,
                ..Default::default()
            };
            r.running = Some(Running { thread: thread.clone(), since_ms: now });
            let ev = Event { id, thread: thread.clone(), due_ms: 0, created_ms: now, attempts: 0, kind: EventKind::User { text, metadata: meta } };
            Some(Firing { thread: Some((thread, tm)), events: vec![ev] })
        }
        RunMode::Owner => {
            let text = format!("[Duty {} fired at {when}]{signal} {}", r.name, r.prompt);
            let ev = Event { id, thread: r.owner.clone(), due_ms: 0, created_ms: now, attempts: 0, kind: EventKind::User { text, metadata: meta } };
            Some(Firing { thread: None, events: vec![ev] })
        }
    }
}

/// What the tick needs from the queue (kept as a trait so the tick is testable without one).
pub trait Runner {
    fn reload(&self);
    fn is_inflight(&self, thread: &str) -> bool;
    fn cancel(&self, thread: &str) -> bool;
    fn forget(&self, thread: &str);
}

/// One pass: fire what is due, stop runs past their limit, notice runs that ended without an answer, and (with
/// `sweep`) delete closed runs past `run_keep` per routine. Errors are logged; the next tick tries again.
pub fn tick(store: &Store, cfg: &Config, runner: &dyn Runner, sweep: bool) {
    let now = now_ms();
    let routines = match store.routines() { Ok(r) => r, Err(e) => { tracing::error!("routines: {e:#}"); return; } };
    let mut fired = false;
    for r in &routines {
        let owner = store.thread(&r.owner).ok().flatten();
        if due(r, owner.as_ref(), now) {
            match store.fire_routine(&r.id, |r, o, q| decide(r, o, q, cfg, now)) {
                Ok(Some(seqs)) if !seqs.is_empty() => {
                    tracing::info!("routine {} ({} of {}): fired or alerted", r.id, r.name, r.owner);
                    fired = true;
                }
                Ok(_) => {}
                Err(e) => tracing::error!("routine {}: firing failed: {e:#}", r.id),
            }
        }
        if let Some(run) = &r.running {
            let meta = store.thread(&run.thread).ok().flatten();
            let ended = match &meta { None => Some("its run's thread is gone"), Some(m) if m.closed.is_some() => Some("its run closed without an answer"), _ => None };
            if let Some(why) = ended {
                // through end_run, so a third failure in a row alerts whichever way the run ended (a closed thread
                // stays closed; a gone one stays gone)
                let d = RunDone { routine: r.id.clone(), thread: run.thread.clone(), result: None, error: Some(why.to_owned()) };
                match store.end_run(&d, why) { Ok(seqs) => fired |= !seqs.is_empty(), Err(e) => tracing::error!("routine {}: {e:#}", r.id) }
            } else if now > run.since_ms.saturating_add(r.run_limit_s.saturating_mul(1000)) {
                tracing::warn!("routine {}: run {} passed its {} s limit; stopped", r.id, run.thread, r.run_limit_s);
                if runner.is_inflight(&run.thread) { runner.cancel(&run.thread); }
                let d = RunDone { routine: r.id.clone(), thread: run.thread.clone(), result: None, error: Some(format!("the run passed its limit of {} s and was stopped", r.run_limit_s)) };
                match store.end_run(&d, "routine run stopped at its run limit") { Ok(seqs) => fired |= !seqs.is_empty(), Err(e) => tracing::error!("routine {}: {e:#}", r.id) }
                runner.forget(&run.thread);
            }
        }
    }
    if fired { runner.reload(); }
    if sweep { sweep_runs(store, cfg, &routines, now); }
}

/// Closed fresh runs beyond the newest `run_keep` of each routine, and those of routines that no longer exist
/// (after an hour), go in one transaction.
fn sweep_runs(store: &Store, cfg: &Config, routines: &[Routine], now: u64) {
    let Ok(threads) = store.threads() else { return };
    let mut by: std::collections::HashMap<String, Vec<(u64, String)>> = Default::default();
    let mut gone = Vec::new();
    for (t, m) in threads {
        let Some(ro) = &m.routine_of else { continue };
        if m.closed.is_none() { continue; }
        if routines.iter().any(|r| r.id == ro.routine) {
            by.entry(ro.routine.clone()).or_default().push((m.created_ms, t));
        } else if m.updated_ms + 3_600_000 < now {
            gone.push(t);
        }
    }
    for (_, mut v) in by {
        if v.len() <= cfg.run_keep { continue; }
        v.sort();
        let n = v.len() - cfg.run_keep;
        gone.extend(v.into_iter().take(n).map(|(_, t)| t));
    }
    if gone.is_empty() { return; }
    match store.delete_threads(&gone) {
        Ok(()) => tracing::info!("routines: swept {} closed run(s)", gone.len()),
        Err(e) => tracing::error!("routines: sweep failed: {e:#}"),
    }
}

// ---- the tool and the API's view -------------------------------------------------------------------

pub fn defs() -> Vec<Value> {
    vec![json!({"type": "function", "function": {"name": TOOL,
        "description": "Your standing duties (routines): prompts that run on a schedule or when you have been idle, while nobody is talking to you. By default each firing runs in a short-lived thread of its own with your tools and your workspace, which records a one-line result and uses hand_off to you only when something needs you; run=\"owner\" puts the prompt in this conversation instead. action=list shows your duties with their next run and last result.",
        "parameters": {"type": "object", "properties": {
            "action": {"type": "string", "enum": ["add", "list", "edit", "enable", "disable", "delete"]},
            "name": {"type": "string", "description": "The duty's name: 1-40 of [a-z0-9-]"},
            "prompt": {"type": "string", "description": "What to do each time it fires: the whole brief, since a fresh run knows only this and your workspace"},
            "every_s": {"type": "integer", "description": "Fire every N seconds (at least 300)"},
            "at": {"type": "string", "description": "Fire at these local times of day, \"08:00\" or \"08:00,17:30\""},
            "days": {"type": "string", "description": "With at: the weekdays, \"mon,tue,wed,thu,fri\"; every day by default"},
            "timezone": {"type": "string", "description": "With at: an IANA zone name; the operator's default zone otherwise"},
            "idle_s": {"type": "integer", "description": "Fire once each time nobody has written to you for this many seconds (at least 300)"},
            "run": {"type": "string", "enum": ["fresh", "owner"], "description": "fresh (default) or owner"}}, "required": ["action"]}}})]
}

pub fn hand_off_defs() -> Vec<Value> {
    vec![json!({"type": "function", "function": {"name": HAND_OFF,
        "description": "Hand work to another existing thread (another agent, or the owner of the duty you are running): it gets your prompt, and the workspace files you name inline, as a message, and runs when it can. You get a confirmation at once and your turn goes on; nothing comes back unless it answers you itself.",
        "parameters": {"type": "object", "properties": {
            "thread": {"type": "string", "description": "The thread to hand to; it must exist"},
            "prompt": {"type": "string", "description": "What it should know or do: the whole brief"},
            "files": {"type": "array", "items": {"type": "string"}, "description": "Workspace paths (my/... or shared/...) to put in the message, up to 64 KiB in all"}}, "required": ["thread", "prompt"]}}})]
}

/// The `hand_off` tool, run by the local worker after the sender's commit: the target's message (to queue first) and
/// the sender's result, or an error result alone. The hop count was checked in the sender's slice and rides in the
/// arguments as `_hops`.
pub fn hand_off(store: &Store, cfg: &Config, sender: &str, call: &str, args: &Value) -> (Option<Event>, String) {
    let r = (|| -> Result<(Event, String)> {
        let target = args.get("thread").and_then(|v| v.as_str()).context("thread is required")?.trim();
        let prompt = args.get("prompt").and_then(|v| v.as_str()).context("prompt is required")?;
        if prompt.trim().is_empty() || prompt.len() > PROMPT_MAX { bail!("prompt must be 1 byte to 16 KiB"); }
        if target == sender { bail!("that is you"); }
        // a message to a missing thread would make it (and bring a deleted one back): only existing, open threads
        let Some(t) = store.thread(target)? else { bail!("no thread named {target:?}; a hand-off goes to a thread that exists") };
        if t.closed.is_some() { bail!("{target} is closed"); }
        if t.goldfish_of.is_some() || t.routine_of.is_some() { bail!("{target} is a goldfish or a routine run, which takes no hand-offs"); }
        let hops = args.get("_hops").and_then(|v| v.as_u64()).unwrap_or(1);
        let mut text = format!("[Hand-off from {sender}, hop {hops}]\n\n{prompt}");
        let files: Vec<String> = args.get("files").and_then(|f| f.as_array()).map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_owned)).collect()).unwrap_or_default();
        if !files.is_empty() {
            let me = store.thread(sender)?.context("the sender is gone")?;
            if !crate::workspace::listed(me.tools.as_deref()) { bail!("files come from your workspace, and you have no workspace tools; put what matters in the prompt"); }
            let ws = crate::workspace::Workspace::from_cfg(cfg).context("files need a workspace, and none is configured")?;
            let agent = crate::workspace::Workspace::agent_of(store, sender);
            let mut used = 0usize;
            for f in &files {
                let p = ws.resolve(&agent, f)?;
                let size = std::fs::metadata(&p).with_context(|| format!("reading {f}"))?.len() as usize;
                if used + size > HAND_OFF_FILES_MAX { bail!("the files are over 64 KiB together; hand off fewer, or name them in the prompt for the target to read"); }
                let b = std::fs::read(&p).with_context(|| format!("reading {f}"))?;
                if used + b.len() > HAND_OFF_FILES_MAX { bail!("the files are over 64 KiB together; hand off fewer, or name them in the prompt for the target to read"); }
                used += b.len();
                text.push_str(&format!("\n\n[file {f}:]\n{}", String::from_utf8_lossy(&b)));
            }
        }
        let ev = Event { id: format!("handoff-{call}"), thread: target.to_owned(), due_ms: 0, created_ms: 0, attempts: 0,
                         kind: EventKind::User { text, metadata: json!({"synthetic": "hand_off", "from": sender, "hops": hops}) } };
        Ok((ev, format!("Handed off to {target}.")))
    })();
    match r {
        Ok((ev, msg)) => (Some(ev), msg),
        Err(e) => (None, format!("Error: {e:#}")),
    }
}

/// A routine as the API and the tool show it.
pub fn view(r: &Routine, cfg: &Config) -> Value {
    let tz = tz_of(match &r.trigger { Trigger::At { timezone, .. } => timezone.as_deref(), _ => None }, cfg).unwrap_or(chrono_tz::UTC);
    let at = |ms: u64| if ms == 0 { Value::Null } else { json!(local_time(ms, tz)) };
    json!({"id": r.id, "owner": r.owner, "name": r.name, "prompt": r.prompt, "trigger": r.trigger, "run": r.run,
           "enabled": r.enabled, "paused_reason": r.paused_reason, "next_due": at(r.next_due_ms), "next_due_ms": r.next_due_ms,
           "last_fired": at(r.last_fired_ms), "running": r.running, "last_result": r.last_result, "last_error": r.last_error,
           "fires": r.fires, "skipped": r.skipped, "fired_last_hour": r.fired_recent.iter().filter(|&&t| t + 3_600_000 > now_ms()).count(),
           "max_per_hour": r.max_per_hour, "run_limit_s": r.run_limit_s, "created_by": r.created_by})
}

/// One line per duty, for the model.
pub fn duty_lines(store: &Store, cfg: &Config, owner: &str) -> String {
    let mut rs: Vec<Routine> = store.routines().unwrap_or_default().into_iter().filter(|r| r.owner == owner).collect();
    if rs.is_empty() { return "You have no standing duties.".into(); }
    rs.sort_by(|a, b| a.name.cmp(&b.name));
    rs.iter().map(|r| {
        let v = view(r, cfg);
        let when = match &r.trigger {
            Trigger::Every { seconds } => format!("every {} min", seconds / 60),
            Trigger::At { times, days, .. } => format!("at {}{}", times.join(","), if days.is_empty() { String::new() } else { format!(" on {}", days.join(",")) }),
            Trigger::Idle { seconds } => format!("after {} min idle", seconds / 60),
            Trigger::Signal { name, .. } => format!("on signal {name}"),
        };
        let state = if r.enabled { v["next_due"].as_str().map(|n| format!("next {n}")).unwrap_or_else(|| "waiting".into()) } else { format!("paused: {}", r.paused_reason.as_deref().unwrap_or("disabled")) };
        let last = r.last_error.as_deref().filter(|_| r.errors_in_row > 0).map(|e| format!("; last error: {e}")).or_else(|| r.last_result.as_deref().map(|x| format!("; last result: {}", cut(x, 200)))).unwrap_or_default();
        format!("- {} ({when}, {}{}; {state}{last})", r.name, if r.run == RunMode::Owner { "in this conversation" } else { "fresh run" }, if r.running.is_some() { ", running now" } else { "" })
    }).collect::<Vec<_>>().join("\n")
}

/// The `routine` tool, run by the dispatcher after the commit (as `workspace` is).
pub fn run_tool(store: &Store, cfg: &Config, thread: &str, args: &Value) -> String {
    let r = (|| -> Result<String> {
        let me = store.thread(thread)?.context("this thread is gone")?;
        if me.goldfish_of.is_some() || me.routine_of.is_some() { bail!("a goldfish or a routine run cannot manage routines; say in your answer what should be set up"); }
        let action = args.get("action").and_then(|v| v.as_str()).context("action is required")?;
        let find = || -> Result<Routine> {
            let name = args.get("name").and_then(|v| v.as_str()).context("name is required")?;
            store.routines()?.into_iter().find(|r| r.owner == thread && r.name == name).with_context(|| format!("you have no duty named {name:?}"))
        };
        Ok(match action {
            "list" => duty_lines(store, cfg, thread),
            "add" => {
                let r = new_routine(store, cfg, thread, args, thread)?;
                format!("Added duty {}. {}", r.name, view(&r, cfg)["next_due"].as_str().map(|n| format!("It first fires {n}.")).unwrap_or_else(|| "It fires when its trigger comes.".into()))
            }
            "edit" => { let r = find()?; edit(store, cfg, &r.id, args, false)?; format!("Changed duty {}.", r.name) }
            "enable" => { let r = find()?; edit(store, cfg, &r.id, &json!({"enabled": true}), false)?; format!("Enabled duty {}.", r.name) }
            "disable" => { let r = find()?; edit(store, cfg, &r.id, &json!({"enabled": false}), false)?; format!("Disabled duty {}.", r.name) }
            "delete" => { let r = find()?; store.delete_routine(&r.id)?; format!("Deleted duty {}.", r.name) }
            other => bail!("action {other:?} is not one of add, list, edit, enable, disable, delete"),
        })
    })();
    r.unwrap_or_else(|e| format!("Error: {e:#}"))
}

/// Whether `sender` may hand off now: under `max_hops` and `max_handoffs_per_hour`. The target's hops on success.
pub fn handoff_check(sender: &ThreadMeta, cfg: &Config, now: u64) -> Result<u64> {
    let hops = sender.hops + 1;
    if hops > cfg.max_hops {
        bail!("this would be hand-off number {hops} in a chain with no person in it (the limit is {}); a loop between agents is likely: stop and say what you would hand off", cfg.max_hops);
    }
    let recent = sender.handoffs_recent.iter().filter(|&&t| t + 3_600_000 > now).count() as u32;
    if recent >= cfg.max_handoffs_per_hour {
        bail!("you handed off {recent} times in the last hour, the limit; say in your answer what you would hand off");
    }
    Ok(hops)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn la() -> chrono_tz::Tz { "America/Los_Angeles".parse().unwrap() }
    fn ms(tz: chrono_tz::Tz, y: i32, m: u32, d: u32, h: u32, mi: u32) -> u64 {
        tz.with_ymd_and_hms(y, m, d, h, mi, 0).earliest().unwrap().timestamp_millis() as u64
    }

    #[test]
    fn daylight_saving_days_resolve_forward_and_first() {
        let tz = la();
        // 2026-03-08: 02:00 to 03:00 does not exist in Los Angeles; 02:30 moves to 03:00 local
        let t = [NaiveTime::from_hms_opt(2, 30, 0).unwrap()];
        let before = ms(tz, 2026, 3, 8, 0, 0);
        let due = next_at(&t, &[], tz, before).unwrap();
        assert_eq!(local_time(due, tz), "2026-03-08 03:00 PDT");
        // 2026-11-01: 01:30 happens twice; the first (PDT) is taken, and the next is the day after, not an hour later
        let t = [NaiveTime::from_hms_opt(1, 30, 0).unwrap()];
        let before = ms(tz, 2026, 11, 1, 0, 0);
        let due = next_at(&t, &[], tz, before).unwrap();
        assert_eq!(local_time(due, tz), "2026-11-01 01:30 PDT");
        let next = next_at(&t, &[], tz, due).unwrap();
        assert_eq!(local_time(next, tz), "2026-11-02 01:30 PST");
    }

    #[test]
    fn weekdays_and_several_times() {
        let tz = la();
        let t = parse_times(&["17:30".into(), "08:00".into()]).unwrap();
        let d = parse_days(&["mon".into(), "fri".into()]).unwrap();
        // Saturday 2026-11-21 noon -> Monday 08:00
        let due = next_at(&t, &d, tz, ms(tz, 2026, 11, 21, 12, 0)).unwrap();
        assert_eq!(local_time(due, tz), "2026-11-23 08:00 PST");
        let due = next_at(&t, &d, tz, due).unwrap();
        assert_eq!(local_time(due, tz), "2026-11-23 17:30 PST");
        assert!(parse_times(&["25:00".into()]).is_err() && parse_days(&["someday".into()]).is_err());
    }

    fn cfg() -> Config { let mut c = Config::default(); c.default_timezone = "America/Los_Angeles".into(); c }

    fn routine(trigger: Trigger, run: RunMode) -> Routine {
        Routine { id: "r-1".into(), owner: "agent".into(), name: "check".into(), prompt: "look".into(), trigger, run, enabled: true,
                  paused_reason: None, next_due_ms: 1, fire_now: false, last_fired_ms: 0, fired_recent: vec![], max_per_hour: 3, running: None,
                  run_limit_s: 900, last_result: None, last_error: None, errors_in_row: 0, fires: 0, skipped: 0, idle_fired_for: 0,
                  signal_due_ms: 0, signal_text: None, signal_waiting: false, created_ms: 0, created_by: "t".into() }
    }
    fn owner() -> ThreadMeta { ThreadMeta { tools: Some(vec!["echo".into(), "routine".into(), "goldfish".into(), "buzz_subscribe".into()]), ..Default::default() } }

    #[test]
    fn a_fresh_firing_starts_a_run_with_its_owners_tools_less_the_forbidden_ones() {
        let c = cfg();
        let mut r = routine(Trigger::Every { seconds: 600 }, RunMode::Fresh);
        let now = 10_000_000;
        let f = decide(&mut r, Some(&owner()), &|_| false, &c, now).expect("fires");
        let (t, tm) = f.thread.unwrap();
        assert_eq!(t, "agent.rt-check-1-1");
        assert_eq!(tm.tools.unwrap(), vec!["echo".to_owned(), "hand_off".to_owned()], "routine, goldfish and buzz_subscribe are stripped; hand_off is added");
        assert_eq!(tm.routine_of.unwrap().owner, "agent");
        assert_eq!(tm.hops, 1, "a firing starts its own chain");
        assert_eq!(f.events[0].id, format!("rt-r-1-{now}"));
        assert_eq!(r.next_due_ms, now + 600_000, "next due counts from now");
        assert_eq!(r.running.as_ref().unwrap().thread, "agent.rt-check-1-1");
        // due again while the run is going: skipped, not stacked
        r.next_due_ms = 1;
        assert!(decide(&mut r, Some(&owner()), &|_| false, &c, now + 1).is_none());
        assert_eq!(r.skipped, 1);
    }

    #[test]
    fn a_routine_pauses_itself_past_max_per_hour_and_toggling_does_not_clear_it() {
        let c = cfg();
        let mut r = routine(Trigger::Every { seconds: 600 }, RunMode::Owner);
        let mut now = 50_000_000;
        for _ in 0..3 {
            r.next_due_ms = 1;
            assert!(decide(&mut r, Some(&owner()), &|_| false, &c, now).is_some());
            now += 60_000;
        }
        r.next_due_ms = 1;
        assert!(decide(&mut r, Some(&owner()), &|_| false, &c, now).is_none());
        assert!(!r.enabled && r.paused_reason.as_deref().unwrap().contains("3 times"), "{:?}", r.paused_reason);
        r.enabled = true;
        r.next_due_ms = 1;
        assert!(decide(&mut r, Some(&owner()), &|_| false, &c, now + 1000).is_none(), "the hour's count survived the re-enable");
        // an owner firing still waiting in the queue: the next one is skipped
        let mut r = routine(Trigger::Every { seconds: 600 }, RunMode::Owner);
        assert!(decide(&mut r, Some(&owner()), &|p| p == "rt-r-1-", &c, now).is_none());
        assert_eq!(r.skipped, 1);
    }

    #[test]
    fn idle_fires_once_per_quiet_period_and_a_closed_owner_disables() {
        let c = cfg();
        let mut r = routine(Trigger::Idle { seconds: 600 }, RunMode::Owner);
        let mut o = owner();
        o.last_person_ms = 1_000_000;
        assert!(!due(&r, Some(&o), 1_000_000 + 599_000));
        assert!(decide(&mut r, Some(&o), &|_| false, &c, 1_000_000 + 600_000).is_some());
        assert!(!due(&r, Some(&o), 1_000_000 + 9_600_000), "once per quiet period");
        o.last_person_ms = 20_000_000;
        assert!(due(&r, Some(&o), 20_600_000), "a person spoke: a new period");
        o.closed = Some("x".into());
        assert!(decide(&mut r, Some(&o), &|_| false, &c, 20_600_000).is_none());
        assert!(!r.enabled && r.paused_reason.as_deref() == Some("owner closed"));
    }

    #[test]
    fn a_late_end_of_an_older_run_changes_nothing() {
        let mut r = routine(Trigger::Every { seconds: 600 }, RunMode::Fresh);
        r.running = Some(Running { thread: "agent.rt-check-2".into(), since_ms: 0 });
        r.run_ended(&RunDone { routine: "r-1".into(), thread: "agent.rt-check-1".into(), result: Some("old".into()), error: None });
        assert!(r.running.is_some() && r.last_result.is_none(), "neither the run nor the result changed");
        r.run_ended(&RunDone { routine: "r-1".into(), thread: "agent.rt-check-2".into(), result: None, error: Some("boom".into()) });
        assert!(r.running.is_none() && r.errors_in_row == 1);
    }

    #[test]
    fn a_signal_that_finds_its_last_run_going_waits_for_it() {
        let c = cfg();
        let mut r = routine(Trigger::Signal { name: "node-dark".into(), cooldown_s: 60 }, RunMode::Fresh);
        r.max_per_hour = 10;
        r.running = Some(Running { thread: "agent.rt-x".into(), since_ms: 0 });
        r.signal_due_ms = 1_000;
        r.signal_text = Some("F is back".into());
        assert!(decide(&mut r, Some(&owner()), &|_| false, &c, 2_000).is_none());
        assert!(decide(&mut r, Some(&owner()), &|_| false, &c, 17_001).is_none());
        assert_eq!(r.skipped, 1, "counted once, not every check");
        assert_eq!(r.signal_text.as_deref(), Some("F is back"), "the text waits too");
        r.running = None;
        let f = decide(&mut r, Some(&owner()), &|_| false, &c, 40_000).expect("fires once the run is over");
        assert!(matches!(&f.events[0].kind, EventKind::User { text, .. } if text.contains("[Signal: F is back]")));
        assert!(r.signal_due_ms == 0 && !r.signal_waiting);
    }

    struct NoQueue;
    impl Runner for NoQueue {
        fn reload(&self) {}
        fn is_inflight(&self, _: &str) -> bool { false }
        fn cancel(&self, _: &str) -> bool { false }
        fn forget(&self, _: &str) {}
    }

    #[test]
    fn runs_that_vanish_count_as_failures_and_the_third_alerts() {
        // the tick's ended branch (a run thread deleted or closed without an answer) goes through end_run
        let d = tempfile::tempdir().unwrap();
        let s = Store::open(d.path(), false).unwrap();
        s.new_thread("agent", &ThreadMeta::default()).unwrap();
        let mut r = routine(Trigger::Every { seconds: 600 }, RunMode::Fresh);
        r.next_due_ms = u64::MAX;
        s.add_routine(&r).unwrap();
        for i in 0..3 {
            let t = format!("agent.rt-gone-{i}");
            s.update_routine("r-1", move |x| { x.running = Some(Running { thread: t, since_ms: now_ms() }); Ok(()) }).unwrap();
            tick(&s, &cfg(), &NoQueue, false);   // the run's thread never existed: gone
        }
        let r = s.routine("r-1").unwrap().unwrap();
        assert!(r.running.is_none() && r.errors_in_row == 3, "{r:?}");
        let alerts = s.replies(Some("agent")).unwrap().into_iter().filter(|x| x.kind == "alert").count();
        assert_eq!(alerts, 1);
    }

    #[test]
    fn hand_offs_stop_at_the_hop_and_rate_limits() {
        let mut c = cfg();
        c.max_hops = 3;
        c.max_handoffs_per_hour = 2;
        let mut m = ThreadMeta { hops: 2, ..Default::default() };
        assert_eq!(handoff_check(&m, &c, 10_000_000).unwrap(), 3);
        m.hops = 3;
        assert!(handoff_check(&m, &c, 10_000_000).unwrap_err().to_string().contains("loop between agents"));
        m.hops = 0;
        m.handoffs_recent = vec![9_000_000, 9_500_000];
        assert!(handoff_check(&m, &c, 10_000_000).unwrap_err().to_string().contains("last hour"));
        assert!(handoff_check(&m, &c, 9_000_000 + 3_600_001).is_ok(), "an hour later one has aged out");
    }

    #[test]
    fn names_and_long_run_threads() {
        assert!(name_ok("nightly-report") && !name_ok("Nightly") && !name_ok("a b") && !name_ok(&"x".repeat(41)));
        let mut r = routine(Trigger::Every { seconds: 600 }, RunMode::Fresh);
        r.owner = "a".repeat(120);
        assert_eq!(run_thread(&r, 7), "rt-r-1-7");
    }
}
