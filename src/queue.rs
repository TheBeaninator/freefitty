//! The scheduler: which thread runs next.
//!
//! Every queued event is in the store and mirrored here in seq order. A slice takes all of one thread's
//! due events; a thread with a slice in flight is skipped, so a thread never runs twice at once, and a
//! timer is just an event whose due time has not come. Threads run concurrently up to `MAX_SLICES`; the
//! router holds a turn while the nodes are full. While no node is up nothing starts, so an outage costs
//! no delivery attempts.

use crate::engine::{Engine, Outcome};
use crate::store::{now_ms, Event, Store};
use anyhow::Result;
use std::collections::{BTreeMap, HashSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::Notify;

const MAX_SLICES: usize = 64;

/// One thread's due events, in order.
type Batch = (String, Vec<(u64, Event)>);

/// What `Queue::push` did with an event.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pushed {
    Queued(u64),
    /// An event with that id already ran or is waiting.
    Duplicate,
    /// Its thread was deleted (DELETE /threads/{id}) and it is not a person's message: dropped.
    Deleted,
}

pub struct Queue {
    store: Arc<Store>,
    engine: Arc<Engine>,
    events: Mutex<BTreeMap<u64, Event>>,
    inflight: Mutex<HashSet<String>>,
    /// The running slices' cancel signals, by thread.
    cancels: Mutex<std::collections::HashMap<String, Arc<Notify>>>,
    running: AtomicUsize,
    pub notify: Notify,
    /// Replies landed: /output readers wake.
    pub replies: Arc<Notify>,
    /// Invocations committed: the dispatcher posts them.
    pub kick: Box<dyn Fn() + Send + Sync>,
    stopping: std::sync::atomic::AtomicBool,
    /// A test seam, empty in the daemon: runs after an event is in the store and before it is in the queue
    /// here, the window in which a DELETE of its thread can land (FF-DELETE-RACE 1fb8b949c1).
    pub after_store_push: Mutex<Option<Arc<dyn Fn(&Event) + Send + Sync>>>,
}

impl Queue {
    pub fn new(store: Arc<Store>, engine: Arc<Engine>, replies: Arc<Notify>, kick: Box<dyn Fn() + Send + Sync>) -> Result<Arc<Queue>> {
        let events: BTreeMap<u64, Event> = store.events()?.into_iter().collect();
        tracing::info!("queue: {} event(s) waiting", events.len());
        Ok(Arc::new(Queue {
            store,
            engine,
            events: Mutex::new(events),
            inflight: Mutex::new(HashSet::new()),
            cancels: Mutex::new(std::collections::HashMap::new()),
            running: AtomicUsize::new(0),
            notify: Notify::new(),
            replies,
            kick,
            stopping: std::sync::atomic::AtomicBool::new(false),
            after_store_push: Mutex::new(None),
        }))
    }

    /// Queue an event: its seq, `Duplicate` when an event with that id already ran or waits (a tool server posting
    /// a result twice), `Deleted` when its thread was deleted and it is not a person's message.
    pub fn push(&self, mut ev: Event) -> Result<Pushed> {
        if self.store.is_processed(&ev.id)? {
            return Ok(Pushed::Duplicate);
        }
        // the same result posted twice before a slice picked it: the second copy must not queue either
        if self.events.lock().unwrap().values().any(|e| e.id == ev.id) {
            return Ok(Pushed::Duplicate);
        }
        if ev.created_ms == 0 { ev.created_ms = now_ms(); }   // the mirror's copy ages from now too
        let Some(seq) = self.store.push(ev.clone())? else {
            tracing::info!("{}: deleted; event {} dropped", ev.thread, ev.id);
            return Ok(Pushed::Deleted);
        };
        let seam = self.after_store_push.lock().unwrap().clone();
        if let Some(f) = seam { f(&ev); }
        // a person talking to a live-matching thread (live_threads): its slot is held from now, before its slice starts
        // (FreeFitty's own messages, a hand-off or an alert, are not a person talking)
        let synthetic = matches!(&ev.kind, crate::store::EventKind::User { metadata, .. } if metadata.get("synthetic").is_some());
        if !synthetic && matches!(ev.kind, crate::store::EventKind::User { .. } | crate::store::EventKind::Subscription { .. }) { self.engine.touch_live(&ev.thread); }
        self.events.lock().unwrap().insert(seq, ev);
        self.notify.notify_one();
        Ok(Pushed::Queued(seq))
    }

    pub fn requeue(&self, items: Vec<(u64, Event)>) {
        let mut ev = self.events.lock().unwrap();
        for (s, e) in items { ev.insert(s, e); }
        drop(ev);
        self.notify.notify_one();
    }

    /// A slice of this thread is running right now.
    pub fn is_inflight(&self, thread: &str) -> bool {
        self.inflight.lock().unwrap().contains(thread)
    }

    /// A due event is queued for this thread, waiting for a slice to pick it up.
    pub fn has_due(&self, thread: &str) -> bool {
        let now = now_ms();
        self.events.lock().unwrap().values().any(|e| e.thread == thread && e.due_ms <= now)
    }

    /// Stop the thread's running slice at its next await (a node request is dropped mid-generation): nothing it
    /// did is committed, as with a failed slice, and its events stay queued unless `forget_thread` took them
    /// first. False when no slice of the thread is running.
    pub fn cancel(&self, thread: &str) -> bool {
        match self.cancels.lock().unwrap().get(thread) {
            Some(n) => { n.notify_one(); true }
            None => false,
        }
    }

    pub fn forget_thread(&self, thread: &str) {
        self.events.lock().unwrap().retain(|_, e| e.thread != thread);
    }

    pub fn stats(&self) -> serde_json::Value {
        let ev = self.events.lock().unwrap();
        let inflight = self.inflight.lock().unwrap();
        let now = now_ms();
        let age = |e: &Event| now.saturating_sub(e.due_ms.max(e.created_ms)) / 1000;
        let due = || ev.values().filter(|e| e.due_ms <= now);
        // a due event of a thread whose slice is running waits for that slice, as it must; one of an idle
        // thread waits for nothing but a start: starvation shows in oldest_runnable_s, not in a green status
        let runnable = || due().filter(|e| !inflight.contains(&e.thread));
        serde_json::json!({
            "queued": ev.len(),
            "due": due().count(),
            "oldest_due_s": due().map(age).max().unwrap_or(0),
            "runnable": runnable().count(),
            "oldest_runnable_s": runnable().map(age).max().unwrap_or(0),
            "running": self.running.load(Ordering::Relaxed),
            "inflight": inflight.len(),
        })
    }

    pub fn stop(&self) {
        self.stopping.store(true, Ordering::Relaxed);
        self.notify.notify_one();
    }

    pub fn is_stopping(&self) -> bool {
        self.stopping.load(Ordering::Relaxed)
    }

    pub fn running(&self) -> usize {
        self.running.load(Ordering::Relaxed)
    }

    pub async fn run(self: Arc<Self>) {
        loop {
            if self.stopping.load(Ordering::Relaxed) { return; }
            if !self.engine.router.any_up().await {
                let _ = tokio::time::timeout(Duration::from_secs(1), self.notify.notified()).await;
                continue;
            }
            let now = now_ms();
            let (batches, next_due) = self.pick(now);
            for (thread, batch) in batches {
                self.running.fetch_add(1, Ordering::Relaxed);
                let me = self.clone();
                tokio::spawn(async move { me.slice(thread, batch).await });
            }
            let wait = next_due.map(|d| Duration::from_millis(d.saturating_sub(now_ms()).clamp(10, 1000))).unwrap_or(Duration::from_secs(1));
            let _ = tokio::time::timeout(wait, self.notify.notified()).await;
        }
    }

    /// One batch per thread with due events and no slice in flight, in seq order; and the earliest due time
    /// among what stays.
    fn pick(&self, now: u64) -> (Vec<Batch>, Option<u64>) {
        let events = self.events.lock().unwrap();
        let mut inflight = self.inflight.lock().unwrap();
        let room = MAX_SLICES.saturating_sub(self.running.load(Ordering::Relaxed));
        let mut batches: Vec<Batch> = Vec::new();
        let mut skipped: HashSet<String> = HashSet::new();
        let mut next_due: Option<u64> = None;
        for (seq, ev) in events.iter() {
            if inflight.contains(&ev.thread) || skipped.contains(&ev.thread) { continue; }
            if ev.due_ms > now {
                next_due = Some(next_due.map_or(ev.due_ms, |d| d.min(ev.due_ms)));
                // a timer lets later events of its thread run first; a failed event waiting for its retry
                // holds the thread, so what came after it never runs ahead of it
                if ev.attempts > 0 { skipped.insert(ev.thread.clone()); }
                continue;
            }
            if let Some(b) = batches.iter_mut().find(|(t, _)| t == &ev.thread) {
                b.1.push((*seq, ev.clone()));
            } else if batches.len() < room {
                batches.push((ev.thread.clone(), vec![(*seq, ev.clone())]));
            } else {
                skipped.insert(ev.thread.clone());
            }
        }
        for (t, _) in &batches { inflight.insert(t.clone()); }
        (batches, next_due)
    }

    async fn slice(&self, thread: String, batch: Vec<(u64, Event)>) {
        // the in-flight mark and the running count are released however this ends, a panic included
        struct Release<'a>(&'a Queue, &'a str);
        impl Drop for Release<'_> {
            fn drop(&mut self) {
                self.0.inflight.lock().unwrap().remove(self.1);
                self.0.cancels.lock().unwrap().remove(self.1);
                self.0.running.fetch_sub(1, Ordering::Relaxed);
                self.0.notify.notify_one();
            }
        }
        let _release = Release(self, &thread);
        let cancel = Arc::new(Notify::new());
        self.cancels.lock().unwrap().insert(thread.clone(), cancel.clone());
        let seqs: Vec<u64> = batch.iter().map(|(s, _)| *s).collect();
        let reply_to = batch.iter().rev().find_map(|(_, e)| match e.kind { crate::store::EventKind::User { .. } => Some(e.id.clone()), _ => None });
        // no clock here: `slice_timeout_s` bounds each request to a node (the router's client), and the wait for a
        // free slot is not the thread's fault. Before 2026-11-07 a slice that queued behind long prompts for 15 min
        // failed "slice timed out" three times and dead-lettered; `/health` oldest_due_s is where the wait shows.
        // a panic inside the slice (a poison event, a bug) is a failed attempt like any other: counted, retried, and
        // dead-lettered at max_attempts, instead of the same events being picked and panicking again forever
        let began = std::time::Instant::now();
        let run = futures_util::FutureExt::catch_unwind(std::panic::AssertUnwindSafe(self.engine.slice(&thread, &batch)));
        let ran = tokio::select! {
            r = run => r,
            _ = cancel.notified() => {
                // the slice future is dropped here. The store commit is one synchronous transaction, so the
                // events are either all committed (a cancel that came after it) or untouched: keep queued only
                // what the store still holds
                tracing::warn!("{thread}: slice cancelled by the operator; nothing it was doing is committed");
                self.engine.metrics.slice("cancelled", began.elapsed().as_secs_f64());
                let held: HashSet<u64> = self.store.events().map(|v| v.into_iter().map(|(s, _)| s).collect()).unwrap_or_default();
                self.events.lock().unwrap().retain(|s, _| !seqs.contains(s) || held.contains(s));
                return;
            }
        };
        let outcome = match ran {
            Ok(o) => o,
            Err(p) => {
                let why = p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_else(|| "a panic".into());
                tracing::error!("{thread}: the slice panicked ({why}); counted as a failed attempt");
                self.engine.metrics.slice("panic", began.elapsed().as_secs_f64());
                Outcome::Transient(format!("panic: {why}"))
            }
        };
        let kind = match &outcome { Outcome::Done => "done", Outcome::Requeue => "requeued", Outcome::Transient(w) if w.starts_with("panic: ") => "", Outcome::Transient(_) => "transient", Outcome::Fatal(_) => "fatal", Outcome::Defer(..) => "deferred" };
        if !kind.is_empty() { self.engine.metrics.slice(kind, began.elapsed().as_secs_f64()); }
        let result = match outcome {
            Outcome::Done => {
                let mut ev = self.events.lock().unwrap();
                for s in &seqs { ev.remove(s); }
                // wake-ups and replies the slice committed
                drop(ev);
                self.reload_new();
                (self.kick)();
                self.replies.notify_waiters();
                Ok(())
            }
            Outcome::Transient(why) => {
                tracing::warn!("{thread}: slice failed ({why})");
                match self.store.failed(&seqs, self.engine.cfg.retry_after_s * 1000, self.engine.cfg.max_attempts) {
                    Ok(dead) => {
                        if !dead.is_empty() {
                            tracing::error!("{thread}: {} event(s) dead-lettered after {} attempts", dead.len(), self.engine.cfg.max_attempts);
                            let _ = self.store.push_reply(&thread, &format!("Error: this turn failed {} times and was set aside ({why}). `freefitty dlq redrive` runs it again.", self.engine.cfg.max_attempts), reply_to.as_deref(), "error");
                            if let Some(ev) = self.engine.goldfish_failed(&thread, &why) { let _ = self.push(ev); }
                            self.engine.routine_run_failed(&thread, &format!("the run failed {} times ({why})", self.engine.cfg.max_attempts));
                            self.reload_new();   // an alert the failure raised
                            self.replies.notify_waiters();
                            let mut ev = self.events.lock().unwrap();
                            for s in &seqs { ev.remove(s); }
                        }
                        self.reload_due(&seqs);
                        Ok(())
                    }
                    Err(e) => Err(e),
                }
            }
            Outcome::Defer(why, secs) => {
                tracing::info!("{thread}: deferred {secs} s ({why})");
                let r = self.store.defer(&seqs, secs * 1000);
                self.reload_due(&seqs);
                r
            }
            Outcome::Requeue => {
                // nothing ran: the stored events are untouched (no attempt counted) and the next start runs them
                tracing::info!("{thread}: stopping before the turn reached a node; it runs after the restart");
                Ok(())
            }
            Outcome::Fatal(why) => {
                tracing::error!("{thread}: {why}; its events are set aside and the thread is closed");
                let r = self.store.bury(&seqs, &thread, &why).map(|_| ());
                self.engine.router.end_live(&thread);
                let _ = self.store.push_reply(&thread, &format!("Error: {why}. The thread is closed; start a new one."), reply_to.as_deref(), "error");
                if let Some(ev) = self.engine.goldfish_failed(&thread, &why) { let _ = self.push(ev); }
                self.engine.routine_run_failed(&thread, &why);
                self.reload_new();   // an alert the failure raised
                self.replies.notify_waiters();
                let mut ev = self.events.lock().unwrap();
                for s in &seqs { ev.remove(s); }
                r
            }
        };
        if let Err(e) = result { tracing::error!("{thread}: store failed after the slice: {e:#}"); }
    }

    /// Mirror events the store has that the map does not (the slice's new wake-ups).
    fn reload_new(&self) {
        if let Ok(all) = self.store.events() {
            let mut ev = self.events.lock().unwrap();
            for (s, e) in all {
                ev.entry(s).or_insert(e);
            }
        }
    }

    /// Mirror the retried events' new due times and attempt counts.
    fn reload_due(&self, seqs: &[u64]) {
        if let Ok(all) = self.store.events() {
            let mut ev = self.events.lock().unwrap();
            for (s, e) in all {
                if seqs.contains(&s) { ev.insert(s, e); }
            }
        }
    }
}

impl crate::routines::Runner for Queue {
    fn reload(&self) {
        self.reload_new();
        self.notify.notify_one();
    }
    fn is_inflight(&self, thread: &str) -> bool {
        Queue::is_inflight(self, thread)
    }
    fn cancel(&self, thread: &str) -> bool {
        Queue::cancel(self, thread)
    }
    fn forget(&self, thread: &str) {
        self.forget_thread(thread)
    }
}
