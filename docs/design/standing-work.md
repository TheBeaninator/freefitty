# FreeFitty standing work: routines, duties, workspace, hand-off, memory

Status: DRAFT v2.1 for approval. Nothing is built or carded.

Sources:
- the operator's note "FreeFitty as a Grok-Bot-like System" (2026-11-21);
- Gemini's review of the note (2026-11-22);
- a fresh Fable review of v1 against the code (2026-11-22). Its verdict was "rework 3.2, 3.3, 3.5 and the in-slice
  tools". Every finding is answered here, tagged [B1]..[B4] for blockers, [S1]..[S9] for should-fix, [N] for nits;
- FreeFitty master `b59d4a8`.

## 1. What this adds

| Piece | One line |
|---|---|
| Workspace | Files an agent keeps on the host, private or shared, through four tools |
| Memory | A `MEMORY.md` in the agent's workspace, shown again after every refocus |
| Routine (duty) | A named, owned, stored prompt plus a trigger (a schedule or an idle time), fired by FreeFitty |
| Signal | A named poke from the operator API or a pod script that fires the routines listening for it |
| Hand-off | One thread queues a prompt and workspace files for another existing thread |

Out of scope, as the note says: external connectors, browser or desktop automation, multi-user tenancy and a
multi-process FreeFitty.

## 2. Invariants

1. **Pure step.** Every new thing reaches a thread as an event in the existing queue: one slice, one commit.
2. **Sleeping is free.** Idle routines cost a row in a table.
3. **The request prefix doesn't change between turns because of this.** No duty or memory text goes in the system
   prompt. They arrive through tool results, the message a firing writes at the tail, or a snapshot written once
   inside the refocus line [S5].
4. **Opt-in.** The new tools live in the opt-in list, not in `builtin_defs` [B4]. A thread sees them only when its tool
   list names them. Every current thread, including those with no list (`tools: None` means every tool except opt-in
   ones, rap.rs:56), keeps its exact request.
5. **One source of truth.** Routines live in FreeFitty's store. Beekeeper and the phone read them through the API.

## 3. Build in two phases, deploy once

- **Phase 1:** the tool-list change path (4), the workspace (5) and memory (6).
- **Phase 2:** routines (7), signals (8) and hand-off (9).

Each phase is built, tested and reviewed on its own, so each review stays small (the note's phased rollout). Both
ship in one restart, when the operator decides to restart FreeFitty. Phase 1 has no user on the pod alone: its one
Buzz agent needs routines before the workspace earns its keep.

## 4. Giving an existing agent the tools [B4]

The API refuses a tool-list change on an existing thread today (api.rs:235). Phase 1 adds an explicit operator call:

```
PUT /threads/{id}/tools   {"tools": [...]}
```

- It's refused while a slice is running. The next turn records the new tool list in the thread's `instructions`
  history, as every change of instructions is.
- **Cost:** the next turn re-reads the thread's whole prefix (the tool list is part of it). The thread's parked state
  is dropped. A thread born from an expert leaves its frozen state. The API answer states this.
- The Beekeeper sync script calls it once per agent, with the agent's list plus the new tool names.

## 5. Workspace (phase 1)

### 5.1 Root and paths [S3]

- `workspace_dir` must be set explicitly. With it unset, the workspace tools don't exist. There's no default under
  `data_dir`, since the read rule closes `data_dir` (config.rs:360). The pod would use `/data/pod/workspace`.
- `my/...` is `<root>/threads/<agent>/...`. A routine run uses its owner's folder.
- `shared/...` is `<root>/shared/...`.
- Path check: canonicalize the deepest existing ancestor, then join the rest. Refuse `..`, absolute paths, symlinks out
  of the root, and FreeFitty's data, park and config directories. The root itself is exempt from the `data_dir` rule.
  This is a new function beside `model_read`, which needs the file to exist already (config.rs:358).

### 5.2 Limits [S3]

| Limit | Default |
|---|---|
| bytes per agent folder | 256 MiB |
| files and folders per agent folder | 2,000 |
| whole workspace | 4 GiB, 50,000 files and folders (`shared/` included) |
| refuse every write that grows the workspace or adds a file or folder while the disk holding `data_dir` has under this free (protects redb commits) | 40 GiB, the pod's existing /data floor (DATA-SPACE-GUARD) |

A refused write tells the model which limit it hit.

### 5.3 Tools, and how they run [B1]

- `workspace_read {path, offset?}`: up to 64 KiB, with a note saying how to read on.
- `workspace_list {path?}`: names, sizes and ages.
- `workspace_write {path, text, if_match?}`: replaces the whole file, up to 1 MiB, written to `<name>.ffpart` then renamed (names ending in `.ffpart` are refused).
  There's no `append`, so every write is idempotent.
  - `if_match` is the version (a 64-bit content hash) that `workspace_read` returns. A write whose file changed since is refused with the new
    hash.
  - The owner and its routine runs share `my/`, so two of them editing `MEMORY.md` can't silently overwrite each
    other: the loser re-reads and merges.
- `workspace_delete {path}`: idempotent.

They don't answer inside the turn loop. Answering inside the loop stalls the thread after three rounds, or as soon as
another event is queued (engine.rs:657-662). It would also repeat side effects when a later node error re-runs the
slice.

Instead each call is committed like a RAP call, with the endpoint `local:workspace`: it becomes a pending call and an
entry in the existing invocations table. After the commit, a local worker (apart from the HTTP posts, so a slow tool
server never holds it) does the file operation and delivers the result as a `ToolResult` event with id
`local-<call id>`. The invocation is dropped only once that result is stored.

- A crash after the operation and before the result re-runs an idempotent operation, and event-id dedup drops a second
  result.
- Results arrive like any tool's, so the turn rules that already exist (wait for all of the latest turn's results)
  apply unchanged.

## 6. Memory: `my/MEMORY.md` (phase 1)

- The agent keeps facts it must not lose with the workspace tools. There's no memory table (Gemini's suggestion).
- **At a refocus**, for a thread that has the workspace tools: the current `MEMORY.md` (up to 8 KiB) and, in phase 2,
  its duty list go inside the `[Refocus …]` user line, before the notes [S5]. The notes message can carry stub tool
  calls that the tail's results must follow (engine.rs:152), so nothing goes between it and the tail. The text is
  stored in the compaction record once and replayed, so it costs no cache.
- **At a window cut:** one static sentence in the `[Paged.]` notice, only for threads with the tools: "Your memory file
  is my/MEMORY.md."

## 7. Routines (phase 2)

### 7.1 The record (table `routines`, key = id)

```
Routine {
  id           "r-<8 hex>"
  owner        thread id (must exist, be open and have a tool list)
  name         [a-z0-9-]{1,40}, unique per owner   (keeps <owner>.rt-<name>-<n> within the 128-char id limit) [N]
  prompt       up to 16 KiB
  trigger      Every{seconds >= 300} | At{times, days, timezone?} | Idle{seconds}
               | Signal{name, cooldown_s = 60}
  run          "fresh" (default) | "owner"
  enabled, paused_reason
  next_due_ms, last_fired_ms
  fired_recent [timestamps in the last hour]   (survives disable and enable) [S8]
  max_per_hour 12
  running      {thread, since_ms} | null       (fresh runs) [B3]
  run_limit_s  900
  last_result  up to 2 KiB, last_error, fires, skipped
  created_ms, created_by
}
```

v1's per-routine `tools`, `gen` and stale-drop are gone (the reviewer's simpler path).

### 7.2 Firing from the table [B2]

Routines don't sit in the queue as events. The queue loop already wakes at least once a second (queue.rs:168). On each
tick it asks the store for routines with `next_due_ms <= now`, and fires each due routine in **one transaction**:

1. **Checks:**
   - enabled;
   - owner exists and is open: if not, the routine is disabled with `paused_reason = "owner closed"` [B2][S8];
   - for a fresh run, `running` is null [B3]: if not, count `skipped` and move on;
   - fired fewer than `max_per_hour` times in the last hour [S8]: if not, set `paused_reason` and queue one alert on
     the owner (8.3).
2. Writes `last_fired`, appends to `fired_recent`, and computes `next_due` **from now** (7.4), so no burst after
   downtime.
3. Starts the run:
   - **fresh:** creates thread `<owner>.rt-<name>-<id>-<n>` with `routine_of = {routine, owner}`, the run tool list (7.3)
     and its first event (id `rt-<routine id>-<firing ms>`), and sets `running`;
   - **owner:** queues one event on the owner (id `rt-<routine id>-<firing ms>`) whose text is
     `[Duty <name> fired at <local time>] <prompt>`.

Event ids are unique per firing, so queue dedup (queue.rs:74) and processed-id dedup (engine.rs:265) apply as they do
today. A routine with no due time (a signal routine at rest) costs nothing. Because nothing about routines is queued
ahead of time, a rollback has no stale firings to misread [S6].

### 7.3 Fresh runs: the goldfish lifecycle, reused [B3]

- **Tools:** the owner's list, plus `hand_off`, minus `routine`, `goldfish`, `commission_expert` and any name in
  `run_strip_tools` (default `["buzz_subscribe"]`). A run can't register routines or open subscriptions on a thread
  about to close.
- **First message:** "You are running <owner>'s standing duty <name>. Use hand_off to <owner> only if something needs
  its attention. Finish with a one-line result." followed by the prompt.
- **End:** like a goldfish answering (engine.rs:688-694). A turn that ends with nothing out and nothing pending closes
  the thread with "routine run done". In the same commit, its last text is written to `last_result` and `running` is
  cleared. That needs a new `Commit` field, `routine_updates`.
- **Other ends** clear `running` too and write `last_error`:
  - **run limit:** the tick sees `since + run_limit_s` passed, cancels the slice (`Queue::cancel`) and closes the
    thread;
  - **dead letter:** the queue's dead-letter path closes the thread when it has `routine_of` (queue.rs:263);
  - **waits forever:** a run that calls `sleep_until_event_or_input` is treated as finished.
- **Cleanup:** closed runs are kept for `run_keep` (default the last 20 per routine) so the operator can read them. Older ones
  are deleted in one batched transaction an hour, which writes tombstones for the deleted runs together. Tombstones
  still matter: a late tool result must not bring a run back (store.rs:442). At a five-minute routine that's ~2,000
  small tombstone rows a week, which the existing weekly expiry clears.

### 7.4 Next due, daylight saving and idle [S2][N]

- **A new function, not `until()`:** `until()` refuses both daylight-saving edges (engine.rs:1234) and defaults to UTC.
  - Spring gap: a missing local time moves forward to the first valid instant.
  - Autumn: a repeated hour takes the first occurrence.
  - No timezone given: `default_timezone` from the config (the pod: `America/Los_Angeles`).
  - Tests cover both 2026 changeover days.
- **Jitter:** `At` routines get a fixed 0-120 s offset from a hash of their id, so twenty "08:00" duties don't start
  twenty cold threads at once [N].
- **Idle:**
  - It's measured from the owner's last message from a person. That needs a new `ThreadMeta.last_person_ms`, set only
    by `User` events that aren't marked synthetic; `updated_ms` moves on every commit (store.rs:720).
  - It fires once per idle period, and re-arms only after the next message from a person.

### 7.5 The `routine` tool

```
routine {action: "add", name, prompt, every_s | at+days+timezone? | idle_s | signal, run?}
routine {action: "list"}            -> this thread's duties: trigger, next due (local time), last result, paused?
routine {action: "enable" | "disable" | "delete" | "edit", name, ...}
```

A thread manages only its own routines. Re-enabling a paused routine keeps its `fired_recent`, so the pause guard
can't be cleared by toggling [S8].

## 8. Signals and guards (phase 2)

### 8.1 Signals

- Sources: `POST /signals/{name}` (operator token) and pod scripts. **No agent `signal` tool in v1**, which answers
  question 4 the safe way. A node-health watcher is one `curl`.
- A signal fires each enabled `Signal{name}` routine, unless it's in cooldown.
- **Trailing firing [S8]:** during cooldown, the signal is remembered and fires once when the cooldown ends. A burst of
  health alerts gives one firing now and one at the end, not silence.
- Signals arriving while a firing for that routine is still waiting merge into it [N].
- A signal that finds the routine's last run still going waits for it (rechecked every 15 s, counted once in
  `skipped`) instead of being dropped: a "back up" right after a "down" must not be lost (found in review).

### 8.2 Loop guards [S1]

- **Hops:** `ThreadMeta.hops`.
  - Reset to 0 only by a message from a person, or a subscription event: that is how a Buzz member hears its
    people, and buzz-rap's author gate lets only the owner through by default (found in review: without it a
    Buzz-only agent's hops only climb).
  - A hand-off sets the target's hops to the sender's + 1. A firing's fresh run starts at 1, not the owner's + 1
    (changed while building: owner + 1 would climb every cycle for an agent nobody talks to, since its run hands off
    to it, and its duties would stop at the limit after a few cycles; loops happen through hand-offs, which still
    count).
  - It sits on the thread, not the event, so a tool call in between doesn't reset it.
  - Past `max_hops` (6) a hand-off returns an error to the model and the journal says so.
- **Hand-off rate:** at most `max_handoffs_per_hour` (20) per thread.
- **Buzz loops:** agent-to-agent loops through Buzz are already blocked by buzz-rap's owner-only author gate, which is
  on by default. The design says so instead of claiming to cover them.

### 8.3 Alerts [S8]

A pause, an owner closing, or a run error over 3 in a row does two things:

- queues one `[FreeFitty]` message on the owner (if open);
- adds a reply with kind `alert` on `/output`.

The Buzz side posts `alert` replies to the owner's DM itself, through the buzz-rap sync script. So the operator hears about a
pause even when the owner's model doesn't relay it, or the owner is closed.

## 9. Hand-off (phase 2)

`hand_off {thread, prompt, files?: [workspace paths]}`

- **Target rules [S9]:** it must already exist and be open. It can't be the sender, a goldfish or a routine run. A
  mistyped name is an error, never a new thread.
- **How it runs [B1]:** the hop and rate checks run in the sender's slice (refused there as an error result, the
  record committed with the turn); the call is a pending call plus a local job, like the workspace tools. After the commit, the
  worker queues the target's message (`[Hand-off from <me>] <prompt>` plus the files inline, up to 64 KiB). Then it
  answers the sender. If the target was deleted in between, the answer is an error, not "Handed off" [S9].

## 10. Synthetic messages [S4][S7]

Firings, hand-offs and alerts are `User` events marked `synthetic` in their metadata.

- **[S7]** `Queue::push` skips `touch_live` for them, so they don't hold live slots (queue.rs:89).
- **[S4]** The `[Paged.]` notice leaves them out when it quotes the person's words (window.rs:211).
- `last_person_ms` ignores them.

## 11. Operator surface

```
PUT    /threads/{id}/tools          (phase 1)
GET    /routines[?owner=T]          Beekeeper and the phone read this
POST   /routines   PATCH /routines/{id}   DELETE /routines/{id}   POST /routines/{id}/fire
POST   /signals/{name}
GET    /threads/{id}                gains "duties"
/health                             gains routines {enabled, paused, running, next_due_s}
```

There's no CLI duplicate of these in v1, per the reviewer. `curl` with the operator token covers testing.

## 12. Compatibility and rollback [S6]

- **Store:** a new table `routines`; workspace and hand-off jobs reuse the invocations table. Schema stays 1, and an older binary ignores
  unknown tables.
- **What an older binary would do with leftovers:**
  - an open routine run or hand-off message: runs as a plain thread, nothing re-armed;
  - workspace calls still pending: they stay pending until the thread is woken.

  Rollback is therefore safe but not seamless; say so in the release note.
- **Backups:** `Store::backup` copies a fixed table list (store.rs:332). Add `routines`, and `deleted`,
  which is missing today.
- **Config:** new keys (`workspace_dir`, workspace limits, `default_timezone`, `max_hops`,
  `max_handoffs_per_hour`, `run_strip_tools`, `run_keep`). Config refuses unknown keys (config.rs:11), so a rollback
  restores the config backup too.
- **Deploy:** only when the operator restarts FreeFitty.

## 13. Tests (in-repo, fake node, no hardware)

**Phase 1:**
- A thread without the tools sends byte-identical requests.
- `PUT /tools` works and is refused while a slice runs.
- Workspace escapes are refused (`..`, symlinks, absolute paths, the data dir, an unwritten nested path).
- Every limit triggers.
- A crash between the file operation and the result yields one result.
- Read, write, read across turns doesn't stall.
- A refocus puts `MEMORY.md` inside the refocus line.

**Phase 2:**
- Firing and dedup, across a restart.
- Four hours down gives one firing.
- An overlapping fresh run is skipped.
- Each run end clears `running`: run limit, dead letter, waiting forever.
- `max_per_hour` pauses, survives re-enable, and raises an alert.
- The owner closing disables its routines and alerts.
- Both daylight-saving days.
- Idle fires once per period.
- A signal arriving during cooldown fires once at the end.
- A hand-off chain stops at 6 hops, and the rate cap trips.
- A hand-off to a missing or deleted target is an error.
- Synthetic messages hold no live slot and stay out of the notice.
- A backup holds `routines`.

## 14. Decisions and why

1. **Routines run in a fresh thread by default** (`run = "owner"` is the opt-in).
   - The standing work the pod does today is pollers and reports: hourly status reports, the disk watcher, review triggers.
     None of it needs the conversation it reports to.
   - A fresh run starts on the cached system prompt, so it's cheap. It reads `MEMORY.md` when it needs context, and it
     only touches the owner when it hands off.
   - Running in the owner thread costs the owner context on every no-op check, and wakes a parked owner every time.
   - What would change this: a duty that needs the live conversation. That's what `run = "owner"` is for.
2. **Memory is `my/MEMORY.md`**, written with `if_match`.
   - A file the operator can read and edit on the host, no new store state, and it rides the same tools.
   - The one real risk is the owner and a routine run overwriting each other. `if_match` closes it.
3. **Pod workspace root is `/data/pod/workspace`** (doesn't exist yet). The write floor is the pod's own 40 GiB /data
   floor rather than a second number.
   - 256 MiB and 2,000 files per agent, 4 GiB in total.
   - There's one agent today; 4 GiB is under 2% of /data's current free space.
4. **Build in two phases, deploy once** (3). Two restarts would mean asking the operator twice for no gain: phase 1 has no user
   before routines exist.

Approval asked: this design as written, so the two phases can be carded and built.
