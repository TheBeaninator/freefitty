//! The workspace: files an agent keeps on the host between turns, through four opt-in tools.
//!
//! A thread names paths as `my/...` (its agent's own folder, `<root>/threads/<agent>/`) or `shared/...`
//! (`<root>/shared/`, every agent's). The agent of a goldfish is its elephant's, so a thread and the help it asks
//! for keep one folder. The tools are RAP tools with the endpoint [`ENDPOINT`]: a call is committed with the turn
//! like any tool call, and the dispatcher runs it after the commit and queues its result. That keeps the turn loop
//! as it is (a result wakes the thread the usual way) and a slice that runs again never repeats a write: the
//! operation only runs from a committed invocation, and every operation is idempotent (a write replaces the whole
//! file, a delete of a missing file succeeds), so a crash between the operation and its result repeats nothing
//! that matters.
//!
//! `my/MEMORY.md` is the agent's memory by convention: a refocus shows it again after the notes.

use crate::config::Config;
use crate::store::Store;
use anyhow::{bail, Context, Result};
use serde_json::{json, Value};
use std::path::{Component, Path, PathBuf};

pub const ENDPOINT: &str = "local:workspace";
pub const READ: &str = "workspace_read";
pub const LIST: &str = "workspace_list";
pub const WRITE: &str = "workspace_write";
pub const DELETE: &str = "workspace_delete";
pub const NAMES: [&str; 4] = [READ, LIST, WRITE, DELETE];
/// The memory file, under the agent's own folder.
pub const MEMORY: &str = "MEMORY.md";

const READ_CHUNK: usize = 64 << 10;
const WRITE_MAX: usize = 1 << 20;
/// The most of MEMORY.md a refocus shows.
pub const MEMORY_SHOWN: usize = 8 << 10;

pub fn is_name(n: &str) -> bool {
    NAMES.contains(&n)
}

/// Whether a thread with this tool list has the workspace (it names any of the four tools).
pub fn listed(tools: Option<&[String]>) -> bool {
    tools.is_some_and(|t| t.iter().any(|n| is_name(n)))
}

/// The four tool definitions, as the model sees them.
pub fn defs() -> Vec<Value> {
    let path = |what: &str| json!({"type": "string", "description": format!("{what}: my/... for your own folder, shared/... for files every agent sees")});
    vec![
        json!({"type": "function", "function": {"name": READ,
            "description": "Read a file from your workspace (files you keep between turns; my/MEMORY.md is your memory). Up to 64 KiB per call; the result says how to read on, and gives the file's version for workspace_write's if_match.",
            "parameters": {"type": "object", "properties": {
                "path": path("The file"),
                "offset": {"type": "integer", "description": "Byte to start at; 0 by default"}}, "required": ["path"]}}}),
        json!({"type": "function", "function": {"name": LIST,
            "description": "List a folder of your workspace: names, sizes and ages.",
            "parameters": {"type": "object", "properties": {
                "path": path("The folder; my by default")}}}}),
        json!({"type": "function", "function": {"name": WRITE,
            "description": "Write a whole file in your workspace, replacing what was there (up to 1 MiB; write a larger file in parts as separate files). Folders are made as needed. Pass if_match (the version workspace_read gave) when another run of yours may have changed the file since: the write is then refused if it did, and you read again and merge.",
            "parameters": {"type": "object", "properties": {
                "path": path("The file"),
                "text": {"type": "string", "description": "The whole new content"},
                "if_match": {"type": "string", "description": "Write only if the file is still at this version (\"none\" = only if it does not exist)"}}, "required": ["path", "text"]}}}),
        json!({"type": "function", "function": {"name": DELETE,
            "description": "Delete a file (or an empty folder) from your workspace.",
            "parameters": {"type": "object", "properties": {
                "path": path("The file or empty folder")}, "required": ["path"]}}}),
    ]
}

/// A file's version: the hash of its bytes.
pub fn version(bytes: &[u8]) -> String {
    crate::rap::short_hash(&String::from_utf8_lossy(bytes))
}

#[derive(Clone)]
pub struct Limits {
    pub agent_bytes: u64,
    pub agent_files: u64,
    pub total_bytes: u64,
    /// Files and folders in the whole workspace (`shared/` included): an empty file costs an inode too.
    pub total_files: u64,
    pub min_free_bytes: u64,
}

pub struct Workspace {
    root: PathBuf,
    limits: Limits,
    /// Directories no path may reach whatever the root holds: FreeFitty's data, park and config directories.
    closed: Vec<PathBuf>,
    /// The filesystem whose free space guards writes: the one holding the data directory (redb commits need room).
    data_dir: PathBuf,
}

impl Workspace {
    /// The workspace of this config; None when `workspace_dir` is not set (the tools then do not exist).
    pub fn from_cfg(cfg: &Config) -> Option<Workspace> {
        let root = cfg.workspace_dir.clone()?;
        let park = cfg.park_dir.clone().unwrap_or_else(|| cfg.data_dir.join("parked"));
        let mut closed = vec![cfg.data_dir.clone(), park];
        if let Some(c) = cfg.config_path.as_deref().and_then(|c| c.parent()) { closed.push(c.to_path_buf()); }
        Some(Workspace {
            root,
            limits: Limits {
                agent_bytes: cfg.workspace_agent_max_mib << 20,
                agent_files: cfg.workspace_agent_max_files,
                total_bytes: cfg.workspace_total_max_mib << 20,
                total_files: cfg.workspace_total_max_files,
                min_free_bytes: cfg.workspace_min_free_gib << 30,
            },
            closed,
            data_dir: cfg.data_dir.clone(),
        })
    }

    #[cfg(test)]
    fn new_for_test(root: PathBuf, limits: Limits, closed: Vec<PathBuf>) -> Workspace {
        let data_dir = root.clone();
        Workspace { root, limits, closed, data_dir }
    }

    /// The agent a thread's `my/` belongs to: the thread itself, the elephant a goldfish answers, or the owner a
    /// routine run reports to (followed up to a few levels).
    pub fn agent_of(store: &Store, thread: &str) -> String {
        let mut t = thread.to_owned();
        for _ in 0..8 {
            let m = store.thread(&t).ok().flatten();
            match (m.as_ref().and_then(|m| m.goldfish_of.as_ref()), m.as_ref().and_then(|m| m.routine_of.as_ref())) {
                (Some(g), _) => t = g.thread.clone(),
                (None, Some(r)) => t = r.owner.clone(),
                _ => break,
            }
        }
        t
    }

    fn agent_dir(&self, agent: &str) -> PathBuf {
        self.root.join("threads").join(agent)
    }

    /// The agent's memory file as a refocus shows it: up to [`MEMORY_SHOWN`] bytes, None when there is none.
    pub fn memory(&self, agent: &str) -> Option<String> {
        if !agent_ok(agent) { return None; }
        let b = std::fs::read(self.agent_dir(agent).join(MEMORY)).ok()?;
        if b.is_empty() { return None; }
        let mut end = b.len().min(MEMORY_SHOWN);
        while end < b.len() && end > 0 && (b[end] & 0xC0) == 0x80 { end -= 1; }
        let mut s = String::from_utf8_lossy(&b[..end]).into_owned();
        if b.len() > end { s.push_str(&format!("\n[... {} more bytes; workspace_read my/{MEMORY} for the rest]", b.len() - end)); }
        Some(s)
    }

    /// Resolve a path the model named to a place under the root: `my/...` or `shared/...`, no `..`, nothing absolute,
    /// and no symlink leading out. The answer may not exist yet (a write makes it).
    pub fn resolve(&self, agent: &str, p: &str) -> Result<PathBuf> {
        if !agent_ok(agent) { bail!("this thread's name cannot be a folder name"); }
        if p.contains('\0') { bail!("the path has a NUL byte"); }
        let rel = Path::new(p.trim());
        let mut parts = Vec::new();
        for c in rel.components() {
            match c {
                Component::Normal(s) if s.to_string_lossy().ends_with(".ffpart") => bail!("{p:?}: names ending in .ffpart are FreeFitty's own temporary files"),
                Component::Normal(s) => parts.push(s.to_owned()),
                Component::CurDir => {}
                _ => bail!("{p:?}: use a path under my/ or shared/, with no .. and not starting with /"),
            }
        }
        let (base, rest) = match parts.split_first() {
            Some((first, rest)) if first == "my" => (self.agent_dir(agent), rest),
            Some((first, rest)) if first == "shared" => (self.root.join("shared"), rest),
            _ => bail!("{p:?}: a workspace path starts with my/ (your own folder) or shared/ (every agent's)"),
        };
        std::fs::create_dir_all(&base).with_context(|| format!("making {}", base.display()))?;
        let root = std::fs::canonicalize(&self.root).context("the workspace root")?;
        let mut path = base;
        for r in rest { path.push(r); }
        // the deepest part that exists, resolved (symlinks included), must be under the root; the rest is plain names
        let mut existing = path.clone();
        let mut tail = Vec::new();
        while std::fs::symlink_metadata(&existing).is_err() {
            match (existing.file_name().map(|n| n.to_owned()), existing.parent().map(Path::to_path_buf)) {
                (Some(n), Some(parent)) => { tail.push(n); existing = parent; }
                _ => bail!("{p:?} cannot be resolved"),
            }
        }
        let mut real = std::fs::canonicalize(&existing).with_context(|| format!("resolving {p:?}"))?;
        for n in tail.into_iter().rev() { real.push(n); }
        if !real.starts_with(&root) { bail!("{p:?} leads out of the workspace"); }
        for c in &self.closed {
            if let Ok(c) = std::fs::canonicalize(c) {
                // the root may sit inside the data directory on a test box; the root itself is exempt, its closed
                // neighbours are not
                if real.starts_with(&c) && !root.starts_with(&c) { bail!("{p:?} is in FreeFitty's own files"); }
            }
        }
        Ok(real)
    }

    /// Run one call; the text is the tool result (an error is a result too: "Error: ...").
    pub fn run(&self, agent: &str, name: &str, args: &Value) -> String {
        let r = match name {
            READ => self.read(agent, args),
            LIST => self.list(agent, args),
            WRITE => self.write(agent, args),
            DELETE => self.delete(agent, args),
            _ => Err(anyhow::anyhow!("{name} is not a workspace tool")),
        };
        r.unwrap_or_else(|e| format!("Error: {e:#}"))
    }

    fn arg<'a>(args: &'a Value, k: &str) -> Option<&'a str> {
        args.get(k).and_then(|v| v.as_str())
    }

    fn read(&self, agent: &str, args: &Value) -> Result<String> {
        let p = Self::arg(args, "path").context("path is required")?;
        let f = self.resolve(agent, p)?;
        if f.is_dir() { bail!("{p} is a folder; workspace_list shows what is in it"); }
        let b = match std::fs::read(&f) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => bail!("{p} does not exist"),
            Err(e) => return Err(e).with_context(|| format!("reading {p}")),
        };
        let off = (args.get("offset").and_then(|o| o.as_u64()).unwrap_or(0) as usize).min(b.len());
        let mut end = (off + READ_CHUNK).min(b.len());
        // whole characters only
        while end < b.len() && end > off && (b[end] & 0xC0) == 0x80 { end -= 1; }
        let text = String::from_utf8_lossy(&b[off..end]);
        let more = if end < b.len() { format!(" Bytes {off} to {end} shown; read on with offset {end}.") } else { String::new() };
        Ok(format!("[{p}: {} bytes, version {}.{more}]\n{text}", b.len(), version(&b)))
    }

    fn list(&self, agent: &str, args: &Value) -> Result<String> {
        let p = Self::arg(args, "path").unwrap_or("my");
        let d = self.resolve(agent, p)?;
        let rd = match std::fs::read_dir(&d) {
            Ok(r) => r,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => bail!("{p} does not exist"),
            Err(e) => return Err(e).with_context(|| format!("listing {p}")),
        };
        let now = std::time::SystemTime::now();
        let mut rows: Vec<(String, String)> = Vec::new();
        for e in rd.flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            if name.ends_with(".ffpart") { continue; }
            let Ok(m) = e.metadata() else { continue };
            let age = m.modified().ok().and_then(|t| now.duration_since(t).ok()).map(|d| d.as_secs()).unwrap_or(0);
            let age = if age < 120 { format!("{age} s") } else if age < 7200 { format!("{} min", age / 60) } else if age < 172_800 { format!("{} h", age / 3600) } else { format!("{} d", age / 86400) };
            rows.push((name.clone(), if m.is_dir() { format!("{name}/  (folder, {age} old)") } else { format!("{name}  {} bytes, {age} old", m.len()) }));
        }
        rows.sort();
        if rows.is_empty() { return Ok(format!("{p} is empty")); }
        Ok(format!("{p}:\n{}", rows.into_iter().map(|r| r.1).collect::<Vec<_>>().join("\n")))
    }

    fn write(&self, agent: &str, args: &Value) -> Result<String> {
        let p = Self::arg(args, "path").context("path is required")?;
        let text = Self::arg(args, "text").context("text is required")?;
        if text.len() > WRITE_MAX { bail!("the text is {} bytes; one write takes up to {WRITE_MAX}: split it into several files", text.len()); }
        let f = self.resolve(agent, p)?;
        if f.is_dir() { bail!("{p} is a folder"); }
        let new_v = version(text.as_bytes());
        let old = std::fs::read(&f).ok();
        if let Some(want) = Self::arg(args, "if_match") {
            let have = old.as_deref().map(version);
            let ok = match (want, &have) {
                ("none", None) => true,
                (w, Some(h)) => w == h,
                _ => false,
            };
            // the file already holds exactly this text: this write ran before (a repeat after a crash) and succeeded
            if !ok && have.as_deref() != Some(new_v.as_str()) {
                bail!("{p} changed since you read it (it is now at version {}); read it again, merge, and write with the new version", have.unwrap_or_else(|| "none (deleted)".into()));
            }
        }
        let old_len = old.as_ref().map(|b| b.len() as u64).unwrap_or(0);
        let mine_dir = std::fs::canonicalize(self.agent_dir(agent)).unwrap_or_default();
        let is_mine = f.starts_with(&mine_dir);
        let grow = (text.len() as u64).saturating_sub(old_len);
        // a new file adds one, and each missing folder on its way one more (an empty write costs inodes too)
        let new_entries = if old.is_some() { 0 } else {
            1 + f.parent().map(|p| p.ancestors().take_while(|a| !a.exists()).count() as u64).unwrap_or(0)
        };
        if grow > 0 || new_entries > 0 {
            match free_bytes(&self.data_dir) {
                Some(free) if free.saturating_sub(grow) < self.limits.min_free_bytes => {
                    bail!("the host disk is nearly full ({} GiB free, writes stop under {} GiB); nothing was written", free >> 30, self.limits.min_free_bytes >> 30);
                }
                Some(_) => {}
                None => warn_once("workspace: free space on the data directory's disk could not be read (df); the floor is not enforced"),
            }
            let total = usage(&self.root);
            if total.0 + grow > self.limits.total_bytes {
                bail!("the workspace is full ({} of {} MiB used by every agent together); delete files first", total.0 >> 20, self.limits.total_bytes >> 20);
            }
            if total.1 + new_entries > self.limits.total_files {
                bail!("the workspace holds {} files and folders, its limit; delete some first", total.1);
            }
            if is_mine {
                let mine = usage(&mine_dir);
                if mine.0 + grow > self.limits.agent_bytes {
                    bail!("your folder would pass its {} MiB limit ({} MiB used); delete files first", self.limits.agent_bytes >> 20, mine.0 >> 20);
                }
                if mine.1 + new_entries > self.limits.agent_files {
                    bail!("your folder has {} files and folders, its limit; delete some first", mine.1);
                }
            }
        }
        if let Some(parent) = f.parent() { std::fs::create_dir_all(parent).with_context(|| format!("making the folder of {p}"))?; }
        let part = f.with_file_name(format!("{}.ffpart", f.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()));
        std::fs::write(&part, text.as_bytes()).with_context(|| format!("writing {p}"))?;
        std::fs::rename(&part, &f).with_context(|| format!("writing {p}"))?;
        Ok(format!("Wrote {p}: {} bytes, version {new_v}.", text.len()))
    }

    fn delete(&self, agent: &str, args: &Value) -> Result<String> {
        let p = Self::arg(args, "path").context("path is required")?;
        let f = self.resolve(agent, p)?;
        if f == std::fs::canonicalize(self.agent_dir(agent)).unwrap_or_default() || f == std::fs::canonicalize(self.root.join("shared")).unwrap_or_default() {
            bail!("{p} is a workspace's top folder; delete what is in it instead");
        }
        let r = match std::fs::symlink_metadata(&f) {
            Ok(m) if m.is_dir() => std::fs::remove_dir(&f),
            Ok(_) => std::fs::remove_file(&f),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(format!("{p} was already gone.")),
            Err(e) => Err(e),
        };
        match r {
            Ok(()) => Ok(format!("Deleted {p}.")),
            Err(e) if e.kind() == std::io::ErrorKind::DirectoryNotEmpty => bail!("{p} is a folder with files in it; delete those first"),
            Err(e) => Err(e).with_context(|| format!("deleting {p}")),
        }
    }
}

/// A thread id is the agent's folder name: ids are [A-Za-z0-9._-] already; refuse anything that would not be one
/// plain path component.
fn agent_ok(a: &str) -> bool {
    !a.is_empty() && a != "." && a != ".." && a.len() <= 128 && a.bytes().all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
}

/// Bytes and entries (files and folders) under a directory (symlinks counted as themselves, not followed).
fn usage(d: &Path) -> (u64, u64) {
    let mut bytes = 0;
    let mut files = 0;
    let mut stack = vec![d.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&dir) else { continue };
        for e in rd.flatten() {
            let Ok(m) = e.path().symlink_metadata() else { continue };
            files += 1;
            if m.is_dir() { stack.push(e.path()); } else { bytes += m.len(); }
        }
    }
    (bytes, files)
}

fn warn_once(msg: &str) {
    static WARNED: std::sync::Once = std::sync::Once::new();
    WARNED.call_once(|| tracing::warn!("{msg}"));
}

/// Free bytes on the filesystem holding `p` (Linux `df`); None when it cannot be read, which never blocks a write.
fn free_bytes(p: &Path) -> Option<u64> {
    let probe = if p.exists() { p.to_path_buf() } else { p.ancestors().find(|a| a.exists())?.to_path_buf() };
    let out = std::process::Command::new("df").arg("-B1").arg("--output=avail").arg(&probe).output().ok()?;
    if !out.status.success() { return None; }
    String::from_utf8_lossy(&out.stdout).lines().nth(1)?.trim().parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ws(limits: Option<Limits>) -> (tempfile::TempDir, Workspace) {
        let d = tempfile::tempdir().unwrap();
        let root = d.path().join("ws");
        std::fs::create_dir_all(&root).unwrap();
        let closed = vec![d.path().join("data")];
        std::fs::create_dir_all(&closed[0]).unwrap();
        let l = limits.unwrap_or(Limits { agent_bytes: 1 << 20, agent_files: 100, total_bytes: 4 << 20, total_files: 1000, min_free_bytes: 0 });
        (d, Workspace::new_for_test(root, l, closed))
    }

    #[test]
    fn paths_stay_inside_the_workspace() {
        let (d, w) = ws(None);
        assert!(w.resolve("a1", "my/notes.txt").unwrap().ends_with("ws/threads/a1/notes.txt"));
        assert!(w.resolve("a1", "shared/x/y.md").unwrap().ends_with("ws/shared/x/y.md"));
        assert!(w.resolve("a1", "my/new/deep/file").is_ok(), "a path not written yet resolves");
        for bad in ["../x", "/etc/passwd", "my/../../x", "my/../other/x", "notes.txt", "", "other/x", "my/a\0b"] {
            assert!(w.resolve("a1", bad).is_err(), "{bad:?} must be refused");
        }
        // a symlink inside the folder that leads out, and one that leads into FreeFitty's own files
        std::os::unix::fs::symlink("/tmp", w.agent_dir("a1").join("out")).unwrap();
        assert!(w.resolve("a1", "my/out/x").is_err(), "a symlink out of the root is refused");
        std::os::unix::fs::symlink(d.path().join("data"), w.root.join("shared").join("data")).unwrap();
        assert!(w.resolve("a1", "shared/data/freefitty.redb").is_err(), "the data directory stays closed");
        assert!(w.resolve("../a", "my/x").is_err() && w.resolve("", "my/x").is_err(), "an agent name must be one component");
    }

    #[test]
    fn write_read_list_delete_and_if_match() {
        let (_d, w) = ws(None);
        let out = w.run("a1", WRITE, &json!({"path": "my/MEMORY.md", "text": "fact one", "if_match": "none"}));
        assert!(out.starts_with("Wrote my/MEMORY.md: 8 bytes, version "), "{out}");
        let v1 = version(b"fact one");
        let read = w.run("a1", READ, &json!({"path": "my/MEMORY.md"}));
        assert!(read.contains(&format!("version {v1}")) && read.ends_with("fact one"), "{read}");
        assert_eq!(w.memory("a1").as_deref(), Some("fact one"));
        // a second writer with the old version is refused; the first, with the right one, goes through
        let ok = w.run("a1", WRITE, &json!({"path": "my/MEMORY.md", "text": "fact one\nfact two", "if_match": v1}));
        assert!(ok.starts_with("Wrote"), "{ok}");
        let stale = w.run("a1", WRITE, &json!({"path": "my/MEMORY.md", "text": "fact one\nfact three", "if_match": v1}));
        assert!(stale.starts_with("Error:") && stale.contains("changed since you read it"), "{stale}");
        // the same write again (a repeat after a crash) is a success, not a conflict
        let again = w.run("a1", WRITE, &json!({"path": "my/MEMORY.md", "text": "fact one\nfact two", "if_match": v1}));
        assert!(again.starts_with("Wrote"), "{again}");
        assert!(w.run("a1", WRITE, &json!({"path": "my/MEMORY.md", "text": "x", "if_match": "none"})).contains("changed since"));
        let ls = w.run("a1", LIST, &json!({}));
        assert!(ls.contains("MEMORY.md  17 bytes"), "{ls}");
        assert!(!ls.contains(".ffpart"));
        assert_eq!(w.run("a1", DELETE, &json!({"path": "my/MEMORY.md"})), "Deleted my/MEMORY.md.");
        assert_eq!(w.run("a1", DELETE, &json!({"path": "my/MEMORY.md"})), "my/MEMORY.md was already gone.", "a repeated delete succeeds");
        assert!(w.run("a1", READ, &json!({"path": "my/MEMORY.md"})).contains("does not exist"));
        assert!(w.run("a1", DELETE, &json!({"path": "my"})).starts_with("Error:"), "the top folder stays");
    }

    #[test]
    fn long_files_read_in_chunks() {
        let (_d, w) = ws(None);
        let text = "é".repeat(40_000); // 80,000 bytes, two-byte characters
        assert!(w.run("a1", WRITE, &json!({"path": "my/big", "text": text})).starts_with("Wrote"));
        let first = w.run("a1", READ, &json!({"path": "my/big"}));
        assert!(first.contains("read on with offset 65536"), "{}", &first[..120]);
        let rest = w.run("a1", READ, &json!({"path": "my/big", "offset": 65536}));
        assert!(rest.contains("80000 bytes") && !rest.contains("read on"), "{}", &rest[..120]);
        assert!(!rest.contains('\u{fffd}'), "chunks split on whole characters");
    }

    #[test]
    fn limits_refuse_a_write_and_say_which() {
        let (_d, w) = ws(Some(Limits { agent_bytes: 100, agent_files: 2, total_bytes: 150, total_files: 1000, min_free_bytes: 0 }));
        assert!(w.run("a1", WRITE, &json!({"path": "my/a", "text": "x".repeat(60)})).starts_with("Wrote"));
        let over = w.run("a1", WRITE, &json!({"path": "my/b", "text": "x".repeat(60)}));
        assert!(over.contains("your folder would pass"), "{over}");
        assert!(w.run("a1", WRITE, &json!({"path": "my/b", "text": "x"})).starts_with("Wrote"));
        let files = w.run("a1", WRITE, &json!({"path": "my/c", "text": "x"}));
        assert!(files.contains("its limit"), "{files}");
        // rewriting a file in place does not count it twice
        assert!(w.run("a1", WRITE, &json!({"path": "my/a", "text": "y".repeat(60)})).starts_with("Wrote"));
        let total = w.run("a2", WRITE, &json!({"path": "my/z", "text": "x".repeat(100)}));
        assert!(total.contains("the workspace is full"), "{total}");
        let (_d2, full) = ws(Some(Limits { agent_bytes: 1 << 20, agent_files: 100, total_bytes: 1 << 20, total_files: 1000, min_free_bytes: u64::MAX >> 2 }));
        let disk = full.run("a1", WRITE, &json!({"path": "my/a", "text": "x"}));
        assert!(disk.contains("host disk is nearly full"), "{disk}");
        assert!(full.run("a1", WRITE, &json!({"path": "my/a", "text": ""})).contains("host disk is nearly full"), "an empty new file costs an inode: refused too");
        // empty files in shared/ count against the whole workspace's entries
        let (_d3, w3) = ws(Some(Limits { agent_bytes: 1 << 20, agent_files: 100, total_bytes: 1 << 20, total_files: 5, min_free_bytes: 0 }));
        let mut refused = None;
        for i in 0..10 {
            let out = w3.run("a1", WRITE, &json!({"path": format!("shared/e{i}"), "text": ""}));
            if out.starts_with("Error:") { refused = Some((i, out)); break; }
        }
        let (i, out) = refused.expect("the flood is stopped");
        assert!(i <= 5 && out.contains("files and folders, its limit"), "{i}: {out}");
        // a folder already over its byte limit may still shrink a file
        let (_d4, w4) = ws(Some(Limits { agent_bytes: 50, agent_files: 100, total_bytes: 1 << 20, total_files: 1000, min_free_bytes: 0 }));
        std::fs::create_dir_all(w4.agent_dir("a1")).unwrap();
        std::fs::write(w4.agent_dir("a1").join("big"), "x".repeat(80)).unwrap();
        assert!(w4.run("a1", WRITE, &json!({"path": "my/big", "text": "small"})).starts_with("Wrote"));
    }

    #[test]
    fn temporary_names_are_refused() {
        let (_d, w) = ws(None);
        assert!(w.run("a1", WRITE, &json!({"path": "my/x.ffpart", "text": "y"})).contains(".ffpart"));
        assert!(w.run("a1", WRITE, &json!({"path": "my/x.ffpart/z", "text": "y"})).contains(".ffpart"));
        let multi = "é".repeat(5000); // 10,000 bytes: the snapshot cut lands mid-character unless it backs up
        assert!(w.run("a1", WRITE, &json!({"path": "my/MEMORY.md", "text": format!("a{multi}")})).starts_with("Wrote"));
        let m = w.memory("a1").unwrap();
        assert!(!m.contains('\u{fffd}') && m.contains("more bytes"), "{}", &m[m.len() - 80..]);
    }

    #[test]
    fn a_goldfish_uses_its_elephants_folder() {
        let d = tempfile::tempdir().unwrap();
        let s = Store::open(d.path(), false).unwrap();
        let gf = crate::store::ThreadMeta { goldfish_of: Some(crate::store::GoldfishOf { thread: "agent-1".into(), call: "c".into(), provider_call_id: None }), ..Default::default() };
        s.new_thread("agent-1.gf-x-1", &gf).unwrap();
        s.new_thread("agent-1", &Default::default()).unwrap();
        assert_eq!(Workspace::agent_of(&s, "agent-1.gf-x-1"), "agent-1");
        assert_eq!(Workspace::agent_of(&s, "agent-1"), "agent-1");
        assert_eq!(Workspace::agent_of(&s, "nobody"), "nobody");
    }
}
