//! Parking: a thread that will be quiet a while has its node's cached state copied to this host's disk, and
//! the state goes back into whichever node runs its next turn.
//!
//! A node's prompt cache spills to its own disk, but that tier is small: a worker's drive is shared with
//! weights, and the cache caps its writes an hour, so under memory pressure a sleeper's state is dropped and its
//! next turn reads the whole prompt again (the pod, 2026-11-07: 12 of 621 resumes on node C came from disk).
//! FreeFitty knows which threads sleep and for how long, so it saves them itself: `POST /cache/export` on the
//! thread's node into `<park_dir>/<thread>.kv`, and `POST /cache/import` of that file on the node the next turn
//! runs on, which may be any node. A thread is parked at once when it sleeps at least `park_after_s` or waits
//! for an event with nothing else out, and after `park_after_s` when a tool call is out or its turn ended
//! with nothing pending and nothing new has come in. A short sleep is never parked: the node still has it.
//! The file is written beside its final name and renamed, so a restore never reads half of one; a turn that
//! runs removes it, since the node's cache is newer from then on.

use std::path::{Path, PathBuf};

pub struct Parking {
    dir: PathBuf,
    max_bytes: u64,
}

impl Parking {
    pub fn new(dir: PathBuf, max_gib: u64) -> std::io::Result<Parking> {
        std::fs::create_dir_all(&dir)?;
        let p = Parking { dir, max_bytes: max_gib.saturating_mul(1 << 30) };
        // a write cut short by a stop leaves its temporary file
        if let Ok(rd) = std::fs::read_dir(&p.dir) {
            for e in rd.flatten() {
                if e.file_name().to_string_lossy().ends_with(".part") { let _ = std::fs::remove_file(e.path()); }
            }
        }
        p.prune(|_, _| false);
        Ok(p)
    }

    /// Where a thread's state is parked (thread ids are `[A-Za-z0-9._-]`, so the name is safe).
    pub fn path(&self, thread: &str) -> PathBuf {
        self.dir.join(format!("{thread}.kv"))
    }

    pub fn has(&self, thread: &str) -> Option<PathBuf> {
        let p = self.path(thread);
        p.is_file().then_some(p)
    }

    pub fn forget(&self, thread: &str) {
        let p = self.path(thread);
        let _ = std::fs::remove_file(&p);
        let _ = std::fs::remove_file(tokens_path(&p));
    }

    /// Bytes parked now.
    pub fn bytes(&self) -> u64 {
        self.files().iter().map(|f| f.1).sum()
    }

    /// Parked states that can never be restored go (see `prune_dir`), then the least recently used until the
    /// rest fit under `park_max_gib`.
    pub fn prune(&self, superseded: impl Fn(&Path, std::time::SystemTime) -> bool) -> Pruned {
        prune_dir(&self.dir, self.max_bytes, &[], "parked state", superseded)
    }

    fn files(&self) -> Vec<(PathBuf, u64, std::time::SystemTime)> {
        kv_files(&self.dir).into_iter().map(|f| (f.path, f.len, f.used)).collect()
    }
}

pub struct KvFile {
    pub path: PathBuf,
    pub len: u64,
    /// When it was written or last marked used by `touch`: the time that says what it was made under.
    pub written: std::time::SystemTime,
    /// The later of that and its last read (a relatime mount records a read within a day).
    pub used: std::time::SystemTime,
}

/// The `.kv` files in a directory.
pub fn kv_files(dir: &Path) -> Vec<KvFile> {
    let Ok(rd) = std::fs::read_dir(dir) else { return vec![] };
    rd.flatten()
        .filter(|e| e.file_name().to_string_lossy().ends_with(".kv"))
        .filter_map(|e| {
            let m = e.metadata().ok()?;
            let written = m.modified().ok()?;
            Some(KvFile { path: e.path(), len: m.len(), written, used: written.max(m.accessed().unwrap_or(written)) })
        })
        .collect()
}

#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct Pruned {
    pub kept: usize,
    pub kept_bytes: u64,
    pub superseded_bytes: u64,
    pub over_cap_bytes: u64,
}

/// A directory of saved states kept within bounds. First every `.kv` file `superseded(path, written)` names goes:
/// state that can never be imported again (its expert has a newer version, or it was made under a system prompt or
/// tool set no longer in use). Age alone never removes one. Then, only if the rest are over `max_bytes`, the least
/// recently used go until they fit. `keep` are never removed (a file being written).
pub fn prune_dir(dir: &Path, max_bytes: u64, keep: &[PathBuf], what: &str, superseded: impl Fn(&Path, std::time::SystemTime) -> bool) -> Pruned {
    let mut out = Pruned::default();
    let mut rest = Vec::new();
    for f in kv_files(dir).into_iter().filter(|f| !keep.contains(&f.path)) {
        if superseded(&f.path, f.written) && std::fs::remove_file(&f.path).is_ok() {
            let _ = std::fs::remove_file(tokens_path(&f.path));
            tracing::info!("{what} {} dropped: superseded", f.path.display());
            out.superseded_bytes += f.len;
        } else {
            rest.push(f);
        }
    }
    rest.sort_by_key(|f| f.used);
    let mut total: u64 = rest.iter().map(|f| f.len).sum();
    for f in rest {
        if total > max_bytes && std::fs::remove_file(&f.path).is_ok() {
            let _ = std::fs::remove_file(tokens_path(&f.path));
            tracing::warn!("{what} {} dropped: the directory is over {} GiB and it was used least recently", f.path.display(), max_bytes >> 30);
            total -= f.len;
            out.over_cap_bytes += f.len;
        } else {
            out.kept += 1;
            out.kept_bytes += f.len;
        }
    }
    out
}

/// Mark a saved state as used now: written under what is current, and recently needed.
pub fn touch(path: &Path) {
    if let Ok(f) = std::fs::File::options().write(true).open(path) {
        let _ = f.set_modified(std::time::SystemTime::now());
    }
}

/// How many tokens a saved state file covers.
///
/// Understands:
/// - `SFCX` v1 (`strixflerp` `dsv41-flash.strixfold-tp4` `cache_wire.zig`: 84-byte header + 32-byte MAC +
///   `4 * ids_n` token ids + `slot_bytes` + `blocks * block_bytes`, with `positions` at bytes 24..28),
/// - `STRXPCCH` (one entry, or a base then its delta: `n` at byte 16, state size at 24, state offset at 32),
/// - Any opaque engine format via its `<path>.tokens` sidecar written from `X-Cache-Tokens` at export time.
pub fn tokens_in(path: &Path) -> Option<u64> {
    use std::io::{Read, Seek, SeekFrom};
    if let Ok(mut f) = std::fs::File::open(path) {
        if let Ok(meta) = f.metadata() {
            let len = meta.len();
            if len >= 84 {
                let mut h = [0u8; 84];
                if f.read_exact(&mut h).is_ok() && &h[..4] == b"SFCX" {
                    let u32le = |a: usize| u32::from_le_bytes(h[a..a + 4].try_into().unwrap());
                    let u64le = |a: usize| u64::from_le_bytes(h[a..a + 8].try_into().unwrap());
                    let version = u32le(4);
                    let positions = u32le(24);
                    let ids_n = u32le(28);
                    let blocks = u32le(32);
                    let slot_bytes = u64le(68);
                    let block_bytes = u64le(76);
                    let expected = 84u64
                        .checked_add(32)
                        .and_then(|v| v.checked_add(u64::from(ids_n).checked_mul(4)?))
                        .and_then(|v| v.checked_add(slot_bytes))
                        .and_then(|v| v.checked_add(u64::from(blocks).checked_mul(block_bytes)?));
                    if version == 1 && expected == Some(len) && positions > 0 {
                        return Some(u64::from(positions));
                    }
                    return None;
                }
            }
            if len >= 40 && f.seek(SeekFrom::Start(0)).is_ok() {
                let (mut off, mut n) = (0u64, None);
                let mut ok = true;
                while off + 40 <= len {
                    let mut h = [0u8; 40];
                    if f.seek(SeekFrom::Start(off)).is_err() || f.read_exact(&mut h).is_err() || &h[..8] != b"STRXPCCH" {
                        ok = false;
                        break;
                    }
                    let u = |a: usize| u64::from_le_bytes(h[a..a + 8].try_into().unwrap());
                    n = Some(u(16));
                    let step = match u(32).checked_add(u(24)) {
                        Some(s) if s > 0 => s,
                        _ => { ok = false; break; }
                    };
                    off = match off.checked_add(step) {
                        Some(next) => next,
                        None => { ok = false; break; }
                    };
                }
                if ok && n.is_some() {
                    return n;
                }
            }
        }
    }
    std::fs::read_to_string(tokens_path(path))
        .ok()?
        .trim()
        .parse::<u64>()
        .ok()
        .filter(|&n| n > 0)
}

/// The sidecar file holding the `X-Cache-Tokens` count for an opaque saved state file.
pub fn tokens_path(path: &Path) -> PathBuf {
    let mut s = path.as_os_str().to_owned();
    s.push(".tokens");
    PathBuf::from(s)
}

/// The temporary name a parked file is written under.
pub fn part_path(path: &Path) -> PathBuf {
    let mut s = path.as_os_str().to_owned();
    s.push(".part");
    PathBuf::from(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_oldest_files_go_first_and_parts_are_cleared() {
        let d = tempfile::tempdir().unwrap();
        std::fs::write(d.path().join("old.kv"), vec![0u8; 1 << 20]).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20));
        std::fs::write(d.path().join("new.kv"), vec![0u8; 1 << 20]).unwrap();
        std::fs::write(d.path().join("cut.kv.part"), b"x").unwrap();
        let mut p = Parking::new(d.path().to_owned(), 1).unwrap();
        assert!(!d.path().join("cut.kv.part").exists());
        assert_eq!(p.bytes(), 2 << 20);
        p.max_bytes = 1 << 20;
        p.prune(|_, _| false);
        assert!(p.has("new").is_some() && p.has("old").is_none());
        p.forget("new");
        assert_eq!(p.bytes(), 0);
    }

    #[test]
    fn superseded_states_go_first_and_age_alone_removes_nothing() {
        let d = tempfile::tempdir().unwrap();
        let year_ago = std::time::SystemTime::now() - std::time::Duration::from_secs(365 * 86_400);
        for n in ["old-current", "superseded", "writing", "recent"] {
            let p = d.path().join(format!("{n}.kv"));
            std::fs::write(&p, vec![0u8; 1 << 10]).unwrap();
            if n != "recent" {
                let t = std::fs::FileTimes::new().set_accessed(year_ago).set_modified(year_ago);
                std::fs::File::options().write(true).open(&p).unwrap().set_times(t).unwrap();
            }
        }
        let keep = [d.path().join("writing.kv")];
        let gone = |p: &Path, _| p.ends_with("superseded.kv") || p.ends_with("writing.kv");
        let r = prune_dir(d.path(), u64::MAX, &keep, "state", gone);
        assert_eq!((r.kept, r.superseded_bytes, r.over_cap_bytes), (2, 1 << 10, 0));
        assert!(d.path().join("old-current.kv").exists() && d.path().join("writing.kv").exists());
        // over the cap, the least recently used goes; touching one makes it the most recent
        touch(&d.path().join("old-current.kv"));
        let r = prune_dir(d.path(), 1 << 10, &keep, "state", |_, _| false);
        assert_eq!((r.kept, r.over_cap_bytes), (1, 1 << 10));
        assert!(!d.path().join("recent.kv").exists() && d.path().join("old-current.kv").exists());
    }

    #[test]
    fn tokens_in_reads_sfcx_strxpcch_and_sidecar() {
        let d = tempfile::tempdir().unwrap();

        // SFCX v1 (strixflerp dsv41-flash.strixfold-tp4 cache_wire.zig)
        let (positions, ids_n, blocks, slot_bytes, block_bytes) = (4096u32, 16u32, 2u32, 64u64, 128u64);
        let total = 84 + 32 + (ids_n as usize) * 4 + (slot_bytes as usize) + (blocks as usize) * (block_bytes as usize);
        let mut sfcx = vec![0u8; total];
        sfcx[0..4].copy_from_slice(b"SFCX");
        sfcx[4..8].copy_from_slice(&1u32.to_le_bytes());
        sfcx[24..28].copy_from_slice(&positions.to_le_bytes());
        sfcx[28..32].copy_from_slice(&ids_n.to_le_bytes());
        sfcx[32..36].copy_from_slice(&blocks.to_le_bytes());
        sfcx[68..76].copy_from_slice(&slot_bytes.to_le_bytes());
        sfcx[76..84].copy_from_slice(&block_bytes.to_le_bytes());
        let p_sfcx = d.path().join("a.kv");
        std::fs::write(&p_sfcx, &sfcx).unwrap();
        assert_eq!(tokens_in(&p_sfcx), Some(4096));
        // truncated SFCX is rejected
        let p_bad = d.path().join("bad.kv");
        std::fs::write(&p_bad, &sfcx[..total - 1]).unwrap();
        assert_eq!(tokens_in(&p_bad), None);

        // STRXPCCH
        let mut strx = vec![0u8; 4096 + 64];
        strx[0..8].copy_from_slice(b"STRXPCCH");
        strx[16..24].copy_from_slice(&1234u64.to_le_bytes());
        strx[24..32].copy_from_slice(&64u64.to_le_bytes());
        strx[32..40].copy_from_slice(&4096u64.to_le_bytes());
        let p_strx = d.path().join("b.kv");
        std::fs::write(&p_strx, &strx).unwrap();
        assert_eq!(tokens_in(&p_strx), Some(1234));

        // Opaque format with .tokens sidecar + prune/forget cleanup
        let p_opaque = d.path().join("c.kv");
        std::fs::write(&p_opaque, b"OPAQUE_STATE_BYTES").unwrap();
        assert_eq!(tokens_in(&p_opaque), None);
        std::fs::write(tokens_path(&p_opaque), "8192\n").unwrap();
        assert_eq!(tokens_in(&p_opaque), Some(8192));
        let p = Parking::new(d.path().to_owned(), 1).unwrap();
        p.forget("c");
        assert!(!p_opaque.exists() && !tokens_path(&p_opaque).exists());
    }
}
