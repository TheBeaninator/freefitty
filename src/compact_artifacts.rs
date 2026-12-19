//! Compaction artifact storage and refocus plan processing: transcript-only extraction (text + inline images),
//! verbatim `KEEP` spans, sub-message `SLICE` artifacts, code-built artifact tables, and lifecycle/size limits.
//!
//! During `refocus`, the model may emit directive lines before its notes:
//!   KEEP <start>..<end> | <why>
//!   ARTIFACT <slug> <start>..<end> | review: <when to review>
//!   SLICE <slug> <m>:<sel>[,<m>:<sel>...] | review: <when to review>   (sel: L<a-b>, C<a-b>, R)
//!   DROP <start>..<end> | <why>
//!
//! FreeFitty validates every directive against the compacted range `from..keep_from`, enforces tool-pair
//! closure and token/byte/count budgets, copies exact transcript bytes (never model-retyped text), and
//! appends a code-built Artifacts table and Plan notes for any rejected or adjusted lines.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::config::Config;

const DIR_NAME: &str = "compaction-artifacts";
const INDEX_FILE: &str = "index.json";
const MAX_SINGLE_IMAGE_BYTES: usize = 4 * 1024 * 1024;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArtifactRecord {
    pub id: String,
    pub path: String,
    pub images: Vec<String>,
    pub gen: u64,
    pub created_ms: u64,
    pub expires_ms: u64,
    pub from_msg: u64,
    pub to_msg: u64,
    pub bytes: u64,
    pub review: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sel: Option<String>,
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct ArtifactIndex {
    artifacts: Vec<ArtifactRecord>,
}

/// Output of processing a refocus answer's directives.
#[derive(Debug, Clone)]
pub struct PlanResult {
    /// Cleaned notes followed by any code-built Artifacts table and Plan notes.
    pub summary: String,
    /// Disjoint `(start, end)` inclusive history ranges kept verbatim, ordered by `(survived DESC, start ASC)`.
    pub kept: Vec<(u64, u64)>,
    /// Parallel survival count for each span in `kept` (1 = newly kept, 2+ = re-kept across refocuses).
    pub kept_survived: Vec<u32>,
    /// Estimated tokens in `kept` spans.
    pub kept_tokens: u64,
    /// Number of ARTIFACT/SLICE files saved in this cut.
    pub artifacts_saved: usize,
    /// Number of rejected/skipped/adjusted directive notes.
    pub rejected_count: usize,
}

#[derive(Debug, Clone)]
enum Selector {
    /// 1-based inclusive line range.
    Lines(usize, usize),
    /// 0-based char range `[start, end)`.
    Chars(usize, usize),
    /// Tool result text without call metadata.
    ResultText,
}

#[derive(Debug, Clone)]
struct SliceItem {
    msg: u64,
    sel: Selector,
    raw: String,
}

#[derive(Debug, Clone)]
enum PlanDirective {
    Keep { start: u64, end: u64 },
    Drop { start: u64, end: u64 },
    Artifact { slug: String, start: u64, end: u64, review: String },
    Slice { slug: String, items: Vec<SliceItem>, review: String },
    Malformed { raw: String, reason: String },
}

fn sanitize_slug(raw: &str) -> Option<String> {
    let s: String = raw
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c.to_ascii_lowercase() } else { '-' })
        .collect();
    let trimmed = s.trim_matches('-');
    if trimmed.is_empty() {
        return None;
    }
    Some(trimmed.chars().take(48).collect())
}

fn parse_range(s: &str) -> Option<(u64, u64)> {
    let r = s.trim().trim_start_matches('#');
    let (start, end) = if let Some((a, b)) = r.split_once("..") {
        let a = a.trim_start_matches('#').parse::<u64>().ok()?;
        let b = b.trim_start_matches('#').trim_start_matches('=').parse::<u64>().ok()?;
        (a, b)
    } else {
        let a = r.parse::<u64>().ok()?;
        (a, a)
    };
    if start > end {
        return None;
    }
    Some((start, end))
}

fn parse_selector(s: &str) -> Option<Selector> {
    let s = s.trim();
    if s == "R" {
        return Some(Selector::ResultText);
    }
    if let Some(rest) = s.strip_prefix('L') {
        let (a, b) = if let Some((x, y)) = rest.split_once('-') {
            (x.parse::<usize>().ok()?, y.parse::<usize>().ok()?)
        } else {
            let x = rest.parse::<usize>().ok()?;
            (x, x)
        };
        if a == 0 || a > b {
            return None;
        }
        return Some(Selector::Lines(a, b));
    }
    if let Some(rest) = s.strip_prefix('C') {
        let (x, y) = rest.split_once('-')?;
        let a = x.parse::<usize>().ok()?;
        let b = y.parse::<usize>().ok()?;
        if a >= b {
            return None;
        }
        return Some(Selector::Chars(a, b));
    }
    None
}

fn looks_like_range_directive(rest: &str) -> bool {
    let tok = rest.split_once('|').map(|(h, _)| h).unwrap_or(rest).trim().split_whitespace().next().unwrap_or("");
    let starts_num = tok.starts_with('#') || tok.as_bytes().first().is_some_and(|b| b.is_ascii_digit());
    starts_num || rest.contains('|')
}

fn parse_directive(line: &str) -> Option<PlanDirective> {
    let trimmed = line.trim();
    if let Some(rest) = trimmed.strip_prefix("KEEP ") {
        if !looks_like_range_directive(rest) {
            return None;
        }
        let head = rest.split_once('|').map(|(h, _)| h).unwrap_or(rest).trim();
        let tok = head.split_whitespace().next().unwrap_or("");
        return match parse_range(tok) {
            Some((start, end)) => Some(PlanDirective::Keep { start, end }),
            None => Some(PlanDirective::Malformed {
                raw: trimmed.to_string(),
                reason: "invalid KEEP range".to_string(),
            }),
        };
    }
    if let Some(rest) = trimmed.strip_prefix("DROP ") {
        if !looks_like_range_directive(rest) {
            return None;
        }
        let head = rest.split_once('|').map(|(h, _)| h).unwrap_or(rest).trim();
        let tok = head.split_whitespace().next().unwrap_or("");
        return match parse_range(tok) {
            Some((start, end)) => Some(PlanDirective::Drop { start, end }),
            None => Some(PlanDirective::Malformed {
                raw: trimmed.to_string(),
                reason: "invalid DROP range".to_string(),
            }),
        };
    }
    if let Some(rest) = trimmed.strip_prefix("ARTIFACT ") {
        let rest = rest.trim();
        let (head, review) = match rest.split_once('|') {
            Some((h, r)) => (h.trim(), r.trim().strip_prefix("review:").unwrap_or(r).trim().to_string()),
            None => (rest, "when revisiting this topic".to_string()),
        };
        let mut parts = head.split_whitespace();
        let Some(slug) = parts.next().and_then(sanitize_slug) else {
            return Some(PlanDirective::Malformed { raw: trimmed.to_string(), reason: "invalid ARTIFACT slug".to_string() });
        };
        let Some((start, end)) = parts.next().and_then(parse_range) else {
            return Some(PlanDirective::Malformed { raw: trimmed.to_string(), reason: "invalid ARTIFACT range".to_string() });
        };
        return Some(PlanDirective::Artifact { slug, start, end, review });
    }
    if let Some(rest) = trimmed.strip_prefix("SLICE ") {
        let rest = rest.trim();
        let (head, review) = match rest.split_once('|') {
            Some((h, r)) => (h.trim(), r.trim().strip_prefix("review:").unwrap_or(r).trim().to_string()),
            None => (rest, "when revisiting this topic".to_string()),
        };
        let mut parts = head.split_whitespace();
        let Some(slug) = parts.next().and_then(sanitize_slug) else {
            return Some(PlanDirective::Malformed { raw: trimmed.to_string(), reason: "invalid SLICE slug".to_string() });
        };
        let Some(spec) = parts.next() else {
            return Some(PlanDirective::Malformed { raw: trimmed.to_string(), reason: "missing SLICE selector".to_string() });
        };
        let mut items = Vec::new();
        for tok in spec.split(',') {
            let Some((m_str, sel_str)) = tok.split_once(':') else {
                return Some(PlanDirective::Malformed { raw: trimmed.to_string(), reason: format!("bad SLICE selector '{tok}'") });
            };
            let Some(msg) = m_str.trim().trim_start_matches('#').parse::<u64>().ok() else {
                return Some(PlanDirective::Malformed { raw: trimmed.to_string(), reason: format!("bad SLICE message '{m_str}'") });
            };
            let Some(sel) = parse_selector(sel_str) else {
                return Some(PlanDirective::Malformed { raw: trimmed.to_string(), reason: format!("unsupported SLICE selector '{sel_str}'") });
            };
            items.push(SliceItem { msg, sel, raw: tok.trim().to_string() });
        }
        if items.is_empty() {
            return Some(PlanDirective::Malformed { raw: trimmed.to_string(), reason: "empty SLICE selector".to_string() });
        }
        return Some(PlanDirective::Slice { slug, items, review });
    }
    None
}

fn decode_b64(input: &str) -> Option<Vec<u8>> {
    fn val(b: u8) -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    }
    let clean: Vec<u8> = input.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    if clean.len() % 4 != 0 {
        return None;
    }
    let mut out = Vec::with_capacity(clean.len() * 3 / 4);
    for chunk in clean.chunks_exact(4) {
        let a = val(chunk[0])?;
        let b = val(chunk[1])?;
        out.push((a << 2) | (b >> 4));
        if chunk[2] != b'=' {
            let c = val(chunk[2])?;
            out.push((b << 4) | (c >> 2));
            if chunk[3] != b'=' {
                let d = val(chunk[3])?;
                out.push((c << 6) | d);
            }
        }
    }
    Some(out)
}

fn parse_data_image(url: &str) -> Option<(&'static str, Vec<u8>)> {
    let rest = url.strip_prefix("data:image/")?;
    let (meta, b64) = rest.split_once(";base64,")?;
    let ext = match meta.to_ascii_lowercase().as_str() {
        "png" => "png",
        "jpeg" | "jpg" => "jpg",
        "webp" => "webp",
        "gif" => "gif",
        _ => return None,
    };
    if b64.len() > MAX_SINGLE_IMAGE_BYTES * 4 / 3 + 16 {
        return None;
    }
    let bytes = decode_b64(b64)?;
    if bytes.is_empty() || bytes.len() > MAX_SINGLE_IMAGE_BYTES {
        return None;
    }
    Some((ext, bytes))
}

fn extract_plain_content(msg: &Value) -> (String, Vec<String>) {
    let mut text = String::new();
    let mut images = Vec::new();
    match msg.get("content") {
        Some(Value::String(s)) => text.push_str(s),
        Some(Value::Array(arr)) => {
            for part in arr {
                match part.get("type").and_then(Value::as_str) {
                    Some("text") => {
                        if let Some(t) = part.get("text").and_then(Value::as_str) {
                            if !text.is_empty() {
                                text.push('\n');
                            }
                            text.push_str(t);
                        }
                    }
                    Some("image_url") => {
                        if let Some(u) = part.pointer("/image_url/url").and_then(Value::as_str) {
                            if u.starts_with("data:image/") {
                                images.push(u.to_string());
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        _ => {}
    }
    (text, images)
}

fn extract_message_text_and_images(msg: &Value) -> (String, Vec<String>) {
    let (mut text, images) = extract_plain_content(msg);
    if let Some(tcs) = msg.get("tool_calls").and_then(Value::as_array) {
        for tc in tcs {
            let name = tc.pointer("/function/name").and_then(Value::as_str).unwrap_or("tool");
            let args = tc.pointer("/function/arguments").and_then(Value::as_str).unwrap_or("");
            if !text.is_empty() {
                text.push('\n');
            }
            text.push_str(&format!("[tool_call {name}: {args}]"));
        }
    }
    (text, images)
}

fn apply_selector(msg: &Value, sel: &Selector) -> String {
    match sel {
        Selector::ResultText => extract_plain_content(msg).0,
        Selector::Lines(a, b) => {
            let (txt, _) = extract_message_text_and_images(msg);
            txt.lines()
                .enumerate()
                .filter_map(|(i, line)| {
                    let ln = i + 1;
                    (ln >= *a && ln <= *b).then_some(line)
                })
                .collect::<Vec<_>>()
                .join("\n")
        }
        Selector::Chars(a, b) => {
            let (txt, _) = extract_message_text_and_images(msg);
            txt.chars().skip(*a).take(b.saturating_sub(*a)).collect()
        }
    }
}

fn artifacts_dir(workspace_root: &Path, agent: &str) -> PathBuf {
    workspace_root.join("threads").join(agent).join(DIR_NAME)
}

fn load_index(dir: &Path) -> ArtifactIndex {
    std::fs::read_to_string(dir.join(INDEX_FILE))
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default()
}

fn save_index(dir: &Path, idx: &ArtifactIndex) {
    if let Ok(s) = serde_json::to_string_pretty(idx) {
        let _ = std::fs::write(dir.join(INDEX_FILE), s);
    }
}

fn remove_record_files(agent_dir: &Path, rec: &ArtifactRecord) {
    fn strip(rel: &str) -> &str { rel.strip_prefix("my/").unwrap_or(rel) }
    let _ = std::fs::remove_file(agent_dir.join(strip(&rec.path)));
    for img in &rec.images {
        let _ = std::fs::remove_file(agent_dir.join(strip(img)));
    }
}

fn prune_index(agent_dir: &Path, idx: &mut ArtifactIndex, cfg: &Config, current_gen: u64, now_ms: u64) {
    let keep_gens = cfg.compact_artifact_keep_gens as u64;
    let min_gen = current_gen.saturating_sub(keep_gens.saturating_sub(1));
    let mut kept = Vec::with_capacity(idx.artifacts.len());
    for rec in idx.artifacts.drain(..) {
        let expired = rec.expires_ms > 0 && now_ms > rec.expires_ms;
        let too_old_gen = keep_gens > 0 && rec.gen < min_gen;
        if expired || too_old_gen {
            remove_record_files(agent_dir, &rec);
        } else {
            kept.push(rec);
        }
    }
    kept.sort_by_key(|r| r.created_ms);
    let max_files = cfg.compact_artifact_max_files;
    let max_bytes = cfg.compact_artifact_max_total_mib << 20;
    while kept.len() > max_files || kept.iter().map(|r| r.bytes).sum::<u64>() > max_bytes {
        if kept.is_empty() {
            break;
        }
        let oldest = kept.remove(0);
        remove_record_files(agent_dir, &oldest);
    }
    idx.artifacts = kept;
}

/// Map each `tool_call_id` to its emitting assistant index and its result message indices.
fn tool_call_index(history: &[Value]) -> (HashMap<String, u64>, HashMap<String, Vec<u64>>) {
    let mut call_at: HashMap<String, u64> = HashMap::new();
    let mut results_of: HashMap<String, Vec<u64>> = HashMap::new();
    for (i, msg) in history.iter().enumerate() {
        let idx = i as u64;
        if let Some(tcs) = msg.get("tool_calls").and_then(Value::as_array) {
            for tc in tcs {
                if let Some(id) = tc.get("id").and_then(Value::as_str) {
                    call_at.insert(id.to_string(), idx);
                }
            }
        }
        if msg.get("role").and_then(Value::as_str) == Some("tool") {
            if let Some(id) = msg.get("tool_call_id").and_then(Value::as_str) {
                results_of.entry(id.to_string()).or_default().push(idx);
            }
        }
    }
    (call_at, results_of)
}

fn in_prev_kept(idx: u64, prev_kept: &[(u64, u64)]) -> bool {
    prev_kept.iter().any(|&(a, b)| idx >= a && idx <= b)
}

fn keep_range_valid(start: u64, end: u64, from: u64, keep_from: u64, history_len: usize, prev_kept: &[(u64, u64)]) -> bool {
    if (end as usize) >= history_len {
        return false;
    }
    if start >= from && end < keep_from {
        return true;
    }
    // Allow re-keeping a range that was kept in the previous refocus (so stable anchors survive across refocuses)
    prev_kept.iter().any(|&(a, b)| start >= a && end <= b)
}

/// Validate and close tool call/result pairs for a `KEEP start..=end` range.
/// Extends `end` forward to include results of any included assistant call; rejects lone tool results,
/// pending calls, or calls whose results lie outside the selectable range.
fn close_keep_range(
    start: u64,
    mut end: u64,
    from: u64,
    keep_from: u64,
    history: &[Value],
    call_at: &HashMap<String, u64>,
    results_of: &HashMap<String, Vec<u64>>,
    pending_ids: &HashSet<&str>,
    prev_kept: &[(u64, u64)],
) -> Result<(u64, bool), String> {
    let orig_end = end;
    let mut cursor = start;
    while cursor <= end {
        let msg = &history[cursor as usize];
        if msg.get("role").and_then(Value::as_str) == Some("tool") {
            let cid = msg.get("tool_call_id").and_then(Value::as_str).unwrap_or("");
            match call_at.get(cid) {
                Some(&c_idx) if c_idx >= start && c_idx <= end => {}
                _ => {
                    return Err(format!(
                        "KEEP #{start}..#{orig_end} rejected: tool result #{cursor} without its assistant call"
                    ));
                }
            }
        }
        if let Some(tcs) = msg.get("tool_calls").and_then(Value::as_array) {
            for tc in tcs {
                if let Some(cid) = tc.get("id").and_then(Value::as_str) {
                    if pending_ids.contains(cid) {
                        return Err(format!(
                            "KEEP #{start}..#{orig_end} rejected: message #{cursor} contains pending tool call '{cid}' (handled by bridge)"
                        ));
                    }
                    if let Some(res_idxs) = results_of.get(cid) {
                        for &r_idx in res_idxs {
                            let valid_r = (r_idx >= from && r_idx < keep_from) || in_prev_kept(r_idx, prev_kept);
                            if !valid_r || (r_idx as usize) >= history.len() {
                                return Err(format!(
                                    "KEEP #{start}..#{orig_end} rejected: tool call in #{cursor} has result #{r_idx} outside compacted range"
                                ));
                            }
                            if r_idx > end {
                                end = r_idx;
                            }
                        }
                    }
                }
            }
        }
        cursor += 1;
    }
    Ok((end, end != orig_end))
}

fn msg_tokens(msg: &Value) -> u64 {
    crate::window::weigh(msg).max(1)
}

/// Coalesce kept indices into contiguous spans with uniform survival count, then sort by
/// `(survived DESC, start ASC)` so the most-frequently-kept anchors stay locked at the front of the prefix.
fn coalesce_and_rank_spans(indices: &BTreeSet<u64>, prev_survival: &HashMap<u64, u32>) -> (Vec<(u64, u64)>, Vec<u32>) {
    let mut ranked: Vec<(u64, u64, u32)> = Vec::new();
    for &i in indices {
        let surv = prev_survival.get(&i).map(|s| s.saturating_add(1)).unwrap_or(1);
        if let Some(last) = ranked.last_mut() {
            if i == last.1 + 1 && last.2 == surv {
                last.1 = i;
                continue;
            }
        }
        ranked.push((i, i, surv));
    }
    ranked.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
    let spans = ranked.iter().map(|&(a, b, _)| (a, b)).collect();
    let survs = ranked.iter().map(|&(_, _, s)| s).collect();
    (spans, survs)
}

fn unique_slug(used: &mut HashSet<String>, base: &str) -> String {
    if used.insert(base.to_string()) {
        return base.to_string();
    }
    let mut k = 2usize;
    loop {
        let cand = format!("{base}-{k}");
        if used.insert(cand.clone()) {
            return cand;
        }
        k += 1;
    }
}

/// Strip directive lines (outside fenced code blocks) so callers can measure pure notes length.
pub fn strip_directive_lines(summary: &str) -> String {
    let mut in_fence = false;
    let mut out = Vec::new();
    for line in summary.lines() {
        let t = line.trim_start();
        if t.starts_with("```") || t.starts_with("~~~") {
            in_fence = !in_fence;
            out.push(line);
            continue;
        }
        if !in_fence && parse_directive(line).is_some() {
            continue;
        }
        out.push(line);
    }
    out.join("\n")
}

fn format_expires(expires_ms: u64, now_ms: u64) -> String {
    if expires_ms == 0 {
        return "never".to_string();
    }
    let rem_ms = expires_ms.saturating_sub(now_ms);
    let days = (rem_ms + 86_399_999) / 86_400_000;
    format!("{days}d")
}

/// Process all refocus plan directives (`KEEP`, `ARTIFACT`, `SLICE`, `DROP`) in `summary`.
pub fn process_refocus_plan(
    cfg: &Config,
    agent: &str,
    compaction_gen: u64,
    from: u64,
    keep_from: u64,
    history: &[Value],
    summary: &str,
    now_ms: u64,
    keep_tokens_override: Option<u64>,
    pending_call_ids: &[String],
    prev_kept: &[(u64, u64)],
    prev_survived: &[u32],
) -> PlanResult {
    let mut directives: Vec<PlanDirective> = Vec::new();
    let mut note_lines: Vec<String> = Vec::new();
    let mut plan_notes: Vec<String> = Vec::new();
    let max_dir = cfg.compact_max_directives;
    let mut in_fence = false;

    for line in summary.lines() {
        let t = line.trim_start();
        if t.starts_with("```") || t.starts_with("~~~") {
            in_fence = !in_fence;
            note_lines.push(line.to_string());
            continue;
        }
        if !in_fence {
            if let Some(d) = parse_directive(line) {
                if directives.len() >= max_dir {
                    plan_notes.push(format!("directive skipped (limit {} per refocus): {}", max_dir, line.trim()));
                } else {
                    directives.push(d);
                }
                continue;
            }
        }
        note_lines.push(line.to_string());
    }

    if directives.is_empty() && plan_notes.is_empty() {
        return PlanResult { summary: summary.to_string(), kept: Vec::new(), kept_survived: Vec::new(), kept_tokens: 0, artifacts_saved: 0, rejected_count: 0 };
    }

    let notes_text = note_lines.join("\n").trim().to_string();
    let notes_est = (notes_text.len() as u64) / 4;
    let mut keep_budget = match keep_tokens_override {
        Some(v) => v,
        None if cfg.compact_keep_tokens > 0 => cfg.compact_keep_tokens,
        None if cfg.compact_at_tokens > 0 => cfg.compact_at_tokens / 4,
        None => 8192,
    };
    if cfg.compact_at_tokens > 0 {
        let tail_start = (keep_from as usize).min(history.len());
        let tail_est: u64 = history[tail_start..].iter().map(msg_tokens).sum();
        let net_cap = (cfg.compact_at_tokens / 2).saturating_sub(notes_est).saturating_sub(tail_est);
        keep_budget = keep_budget.min(net_cap);
    }

    let (call_at, results_of) = tool_call_index(history);
    let pending_set: HashSet<&str> = pending_call_ids.iter().map(String::as_str).collect();
    let mut prev_survival: HashMap<u64, u32> = HashMap::new();
    for (idx_s, &(a, b)) in prev_kept.iter().enumerate() {
        let s = prev_survived.get(idx_s).copied().unwrap_or(1);
        for i in a..=b {
            prev_survival.insert(i, s);
        }
    }
    let mut kept_set: BTreeSet<u64> = BTreeSet::new();
    let mut kept_tokens: u64 = 0;

    // Pass 1: process KEEP, DROP, and Malformed (KEEP wins over ARTIFACT/SLICE on overlap).
    let mut artifact_directives: Vec<PlanDirective> = Vec::new();
    for d in directives {
        match d {
            PlanDirective::Malformed { raw, reason } => {
                plan_notes.push(format!("malformed directive ({reason}): {raw}"));
            }
            PlanDirective::Drop { start, end } => {
                if start < from || end >= keep_from || (end as usize) >= history.len() {
                    plan_notes.push(format!(
                        "DROP #{start}..#{end} ignored: outside compacted transcript #{from}..#{}",
                        keep_from.saturating_sub(1)
                    ));
                }
            }
            PlanDirective::Keep { start, end } => {
                if !keep_range_valid(start, end, from, keep_from, history.len(), prev_kept) {
                    plan_notes.push(format!(
                        "KEEP #{start}..#{end} rejected: outside compacted transcript #{from}..#{}",
                        keep_from.saturating_sub(1)
                    ));
                    continue;
                }
                let (closed_end, extended) = match close_keep_range(start, end, from, keep_from, history, &call_at, &results_of, &pending_set, prev_kept) {
                    Ok(v) => v,
                    Err(e) => {
                        plan_notes.push(e);
                        continue;
                    }
                };
                let added_tokens: u64 = (start..=closed_end)
                    .filter(|i| !kept_set.contains(i))
                    .map(|i| msg_tokens(&history[i as usize]))
                    .sum();
                if kept_tokens + added_tokens > keep_budget {
                    plan_notes.push(format!(
                        "KEEP #{start}..#{closed_end} rejected: exceeds keep token budget ({} + {} > {} tok)",
                        kept_tokens, added_tokens, keep_budget
                    ));
                    continue;
                }
                for i in start..=closed_end {
                    kept_set.insert(i);
                }
                kept_tokens += added_tokens;
                if extended {
                    plan_notes.push(format!(
                        "KEEP #{start}..#{end} extended to #{start}..#{closed_end} to include tool results"
                    ));
                }
            }
            other @ (PlanDirective::Artifact { .. } | PlanDirective::Slice { .. }) => {
                artifact_directives.push(other);
            }
        }
    }

    // Pass 2: process ARTIFACT and SLICE into workspace files.
    let mut table_rows: Vec<(String, String, String, u64, String, String)> = Vec::new();
    let ws_ok = cfg.compact_artifacts
        && cfg.workspace_dir.is_some()
        && !agent.is_empty()
        && !agent.contains('/')
        && !agent.contains("..");

    if !artifact_directives.is_empty() && !ws_ok {
        for d in artifact_directives {
            let name = match d {
                PlanDirective::Artifact { slug, .. } => format!("ARTIFACT '{slug}'"),
                PlanDirective::Slice { slug, .. } => format!("SLICE '{slug}'"),
                _ => "artifact".to_string(),
            };
            plan_notes.push(format!("{name} rejected: workspace unavailable or compact_artifacts disabled"));
        }
    } else if !artifact_directives.is_empty() {
        let ws_root = cfg.workspace_dir.as_deref().unwrap();
        let dir = artifacts_dir(ws_root, agent);
        let agent_dir = ws_root.join("threads").join(agent);
        let _ = std::fs::create_dir_all(&dir);

        let mut idx = load_index(&dir);
        let ttl_ms = cfg.compact_artifact_ttl_days.saturating_mul(86_400_000);
        let mut created_this_cut = 0usize;
        let mut used_slugs: HashSet<String> = HashSet::new();

        for d in artifact_directives {
            match d {
                PlanDirective::Artifact { slug, start, end, review } => {
                    if created_this_cut >= cfg.compact_artifact_max_per_cut {
                        plan_notes.push(format!(
                            "artifact '{slug}' skipped: max {} artifacts per compaction",
                            cfg.compact_artifact_max_per_cut
                        ));
                        continue;
                    }
                    if start < from || end >= keep_from || (end as usize) >= history.len() {
                        plan_notes.push(format!(
                            "artifact '{slug}' rejected: range #{start}..#{end} outside compacted transcript #{from}..#{}",
                            keep_from.saturating_sub(1)
                        ));
                        continue;
                    }
                    let indices: Vec<u64> = (start..=end).filter(|i| !kept_set.contains(i)).collect();
                    if indices.is_empty() {
                        plan_notes.push(format!("artifact '{slug}' skipped: msgs #{start}..#{end} already kept verbatim"));
                        continue;
                    }
                    let uniq_slug = unique_slug(&mut used_slugs, &slug);
                    let id = format!("g{compaction_gen}-{uniq_slug}");
                    let md_rel = format!("my/{DIR_NAME}/{id}.md");
                    let md_path = dir.join(format!("{id}.md"));

                    let mut body = format!(
                        "# Compaction Artifact: {slug}\n- Generation: {compaction_gen}\n- Transcript range: #{start}..#{end}\n- Review when: {review}\n\n"
                    );
                    let mut saved_imgs: Vec<String> = Vec::new();
                    let mut img_bytes_total: u64 = 0;

                    for msg_idx in indices {
                        let msg = &history[msg_idx as usize];
                        let role = msg.get("role").and_then(Value::as_str).unwrap_or("unknown");
                        let (txt, imgs) = extract_message_text_and_images(msg);
                        body.push_str(&format!("## Message #{msg_idx} ({role})\n"));
                        if !txt.is_empty() {
                            body.push_str(&txt);
                            body.push_str("\n\n");
                        }
                        for img_url in imgs {
                            if saved_imgs.len() >= cfg.compact_artifact_max_images {
                                body.push_str("[additional transcript image omitted: per-artifact image cap]\n\n");
                                break;
                            }
                            if let Some((ext, raw)) = parse_data_image(&img_url) {
                                let k = saved_imgs.len() + 1;
                                let img_file = format!("{id}-img{k}.{ext}");
                                let img_rel = format!("my/{DIR_NAME}/{img_file}");
                                if std::fs::write(dir.join(&img_file), &raw).is_ok() {
                                    img_bytes_total += raw.len() as u64;
                                    saved_imgs.push(img_rel.clone());
                                    body.push_str(&format!("![transcript image {k}]({img_rel})\n\n"));
                                }
                            }
                        }
                        if body.len() >= cfg.compact_artifact_max_bytes {
                            body.truncate(cfg.compact_artifact_max_bytes);
                            while !body.is_char_boundary(body.len()) {
                                body.pop();
                            }
                            body.push_str("\n\n[truncated at compact_artifact_max_bytes]\n");
                            break;
                        }
                    }

                    if std::fs::write(&md_path, &body).is_ok() {
                        let total_bytes = body.len() as u64 + img_bytes_total;
                        let expires_ms = if ttl_ms > 0 { now_ms.saturating_add(ttl_ms) } else { 0 };
                        idx.artifacts.push(ArtifactRecord {
                            id,
                            path: md_rel.clone(),
                            images: saved_imgs.clone(),
                            gen: compaction_gen,
                            created_ms: now_ms,
                            expires_ms,
                            from_msg: start,
                            to_msg: end,
                            bytes: total_bytes,
                            review: review.clone(),
                            sel: None,
                        });
                        created_this_cut += 1;
                        let msgs_col = if saved_imgs.is_empty() {
                            format!("#{start}..#{end}")
                        } else {
                            format!("#{start}..#{end} ({} image(s))", saved_imgs.len())
                        };
                        table_rows.push((
                            slug,
                            md_rel,
                            msgs_col,
                            total_bytes,
                            format_expires(expires_ms, now_ms),
                            review,
                        ));
                    } else {
                        plan_notes.push(format!("artifact '{slug}' failed to write"));
                    }
                }
                PlanDirective::Slice { slug, items, review } => {
                    if created_this_cut >= cfg.compact_artifact_max_per_cut {
                        plan_notes.push(format!(
                            "slice '{slug}' skipped: max {} artifacts per compaction",
                            cfg.compact_artifact_max_per_cut
                        ));
                        continue;
                    }
                    let mut valid_items = Vec::new();
                    for item in items {
                        if item.msg < from || item.msg >= keep_from || (item.msg as usize) >= history.len() {
                            plan_notes.push(format!(
                                "slice '{slug}' item '{}' rejected: msg #{} outside compacted transcript #{from}..#{}",
                                item.raw, item.msg, keep_from.saturating_sub(1)
                            ));
                        } else if kept_set.contains(&item.msg) {
                            plan_notes.push(format!(
                                "slice '{slug}' item '{}' skipped: msg #{} already kept verbatim",
                                item.raw, item.msg
                            ));
                        } else {
                            valid_items.push(item);
                        }
                    }
                    if valid_items.is_empty() {
                        continue;
                    }
                    let uniq_slug = unique_slug(&mut used_slugs, &slug);
                    let id = format!("g{compaction_gen}-{uniq_slug}");
                    let md_rel = format!("my/{DIR_NAME}/{id}.md");
                    let md_path = dir.join(format!("{id}.md"));
                    let sel_summary = valid_items.iter().map(|i| i.raw.as_str()).collect::<Vec<_>>().join(",");
                    let min_m = valid_items.iter().map(|i| i.msg).min().unwrap();
                    let max_m = valid_items.iter().map(|i| i.msg).max().unwrap();

                    let mut body = format!(
                        "# Compaction Slice: {slug}\n- Generation: {compaction_gen}\n- Selectors: {sel_summary}\n- Review when: {review}\n\n"
                    );
                    for item in &valid_items {
                        let msg = &history[item.msg as usize];
                        let role = msg.get("role").and_then(Value::as_str).unwrap_or("unknown");
                        let sliced = apply_selector(msg, &item.sel);
                        body.push_str(&format!("## Slice {} ({role})\n", item.raw));
                        if !sliced.is_empty() {
                            body.push_str(&sliced);
                            body.push_str("\n\n");
                        }
                        if body.len() >= cfg.compact_artifact_max_bytes {
                            body.truncate(cfg.compact_artifact_max_bytes);
                            while !body.is_char_boundary(body.len()) {
                                body.pop();
                            }
                            body.push_str("\n\n[truncated at compact_artifact_max_bytes]\n");
                            break;
                        }
                    }

                    if std::fs::write(&md_path, &body).is_ok() {
                        let total_bytes = body.len() as u64;
                        let expires_ms = if ttl_ms > 0 { now_ms.saturating_add(ttl_ms) } else { 0 };
                        idx.artifacts.push(ArtifactRecord {
                            id,
                            path: md_rel.clone(),
                            images: Vec::new(),
                            gen: compaction_gen,
                            created_ms: now_ms,
                            expires_ms,
                            from_msg: min_m,
                            to_msg: max_m,
                            bytes: total_bytes,
                            review: review.clone(),
                            sel: Some(sel_summary.clone()),
                        });
                        created_this_cut += 1;
                        table_rows.push((
                            slug,
                            md_rel,
                            sel_summary,
                            total_bytes,
                            format_expires(expires_ms, now_ms),
                            review,
                        ));
                    } else {
                        plan_notes.push(format!("slice '{slug}' failed to write"));
                    }
                }
                _ => {}
            }
        }

        prune_index(&agent_dir, &mut idx, cfg, compaction_gen, now_ms);
        save_index(&dir, &idx);
    }

    let artifacts_saved = table_rows.len();
    let rejected_count = plan_notes.len();
    let mut out = notes_text;
    if !table_rows.is_empty() {
        if !out.is_empty() {
            out.push_str("\n\n");
        }
        out.push_str("### Artifacts\n| slug | path | msgs | bytes | expires | review |\n| --- | --- | --- | --- | --- | --- |\n");
        for (slug, path, msgs, bytes, expires, review) in table_rows {
            let safe_rev = review.replace('|', "/");
            out.push_str(&format!("| {slug} | `{path}` | {msgs} | {bytes} B | {expires} | {safe_rev} |\n"));
        }
        out = out.trim_end().to_string();
    }
    if !plan_notes.is_empty() {
        if !out.is_empty() {
            out.push_str("\n\n");
        }
        out.push_str("### Plan notes\n");
        for n in plan_notes {
            out.push_str(&format!("- {n}\n"));
        }
        out = out.trim_end().to_string();
    }

    let (kept, kept_survived) = coalesce_and_rank_spans(&kept_set, &prev_survival);
    PlanResult { summary: out, kept, kept_survived, kept_tokens, artifacts_saved, rejected_count }
}

/// Backwards-compatible wrapper returning only the rewritten summary text.
pub fn process_compaction_artifacts(
    cfg: &Config,
    agent: &str,
    compaction_gen: u64,
    from: u64,
    keep_from: u64,
    history: &[Value],
    summary: &str,
    now_ms: u64,
) -> String {
    process_refocus_plan(cfg, agent, compaction_gen, from, keep_from, history, summary, now_ms, None, &[], &[], &[]).summary
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn extracts_transcript_text_and_images_and_rejects_out_of_range() {
        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = Config::default();
        cfg.workspace_dir = Some(tmp.path().to_path_buf());
        cfg.compact_artifacts = true;
        let png_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII=";
        let history = vec![
            json!({"role": "user", "content": "msg zero"}),
            json!({"role": "assistant", "content": "important table: 42.5 tok/s"}),
            json!({"role": "user", "content": [
                {"type": "text", "text": "screenshot attached"},
                {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{png_b64}")}}
            ]}),
            json!({"role": "user", "content": "kept tail message"}),
        ];
        let summary = "Notes here.\nARTIFACT bench-shot 1..2 | review: before reporting results\nARTIFACT bad-range 2..3 | review: never";
        let out = process_compaction_artifacts(&cfg, "agent-test", 1, 0, 3, &history, summary, 1_000_000);
        assert!(out.contains("my/compaction-artifacts/g1-bench-shot.md"), "{out}");
        assert!(out.contains("1 image(s)"), "{out}");
        assert!(out.contains("outside compacted transcript"), "{out}");
        assert!(out.contains("### Artifacts"), "{out}");
        assert!(out.contains("### Plan notes"), "{out}");

        let md = std::fs::read_to_string(tmp.path().join("threads/agent-test/compaction-artifacts/g1-bench-shot.md")).unwrap();
        assert!(md.contains("important table: 42.5 tok/s"));
        assert!(md.contains("my/compaction-artifacts/g1-bench-shot-img1.png"));
        let img = std::fs::read(tmp.path().join("threads/agent-test/compaction-artifacts/g1-bench-shot-img1.png")).unwrap();
        assert_eq!(&img[0..4], b"\x89PNG");
    }

    #[test]
    fn prunes_expired_and_old_generation_artifacts() {
        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = Config::default();
        cfg.workspace_dir = Some(tmp.path().to_path_buf());
        cfg.compact_artifacts = true;
        cfg.compact_artifact_keep_gens = 2;
        let history = vec![
            json!({"role": "user", "content": "old"}),
            json!({"role": "user", "content": "mid"}),
            json!({"role": "user", "content": "new"}),
        ];
        process_compaction_artifacts(&cfg, "agent-p", 1, 0, 1, &history, "ARTIFACT a1 0..0 | review: r1", 1000);
        process_compaction_artifacts(&cfg, "agent-p", 2, 1, 2, &history, "ARTIFACT a2 1..1 | review: r2", 2000);
        process_compaction_artifacts(&cfg, "agent-p", 3, 2, 3, &history, "ARTIFACT a3 2..2 | review: r3", 3000);

        let dir = tmp.path().join("threads/agent-p/compaction-artifacts");
        assert!(!dir.join("g1-a1.md").exists(), "gen 1 should be pruned when keep_gens=2 and gen=3");
        assert!(dir.join("g2-a2.md").exists());
        assert!(dir.join("g3-a3.md").exists());
    }

    #[test]
    fn slice_selectors_and_tool_pair_closure_and_budgets() {
        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = Config::default();
        cfg.workspace_dir = Some(tmp.path().to_path_buf());
        cfg.compact_artifacts = true;
        let history = vec![
            json!({"role": "user", "content": "line1\nline2\nline3\nline4"}),
            json!({"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read", "arguments": "{}"}}]}),
            json!({"role": "tool", "tool_call_id": "c1", "content": "RESULT_BODY_0123456789"}),
            json!({"role": "assistant", "content": "done"}),
            json!({"role": "user", "content": "tail"}),
        ];
        // KEEP 1..1 should extend to 1..2 (tool pair closure); KEEP 2..2 alone should be rejected
        let summary = "KEEP 1..1 | need call\nKEEP 2..2 | lone result\nSLICE snip 0:L2-3,0:C0-5 | review: check lines\nDROP 3..3 | done\nNotes.";
        let res = process_refocus_plan(&cfg, "agent-s", 1, 0, 4, &history, summary, 1000, None, &[], &[], &[]);
        assert_eq!(res.kept, vec![(1, 2)], "KEEP 1..1 extended to include tool result 2");
        assert_eq!(res.kept_survived, vec![1]);
        assert!(res.summary.contains("extended to #1..#2"), "{}", res.summary);
        assert!(res.summary.contains("tool result #2 without its assistant call"), "{}", res.summary);
        let md = std::fs::read_to_string(tmp.path().join("threads/agent-s/compaction-artifacts/g1-snip.md")).unwrap();
        assert!(md.contains("line2\nline3"), "{md}");
        assert!(md.contains("line1"), "{md}");
        assert!(!md.contains("line4"), "{md}");

        // Pending call in KEEP must be rejected; DROP TABLE prose and fenced code blocks must stay in notes; Some(0) disables KEEP
        let prose = "KEEP 1..1 | pending call\nDROP TABLE users;\n```sql\nKEEP 0..0 | inside fence\n```\nFinal note.";
        let res2 = process_refocus_plan(&cfg, "agent-s", 2, 0, 4, &history, prose, 2000, None, &["c1".to_string()], &[], &[]);
        assert!(res2.kept.is_empty(), "pending call KEEP rejected: {:?}", res2.kept);
        assert!(res2.summary.contains("pending tool call 'c1'"), "{}", res2.summary);
        assert!(res2.summary.contains("DROP TABLE users;"), "prose preserved: {}", res2.summary);
        assert!(res2.summary.contains("KEEP 0..0 | inside fence"), "fenced block preserved: {}", res2.summary);

        let res3 = process_refocus_plan(&cfg, "agent-s", 3, 0, 4, &history, "KEEP 0..0 | disabled\nNotes.", 3000, Some(0), &[], &[], &[]);
        assert!(res3.kept.is_empty(), "Some(0) disables KEEP");
    }
}
