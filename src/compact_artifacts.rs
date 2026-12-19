//! Compaction artifact storage: transcript-only extraction (text + inline images) with lifecycle and size limits.
//!
//! During `refocus`, the model may emit lines of the form:
//!   ARTIFACT <slug> <start>..<end> | review: <when to review>
//! FreeFitty extracts ONLY messages in `history[start..=end]` (strictly clamped to the compacted range
//! `from..keep_from`), writes text + decoded inline images into `<workspace>/threads/<agent>/compaction-artifacts/`,
//! rewrites the directive in the summary to the saved workspace path, and enforces TTL, generation, file-count,
//! and byte-budget limits.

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
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct ArtifactIndex {
    artifacts: Vec<ArtifactRecord>,
}

struct Directive {
    slug: String,
    start: u64,
    end: u64,
    review: String,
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

fn parse_directive(line: &str) -> Option<Directive> {
    let rest = line.trim().strip_prefix("ARTIFACT ")?.trim();
    let (head, review) = match rest.split_once('|') {
        Some((h, r)) => (h.trim(), r.trim().strip_prefix("review:").unwrap_or(r).trim().to_string()),
        None => (rest, "when revisiting this topic".to_string()),
    };
    let mut parts = head.split_whitespace();
    let slug = sanitize_slug(parts.next()?)?;
    let range_str = parts.next()?.trim_start_matches('#');
    let (start, end) = if let Some((a, b)) = range_str.split_once("..") {
        let a = a.trim_start_matches('#').parse::<u64>().ok()?;
        let b = b.trim_start_matches('#').trim_start_matches('=').parse::<u64>().ok()?;
        (a, b)
    } else {
        let a = range_str.parse::<u64>().ok()?;
        (a, a)
    };
    if start > end {
        return None;
    }
    Some(Directive { slug, start, end, review })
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

fn extract_message_text_and_images(msg: &Value) -> (String, Vec<String>) {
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

/// Process any `ARTIFACT ...` directives in `summary`, extracting transcript-only content (text + images)
/// from `history[from..keep_from]` into the agent's workspace, enforcing lifecycle & byte limits.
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
    if !cfg.compact_artifacts {
        return summary.to_string();
    }
    let Some(ws_root) = cfg.workspace_dir.as_deref() else {
        return summary.to_string();
    };
    if agent.is_empty() || agent.contains('/') || agent.contains("..") {
        return summary.to_string();
    }
    let dir = artifacts_dir(ws_root, agent);
    let agent_dir = ws_root.join("threads").join(agent);
    let _ = std::fs::create_dir_all(&dir);

    let mut idx = load_index(&dir);
    let ttl_ms = cfg.compact_artifact_ttl_days.saturating_mul(86_400_000);
    let mut created_this_cut = 0usize;
    let mut out_lines = Vec::new();

    for line in summary.lines() {
        let Some(d) = parse_directive(line) else {
            out_lines.push(line.to_string());
            continue;
        };
        if created_this_cut >= cfg.compact_artifact_max_per_cut {
            out_lines.push(format!("- [artifact '{}' skipped: max {} artifacts per compaction]", d.slug, cfg.compact_artifact_max_per_cut));
            continue;
        }
        if d.start < from || d.end >= keep_from || (d.end as usize) >= history.len() {
            out_lines.push(format!(
                "- [artifact '{}' rejected: range #{}..#{} outside compacted transcript #{}..#{}]",
                d.slug, d.start, d.end, from, keep_from.saturating_sub(1)
            ));
            continue;
        }
        let id = format!("g{compaction_gen}-{}", d.slug);
        let md_rel = format!("my/{DIR_NAME}/{id}.md");
        let md_path = dir.join(format!("{id}.md"));

        let mut body = format!(
            "# Compaction Artifact: {}\n- Generation: {}\n- Transcript range: #{}..#{}\n- Review when: {}\n\n",
            d.slug, compaction_gen, d.start, d.end, d.review
        );
        let mut saved_imgs: Vec<String> = Vec::new();
        let mut img_bytes_total: u64 = 0;

        for msg_idx in d.start..=d.end {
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
            idx.artifacts.push(ArtifactRecord {
                id,
                path: md_rel.clone(),
                images: saved_imgs.clone(),
                gen: compaction_gen,
                created_ms: now_ms,
                expires_ms: if ttl_ms > 0 { now_ms.saturating_add(ttl_ms) } else { 0 },
                from_msg: d.start,
                to_msg: d.end,
                bytes: total_bytes,
                review: d.review.clone(),
            });
            created_this_cut += 1;
            out_lines.push(format!(
                "- Artifact `{md_rel}` (msgs #{}..#{}, {} B, {} image(s)) — review: {}",
                d.start, d.end, total_bytes, saved_imgs.len(), d.review
            ));
        } else {
            out_lines.push(format!("- [artifact '{}' failed to write]", d.slug));
        }
    }

    prune_index(&agent_dir, &mut idx, cfg, compaction_gen, now_ms);
    save_index(&dir, &idx);
    out_lines.join("\n")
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
        // 1x1 transparent PNG in base64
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
}
