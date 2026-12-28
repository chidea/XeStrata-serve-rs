// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//! `serve/cache_telemetry.py`: the prefix-cache miss inspector behind
//! `/metrics`' `cache_inspector` (`CacheInspector.snapshot()` :131-139).
//! `classify_cache_outcome` (:38-68) reads a finished request's `reused` count
//! against its prompt ids and the previous request's ids.

use serde_json::{json, Map, Value};
use std::sync::{LazyLock, Mutex};

/// `CACHE_STATUSES` (:10).
pub const CACHE_STATUSES: [&str; 3] = ["hit", "partial", "miss"];
/// `CACHE_MISS_REASONS` (:11-19).
pub const CACHE_MISS_REASONS: [&str; 7] = [
    "none",
    "disabled",
    "empty",
    "image_mismatch",
    "prompt_shorter_than_cached",
    "evicted_or_reset",
    "token_mismatch",
];
/// `EXPOSE_CACHE_HEADERS` (:19-24): the cache headers `/v1/capabilities` advertises.
pub const EXPOSE_CACHE_HEADERS: [&str; 4] = [
    "X-Xe-Cache-Status",
    "X-Xe-Cache-Matched",
    "X-Xe-Cache-Miss-Pos",
    "X-Xe-Cache-Miss-Reason",
];

/// `common_prefix_len` (:26-33): the leading equal ids of both lists.
pub fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// `classify_cache_outcome` (:38-68): status, matched tokens, miss position and
/// reason.  `prompt_cache_enabled` stays `true` (the port has no `--prompt-cache`
/// off switch) and the image keys are always empty (no vision path), so
/// `disabled` and `image_mismatch` never fire here; `prev_ids` is `None` only
/// before the first finished request.
pub fn classify_cache_outcome(
    prompt_ids: &[u32],
    reused: i64,
    prev_ids: Option<&[u32]>,
) -> Map<String, Value> {
    let total = prompt_ids.len() as i64;
    let matched = reused.max(0).min(total);
    let full_target = (total - 1).max(0);
    if matched > 0 && matched >= full_target {
        return json!({"status": "hit", "matched": matched, "miss_pos": matched, "miss_reason": "none"})
            .as_object().unwrap().clone();
    }
    let status = if matched > 0 { "partial" } else { "miss" };
    let prev = match prev_ids {
        None => return json!({"status": status, "matched": matched, "miss_pos": matched, "miss_reason": "empty"})
            .as_object().unwrap().clone(),
        Some(p) => p,
    };
    let common = common_prefix_len(prompt_ids, prev) as i64;
    if common == total && total <= prev.len() as i64 {
        return json!({"status": status, "matched": matched, "miss_pos": matched, "miss_reason": "prompt_shorter_than_cached"})
            .as_object().unwrap().clone();
    }
    if common > matched && common >= 16 {
        return json!({"status": status, "matched": matched, "miss_pos": matched, "miss_reason": "evicted_or_reset"})
            .as_object().unwrap().clone();
    }
    json!({"status": status, "matched": matched, "miss_pos": matched, "miss_reason": "token_mismatch"})
        .as_object().unwrap().clone()
}

/// `CacheInspector` (:115-139): the counters plus the last recorded event.
#[derive(Default)]
struct Inspector {
    status: [i64; 3],
    reasons: [i64; 7],
    last: Option<Map<String, Value>>,
}

/// `self.cache_inspector` (server.py:6478) and `self.engine`'s previous
/// request's ids (`prev_ids` at `server.py:9940`'s call site).
static INSPECTOR: LazyLock<Mutex<Inspector>> = LazyLock::new(|| Mutex::new(Inspector::default()));
static PREV_IDS: LazyLock<Mutex<Vec<u32>>> = LazyLock::new(|| Mutex::new(Vec::new()));

/// `CacheInspector.record(info)` (:124-130) and the `prev_ids` hand-off for the
/// next request; one lock keeps the pair atomic across concurrent requests.
pub fn record_outcome(prompt_ids: &[u32], reused: i64) {
    let mut prev = PREV_IDS.lock().unwrap_or_else(|e| e.into_inner());
    let info = classify_cache_outcome(prompt_ids, reused, Some(&prev));
    *prev = prompt_ids.to_vec();
    let mut ins = INSPECTOR.lock().unwrap_or_else(|e| e.into_inner());
    let status = info.get("status").and_then(Value::as_str).unwrap_or("miss");
    let reason = info
        .get("miss_reason")
        .and_then(Value::as_str)
        .unwrap_or("token_mismatch");
    if let Some(i) = CACHE_STATUSES.iter().position(|s| *s == status) {
        ins.status[i] += 1;
    }
    if let Some(i) = CACHE_MISS_REASONS.iter().position(|s| *s == reason) {
        ins.reasons[i] += 1;
    }
    ins.last = Some(info);
}

/// `CacheInspector.snapshot()` (:131-139): the status and miss-reason counters
/// and the last classified outcome.
pub fn snapshot() -> Value {
    let ins = INSPECTOR.lock().unwrap_or_else(|e| e.into_inner());
    let mut status = serde_json::Map::new();
    for (k, v) in CACHE_STATUSES.iter().zip(&ins.status) {
        status.insert((*k).to_string(), json!(*v));
    }
    let mut reasons = serde_json::Map::new();
    for (k, v) in CACHE_MISS_REASONS.iter().zip(&ins.reasons) {
        reasons.insert((*k).to_string(), json!(*v));
    }
    json!({
        "status": status,
        "miss_reasons": reasons,
        "last": ins.last.clone().map(Value::Object).unwrap_or(Value::Null),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ids(n: usize, start: u32) -> Vec<u32> {
        (0..n).map(|i| start + i as u32).collect()
    }

    /// `INSPECTOR`/`PREV_IDS` are process-global, so `record_outcome` calls in one
    /// test may interleave with another's; the recording tests hold this lock.
    static RECORD_LOCK: LazyLock<Mutex<()>> = LazyLock::new(|| Mutex::new(()));

    #[test]
    fn classify_hit_partial_and_miss() {
        // `matched >= total - 1` with `matched > 0` (:46-48): the whole prompt read.
        let hit = classify_cache_outcome(&ids(10, 0), 9, Some(&ids(10, 0)));
        assert_eq!(hit["status"], "hit");
        assert_eq!(hit["miss_reason"], "none");
        // a shared head that diverges before `total` (so NOT the shorter-prompt
        // gate :61-63) and below `common >= 16` (:64-66): the token stream differs.
        let mut prev = ids(10, 0);
        prev[4] = 999;
        let partial = classify_cache_outcome(&ids(10, 0), 4, Some(&prev));
        assert_eq!(partial["status"], "partial");
        assert_eq!(partial["miss_reason"], "token_mismatch");
        let miss = classify_cache_outcome(&ids(10, 0), 0, Some(&prev));
        assert_eq!(miss["status"], "miss");
        assert_eq!(miss["miss_reason"], "token_mismatch");
    }

    #[test]
    fn classify_reasons_match_the_python_gates() {
        // `prev_ids is None` (:55-57): nothing cached yet.
        let empty = classify_cache_outcome(&ids(10, 0), 0, None);
        assert_eq!(empty["miss_reason"], "empty");
        // `common == total and total <= len(prev_ids)` (:61-63).
        let shorter = classify_cache_outcome(&ids(5, 0), 2, Some(&ids(8, 0)));
        assert_eq!(shorter["miss_reason"], "prompt_shorter_than_cached");
        // `common > matched and common >= 16` (:64-66): the cache dropped a shared head.
        let mut prev = ids(20, 0);
        prev[16] = 999;
        let evicted = classify_cache_outcome(&ids(20, 0), 3, Some(&prev));
        assert_eq!(evicted["miss_reason"], "evicted_or_reset");
        // `matched == 0 and total == 1` keeps `full_target == 0` (:44-47): not a hit;
        // the identical single-id prompt is the previous one (`common == total <=
        // len(prev)` :61-63): the shorter-prompt reason.
        let one = classify_cache_outcome(&[7], 0, Some(&[7]));
        assert_eq!(one["status"], "miss");
        assert_eq!(one["miss_reason"], "prompt_shorter_than_cached");
    }

    #[test]
    fn snapshot_counts_and_last() {
        let _guard = RECORD_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // The counters are process-global (`self.cache_inspector`), so the test
        // asserts the delta of one pair of records, not the absolute value.  The
        // hit gate (:46-48) runs before the `prev_ids is None` gate (:55-57), so
        // the first request can hit.  The second is LONGER than the cached prompt
        // (common 10 < total 12, matched 4): `token_mismatch`.
        let before = snapshot();
        record_outcome(&ids(10, 100), 9); // hit (none)
        record_outcome(&ids(12, 100), 4); // partial, token_mismatch
        let snap = snapshot();
        assert_eq!(
            snap["status"]["partial"].as_i64().unwrap()
                - before["status"]["partial"].as_i64().unwrap(),
            1
        );
        assert_eq!(
            snap["status"]["hit"].as_i64().unwrap() - before["status"]["hit"].as_i64().unwrap(),
            1
        );
        assert_eq!(
            snap["miss_reasons"]["none"].as_i64().unwrap()
                - before["miss_reasons"]["none"].as_i64().unwrap(),
            1
        );
        assert_eq!(
            snap["miss_reasons"]["token_mismatch"].as_i64().unwrap()
                - before["miss_reasons"]["token_mismatch"].as_i64().unwrap(),
            1
        );
        assert_eq!(snap["last"]["status"], "partial");
        assert_eq!(snap["last"]["matched"], 4);
    }
}
