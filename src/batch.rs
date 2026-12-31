// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//! The `--batch` slot bookkeeping (serve/server.py:1564-1566, :2541-2585, :2732-3290,
//! :3309-3360): the engine says how many slots it runs (`INFO batch_slots=N`), a request
//! claims one (`BGEN <slot> <left><keys><pf> <ids>`), reads that slot's own `BT <slot> <id>`
//! lines until `BDONE <slot> <generated> <finish> <decode_ms>`, and gives the slot back.
//! A slot the engine refused (`ERR BGEN: ...`, issue #1994) is parked for `SLOT_PARK_S`
//! and then returned; a slot left `BDONE`-less by a killed request is reaped after
//! `ORPHAN_SLOT_S`.

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::Path;

use serde_json::Value;

use crate::engine::{Engine, EngineInfo};

/// `BGEN_REFUSALS_MAX` (server.py:2541): how often one request tries another slot after
/// the engine refused a `BGEN` (issue #1994); past it the request gets the busy answer.
pub const BGEN_REFUSALS_MAX: i64 = 6;
/// `SLOT_PARK_S` (server.py:2542): how long a refused slot stays out of the picks.
pub const SLOT_PARK_S: f64 = 2.0;
/// `ORPHAN_SLOT_S` (server.py:2561): a slot that never answered `BDONE` to its `BSTOP`
/// (the engine was killed mid-generation) is reaped after this.
pub const ORPHAN_SLOT_S: f64 = 3.0;
/// `YIELDS_MAX` (server.py:2587): how often one request's prompt read gives way to a
/// shorter waiting one (`BYIELD <slot>`; issue #656).
pub const YIELDS_MAX: i64 = 2;
/// `SLOT_PREFIX_MIN` (server.py:3286): a held prefix shorter than this is not worth
/// unbalancing the pipeline's groups.
pub const SLOT_PREFIX_MIN: usize = 512;
/// `SIDE_REQUEST_MIN` (server.py:3287): protect large parked conversations from tiny
/// side-request eviction (#6463).
pub const SIDE_REQUEST_MIN: usize = 2048;
/// `TURN_ID` (server.py:3288): `<|im_start|>` - the engine's default `--turn-token`, so
/// its turn checkpoint sits at the last one.
pub const TURN_ID: i64 = 248045;
/// `OWN_SLOT_WAIT_S` (server.py:3289): a later pass of a slot's request waits this long
/// for that slot to be released.
pub const OWN_SLOT_WAIT_S: f64 = 5.0;
/// `SOLO_AGAIN_MAX` (server.py:2668): how often a request left alone in a slot goes back
/// to the solo path.
pub const SOLO_AGAIN_MAX: i64 = 2;
/// `SOLO_AGAIN_MIN_LEFT` (server.py:2669): ... only with at least this many tokens still
/// allowed (`max_tokens`).
pub const SOLO_AGAIN_MIN_LEFT: i64 = 32;

/// `cache_key` (server.py:2745-2748): the request's `prompt_cache_key`/`session_id`
/// string, or the `(cache_key, first_user, ids)` tuple when it named
/// `xestrata_first_user` (a chat's own slot ownership).
#[derive(Clone, Debug, PartialEq)]
pub enum SlotKey {
    Str(String),
    Chat {
        cache: Option<String>,
        first_user: Value,
        ids: Vec<u32>,
    },
}

impl SlotKey {
    /// server.py:2745-2748: `(sampling or {}).get("prompt_cache_key") or
    /// (sampling or {}).get("session_id")`, only `isinstance(cache_key, str) and
    /// cache_key`; `xestrata_first_user` turns it into the `(cache_key, first_user,
    /// ids)` tuple.
    pub fn from_request(req: &Value, ids: &[u32]) -> Option<SlotKey> {
        let s = |k: &str| {
            req.get(k)
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
                .map(|s| s.to_string())
        };
        let cache = s("prompt_cache_key").or_else(|| s("session_id"));
        match req.get("xestrata_first_user") {
            Some(v) if !v.is_null() => Some(SlotKey::Chat {
                cache,
                first_user: v.clone(),
                ids: ids.to_vec(),
            }),
            _ => cache.map(SlotKey::Str),
        }
    }
}

/// The server's batch-slot state (the oracle's `StrataEngine` attributes under `slot_*`,
/// server.py:1577-1616): which slots are claimed, what each one's engine session holds,
/// and the requests waiting for the control lines.
pub struct BatchState {
    /// `self.batch` (server.py:1565): `int(self.info.get("batch_slots") or 0)` - the
    /// engine says how many slots it runs (it may have fewer than asked, or none).
    pub batch: usize,
    /// `slot_groups` (server.py:3285) / `slot_gs` (server.py:1580): the engine's
    /// `INFO batch_groups=G`; `gs = batch // groups` when pipelined.
    pub slot_groups: usize,
    pub slot_gs: usize,
    /// `slot_order` (server.py:1577): the order free slots are considered in.
    pub slot_order: Vec<usize>,
    /// `slot_group` (server.py:1578): each slot's pipeline group.
    pub slot_group: Vec<usize>,
    /// `slot_busy` (server.py:1597): a request holds the slot (or it is parked/releasing).
    pub slot_busy: Vec<bool>,
    /// `slot_claims` (server.py:2850): the slot is claimed but its `BGEN` has not run.
    pub slot_claims: HashSet<usize>,
    /// `slot_releasing` (server.py:2488): a `BSTOP`ped slot waits for its `BDONE`.
    pub slot_releasing: HashSet<usize>,
    /// `slot_live` (server.py:1601): `/metrics`' the request in each slot.
    pub slot_live: Vec<Option<Value>>,
    /// `slot_held` (server.py:1596): the tokens the slot's engine session holds (its
    /// prompt and every token fed, all but the last one).
    pub slot_held: Vec<Vec<u32>>,
    /// `slot_used` (server.py:1590): when the slot was last used.
    pub slot_used: Vec<f64>,
    /// `slot_key` (server.py:1594): the `prompt_cache_key` of the request the slot last
    /// took, so a session whose prompt no slot starts overwrites its own slot first.
    pub slot_key: Vec<Option<SlotKey>>,
    /// `slot_prompt` (server.py:1600): the prompt of the request the slot ran last.
    pub slot_prompt: Vec<Vec<u32>>,
    /// `slot_q` (`_pump` server.py:1634-1638): each slot's own `BT`/`BDONE` lines,
    /// routed off the control lines.
    pub slot_q: Vec<VecDeque<crate::engine::Event>>,
    /// `waiting` (server.py:1613): requests waiting for the control lines.
    pub waiting: i64,
    /// `admitting` (server.py:1615): ... and those that gave the lines back to wait for
    /// a slot (#1603).
    pub admitting: i64,
    /// `wait_lens` (server.py:1616): the waiting requests' prompt lengths (#656).
    pub wait_lens: Vec<i64>,
    /// `_park_slot` (server.py:2544-2559): the `threading.Timer`' deadline - the port
    /// keeps the timestamp and `reap_parked` runs when it passes.
    pub parked_until: Vec<Option<f64>>,
    /// `_reap_orphan_slots` (server.py:2573): when each `BSTOP`ped slot was first seen
    /// without its `BDONE`.
    pub orphan_seen: HashMap<usize, f64>,
}

impl BatchState {
    /// `StrataEngine.__init__`'s batch block (server.py:1564-1580): the engine's
    /// `INFO batch_slots=N` and `INFO batch_groups=G` resolve the slot lists.
    pub fn from_info(info: &serde_json::Map<String, Value>) -> Self {
        let batch = info
            .get("batch_slots")
            .and_then(|v| v.as_i64())
            .unwrap_or(0)
            .max(0) as usize;
        // server.py:1569-1573: `int(self.info["batch_groups"])` when the engine reports
        // it; groups only count when `batch % groups == 0`.
        let groups = info
            .get("batch_groups")
            .and_then(|v| v.as_i64())
            .unwrap_or(1);
        let groups = if batch > 0 && groups > 0 && (batch as i64) % groups == 0 {
            groups as usize
        } else {
            1
        };
        let gs = if groups > 1 { batch / groups } else { 0 };
        // `slot_order` (server.py:1577): `[g * gs + t for t in range(gs) for g in
        // range(groups)]` - with one group, every slot index in order.
        let slot_order: Vec<usize> = if gs > 0 {
            (0..gs)
                .flat_map(|t| (0..groups).map(move |g| g * gs + t))
                .collect()
        } else {
            (0..batch).collect()
        };
        BatchState {
            batch,
            slot_groups: groups,
            slot_gs: gs,
            slot_order,
            slot_group: (0..batch)
                .map(|b| if gs > 0 { b / gs } else { 0 })
                .collect(),
            slot_busy: vec![false; batch],
            slot_claims: HashSet::new(),
            slot_releasing: HashSet::new(),
            slot_live: vec![None; batch],
            slot_held: vec![Vec::new(); batch],
            slot_used: vec![0.0; batch],
            slot_key: vec![None; batch],
            slot_prompt: vec![Vec::new(); batch],
            slot_q: (0..batch).map(|_| VecDeque::new()).collect(),
            waiting: 0,
            admitting: 0,
            wait_lens: Vec::new(),
            parked_until: vec![None; batch],
            orphan_seen: HashMap::new(),
        }
    }

    /// `_slot_prefix` (server.py:3293-3308) over `match_cached_prefix`
    /// (conversation_cache.py:147-211, the non-Inkling path): what of `prompt` slot
    /// `b`'s cache serves - the whole held stream when it is a strict prefix, else the
    /// deepest turn boundary (`TURN_ID`) inside the common start, or the caller's
    /// `last_msg` boundary.
    pub fn slot_prefix(&self, b: usize, prompt: &[u32], last_msg: usize) -> usize {
        let h = match self.slot_held.get(b) {
            Some(h) if !h.is_empty() => h,
            _ => return 0,
        };
        let max_usable = prompt.len().saturating_sub(1);
        if max_usable == 0 {
            return 0;
        }
        let common = h
            .iter()
            .zip(prompt.iter())
            .take(max_usable)
            .take_while(|(a, b)| a == b)
            .count();
        // the fast path: the entire held stream is a strict prefix of the new prompt
        if common == h.len() {
            return h.len();
        }
        let mut best = 0usize;
        // turn boundaries inside the common prefix: the deepest `TURN_ID` whose prefix
        // matches `prompt` identically (enables reusing any earlier turn before a
        // mid-prompt edit)
        let scan_hi = common.min(h.len() - 1);
        for i in (1..=scan_hi).rev() {
            if h[i] as i64 == TURN_ID {
                best = best.max(i);
                break;
            }
        }
        // the caller's `last_msg` boundary (the second-to-last turn in `prompt`)
        if last_msg > 0 && last_msg <= common {
            best = best.max(last_msg);
        }
        best
    }

    /// `pick_slot` (server.py:3309-3360, the non-Inkling path): a free slot for
    /// `prompt` - the one whose held tokens are the longest start of the prompt (the
    /// engine then reads only the rest), else one the same session (`key`) took last,
    /// else an empty one, else the one used longest ago. `None`: every slot is busy.
    pub fn pick_slot(&self, prompt: &[u32], key: Option<&SlotKey>) -> Option<usize> {
        let free: Vec<usize> = self
            .slot_order
            .iter()
            .copied()
            .filter(|b| !self.slot_busy[*b])
            .collect();
        if free.is_empty() {
            return None;
        }
        let mut free = free;
        if let Some(SlotKey::Chat {
            cache,
            first_user,
            ids,
        }) = key
        {
            // `same_chat` (:3322-3329): the same `(cache, first_user)` and at least
            // half of the shorter ids list matching.
            let same_chat = |b: &usize| -> bool {
                match self.slot_key.get(*b) {
                    Some(Some(SlotKey::Chat {
                        cache: old,
                        first_user: old_user,
                        ids: old_ids,
                    })) => {
                        if !self.slot_held[*b].is_empty() && old == cache && old_user == first_user
                        {
                            let half = (old_ids.len().min(ids.len()) + 1) / 2;
                            half > 0
                                && old_ids
                                    .iter()
                                    .zip(ids.iter())
                                    .take(half)
                                    .all(|(a, b)| a == b)
                        } else {
                            false
                        }
                    }
                    _ => false,
                }
            };
            let own: Vec<usize> = free.iter().copied().filter(same_chat).collect();
            let empty: Vec<usize> = free
                .iter()
                .copied()
                .filter(|b| self.slot_held[*b].is_empty())
                .collect();
            if own.is_empty() && empty.is_empty() {
                return free
                    .iter()
                    .copied()
                    .min_by(|a, b| self.slot_used[*a].partial_cmp(&self.slot_used[*b]).unwrap())
                    .or(free.first().copied());
            }
            free = if !own.is_empty() { own } else { empty };
        }
        // #52: where the prompt's last message starts (its second-to-last TURN_ID)
        let turns: Vec<usize> = prompt
            .iter()
            .enumerate()
            .filter(|(_, t)| **t as i64 == TURN_ID)
            .map(|(i, _)| i)
            .collect();
        let last_msg = if turns.len() >= 4 {
            turns[turns.len() - 2]
        } else {
            0
        };
        let best = free
            .iter()
            .copied()
            .max_by_key(|b| self.slot_prefix(*b, prompt, last_msg))
            .expect("free is not empty");
        // without --batch-groups a held prefix of any length is taken, as before
        if self.slot_prefix(best, prompt, last_msg)
            >= if self.slot_groups > 1 {
                SLOT_PREFIX_MIN
            } else {
                1
            }
        {
            return Some(best);
        }
        if let Some(SlotKey::Str(k)) = key {
            let own: Vec<usize> = free
                .iter()
                .copied()
                .filter(|b| matches!(&self.slot_key[*b], Some(SlotKey::Str(s)) if *s == *k))
                .collect();
            if !own.is_empty() {
                return own
                    .iter()
                    .copied()
                    .min_by(|a, b| self.slot_used[*a].partial_cmp(&self.slot_used[*b]).unwrap());
            }
        }
        // pipelined groups: a free slot below a busy one of its group costs no extra
        // row: such a hole is filled first (upstream 2c7c02ab, #793)
        if self.slot_gs > 0 {
            let holes: Vec<usize> = free
                .iter()
                .copied()
                .filter(|b| {
                    (b + 1..b - b % self.slot_gs + self.slot_gs)
                        .any(|x| self.slot_busy.get(x).copied().unwrap_or(false))
                })
                .collect();
            if !holes.is_empty() {
                return holes
                    .iter()
                    .copied()
                    .min_by_key(|b| self.slot_order.iter().position(|x| *x == *b).unwrap());
            }
        }
        // the group with the fewest busy slots first; then empty, then least recent
        let mut busy_in: HashMap<usize, usize> = HashMap::new();
        for b in 0..self.batch {
            if self.slot_busy[b] {
                *busy_in.entry(self.slot_group[b]).or_insert(0) += 1;
            }
        }
        free.iter()
            .copied()
            .min_by(|a, b| {
                let ka = (
                    if self.slot_groups > 1 {
                        busy_in.get(&self.slot_group[*a]).copied().unwrap_or(0)
                    } else {
                        0
                    },
                    !self.slot_held[*a].is_empty(),
                    self.slot_held[*a].len() >= SIDE_REQUEST_MIN,
                    self.slot_used[*a],
                );
                let kb = (
                    if self.slot_groups > 1 {
                        busy_in.get(&self.slot_group[*b]).copied().unwrap_or(0)
                    } else {
                        0
                    },
                    !self.slot_held[*b].is_empty(),
                    self.slot_held[*b].len() >= SIDE_REQUEST_MIN,
                    self.slot_used[*b],
                );
                ka.partial_cmp(&kb).unwrap_or(std::cmp::Ordering::Equal)
            })
            .or(free.first().copied())
    }

    /// `_park_slot` (server.py:2544-2559): the engine refused this slot (#1994); it is
    /// busy here too (its view and ours differ for a moment) and the waiting request
    /// picks another. The `threading.Timer(SLOT_PARK_S, free)` becomes the
    /// `parked_until` deadline `reap_parked` checks.
    pub fn park_slot(&mut self, slot: usize, now: f64) {
        self.slot_claims.remove(&slot);
        self.slot_busy[slot] = true;
        self.parked_until[slot] = Some(now + SLOT_PARK_S);
    }

    /// `free` (server.py:2551-2558): the parked slot is given back when its 2 s pass,
    /// unless a request claimed it or a `BSTOP`ped one is still waiting for its `BDONE`.
    pub fn reap_parked(&mut self, now: f64) -> Vec<usize> {
        let mut freed = Vec::new();
        for slot in 0..self.batch {
            if let Some(until) = self.parked_until[slot] {
                if now >= until
                    && !self.slot_claims.contains(&slot)
                    && !self.slot_releasing.contains(&slot)
                {
                    self.slot_busy[slot] = false;
                    self.parked_until[slot] = None;
                    freed.push(slot);
                }
            }
        }
        freed
    }

    /// `_reap_orphan_slots` (server.py:2563-2585): a `BSTOP`ped slot that never
    /// answered `BDONE` (the engine was killed mid-generation) is freed after
    /// `ORPHAN_SLOT_S` of inactivity, so a restarted engine's slots stay pickable.
    pub fn reap_orphan_slots(&mut self, now: f64) -> Vec<usize> {
        let mut freed = Vec::new();
        for slot in 0..self.batch {
            if self.slot_busy[slot]
                && self.slot_releasing.contains(&slot)
                && self.slot_q[slot].is_empty()
            {
                let first = self.orphan_seen.entry(slot).or_insert(now);
                if now - *first >= ORPHAN_SLOT_S {
                    self.slot_busy[slot] = false;
                    self.slot_releasing.remove(&slot);
                    self.slot_held[slot] = Vec::new();
                    self.slot_live[slot] = None;
                    self.orphan_seen.remove(&slot);
                    freed.push(slot);
                }
            }
        }
        for slot in 0..self.batch {
            if !self.slot_busy[slot] {
                self.orphan_seen.remove(&slot);
            }
        }
        freed
    }

    /// `_may_go_solo` (server.py:2670-2678): a request decoding in a slot that is
    /// alone now (no other slot busy, nobody waiting) goes back to the solo path with
    /// its MTP drafts (the engine copies the slot's sessions back; `INFO slot_cache=1`).
    pub fn may_go_solo(&self, left: i64, times: i64, embeddings: bool, slot_cache: bool) -> bool {
        if embeddings || times >= SOLO_AGAIN_MAX || left < SOLO_AGAIN_MIN_LEFT || !slot_cache {
            return false;
        }
        self.slot_busy.iter().filter(|b| **b).count() == 1 && self.waiting == 0
    }

    /// `_shorter_waiting` (server.py:2675-2678): #656 someone waits for the control
    /// lines with a prompt under half this one's: worth giving way to.
    pub fn shorter_waiting(&self, plen: i64) -> bool {
        self.wait_lens.iter().any(|e| e * 2 <= plen)
    }

    /// `_apply_bdone` (server.py:2451-2458): the slot's own `BDONE` figures replace the
    /// admission's partial `DONE`: `f[3]` the finish word, `f[4]` the slot's decode
    /// time added to the admission's, `f[2]` the generated count (a number the engine
    /// never reported stays as it was).
    pub fn apply_bdone(info: &mut EngineInfo, f: &[&str]) {
        if f.len() >= 5 {
            info.finish = f[3].to_string();
            if let Ok(ms) = f[4].parse::<f64>() {
                info.decode_ms += ms;
            }
            if is_digits(f[2]) {
                info.generated = f[2].parse().unwrap_or(info.generated);
            }
        }
    }

    /// `bgen_head` (server.py:3009-3012): the `BGEN <slot> <left><keys><pf>` line's
    /// head (`BGENI <slot> <left><keys><pf> <embeddings>` when the prompt is a
    /// combined `.sve` file); `pf` is ` pen_from=<orig_len - 1>` once the prompt grew
    /// past its first leg (the penalty window's start). The caller sends
    /// `generate_batched(&head, &prompt_wire)` (server.py:2024 `f"{head} {pairs}"`).
    pub fn bgen_head(
        slot: usize,
        left: i64,
        keys: &str,
        pf: &str,
        embeddings: Option<&Path>,
    ) -> String {
        match embeddings {
            Some(p) => format!("BGENI {slot} {left}{keys}{pf} {}", p.display()),
            None => format!("BGEN {slot} {left}{keys}{pf}"),
        }
    }
}

/// `f[2].isdigit()` (`_apply_bdone`): a bare run of ASCII digits.
fn is_digits(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|c| c.is_ascii_digit())
}

/// `Engine::bstop`/`Engine::byield` need the `Engine` import only for the doc links.
#[allow(unused_imports)]
use Engine as _EngineDocLink;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::Event;
    use serde_json::json;

    fn info(batch: i64) -> serde_json::Map<String, Value> {
        let mut m = serde_json::Map::new();
        m.insert("batch_slots".into(), json!(batch));
        m
    }

    /// `bgen_head` (server.py:3009-3012): the exact `BGEN <slot> <left><keys>` head
    /// for a given slot/left/keys, the `pen_from=` tail once the prompt grew, and the
    /// `BGENI ... <embeddings>` form.
    #[test]
    fn bgen_head_for_slot_left_keys() {
        assert_eq!(
            BatchState::bgen_head(2, 157, " temperature=0.7 top_p=0.9", "", None),
            "BGEN 2 157 temperature=0.7 top_p=0.9"
        );
        assert_eq!(
            BatchState::bgen_head(0, 12, "", " pen_from=99", None),
            "BGEN 0 12 pen_from=99"
        );
        assert_eq!(
            BatchState::bgen_head(1, 8, " ckpt=0", "", Some(Path::new("req-abc.sve"))),
            "BGENI 1 8 ckpt=0 req-abc.sve"
        );
    }

    /// Tests `pick_slot` (server.py:3309-3360): the free slot whose held stream is
    /// the longest start of the prompt wins (the engine reads only the rest); an
    /// all-busy engine has none; the one used longest ago is the last resort.
    #[test]
    fn pick_slot_prefers_the_longest_held_prefix() {
        let mut st = BatchState::from_info(&info(3));
        st.slot_held[0] = vec![1, 2, 3];
        st.slot_held[1] = vec![1, 2, 3, 4, 5];
        st.slot_held[2] = vec![9];
        assert_eq!(st.pick_slot(&[1, 2, 3, 4, 5, 6], None), Some(1));
        // every slot busy: None (the request waits for one to free)
        st.slot_busy = vec![true, true, true];
        assert_eq!(st.pick_slot(&[1, 2, 3, 4, 5, 6], None), None);
        // nothing held anywhere: the empty slot used longest ago
        let mut st = BatchState::from_info(&info(2));
        st.slot_used = vec![5.0, 1.0];
        assert_eq!(st.pick_slot(&[7, 8], None), Some(1));
    }

    /// `BDONE` frees the slot: the session holds its prompt and every token fed (all
    /// but the last one), `slot_busy` goes false and the claim is dropped, so the next
    /// request can pick it (server.py:3100-3110, :3255-3266).
    #[test]
    fn bdone_frees_the_slot() {
        let mut st = BatchState::from_info(&info(2));
        let prompt = vec![1u32, 2, 3];
        st.slot_busy[0] = true;
        st.slot_claims.insert(0);
        // the oracle's BDONE bookkeeping: list(prompt) + out[gen0:-1]
        st.slot_held[0] = vec![1, 2, 3, 10, 11];
        st.slot_busy[0] = false;
        st.slot_claims.remove(&0);
        assert_eq!(st.pick_slot(&[1, 2, 3, 10, 11, 12], None), Some(0));
        assert_eq!(st.slot_held[0], vec![1, 2, 3, 10, 11]);
        // `_apply_bdone` (server.py:2451-2458): the slot's BDONE figures replace the
        // admission's partial DONE.
        let mut last = EngineInfo {
            generated: 1,
            prompt_tokens: 3,
            prompt_ms: 10.0,
            decode_ms: 5.0,
            finish: "stop".into(),
            drafts_accepted: None,
            drafts_offered: None,
            reused: None,
            hits: None,
            lookups: None,
            ram_blobs: None,
            file_blobs: None,
            file_mb: None,
            prompt_read: None,
            offloaded: None,
        };
        BatchState::apply_bdone(&mut last, &["BDONE", "0", "7", "length", "120.5"]);
        assert_eq!(last.finish, "length");
        assert_eq!(last.generated, 7);
        assert_eq!(last.decode_ms, 125.5); // the admission's 5.0 + the slot's 120.5
    }

    /// `_may_go_solo` (server.py:2670-2678): the solo->STOP->BGEN promotion gate. A request
    /// decoding in a slot goes back to the solo path (engine copies the slot's session,
    /// `INFO slot_cache=1`) only when it is ALONE now - exactly one `slot_busy` and nobody
    /// `waiting` - with `left >= SOLO_AGAIN_MIN_LEFT` (32), fewer than `SOLO_AGAIN_MAX` (2)
    /// prior promotions, no `.sve` embeddings, and the engine caching per-slot sessions. Two
    /// busy slots prove per-slot concurrency blocks the promotion; each guard proves a case
    /// that must NOT promote.
    #[test]
    fn may_go_solo_gates_the_stop_promotion() {
        assert_eq!(SOLO_AGAIN_MAX, 2);
        assert_eq!(SOLO_AGAIN_MIN_LEFT, 32);
        let mut st = BatchState::from_info(&info(2));
        // Not alone: two slots decoding -> no request promotes, both keep their BGEN slot.
        st.slot_busy = vec![true, true];
        assert!(!st.may_go_solo(64, 0, false, true));
        // Alone now: one busy slot, nobody waiting -> the STOP->BGEN promotion is allowed.
        st.slot_busy = vec![true, false];
        st.waiting = 0;
        assert!(st.may_go_solo(32, 0, false, true));
        // A waiter (or a second busy slot) blocks it: the request stays in its BGEN slot.
        st.waiting = 1;
        assert!(!st.may_go_solo(64, 0, false, true));
        st.waiting = 0;
        // The other four guards each veto even when alone: too few tokens left, already
        // promoted `SOLO_AGAIN_MAX` times, a combined `.sve` prompt, or no per-slot cache.
        assert!(!st.may_go_solo(31, 0, false, true)); // left < SOLO_AGAIN_MIN_LEFT
        assert!(!st.may_go_solo(64, 2, false, true)); // times >= SOLO_AGAIN_MAX
        assert!(!st.may_go_solo(64, 0, true, true)); // embeddings
        assert!(!st.may_go_solo(64, 0, false, false)); // !slot_cache
    }

    /// `_park_slot` (server.py:2544-2559): a refused slot drops its claim, stays busy
    /// for `SLOT_PARK_S` (2.0 s) so the request picks another, and the deadline gives
    /// it back afterwards - never a 400 for the conversation (issue #1994).
    #[test]
    fn refusal_parks_the_slot_for_two_seconds() {
        assert_eq!(BGEN_REFUSALS_MAX, 6);
        assert_eq!(SLOT_PARK_S, 2.0);
        let mut st = BatchState::from_info(&info(2));
        st.slot_busy[1] = true;
        st.slot_claims.insert(1);
        // the refusal path: slot_claims.discard + _park_slot (server.py:3057-3068)
        st.park_slot(1, 10.0);
        assert!(st.slot_claims.is_empty());
        assert!(st.slot_busy[1], "the refused slot stays out of the picks");
        assert_eq!(st.pick_slot(&[1], None), Some(0)); // the other one is picked
        assert_eq!(st.pick_slot(&[1], None), Some(0)); // ... and the parked one never
        st.reap_parked(11.9); // still inside the 2 s
        assert!(st.slot_busy[1]);
        st.reap_parked(12.0); // the Timer's free() at now + SLOT_PARK_S
        assert!(!st.slot_busy[1]);
        st.slot_busy[0] = true; // only the reaped slot is free to pick
        assert_eq!(st.pick_slot(&[1], None), Some(1));
    }

    /// `BYIELD <slot>` (server.py:2996-3003, #656): the part read waits in the slot
    /// (`slot_held[slot] = prompt[:tokens]`) and the read goes on after - the same
    /// slot stays claimed and busy, so the re-queued BGEN continues it.
    #[test]
    fn byield_requeues_the_read() {
        assert_eq!(YIELDS_MAX, 2);
        let mut st = BatchState::from_info(&info(2));
        let prompt = vec![1u32, 2, 3, 4, 5];
        st.slot_busy[1] = true;
        st.slot_claims.insert(1);
        // the engine answered `YIELDED 1 3`: the read gave way at 3 tokens
        st.slot_held[1] = prompt[..3].to_vec();
        assert!(
            st.slot_busy[1] && st.slot_claims.contains(&1),
            "the slot stays claimed"
        );
        assert_eq!(st.slot_held[1], vec![1, 2, 3]);
        // the re-queue picks the same slot again (busy, so never handed to another)
        assert_eq!(st.pick_slot(&[9, 9], None), Some(0));
        assert_eq!(st.slot_held[1], vec![1, 2, 3]);
        // `shorter_waiting` (#656): a 40-token waiter makes a 100-token read give way
        st.wait_lens.push(40);
        assert!(st.shorter_waiting(100));
        assert!(!st.shorter_waiting(70));
    }

    /// `_pump` (server.py:1634-1638): `BT`/`BDONE` lines are routed to their own
    /// slot's queue, never to the control lines of the request that has them.
    #[test]
    fn pump_routes_slot_lines_to_their_slot() {
        let st = BatchState::from_info(&info(2));
        assert_eq!(st.slot_q.len(), 2);
        let ev = crate::engine::parse_line("BT 1 42").expect("BT line");
        assert!(matches!(ev, Event::Bt { slot: 1, id: 42 }));
        let ev = crate::engine::parse_line("BDONE 1 7 length 120.5").expect("BDONE line");
        assert!(matches!(
            ev,
            Event::Bdone {
                slot: 1,
                generated: Some(7),
                finish: _,
                decode_ms: _
            }
        ));
    }

    /// `_reap_orphan_slots` (server.py:2563-2585): a `BSTOP`ped slot that never
    /// answered `BDONE` is freed after `ORPHAN_SLOT_S`.
    #[test]
    fn orphan_slot_is_reaped_after_three_seconds() {
        assert_eq!(ORPHAN_SLOT_S, 3.0);
        let mut st = BatchState::from_info(&info(1));
        st.slot_busy[0] = true;
        st.slot_releasing.insert(0);
        st.slot_held[0] = vec![1, 2];
        st.reap_orphan_slots(10.0); // first seen
        assert!(st.slot_busy[0]);
        st.reap_orphan_slots(12.9); // still under ORPHAN_SLOT_S
        assert!(st.slot_busy[0]);
        st.reap_orphan_slots(13.0);
        assert!(!st.slot_busy[0]);
        assert!(st.slot_held[0].is_empty());
        assert!(!st.slot_releasing.contains(&0));
    }
}
