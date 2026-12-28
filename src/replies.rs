// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//! The kept-reply store (`Reply`/`Replies`, server.py:580-648): a reply's SSE lines stay
//! readable after the connection that wrote them closed, so the web app can replay them from a
//! line (`GET /v1/xestrata/replies/<id>`, `_stream_reply` server.py:14220), Stop it
//! (`/cancel`) or say it has it (`/ack`).  A finished one lives until its client acks it or
//! KEEP_S passes; at most MAX are kept, the oldest finished first, and one still running is
//! never dropped.  `open()` is what the generation routes will call when they wire in; the
//! routes below are the read/control side.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use tokio::sync::Notify;

/// `time.time()` as Python uses it: Unix seconds as f64.
pub fn now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs_f64()
}

/// The lock-guarded state of a `Reply` (the `threading.Condition`'s payload in Python).
#[derive(Debug, Default)]
pub struct Inner {
    /// The reply's SSE frames as written (`reply.put(event + b"\n\n")`, server.py:14168).
    pub lines: Vec<String>,
    pub done: bool,
    pub ended_at: Option<f64>,
    pub read_by_client: bool,
}

/// One reply: its lines, whether it ended, and the Stop flag (`cancel: threading.Event`).
#[derive(Debug)]
pub struct Reply {
    /// `read_by_client`/`ended_at` stay public attributes like Python's, so the store and the
    /// tests can set them under the lock.
    pub inner: Mutex<Inner>,
    /// Wakes a waiting `read` when a line arrives or the reply ends (`cond.notify_all()`).
    notify: Notify,
    cancel: AtomicBool,
}

impl Reply {
    fn new() -> Arc<Self> {
        Arc::new(Reply {
            inner: Mutex::new(Inner::default()),
            notify: Notify::new(),
            cancel: AtomicBool::new(false),
        })
    }

    /// `put` (server.py:590): append one frame and wake every reader.
    pub fn append(&self, line: impl Into<String>) {
        self.inner.lock().unwrap().lines.push(line.into());
        self.notify.notify_waiters();
    }

    /// `finish` (server.py:595): the reply ended; stamp `ended_at` and wake every reader.
    pub fn finish(&self) {
        let mut inner = self.inner.lock().unwrap();
        inner.done = true;
        inner.ended_at = Some(now());
        drop(inner);
        self.notify.notify_waiters();
    }

    /// `reply.cancel.set()` (server.py:12239): the web app's Stop.
    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }

    pub fn cancelled(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }

    pub fn done(&self) -> bool {
        self.inner.lock().unwrap().done
    }

    /// `read` (server.py:600): the lines from `start`, waiting up to `wait_s` for one, and
    /// whether the reply has ended.  A `start` past the last line yields the empty tail, like
    /// Python's slice.
    pub async fn read(&self, start: usize, wait_s: f64) -> (Vec<String>, bool) {
        // Subscribe before looking, so a line that lands in between cannot be missed.
        let waiter = self.notify.notified();
        tokio::pin!(waiter);
        waiter.as_mut().enable();
        {
            let inner = self.inner.lock().unwrap();
            if inner.lines.len() > start || inner.done {
                return (tail(&inner.lines, start), inner.done);
            }
        }
        let _ = tokio::time::timeout(Duration::from_secs_f64(wait_s), waiter).await;
        let inner = self.inner.lock().unwrap();
        (tail(&inner.lines, start), inner.done)
    }
}

fn tail(lines: &[String], start: usize) -> Vec<String> {
    lines.get(start..).unwrap_or(&[]).to_vec()
}

/// `Replies` (server.py:607): the replies kept for their clients.
#[derive(Default)]
pub struct Replies {
    items: HashMap<String, Arc<Reply>>,
}

/// `KEEP_S` (server.py:611): a finished reply lives at most this long.
pub const KEEP_S: f64 = 12.0 * 3600.0;
/// `MAX` (server.py:612): at most this many replies are kept.
pub const MAX: usize = 256;

impl Replies {
    /// `open` (server.py:617): the reply a generation run writes into.  A finished one with the
    /// same id is replaced; one still running is an error, and at MAX the oldest finished go
    /// first (a running one is never dropped).
    pub fn open(&mut self, rid: &str) -> Result<Arc<Reply>, &'static str> {
        let stamp = now();
        self.items.retain(|_, r| {
            let inner = r.inner.lock().unwrap();
            !(inner.done
                && (inner.read_by_client
                    || (inner.ended_at.is_some() && stamp - inner.ended_at.unwrap() > KEEP_S)))
        });
        let mut ended: Vec<(f64, String)> = self
            .items
            .iter()
            .filter(|(_, r)| r.done())
            .map(|(k, r)| (r.inner.lock().unwrap().ended_at.unwrap_or(0.0), k.clone()))
            .collect();
        ended.sort_by(|a, b| {
            a.0.partial_cmp(&b.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.1.cmp(&b.1))
        });
        while self.items.len() >= MAX && !ended.is_empty() {
            self.items.remove(&ended.remove(0).1);
        }
        if let Some(old) = self.items.get(rid) {
            if !old.done() {
                return Err("xestrata_reply: a reply with this id is still running");
            }
        }
        let r = Reply::new();
        self.items.insert(rid.to_string(), r.clone());
        Ok(r)
    }

    /// `get` (server.py:634): the reply, dropping one that ended more than KEEP_S ago.
    pub fn get(&mut self, rid: &str) -> Option<Arc<Reply>> {
        let r = self.items.get(rid)?;
        {
            let inner = r.inner.lock().unwrap();
            if inner.done && inner.ended_at.is_some() && now() - inner.ended_at.unwrap() > KEEP_S {
                drop(inner);
                self.items.remove(rid);
                return None;
            }
        }
        Some(r.clone())
    }

    /// `ack` (server.py:643): the client has the reply - a finished one goes now, one still
    /// running when it finishes.  False when there is none.
    pub fn ack(&mut self, rid: &str) -> bool {
        let Some(r) = self.items.get(rid) else {
            return false;
        };
        r.inner.lock().unwrap().read_by_client = true;
        if r.done() {
            self.items.remove(rid);
        }
        true
    }
}

static REPLIES: LazyLock<Mutex<Replies>> = LazyLock::new(|| Mutex::new(Replies::default()));

/// The process-wide store the routes share (the `REPLIES` module global of server.py).
pub fn replies() -> &'static Mutex<Replies> {
    &REPLIES
}
