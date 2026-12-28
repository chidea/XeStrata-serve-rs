// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//! Throwaway: serde_json vs simd-json vs sonic-rs vs jiter (into serde_json::Value)
//! across body sizes and shapes, to find the size threshold for hybrid dispatch.
use std::time::Instant;

fn string_heavy(n_msgs: usize, words_per_msg: usize) -> String {
    let mut body = String::from(r#"{"model":"x","messages":["#);
    for i in 0..n_msgs {
        if i > 0 {
            body.push(',');
        }
        body.push_str(r#"{"role":"user","content":""#);
        for w in 0..words_per_msg {
            body.push_str("token");
            if w % 8 != 7 {
                body.push(' ');
            }
        }
        body.push_str(r#""}"#);
    }
    body.push_str("]}");
    body
}

fn structure_heavy(n_msgs: usize) -> String {
    let mut body = String::from(
        r#"{"model":"x","stream":true,"temperature":0.7,"tools":[{"type":"function","function":{"name":"bash","parameters":{"type":"object","properties":{"command":{"type":"string"},"timeout":{"type":"number"}},"required":["command"]}}}],"messages":["#,
    );
    for i in 0..n_msgs {
        if i > 0 {
            body.push(',');
        }
        body.push_str(r#"{"role":"user","content":"short msg","tool_call_id":12345,"meta":{"ok":true,"n":-42}}"#);
    }
    body.push_str("]}");
    body
}

fn bench(label: &str, body: &str) {
    let n = (20_000_000usize / body.len()).clamp(30, 3000);
    let t0 = Instant::now();
    for _ in 0..n {
        let v: serde_json::Value = serde_json::from_slice(body.as_bytes()).unwrap();
        std::hint::black_box(&v);
    }
    let serde_ms = t0.elapsed().as_secs_f64() * 1000.0 / n as f64;

    let t1 = Instant::now();
    for _ in 0..n {
        let mut buf = body.as_bytes().to_vec();
        let v: serde_json::Value = simd_json::from_slice(&mut buf).unwrap();
        std::hint::black_box(&v);
    }
    let simd_ms = t1.elapsed().as_secs_f64() * 1000.0 / n as f64;

    let t2 = Instant::now();
    for _ in 0..n {
        let v: serde_json::Value = sonic_rs::serde::from_slice(body.as_bytes()).unwrap();
        std::hint::black_box(&v);
    }
    let sonic_ms = t2.elapsed().as_secs_f64() * 1000.0 / n as f64;

    let t3 = Instant::now();
    for _ in 0..n {
        let v: serde_json::Value = jiter::serde::from_slice(body.as_bytes()).unwrap();
        std::hint::black_box(&v);
    }
    let jiter_ms = t3.elapsed().as_secs_f64() * 1000.0 / n as f64;

    println!(
        "{label} {:>6} KiB | serde {serde_ms:.4} ms | simd {:.2}x | sonic {:.2}x | jiter {:.2}x",
        body.len() / 1024,
        serde_ms / simd_ms,
        serde_ms / sonic_ms,
        serde_ms / jiter_ms,
    );
}

fn main() {
    for (msgs, words) in [(1, 16), (1, 128), (1, 2048), (1, 262144 / 5)] {
        bench("string-heavy 1msg ", &string_heavy(msgs, words));
    }
    for msgs in [16, 128, 1024, 8000, 40000] {
        bench("structure-heavy   ", &structure_heavy(msgs));
    }
    for (msgs, words) in [(32, 128), (32, 4096 * 80 / 32 / 5)] {
        bench("string-heavy 32msg", &string_heavy(msgs, words));
    }
}
