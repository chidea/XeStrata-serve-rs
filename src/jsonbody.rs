// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//! jsonbody.rs — the request-body extractor: `jiter::serde::from_slice` (pydantic's
//! parser; measured 2.0-2.7x vs serde_json from 11 KiB up on string-heavy
//! 64K-128K-token chat bodies, `cargo run --release --example parse_bench`) produces
//! the same `serde_json::Value` the axum `Json` extractor it replaces yields. jiter
//! parses from `&[u8]` in place (no mutable copy, unlike simd-json) but loses
//! 0.81-0.99x below ~4 KiB, so small bodies go straight to `Json::from_bytes`.
//! Bodies jiter rejects (including large integers beyond `serde_json::Number`) also
//! go through `Json::from_bytes`, keeping the `JsonRejection` text ("Failed to
//! parse the request body as JSON: ...") byte-identical.

use axum::body::Bytes;
use axum::extract::rejection::{JsonRejection, MissingJsonContentType};
use axum::extract::{FromRequest, Request};
use axum::http::header::CONTENT_TYPE;
use axum::http::HeaderMap;
use serde_json::Value;

/// `Json<Value>` parity with the jiter fast path (see module docs).
pub struct JiterJson(pub Value);

impl<S> FromRequest<S> for JiterJson
where
    S: Send + Sync,
{
    type Rejection = JsonRejection;

    async fn from_request(req: Request, state: &S) -> Result<Self, Self::Rejection> {
        if !json_content_type(req.headers()) {
            // `#[non_exhaustive]` unit struct: cross-crate construction goes through Default.
            return Err(MissingJsonContentType::default().into());
        }
        let bytes = Bytes::from_request(req, state).await?;
        // Below ~4 KiB nothing beats serde_json's single pass: jiter (0.81-0.99x) and
        // sonic-rs (0.77-1.00x) both lose on small bodies (measured,
        // `cargo run --release --example parse_bench`), while jiter wins 2.0-2.7x from
        // 11 KiB up. jiter rejects bodies serde_json accepts at the threshold seam and
        // everything serde_json rejects; the fallback keeps the `JsonRejection` text.
        if bytes.len() >= 4096 {
            if let Ok(value) = jiter::serde::from_slice::<Value>(&bytes) {
                return Ok(Self(value));
            }
        }
        Ok(Self(axum::Json::<Value>::from_bytes(&bytes)?.0))
    }
}

/// axum 0.8.8's `json_content_type` (axum/src/json.rs): `application/json` or an
/// `application/*+json` suffix; anything else rejects `MissingJsonContentType` (415).
fn json_content_type(headers: &HeaderMap) -> bool {
    let Some(content_type) = headers.get(CONTENT_TYPE) else {
        return false;
    };
    let Ok(ct) = content_type.to_str() else {
        return false;
    };
    let Ok(ct) = ct.parse::<mime::Mime>() else {
        return false;
    };
    (ct.type_() == "application" || ct.type_() == "text")
        && (ct.subtype() == "json" || ct.suffix().is_some_and(|s| s == "json"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::http::Request;

    async fn extract(headers: &[(&str, &str)], body: &str) -> Result<Value, JsonRejection> {
        let mut builder = Request::builder();
        for (k, v) in headers {
            builder = builder.header(*k, *v);
        }
        let req = builder.body(Body::from(body.to_string())).unwrap();
        JiterJson::from_request(req, &()).await.map(|v| v.0)
    }

    #[tokio::test]
    async fn long_body_parses_through_the_fast_path() {
        let body = format!(r#"{{"messages":["{}"]}}"#, "x".repeat(100_000));
        let v = extract(&[("content-type", "application/json")], &body)
            .await
            .unwrap();
        assert_eq!(v["messages"][0].as_str().unwrap().len(), 100_000);
    }

    #[tokio::test]
    async fn short_body_keeps_serde_parity() {
        let v = extract(
            &[("content-type", "application/json")],
            r#"{"a":1,"b":[true,null,1.5]}"#,
        )
        .await
        .unwrap();
        assert_eq!(v["b"][2].as_f64().unwrap(), 1.5);
    }

    #[tokio::test]
    async fn malformed_long_body_keeps_serde_error_text() {
        let body = format!(r#"{{"a":"{}"#, "x".repeat(10_000)); // unterminated string
        let err = extract(&[("content-type", "application/json")], &body)
            .await
            .unwrap_err();
        assert_eq!(err.status(), axum::http::StatusCode::BAD_REQUEST);
        assert!(err
            .body_text()
            .starts_with("Failed to parse the request body as JSON: "));
    }

    #[tokio::test]
    async fn big_integer_falls_back_to_serde_number() {
        // jiter (num-bigint) visits integers beyond u64/i64; serde_json's Number
        // visitor rejects them, so the fallback path must yield byte-identical
        // serde_json::Value (f64) semantics.
        let body = r#"{"n":12345678901234567890123456}"#;
        let v = extract(&[("content-type", "application/json")], body)
            .await
            .unwrap();
        let expected: Value = serde_json::from_str(body).unwrap();
        assert_eq!(v, expected);
    }

    #[tokio::test]
    async fn missing_content_type_rejects_415() {
        let err = extract(&[], "{}").await.unwrap_err();
        assert_eq!(err.status(), axum::http::StatusCode::UNSUPPORTED_MEDIA_TYPE);
    }
}
