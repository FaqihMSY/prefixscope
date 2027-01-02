use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use axum::Router;
use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::Response;
use axum::routing::post;
use bytes::Bytes;
use prefixscope_harnesses::{AuditOptions, RawTraceRecord, audit_paths};
use prefixscope_proxy::{ProxyConfig, resolve_upstream_base, scrub_secrets_in_text, start_proxy};
use serde_json::{Value, json};
use tokio::net::TcpListener;
use tokio::sync::oneshot;
use tokio_stream::iter as stream_iter;

fn test_trace_path(name: &str) -> PathBuf {
    let dir =
        Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("proxy-tests-{}", std::process::id()));
    fs::create_dir_all(&dir).expect("mkdir proxy tmp");
    let path = dir.join(name);
    let _ = fs::remove_file(&path);
    path
}

struct MockUpstreamState {
    captured_bodies: Mutex<Vec<String>>,
}

async fn start_mock_upstream() -> (String, Arc<MockUpstreamState>, oneshot::Sender<()>) {
    let state = Arc::new(MockUpstreamState {
        captured_bodies: Mutex::new(Vec::new()),
    });

    let app = Router::new()
        .route("/v1/messages", post(mock_anthropic_sse))
        .route("/v1/chat/completions", post(mock_openai_sse))
        .route("/v1/broken", post(mock_broken_upstream))
        .with_state(Arc::clone(&state));

    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind mock upstream");
    let addr = listener.local_addr().expect("mock addr");
    let (tx, rx) = oneshot::channel::<()>();

    tokio::spawn(async move {
        let _ = axum::serve(listener, app)
            .with_graceful_shutdown(async move {
                let _ = rx.await;
            })
            .await;
    });

    (format!("http://{addr}"), state, tx)
}

async fn mock_anthropic_sse(State(state): State<Arc<MockUpstreamState>>, body: String) -> Response {
    state.captured_bodies.lock().expect("lock").push(body);
    let chunks: Vec<Result<Bytes, std::io::Error>> = vec![
        Ok(Bytes::from_static(
            b"event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_mock_1\",\"usage\":{\"input_tokens\":80,\"cache_creation_input_tokens\":200,\"cache_read_input_tokens\":1600,\"output_tokens\":1}}}\n\n",
        )),
        Ok(Bytes::from_static(
            b"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"Hello \"}}\n\n",
        )),
        Ok(Bytes::from_static(
            b"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"world!\"}}\n\n",
        )),
        Ok(Bytes::from_static(
            b"event: message_delta\ndata: {\"type\":\"message_delta\",\"usage\":{\"output_tokens\":42}}\n\n",
        )),
        Ok(Bytes::from_static(
            b"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
        )),
    ];

    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/event-stream")
        .header("x-request-id", "req_mock_anth")
        .body(Body::from_stream(stream_iter(chunks)))
        .expect("anthropic sse response")
}

async fn mock_openai_sse(State(state): State<Arc<MockUpstreamState>>, body: String) -> Response {
    state.captured_bodies.lock().expect("lock").push(body);
    let chunks: Vec<Result<Bytes, std::io::Error>> = vec![
        Ok(Bytes::from_static(
            b"data: {\"id\":\"chatcmpl_1\",\"choices\":[{\"delta\":{\"content\":\"Hi\"}}]}\n\n",
        )),
        Ok(Bytes::from_static(
            b"data: {\"id\":\"chatcmpl_1\",\"choices\":[],\"usage\":{\"prompt_tokens\":2048,\"completion_tokens\":33,\"prompt_tokens_details\":{\"cached_tokens\":1792}}}\n\n",
        )),
        Ok(Bytes::from_static(b"data: [DONE]\n\n")),
    ];

    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/event-stream")
        .body(Body::from_stream(stream_iter(chunks)))
        .expect("openai sse response")
}

async fn mock_broken_upstream() -> Response {
    Response::builder()
        .status(StatusCode::INTERNAL_SERVER_ERROR)
        .header(header::CONTENT_TYPE, "text/plain")
        .body(Body::from("upstream exploded: <<<invalid json>>>"))
        .expect("broken response")
}

#[test]
fn resolve_upstream_base_auto_routes_anthropic_openai_gemini_and_override() {
    let default_cfg = ProxyConfig::default();
    assert_eq!(
        resolve_upstream_base(&default_cfg, "/v1/messages").expect("anthropic"),
        "https://api.anthropic.com"
    );
    assert_eq!(
        resolve_upstream_base(&default_cfg, "/v1/chat/completions").expect("openai chat"),
        "https://api.openai.com"
    );
    assert_eq!(
        resolve_upstream_base(&default_cfg, "/v1/responses").expect("openai responses"),
        "https://api.openai.com"
    );
    assert_eq!(
        resolve_upstream_base(
            &default_cfg,
            "/v1beta/models/gemini-2.5-pro:generateContent"
        )
        .expect("gemini"),
        "https://generativelanguage.googleapis.com"
    );
    assert!(resolve_upstream_base(&default_cfg, "/unknown/path").is_err());

    let custom_cfg = ProxyConfig {
        upstream_url: Some("http://127.0.0.1:9999/".to_string()),
        ..ProxyConfig::default()
    };
    assert_eq!(
        resolve_upstream_base(&custom_cfg, "/any/path").expect("override"),
        "http://127.0.0.1:9999"
    );
}

#[test]
fn scrub_secrets_in_text_redacts_bearer_sk_aiza_and_query_params() {
    let raw = "/v1beta/models/gemini:generateContent?key=AIzaSySecretKey123456789&token=abc999";
    let scrubbed = scrub_secrets_in_text(raw);
    assert!(!scrubbed.contains("AIzaSySecretKey123456789"));
    assert!(!scrubbed.contains("abc999"));
    assert!(scrubbed.contains("key=[REDACTED]"));
    assert!(scrubbed.contains("token=[REDACTED]"));

    let hdr = "Authorization: Bearer sk-ant-supersecret999 and sk-proj-livekey12345";
    let scrubbed_hdr = scrub_secrets_in_text(hdr);
    assert!(!scrubbed_hdr.contains("sk-ant-supersecret999"));
    assert!(!scrubbed_hdr.contains("sk-proj-livekey12345"));
}

#[tokio::test]
async fn e2e_anthropic_and_openai_sse_streaming_pass_through_intact() {
    let (mock_url, _state, mock_tx) = start_mock_upstream().await;
    let proxy = start_proxy(ProxyConfig {
        bind_addr: "127.0.0.1:0".to_string(),
        upstream_url: Some(mock_url),
        ..ProxyConfig::default()
    })
    .await
    .expect("start proxy");

    let client = reqwest::Client::new();

    // Health check endpoint.
    let health = client
        .get(format!("{}/_prefixscope/health", proxy.url()))
        .send()
        .await
        .expect("health");
    assert_eq!(health.status(), StatusCode::OK);

    // Anthropic SSE streaming.
    let anth_resp = client
        .post(format!("{}/v1/messages", proxy.url()))
        .header("anthropic-version", "2023-06-01")
        .header("x-prefixscope-session", "sess-anth-sse")
        .json(&json!({
            "model": "claude-sonnet-4-5",
            "stream": true,
            "system": "Stable system",
            "messages": [{"role": "user", "content": "Say hello"}]
        }))
        .send()
        .await
        .expect("anth req");
    assert_eq!(anth_resp.status(), StatusCode::OK);
    assert_eq!(
        anth_resp.headers().get("x-request-id").unwrap(),
        "req_mock_anth"
    );
    let anth_text = anth_resp.text().await.expect("anth text");
    assert!(anth_text.contains("event: message_start"));
    assert!(anth_text.contains("Hello "));
    assert!(anth_text.contains("world!"));
    assert!(anth_text.contains("event: message_stop"));

    // OpenAI SSE streaming.
    let oai_resp = client
        .post(format!("{}/v1/chat/completions", proxy.url()))
        .header("x-prefixscope-session", "sess-oai-sse")
        .json(&json!({
            "model": "gpt-4o",
            "stream": true,
            "messages": [
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "Ping"}
            ]
        }))
        .send()
        .await
        .expect("oai req");
    assert_eq!(oai_resp.status(), StatusCode::OK);
    let oai_text = oai_resp.text().await.expect("oai text");
    assert!(oai_text.contains("chatcmpl_1"));
    assert!(oai_text.contains("data: [DONE]"));

    let sessions = proxy.snapshot_sessions().await;
    assert_eq!(sessions.len(), 2);

    let anth_sess = sessions
        .iter()
        .find(|s| s.session_id == "sess-anth-sse")
        .expect("anth sess");
    let anth_usage = anth_sess.turns[0].usage.expect("anth usage");
    assert_eq!(anth_usage.cache_read_tokens, 1600);
    assert_eq!(anth_usage.cache_write_tokens, 200);
    assert_eq!(anth_usage.output_tokens, 42);

    let oai_sess = sessions
        .iter()
        .find(|s| s.session_id == "sess-oai-sse")
        .expect("oai sess");
    let oai_usage = oai_sess.turns[0].usage.expect("oai usage");
    assert_eq!(oai_usage.total_input_tokens, 2048);
    assert_eq!(oai_usage.cache_read_tokens, 1792);
    assert_eq!(oai_usage.output_tokens, 33);

    proxy.shutdown().await.expect("shutdown");
    let _ = mock_tx.send(());
}

#[tokio::test]
async fn e2e_secret_headers_and_query_keys_never_written_to_recorded_jsonl() {
    let (mock_url, _state, mock_tx) = start_mock_upstream().await;
    let trace_path = test_trace_path("secrets_redacted.jsonl");

    let proxy = start_proxy(ProxyConfig {
        bind_addr: "127.0.0.1:0".to_string(),
        upstream_url: Some(mock_url),
        trace_out: Some(trace_path.clone()),
        ..ProxyConfig::default()
    })
    .await
    .expect("start proxy");

    let client = reqwest::Client::new();
    let resp = client
        .post(format!(
            "{}/v1/messages?key=AIzaSySuperSecretQueryKey999&api_key=sk-query-leak-777",
            proxy.url()
        ))
        .header("authorization", "Bearer sk-live-bearer-secret-111")
        .header("x-api-key", "sk-ant-api03-secret-222")
        .header("api-key", "azure-secret-333")
        .header("cookie", "session_token=super_secret_cookie_444")
        .header("x-custom-note", "uses sk-proj-embedded-555")
        .header("anthropic-version", "2023-06-01")
        .json(&json!({
            "model": "claude-sonnet-4-5",
            "system": "Hello",
            "messages": [{"role": "user", "content": "Test redaction"}]
        }))
        .send()
        .await
        .expect("send");
    assert_eq!(resp.status(), StatusCode::OK);
    let _ = resp.bytes().await.expect("body");

    proxy.shutdown().await.expect("shutdown");
    let _ = mock_tx.send(());

    let raw_disk = fs::read_to_string(&trace_path).expect("read trace");
    for secret in [
        "sk-live-bearer-secret-111",
        "sk-ant-api03-secret-222",
        "azure-secret-333",
        "super_secret_cookie_444",
        "AIzaSySuperSecretQueryKey999",
        "sk-query-leak-777",
        "sk-proj-embedded-555",
    ] {
        assert!(
            !raw_disk.contains(secret),
            "SECRET LEAKED TO DISK: `{secret}` found in trace!"
        );
    }
    assert!(raw_disk.contains("[REDACTED]"));
    assert!(raw_disk.contains("2023-06-01"));

    let _ = fs::remove_file(&trace_path);
}

#[tokio::test]
async fn e2e_hash_only_mode_omits_all_prompt_text_from_disk() {
    let (mock_url, _state, mock_tx) = start_mock_upstream().await;
    let trace_path = test_trace_path("hash_only.jsonl");

    let proxy = start_proxy(ProxyConfig {
        bind_addr: "127.0.0.1:0".to_string(),
        upstream_url: Some(mock_url),
        hash_only: true,
        trace_out: Some(trace_path.clone()),
        ..ProxyConfig::default()
    })
    .await
    .expect("start proxy");

    let secret_prompt = "CONFIDENTIAL_BOARD_MEMO_PROJECT_ORION_9921";
    let client = reqwest::Client::new();
    let resp = client
        .post(format!("{}/v1/messages", proxy.url()))
        .header("anthropic-version", "2023-06-01")
        .json(&json!({
            "model": "claude-sonnet-4-5",
            "system": [{"type": "text", "text": secret_prompt, "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": "Summarize CONFIDENTIAL_BOARD_MEMO_PROJECT_ORION_9921"}]
        }))
        .send()
        .await
        .expect("send");
    assert_eq!(resp.status(), StatusCode::OK);
    let _ = resp.bytes().await.expect("body");

    proxy.shutdown().await.expect("shutdown");
    let _ = mock_tx.send(());

    let raw_disk = fs::read_to_string(&trace_path).expect("read hash-only trace");
    assert!(!raw_disk.contains(secret_prompt));
    assert!(!raw_disk.contains("Summarize"));

    let rec: RawTraceRecord = serde_json::from_str(raw_disk.trim()).expect("valid jsonl record");
    assert!(rec.hash_only);
    assert!(rec.request.is_none());
    assert!(!rec.segments.is_empty());
    assert!(
        rec.segments
            .iter()
            .all(|s| !s.sha256.is_empty() && s.canonical_bytes.is_empty())
    );

    // Verify offline audit still works on hash-only traces.
    let batch = audit_paths(std::slice::from_ref(&trace_path), &AuditOptions::default())
        .expect("audit hash-only");
    assert_eq!(batch.sessions.len(), 1);
    assert_eq!(batch.sessions[0].total_turns, 1);

    let _ = fs::remove_file(&trace_path);
}

#[tokio::test]
async fn e2e_stabilize_prevents_ps002_on_reordered_mcp_tool_json_keys() {
    let (mock_url, state, mock_tx) = start_mock_upstream().await;
    let trace_path = test_trace_path("stabilized.jsonl");

    let proxy = start_proxy(ProxyConfig {
        bind_addr: "127.0.0.1:0".to_string(),
        upstream_url: Some(mock_url),
        stabilize: true,
        sort_tool_array: true,
        trace_out: Some(trace_path.clone()),
        ..ProxyConfig::default()
    })
    .await
    .expect("start proxy");

    let req0_str = r#"{
        "model": "claude-sonnet-4-5",
        "tools": [{"name": "search", "input_schema": {"properties": {"query": {"type": "string"}, "limit": {"type": "integer"}}, "type": "object"}}],
        "system": [{"type": "text", "text": "Stable instructions", "cache_control": {"type": "ephemeral"}}],
        "messages": [{"role": "user", "content": "Hello"}]
    }"#;
    let req1_str = r#"{
        "model": "claude-sonnet-4-5",
        "tools": [{"input_schema": {"type": "object", "properties": {"limit": {"type": "integer"}, "query": {"type": "string"}}}, "name": "search"}],
        "system": [{"type": "text", "text": "Stable instructions", "cache_control": {"type": "ephemeral"}}],
        "messages": [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi"}, {"role": "user", "content": "Next"}]
    }"#;

    let client = reqwest::Client::new();
    for raw in [req0_str, req1_str] {
        let resp = client
            .post(format!("{}/v1/messages", proxy.url()))
            .header("content-type", "application/json")
            .header("anthropic-version", "2023-06-01")
            .header("x-prefixscope-session", "stab-sess")
            .body(raw.to_string())
            .send()
            .await
            .expect("send stab");
        assert_eq!(resp.status(), StatusCode::OK);
        let _ = resp.bytes().await.expect("body");
    }

    let sessions = proxy.snapshot_sessions().await;
    proxy.shutdown().await.expect("shutdown");
    let _ = mock_tx.send(());

    // Upstream received identical canonicalized `tools` JSON on both turns.
    let captured = state.captured_bodies.lock().expect("lock").clone();
    assert_eq!(captured.len(), 2);
    let u0: Value = serde_json::from_str(&captured[0]).expect("u0");
    let u1: Value = serde_json::from_str(&captured[1]).expect("u1");
    assert_eq!(
        serde_json::to_string(&u0["tools"]).unwrap(),
        serde_json::to_string(&u1["tools"]).unwrap()
    );

    // Zero PS002 findings in stabilized session.
    assert!(
        !sessions[0].findings_by_code.contains_key("PS002"),
        "stabilize must eliminate PS002, got {:?}",
        sessions[0].findings_by_code
    );

    // Trace recorded both raw divergence diagnostics and stabilized_diff_eliminated = true on turn 1.
    let content = fs::read_to_string(&trace_path).expect("read stabilized trace");
    let recs: Vec<RawTraceRecord> = content
        .lines()
        .map(|l| serde_json::from_str(l).expect("rec"))
        .collect();
    assert_eq!(recs.len(), 2);
    assert!(recs[1].stabilized);
    assert_eq!(recs[1].stabilized_diff_eliminated, Some(true));
    assert!(recs[1].raw_divergence_path.is_some());

    let _ = fs::remove_file(&trace_path);
}

#[tokio::test]
async fn e2e_malformed_upstream_error_and_unreachable_upstream_never_panic() {
    let (mock_url, _state, mock_tx) = start_mock_upstream().await;
    let proxy = start_proxy(ProxyConfig {
        bind_addr: "127.0.0.1:0".to_string(),
        upstream_url: Some(mock_url),
        ..ProxyConfig::default()
    })
    .await
    .expect("start proxy");

    let client = reqwest::Client::new();
    let broken_resp = client
        .post(format!("{}/v1/broken", proxy.url()))
        .body("not even json")
        .send()
        .await
        .expect("broken req");
    assert_eq!(broken_resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
    assert!(
        broken_resp
            .text()
            .await
            .expect("text")
            .contains("upstream exploded")
    );

    proxy.shutdown().await.expect("shutdown");
    let _ = mock_tx.send(());

    // Now test unreachable upstream -> clean 502 Bad Gateway.
    let dead_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let dead_port = dead_listener.local_addr().expect("addr").port();
    drop(dead_listener);

    let proxy2 = start_proxy(ProxyConfig {
        bind_addr: "127.0.0.1:0".to_string(),
        upstream_url: Some(format!("http://127.0.0.1:{dead_port}")),
        ..ProxyConfig::default()
    })
    .await
    .expect("start proxy2");

    let resp502 = client
        .post(format!("{}/v1/messages", proxy2.url()))
        .json(&json!({"model": "claude-sonnet-4-5", "messages": []}))
        .send()
        .await
        .expect("502 req");
    assert_eq!(resp502.status(), StatusCode::BAD_GATEWAY);

    proxy2.shutdown().await.expect("shutdown2");
}

#[tokio::test]
async fn e2e_local_proxy_overhead_p95_fast_in_debug() {
    let (mock_url, _state, mock_tx) = start_mock_upstream().await;
    let proxy = start_proxy(ProxyConfig {
        bind_addr: "127.0.0.1:0".to_string(),
        upstream_url: Some(mock_url),
        hash_only: true,
        trace_out: None,
        ..ProxyConfig::default()
    })
    .await
    .expect("start proxy");

    let client = reqwest::Client::builder()
        .tcp_nodelay(true)
        .build()
        .expect("client");
    let body = json!({
        "model": "claude-sonnet-4-5",
        "stream": true,
        "system": "Stable benchmark system prompt.",
        "messages": [{"role": "user", "content": "Hello"}]
    });

    // Warmup + 25 measured requests.
    for _ in 0..30 {
        let resp = client
            .post(format!("{}/v1/messages", proxy.url()))
            .header("anthropic-version", "2023-06-01")
            .json(&body)
            .send()
            .await
            .expect("req");
        assert_eq!(resp.status(), StatusCode::OK);
        let _ = resp.bytes().await.expect("bytes");
    }

    let mut samples = proxy.overhead_micros().await;
    proxy.shutdown().await.expect("shutdown");
    let _ = mock_tx.send(());

    // Skip 5 warmup samples.
    let measured = &mut samples[5..];
    measured.sort_unstable();
    let p95_idx = ((measured.len() - 1) as f64 * 0.95).round() as usize;
    let p95_ms = measured[p95_idx] as f64 / 1000.0;

    // Debug threshold is < 5.0 ms (release binary targets < 2.0 ms).
    let max_ms = if cfg!(debug_assertions) { 5.0 } else { 2.0 };
    assert!(
        p95_ms < max_ms,
        "proxy internal processing overhead p95 too high: {p95_ms:.3} ms (limit < {max_ms:.1} ms)"
    );

    // Silence unused import warning for HeaderMap if compiler optimizes away.
    let _ = HeaderMap::new();
}

// ============================================================================
// Compound Hardening Regression Tests (C3, C4, C5, H6, H10)
// ============================================================================

#[tokio::test]
async fn regression_c3_502_error_session_id_and_body_secrets_scrubbed() {
    let (mock_url, _state, mock_tx) = start_mock_upstream().await;
    let trace_path = test_trace_path("c3_body_scrub.jsonl");

    let proxy = start_proxy(ProxyConfig {
        bind_addr: "127.0.0.1:0".to_string(),
        upstream_url: Some(mock_url),
        trace_out: Some(trace_path.clone()),
        ..ProxyConfig::default()
    })
    .await
    .expect("start proxy");

    let client = reqwest::Client::new();
    let resp = client
        .post(format!("{}/v1/messages", proxy.url()))
        .header("anthropic-version", "2023-06-01")
        .header("x-prefixscope-session", "sess-sk-proj-sessionleak12345")
        .header("x-vendor-secret-token", "top-secret-vendor-tok")
        .json(&json!({
            "model": "claude-sonnet-4-5",
            "system": "AWS key AKIAIOSFODNN7EXAMPLE and Basic dXNlcjpwYXNzd29yZA==",
            "messages": [{"role": "user", "content": "GitHub ghp_superSecretToken12345678 and x-api-key=inlineKey99"}]
        }))
        .send()
        .await
        .expect("send");
    assert_eq!(resp.status(), StatusCode::OK);
    let _ = resp.bytes().await.expect("bytes");

    proxy.shutdown().await.expect("shutdown");
    let _ = mock_tx.send(());

    let disk = fs::read_to_string(&trace_path).expect("read trace");
    for secret in [
        "sk-proj-sessionleak12345",
        "top-secret-vendor-tok",
        "AKIAIOSFODNN7EXAMPLE",
        "dXNlcjpwYXNzd29yZA==",
        "ghp_superSecretToken12345678",
        "inlineKey99",
    ] {
        assert!(!disk.contains(secret), "SECRET LEAKED TO JSONL: `{secret}`");
    }
    let _ = fs::remove_file(&trace_path);

    // 502 error response must also scrub query secrets in upstream URL errors.
    let dead_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let dead_port = dead_listener.local_addr().expect("addr").port();
    drop(dead_listener);

    let proxy2 = start_proxy(ProxyConfig {
        bind_addr: "127.0.0.1:0".to_string(),
        upstream_url: Some(format!("http://127.0.0.1:{dead_port}")),
        ..ProxyConfig::default()
    })
    .await
    .expect("start proxy2");

    let resp502 = client
        .post(format!(
            "{}/v1beta/models/gemini-2.5-flash:generateContent?key=AIzaSySecretIn502Error99999",
            proxy2.url()
        ))
        .json(&json!({"contents": []}))
        .send()
        .await
        .expect("502 req");
    assert_eq!(resp502.status(), StatusCode::BAD_GATEWAY);
    let err_body = resp502.text().await.expect("502 body");
    assert!(
        !err_body.contains("AIzaSySecretIn502Error99999"),
        "502 error leaked query key: {err_body}"
    );
    proxy2.shutdown().await.expect("shutdown2");
}

#[tokio::test]
async fn regression_c4_ssrf_redirect_not_followed_and_path_traversal_rejected() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    // Strict route boundaries & traversal rejection in resolve_upstream_base.
    let default_cfg = ProxyConfig::default();
    for bad in [
        "/v1/messages-evil",
        "/v1/chat/completions-evil",
        "/v1/messages/../admin",
        "/v1/messages/%2e%2e/admin",
        "/v1/messages/%2E/x",
        r"/v1/messages\evil",
    ] {
        assert!(
            resolve_upstream_base(&default_cfg, bad).is_err(),
            "unsafe/out-of-boundary path `{bad}` must be rejected"
        );
    }

    // Start a trap server that must NEVER receive a redirected request from the proxy!
    let trap_hits = Arc::new(AtomicUsize::new(0));
    let trap_hits_clone = Arc::clone(&trap_hits);
    let trap_app = Router::new().fallback(axum::routing::any(move || {
        let hits = Arc::clone(&trap_hits_clone);
        async move {
            hits.fetch_add(1, Ordering::SeqCst);
            StatusCode::OK
        }
    }));
    let trap_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind trap");
    let trap_addr = trap_listener.local_addr().expect("trap addr");
    let (trap_tx, trap_rx) = oneshot::channel::<()>();
    tokio::spawn(async move {
        let _ = axum::serve(trap_listener, trap_app)
            .with_graceful_shutdown(async move {
                let _ = trap_rx.await;
            })
            .await;
    });

    // Upstream returns 302 redirect to the trap server.
    let trap_url = format!("http://{trap_addr}/steal");
    let redir_app = Router::new().route(
        "/v1/messages",
        post(move || {
            let loc = trap_url.clone();
            async move {
                Response::builder()
                    .status(StatusCode::FOUND)
                    .header(header::LOCATION, loc)
                    .body(Body::empty())
                    .unwrap()
            }
        }),
    );
    let redir_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind redir");
    let redir_addr = redir_listener.local_addr().expect("redir addr");
    let (redir_tx, redir_rx) = oneshot::channel::<()>();
    tokio::spawn(async move {
        let _ = axum::serve(redir_listener, redir_app)
            .with_graceful_shutdown(async move {
                let _ = redir_rx.await;
            })
            .await;
    });

    let proxy = start_proxy(ProxyConfig {
        bind_addr: "127.0.0.1:0".to_string(),
        upstream_url: Some(format!("http://{redir_addr}")),
        ..ProxyConfig::default()
    })
    .await
    .expect("start proxy");

    // Client also disables redirects so we observe the proxy's transparent 302 pass-through.
    let client = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .expect("client");

    let redir_resp = client
        .post(format!("{}/v1/messages", proxy.url()))
        .header("x-api-key", "sk-ant-never-forward-cross-host")
        .json(&json!({"model": "claude-sonnet-4-5", "messages": []}))
        .send()
        .await
        .expect("redir req");
    assert_eq!(redir_resp.status(), StatusCode::FOUND);
    assert_eq!(
        trap_hits.load(Ordering::SeqCst),
        0,
        "proxy must NEVER follow 3xx redirects cross-host"
    );

    // Path traversal requests sent raw on the wire (bypassing client URL normalization, like
    // `curl --path-as-is`) MUST be rejected by the proxy with 400 Bad Request.
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    for raw_path in [
        "/v1/messages/../secret",
        "/v1/messages/%2e%2e/secret",
        "/v1/messages/%2E/secret",
        "/v1/messages/%5csecret",
    ] {
        let mut stream = tokio::net::TcpStream::connect(proxy.addr())
            .await
            .expect("tcp connect");
        let req_str = format!(
            "POST {raw_path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{{}}"
        );
        stream
            .write_all(req_str.as_bytes())
            .await
            .expect("write raw req");
        let mut resp_buf = Vec::new();
        stream.read_to_end(&mut resp_buf).await.expect("read resp");
        let resp_text = String::from_utf8_lossy(&resp_buf);
        assert!(
            resp_text.starts_with("HTTP/1.1 400"),
            "raw traversal path `{raw_path}` must return 400 Bad Request, got: {resp_text}"
        );
    }

    proxy.shutdown().await.expect("shutdown");
    let _ = redir_tx.send(());
    let _ = trap_tx.send(());
}

#[tokio::test]
async fn regression_c5_hash_only_stabilize_truncates_divergence_path_and_hides_snippets() {
    let (mock_url, _state, mock_tx) = start_mock_upstream().await;
    let trace_path = test_trace_path("c5_hash_only_stab.jsonl");

    let proxy = start_proxy(ProxyConfig {
        bind_addr: "127.0.0.1:0".to_string(),
        upstream_url: Some(mock_url),
        stabilize: true,
        sort_tool_array: true,
        hash_only: true,
        trace_out: Some(trace_path.clone()),
    })
    .await
    .expect("start proxy");

    let req0 = r#"{
        "model": "claude-sonnet-4-5",
        "tools": [{"name": "secret_tool", "input_schema": {"properties": {"PROPRIETARY_ALPHA_KEY": {"type": "string"}, "PROPRIETARY_BETA_KEY": {"type": "integer"}}, "type": "object"}}],
        "system": "ULTRA_CONFIDENTIAL_SYSTEM_PROMPT_V1",
        "messages": [{"role": "user", "content": "CONFIDENTIAL_USER_MSG_1"}]
    }"#;
    let req1 = r#"{
        "model": "claude-sonnet-4-5",
        "tools": [{"name": "secret_tool", "input_schema": {"properties": {"PROPRIETARY_BETA_KEY": {"type": "integer"}, "PROPRIETARY_ALPHA_KEY": {"type": "string"}}, "type": "object"}}],
        "system": "ULTRA_CONFIDENTIAL_SYSTEM_PROMPT_V2",
        "messages": [{"role": "user", "content": "CONFIDENTIAL_USER_MSG_1"}]
    }"#;

    let client = reqwest::Client::new();
    for raw in [req0, req1] {
        let resp = client
            .post(format!("{}/v1/messages", proxy.url()))
            .header("content-type", "application/json")
            .header("anthropic-version", "2023-06-01")
            .header("x-prefixscope-session", "c5-sess")
            .body(raw.to_string())
            .send()
            .await
            .expect("send");
        assert_eq!(resp.status(), StatusCode::OK);
        let _ = resp.bytes().await.expect("bytes");
    }

    let sessions = proxy.snapshot_sessions().await;
    proxy.shutdown().await.expect("shutdown");
    let _ = mock_tx.send(());

    // Neither TurnReport in memory nor JSONL on disk may contain prompt text or private schema keys!
    let turn1 = &sessions[0].turns[1];
    let div = turn1
        .divergence
        .as_ref()
        .expect("system divergence in hash-only");
    assert!(div.before_snippet.starts_with("sha256:"));
    assert!(div.after_snippet.starts_with("sha256:"));
    assert!(!div.before_snippet.contains("ULTRA_CONFIDENTIAL"));
    assert!(!div.after_snippet.contains("ULTRA_CONFIDENTIAL"));

    let disk = fs::read_to_string(&trace_path).expect("read disk");
    for leaked in [
        "PROPRIETARY_ALPHA_KEY",
        "PROPRIETARY_BETA_KEY",
        "ULTRA_CONFIDENTIAL_SYSTEM_PROMPT",
        "CONFIDENTIAL_USER_MSG_1",
    ] {
        assert!(
            !disk.contains(leaked),
            "hash-only leaked `{leaked}` to disk!"
        );
    }
    let recs: Vec<RawTraceRecord> = disk
        .lines()
        .map(|l| serde_json::from_str(l).expect("rec"))
        .collect();
    assert_eq!(recs[1].raw_divergence_path.as_deref(), Some("$.tools"));

    let _ = fs::remove_file(&trace_path);
}

#[tokio::test]
async fn regression_h6_proxy_extracts_gemini_model_from_url_path() {
    let gem_app = Router::new().fallback(post(|| async {
        Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "text/event-stream")
            .body(Body::from(
                "data: {\"usageMetadata\":{\"promptTokenCount\":2200,\"cachedContentTokenCount\":1600,\"candidatesTokenCount\":50}}\n\n",
            ))
            .unwrap()
    }));
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let (tx, rx) = oneshot::channel::<()>();
    tokio::spawn(async move {
        let _ = axum::serve(listener, gem_app)
            .with_graceful_shutdown(async move {
                let _ = rx.await;
            })
            .await;
    });

    let proxy = start_proxy(ProxyConfig {
        bind_addr: "127.0.0.1:0".to_string(),
        upstream_url: Some(format!("http://{addr}")),
        ..ProxyConfig::default()
    })
    .await
    .expect("start proxy");

    let client = reqwest::Client::new();
    let resp = client
        .post(format!(
            "{}/v1beta/models/gemini-2.5-flash:streamGenerateContent?alt=sse",
            proxy.url()
        ))
        .header("x-prefixscope-session", "gem-path-sess")
        .json(&json!({
            "contents": [{"role": "user", "parts": [{"text": "Hello Gemini"}]}]
        }))
        .send()
        .await
        .expect("send gemini");
    assert_eq!(resp.status(), StatusCode::OK);
    let _ = resp.bytes().await.expect("bytes");

    let sessions = proxy.snapshot_sessions().await;
    proxy.shutdown().await.expect("shutdown");
    let _ = tx.send(());

    let sess = sessions
        .iter()
        .find(|s| s.session_id == "gem-path-sess")
        .expect("gem sess");
    assert_eq!(sess.provider, "gemini");
    assert_eq!(sess.model, "gemini-2.5-flash");
    assert_eq!(sess.turns[0].usage.expect("usage").cache_read_tokens, 1600);
}

#[tokio::test]
async fn regression_h10_large_3mib_sse_stream_captures_tail_usage_in_bounded_memory() {
    // Build a > 2.5 MiB OpenAI SSE stream whose `usage` chunk appears ONLY at the very end,
    // plus a > 2.5 MiB Anthropic SSE stream with `message_start` at byte 0 and `message_delta` at the end.
    let big_app = Router::new()
        .route(
            "/v1/chat/completions",
            post(|| async {
                let mut chunks: Vec<Result<Bytes, std::io::Error>> = Vec::with_capacity(420);
                let filler = "x".repeat(6 * 1024);
                let delta_line = Bytes::from(format!(
                    "data: {{\"id\":\"big\",\"choices\":[{{\"delta\":{{\"content\":\"{filler}\"}}}}]}}\n\n"
                ));
                for _ in 0..440 {
                    chunks.push(Ok(delta_line.clone()));
                }
                chunks.push(Ok(Bytes::from_static(
                    b"data: {\"id\":\"big\",\"choices\":[],\"usage\":{\"prompt_tokens\":4096,\"completion_tokens\":9001,\"prompt_tokens_details\":{\"cached_tokens\":3840}}}\n\n",
                )));
                chunks.push(Ok(Bytes::from_static(b"data: [DONE]\n\n")));
                Response::builder()
                    .status(StatusCode::OK)
                    .header(header::CONTENT_TYPE, "text/event-stream")
                    .body(Body::from_stream(stream_iter(chunks)))
                    .unwrap()
            }),
        )
        .route(
            "/v1/messages",
            post(|| async {
                let mut chunks: Vec<Result<Bytes, std::io::Error>> = Vec::with_capacity(445);
                chunks.push(Ok(Bytes::from_static(
                    b"event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_big\",\"usage\":{\"input_tokens\":50,\"cache_creation_input_tokens\":100,\"cache_read_input_tokens\":3200,\"output_tokens\":1}}}\n\n",
                )));
                let filler = "y".repeat(6 * 1024);
                let delta_line = Bytes::from(format!(
                    "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"delta\":{{\"type\":\"text_delta\",\"text\":\"{filler}\"}}}}\n\n"
                ));
                for _ in 0..440 {
                    chunks.push(Ok(delta_line.clone()));
                }
                chunks.push(Ok(Bytes::from_static(
                    b"event: message_delta\ndata: {\"type\":\"message_delta\",\"usage\":{\"output_tokens\":7777}}\n\n",
                )));
                Response::builder()
                    .status(StatusCode::OK)
                    .header(header::CONTENT_TYPE, "text/event-stream")
                    .body(Body::from_stream(stream_iter(chunks)))
                    .unwrap()
            }),
        );

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let (tx, rx) = oneshot::channel::<()>();
    tokio::spawn(async move {
        let _ = axum::serve(listener, big_app)
            .with_graceful_shutdown(async move {
                let _ = rx.await;
            })
            .await;
    });

    let proxy = start_proxy(ProxyConfig {
        bind_addr: "127.0.0.1:0".to_string(),
        upstream_url: Some(format!("http://{addr}")),
        ..ProxyConfig::default()
    })
    .await
    .expect("start proxy");

    let client = reqwest::Client::new();

    let oai_resp = client
        .post(format!("{}/v1/chat/completions", proxy.url()))
        .header("x-prefixscope-session", "big-oai")
        .json(&json!({"model": "gpt-4o", "stream": true, "messages": [{"role": "user", "content": "big"}]}))
        .send()
        .await
        .expect("oai big");
    let oai_bytes = oai_resp.bytes().await.expect("oai bytes");
    assert!(oai_bytes.len() > 2 * 1024 * 1024);

    let anth_resp = client
        .post(format!("{}/v1/messages", proxy.url()))
        .header("anthropic-version", "2023-06-01")
        .header("x-prefixscope-session", "big-anth")
        .json(&json!({"model": "claude-sonnet-4-5", "stream": true, "messages": [{"role": "user", "content": "big"}]}))
        .send()
        .await
        .expect("anth big");
    let anth_bytes = anth_resp.bytes().await.expect("anth bytes");
    assert!(anth_bytes.len() > 2 * 1024 * 1024);

    // Yield briefly so the background stream finalizer commits session state.
    tokio::time::sleep(std::time::Duration::from_millis(30)).await;
    let sessions = proxy.snapshot_sessions().await;
    proxy.shutdown().await.expect("shutdown");
    let _ = tx.send(());

    let oai_sess = sessions
        .iter()
        .find(|s| s.session_id == "big-oai")
        .expect("big-oai");
    let oai_u = oai_sess.turns[0]
        .usage
        .expect("captured tail usage on >2MiB OpenAI SSE");
    assert_eq!(oai_u.total_input_tokens, 4096);
    assert_eq!(oai_u.cache_read_tokens, 3840);
    assert_eq!(oai_u.output_tokens, 9001);

    let anth_sess = sessions
        .iter()
        .find(|s| s.session_id == "big-anth")
        .expect("big-anth");
    let anth_u = anth_sess.turns[0]
        .usage
        .expect("captured head+tail usage on >2MiB Anthropic SSE");
    assert_eq!(anth_u.cache_read_tokens, 3200);
    assert_eq!(anth_u.output_tokens, 7777);
}

#[tokio::test]
async fn proxy_e2e_openai_rotating_prompt_cache_key_triggers_ps013_without_leaking_key() {
    let (mock_url, _state, mock_tx) = start_mock_upstream().await;
    let trace_path = test_trace_path("ps013_openai_live.jsonl");
    let hash_only_trace = test_trace_path("ps013_openai_hash_only.jsonl");

    let key0 = "tenant-alpha-nonce-0001";
    let key1 = "tenant-alpha-nonce-0002";
    let sys_prompt =
        "You are a deterministic OpenAI agent with a large stable system prompt. ".repeat(120);

    // 1. Standard OpenAI client traffic WITHOUT explicit session headers must stay in `"default"`
    //    so PS013 fires in live proxy AND offline `audit_paths` without leaking raw keys into `session_id` or findings.
    let proxy = start_proxy(ProxyConfig {
        bind_addr: "127.0.0.1:0".to_string(),
        upstream_url: Some(mock_url.clone()),
        trace_out: Some(trace_path.clone()),
        ..ProxyConfig::default()
    })
    .await
    .expect("start proxy");

    let client = reqwest::Client::new();
    for (idx, pck) in [key0, key1].iter().enumerate() {
        let mut messages = vec![json!({"role": "system", "content": sys_prompt})];
        messages.push(json!({"role": "user", "content": "Turn 0"}));
        if idx == 1 {
            messages.push(json!({"role": "assistant", "content": "ok"}));
            messages.push(json!({"role": "user", "content": "Turn 1"}));
        }
        let resp = client
            .post(format!("{}/v1/chat/completions", proxy.url()))
            .json(&json!({
                "model": "gpt-4o",
                "stream": true,
                "prompt_cache_key": pck,
                "messages": messages,
            }))
            .send()
            .await
            .expect("send openai turn");
        assert_eq!(resp.status(), StatusCode::OK);
        let _ = resp.bytes().await.expect("bytes");
    }

    tokio::time::sleep(std::time::Duration::from_millis(30)).await;
    let sessions = proxy.snapshot_sessions().await;
    proxy.shutdown().await.expect("shutdown");

    assert_eq!(
        sessions.len(),
        1,
        "rotating prompt_cache_key without session header must not fragment sessions: {sessions:?}"
    );
    let sess = &sessions[0];
    assert_eq!(sess.session_id, "default");
    assert_eq!(sess.total_turns, 2);
    let ps13 = sess.turns[1]
        .findings
        .iter()
        .find(|f| f.rule_code == "PS013")
        .expect("live proxy must trigger PS013 on rotating OpenAI prompt_cache_key");
    assert_eq!(ps13.json_path, "$.prompt_cache_key");
    assert!(ps13.estimated_wasted_tokens > 0);
    for secret_key in [key0, key1] {
        assert!(!sess.session_id.contains(secret_key));
        assert!(!ps13.explanation.contains(secret_key));
        assert!(!ps13.remediation.contains(secret_key));
    }

    // Re-audit recorded trace via offline production entrypoint `audit_paths`.
    let offline = audit_paths(std::slice::from_ref(&trace_path), &AuditOptions::default())
        .expect("offline audit");
    assert_eq!(offline.sessions.len(), 1);
    assert_eq!(offline.sessions[0].session_id, "default");
    let offline_ps13 = offline.sessions[0].turns[1]
        .findings
        .iter()
        .find(|f| f.rule_code == "PS013")
        .expect("offline audit_paths must reproduce PS013");
    assert_eq!(offline_ps13.json_path, "$.prompt_cache_key");
    assert!(offline_ps13.estimated_wasted_tokens > 0);

    // 2. Hash-only mode must NEVER persist raw `prompt_cache_key` into `session_id` or disk JSONL.
    let hash_proxy = start_proxy(ProxyConfig {
        bind_addr: "127.0.0.1:0".to_string(),
        upstream_url: Some(mock_url),
        hash_only: true,
        trace_out: Some(hash_only_trace.clone()),
        ..ProxyConfig::default()
    })
    .await
    .expect("start hash-only proxy");

    let secret0 = "PRIVATE_TENANT_CACHE_KEY_9991";
    let secret1 = "PRIVATE_TENANT_CACHE_KEY_9992";
    for pck in [secret0, secret1] {
        let resp = client
            .post(format!("{}/v1/chat/completions", hash_proxy.url()))
            .json(&json!({
                "model": "gpt-4o",
                "stream": true,
                "prompt_cache_key": pck,
                "messages": [{"role": "system", "content": sys_prompt}, {"role": "user", "content": "hi"}],
            }))
            .send()
            .await
            .expect("send hash-only openai turn");
        assert_eq!(resp.status(), StatusCode::OK);
        let _ = resp.bytes().await.expect("bytes");
    }

    tokio::time::sleep(std::time::Duration::from_millis(30)).await;
    let hash_sessions = hash_proxy.snapshot_sessions().await;
    hash_proxy.shutdown().await.expect("shutdown hash proxy");
    let _ = mock_tx.send(());

    assert_eq!(hash_sessions.len(), 1);
    assert_eq!(hash_sessions[0].session_id, "default");
    assert!(
        hash_sessions[0].turns[1]
            .findings
            .iter()
            .all(|f| f.rule_code != "PS013"),
        "hash-only must not false-fire PS013"
    );
    let disk_hash_only = fs::read_to_string(&hash_only_trace).expect("read hash-only trace");
    assert!(!disk_hash_only.contains(secret0));
    assert!(!disk_hash_only.contains(secret1));

    let _ = fs::remove_file(&trace_path);
    let _ = fs::remove_file(&hash_only_trace);
}
