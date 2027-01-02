use std::collections::{BTreeMap, VecDeque};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
#[cfg(all(feature = "rustcrypto-tls", not(feature = "ring-tls")))]
use std::sync::Once;
use std::time::{Duration, Instant};

use axum::Router;
use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderMap, HeaderName, HeaderValue, Method, StatusCode, Uri};
use axum::response::Response;
use axum::routing::any;
use bytes::Bytes;
use chrono::Utc;
use futures_util::StreamExt;
use prefixscope_core::{
    NormalizedTurn, PrefixDiffEngine, SessionReport, TurnReport, preserve_order_json_string,
};
use prefixscope_harnesses::raw::truncate_json_path_to_root;
use prefixscope_harnesses::{RawRecordMeta, RawTraceRecord};
use serde_json::{Value, json};
use thiserror::Error;
use tokio::fs::{File, OpenOptions};
use tokio::io::AsyncWriteExt;
use tokio::net::TcpListener;
use tokio::sync::{Mutex, mpsc, oneshot};
use tokio::task::JoinHandle;
use tokio_stream::wrappers::ReceiverStream;

use crate::{
    InspectRequest, ProxyConfig, Stabilizer, TurnInspector, redact_headers_to_map,
    scrub_secrets_in_text, scrub_secrets_in_value, scrub_segment_secrets,
};

/// Bounded head window retained for early SSE events (`message_start`) and JSON responses (128 KiB).
const MAX_TAP_HEAD_BYTES: usize = 128 * 1024;
/// Bounded rolling tail window retained for end-of-stream usage events (128 KiB).
const MAX_TAP_TAIL_BYTES: usize = 128 * 1024;
const MAX_TAP_TAIL_HALF: usize = MAX_TAP_TAIL_BYTES / 2;

/// Maximum response bytes retained in constant memory by the streaming SSE tap (256 KiB total:
/// 128 KiB head + 128 KiB rolling tail, capturing usage even on >2 MiB streams).
pub const MAX_TAP_BYTES: usize = MAX_TAP_HEAD_BYTES + MAX_TAP_TAIL_BYTES;

/// Maximum distinct sessions tracked in memory before FIFO eviction.
pub const MAX_TRACKED_SESSIONS: usize = 1024;

/// Maximum per-request overhead timing samples retained in the ring buffer.
pub const MAX_OVERHEAD_SAMPLES: usize = 10_000;

/// Maximum incoming request body size accepted by the proxy (32 MiB).
const MAX_REQUEST_BYTES: usize = 32 * 1024 * 1024;

const HOP_BY_HOP_REQUEST_HEADERS: &[&str] = &[
    "host",
    "content-length",
    "transfer-encoding",
    "connection",
    "keep-alive",
    "proxy-connection",
    "te",
    "trailer",
    "upgrade",
    "accept-encoding",
];

const HOP_BY_HOP_RESPONSE_HEADERS: &[&str] = &[
    "transfer-encoding",
    "connection",
    "keep-alive",
    "proxy-connection",
    "te",
    "trailer",
    "upgrade",
];

#[cfg(all(feature = "rustcrypto-tls", not(feature = "ring-tls")))]
static TLS_PROVIDER_INIT: Once = Once::new();

#[cfg(all(feature = "rustcrypto-tls", not(feature = "ring-tls")))]
fn init_tls_provider() {
    TLS_PROVIDER_INIT.call_once(|| {
        let _ = rustls_rustcrypto::provider().install_default();
    });
}

#[cfg(not(all(feature = "rustcrypto-tls", not(feature = "ring-tls"))))]
fn init_tls_provider() {}

/// Errors produced while starting or running the `prefixscope` HTTP/SSE proxy.
#[derive(Debug, Error)]
pub enum ProxyError {
    #[error("failed to bind proxy listener on `{addr}`: {source}")]
    Bind {
        addr: String,
        #[source]
        source: std::io::Error,
    },
    #[error("failed to build HTTP client: {0}")]
    Client(#[from] reqwest::Error),
    #[error("failed to open trace output file `{path}`: {source}")]
    TraceIo {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("rejected unsafe request path `{0}`")]
    InvalidPath(String),
    #[error("cannot determine upstream base URL for path `{0}` (pass --upstream <url>)")]
    UnknownRoute(String),
    #[error("proxy server task failed: {0}")]
    Serve(String),
}

/// Rejects path traversal (`..` segments), percent-encoded dot escapes (`%2e` / `%2E`),
/// and backslashes (`\` / `%5c` / `%5C`) before upstream URL assembly.
pub fn validate_request_path(path: &str) -> Result<(), ProxyError> {
    if !path.starts_with('/') {
        return Err(ProxyError::InvalidPath(scrub_secrets_in_text(path)));
    }
    let lower = path.to_ascii_lowercase();
    if path.contains('\\') || lower.contains("%2e") || lower.contains("%5c") {
        return Err(ProxyError::InvalidPath(scrub_secrets_in_text(path)));
    }
    for segment in path.split('/') {
        if segment == ".." {
            return Err(ProxyError::InvalidPath(scrub_secrets_in_text(path)));
        }
    }
    Ok(())
}

/// Resolves the upstream base URL for `path` using either `config.upstream_url` or
/// strict-boundary automatic provider route matching.
pub fn resolve_upstream_base(config: &ProxyConfig, path: &str) -> Result<String, ProxyError> {
    validate_request_path(path)?;

    if let Some(explicit) = &config.upstream_url {
        let trimmed = explicit.trim().trim_end_matches('/');
        if !trimmed.is_empty() {
            return Ok(trimmed.to_string());
        }
    }

    if path == "/v1/messages" || path.starts_with("/v1/messages/") {
        return Ok("https://api.anthropic.com".to_string());
    }
    if path == "/v1/chat/completions"
        || path.starts_with("/v1/chat/completions/")
        || path == "/v1/responses"
        || path.starts_with("/v1/responses/")
    {
        return Ok("https://api.openai.com".to_string());
    }
    if path == "/v1beta" || path.starts_with("/v1beta/") {
        return Ok("https://generativelanguage.googleapis.com".to_string());
    }

    Err(ProxyError::UnknownRoute(scrub_secrets_in_text(path)))
}

#[derive(Default)]
struct SessionTracker {
    provider: String,
    model: String,
    last_turn: Option<NormalizedTurn>,
    last_raw_turn: Option<NormalizedTurn>,
    reports: Vec<TurnReport>,
}

#[derive(Default)]
struct SessionStore {
    map: BTreeMap<String, SessionTracker>,
    order: VecDeque<String>,
}

impl SessionStore {
    fn get_or_insert(&mut self, session_id: &str) -> &mut SessionTracker {
        if !self.map.contains_key(session_id) {
            while self.map.len() >= MAX_TRACKED_SESSIONS {
                if let Some(oldest) = self.order.pop_front() {
                    self.map.remove(&oldest);
                } else {
                    break;
                }
            }
            self.order.push_back(session_id.to_string());
            self.map
                .insert(session_id.to_string(), SessionTracker::default());
        }
        self.map
            .get_mut(session_id)
            .expect("inserted session exists")
    }
}

/// Constant-memory streaming response tap retaining both a 128 KiB head buffer (for early SSE
/// events such as Anthropic `message_start` and standard JSON bodies) and a 128 KiB rolling tail
/// buffer (so late SSE `usage` / `message_delta` / `usageMetadata` events are never dropped on
/// streams exceeding 2 MiB).
struct BoundedSseTap {
    head: Vec<u8>,
    prev_tail: Vec<u8>,
    curr_tail: Vec<u8>,
    overflowed: bool,
}

impl BoundedSseTap {
    fn new() -> Self {
        Self {
            head: Vec::with_capacity(4096),
            prev_tail: Vec::new(),
            curr_tail: Vec::new(),
            overflowed: false,
        }
    }

    fn push(&mut self, chunk: &[u8]) {
        if chunk.is_empty() {
            return;
        }
        if !self.overflowed {
            if self.head.len().saturating_add(chunk.len()) <= MAX_TAP_HEAD_BYTES {
                self.head.extend_from_slice(chunk);
                return;
            }
            let remaining = MAX_TAP_HEAD_BYTES.saturating_sub(self.head.len());
            self.head.extend_from_slice(&chunk[..remaining]);
            self.overflowed = true;
            self.push_tail(&chunk[remaining..]);
        } else {
            self.push_tail(chunk);
        }
    }

    fn push_tail(&mut self, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        if data.len() >= MAX_TAP_TAIL_BYTES {
            self.prev_tail.clear();
            self.curr_tail.clear();
            let tail_slice = &data[data.len() - MAX_TAP_TAIL_BYTES..];
            self.prev_tail
                .extend_from_slice(&tail_slice[..MAX_TAP_TAIL_HALF]);
            self.curr_tail
                .extend_from_slice(&tail_slice[MAX_TAP_TAIL_HALF..]);
            return;
        }
        if data.len() >= MAX_TAP_TAIL_HALF {
            let keep_prev = MAX_TAP_TAIL_BYTES.saturating_sub(data.len());
            let mut combined_prev = Vec::with_capacity(keep_prev);
            let existing_len = self.prev_tail.len().saturating_add(self.curr_tail.len());
            let skip = existing_len.saturating_sub(keep_prev);
            if skip < self.prev_tail.len() {
                combined_prev.extend_from_slice(&self.prev_tail[skip..]);
                combined_prev.extend_from_slice(&self.curr_tail);
            } else {
                let curr_skip = skip.saturating_sub(self.prev_tail.len());
                if curr_skip < self.curr_tail.len() {
                    combined_prev.extend_from_slice(&self.curr_tail[curr_skip..]);
                }
            }
            self.prev_tail = combined_prev;
            self.curr_tail.clear();
            self.curr_tail.extend_from_slice(data);
            return;
        }
        if self.curr_tail.len().saturating_add(data.len()) > MAX_TAP_TAIL_HALF {
            std::mem::swap(&mut self.prev_tail, &mut self.curr_tail);
            self.curr_tail.clear();
        }
        self.curr_tail.extend_from_slice(data);
    }

    fn into_bytes(mut self) -> Vec<u8> {
        if !self.overflowed {
            return self.head;
        }
        let mut tail = Vec::with_capacity(self.prev_tail.len() + self.curr_tail.len());
        tail.extend_from_slice(&self.prev_tail);
        tail.extend_from_slice(&self.curr_tail);

        // Align tail start to the next newline boundary so truncated mid-line SSE fragments
        // cannot corrupt the first complete `data:` event in the tail window.
        let tail_start = tail
            .iter()
            .position(|&b| b == b'\n')
            .map_or(0, |pos| pos.saturating_add(1));

        self.head.extend_from_slice(b"\n\n");
        if tail_start < tail.len() {
            self.head.extend_from_slice(&tail[tail_start..]);
        }
        self.head
    }
}

struct ProxyState {
    config: ProxyConfig,
    client: reqwest::Client,
    inspector: TurnInspector,
    stabilizer: Stabilizer,
    sessions: Mutex<SessionStore>,
    trace_writer: Option<Mutex<File>>,
    overhead_micros: Mutex<VecDeque<u64>>,
}

/// Running proxy handle returned by [`start_proxy`], providing bound address, live session
/// diagnostics, latency measurements, and clean graceful shutdown.
pub struct ProxyHandle {
    addr: SocketAddr,
    shutdown_tx: Option<oneshot::Sender<()>>,
    join_handle: Option<JoinHandle<Result<(), ProxyError>>>,
    state: Arc<ProxyState>,
}

impl ProxyHandle {
    /// Returns the actual local socket address the proxy is bound to (useful with port `0`).
    #[must_use]
    pub const fn addr(&self) -> SocketAddr {
        self.addr
    }

    /// Returns the HTTP base URL of the running proxy (e.g. `http://127.0.0.1:8787`).
    #[must_use]
    pub fn url(&self) -> String {
        format!("http://{}", self.addr)
    }

    /// Snapshots aggregated `SessionReport`s observed across all proxied sessions so far.
    pub async fn snapshot_sessions(&self) -> Vec<SessionReport> {
        let guard = self.state.sessions.lock().await;
        guard
            .map
            .iter()
            .map(|(sid, tracker)| {
                PrefixDiffEngine::summarize_session(
                    sid.clone(),
                    tracker.provider.clone(),
                    tracker.model.clone(),
                    tracker.reports.clone(),
                )
            })
            .collect()
    }

    /// Returns recorded per-request proxy processing overhead in microseconds.
    pub async fn overhead_micros(&self) -> Vec<u64> {
        self.state
            .overhead_micros
            .lock()
            .await
            .iter()
            .copied()
            .collect()
    }

    /// Gracefully stops the proxy server and flushes any open trace file.
    pub async fn shutdown(mut self) -> Result<(), ProxyError> {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
        if let Some(handle) = self.join_handle.take() {
            handle
                .await
                .map_err(|e| ProxyError::Serve(e.to_string()))??;
        }
        if let Some(writer) = &self.state.trace_writer {
            let mut f = writer.lock().await;
            let _ = f.flush().await;
        }
        Ok(())
    }
}

/// Starts the transparent async streaming HTTP/SSE proxy and returns a [`ProxyHandle`].
pub async fn start_proxy(config: ProxyConfig) -> Result<ProxyHandle, ProxyError> {
    init_tls_provider();

    // Disable automatic redirects so 3xx responses pass transparently to the caller without
    // forwarding sensitive Authorization/API-key headers across hosts (SSRF defense).
    let client = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .tcp_nodelay(true)
        .pool_max_idle_per_host(32)
        .connect_timeout(Duration::from_secs(15))
        .build()?;

    let trace_writer = if let Some(path) = &config.trace_out {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            tokio::fs::create_dir_all(parent)
                .await
                .map_err(|source| ProxyError::TraceIo {
                    path: path.clone(),
                    source,
                })?;
        }
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .await
            .map_err(|source| ProxyError::TraceIo {
                path: path.clone(),
                source,
            })?;
        Some(Mutex::new(file))
    } else {
        None
    };

    let listener = TcpListener::bind(&config.bind_addr)
        .await
        .map_err(|source| ProxyError::Bind {
            addr: config.bind_addr.clone(),
            source,
        })?;
    let addr = listener.local_addr().map_err(|source| ProxyError::Bind {
        addr: config.bind_addr.clone(),
        source,
    })?;

    let stabilizer = Stabilizer::new(config.sort_tool_array);
    let state = Arc::new(ProxyState {
        config,
        client,
        inspector: TurnInspector::default(),
        stabilizer,
        sessions: Mutex::new(SessionStore::default()),
        trace_writer,
        overhead_micros: Mutex::new(VecDeque::with_capacity(256)),
    });

    let app = Router::new()
        .fallback(any(proxy_handler))
        .with_state(Arc::clone(&state));

    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();

    let join_handle = tokio::spawn(async move {
        axum::serve(listener, app)
            .with_graceful_shutdown(async move {
                let _ = shutdown_rx.await;
            })
            .await
            .map_err(|e| ProxyError::Serve(e.to_string()))
    });

    Ok(ProxyHandle {
        addr,
        shutdown_tx: Some(shutdown_tx),
        join_handle: Some(join_handle),
        state,
    })
}

async fn proxy_handler(
    State(state): State<Arc<ProxyState>>,
    method: Method,
    uri: Uri,
    headers: HeaderMap,
    body: Body,
) -> Response {
    let req_start = Instant::now();
    let path_only = uri.path().to_string();
    let path_and_query = uri
        .path_and_query()
        .map(|pq| pq.as_str().to_string())
        .unwrap_or_else(|| path_only.clone());

    if method == Method::GET && path_only == "/_prefixscope/health" {
        return json_response(StatusCode::OK, &json!({"status": "ok"}));
    }

    if let Err(err) = validate_request_path(&path_only) {
        return json_response(
            StatusCode::BAD_REQUEST,
            &json!({"error": "invalid_request_path", "message": scrub_secrets_in_text(&err.to_string())}),
        );
    }

    let upstream_base = match resolve_upstream_base(&state.config, &path_only) {
        Ok(base) => base,
        Err(err @ ProxyError::InvalidPath(_)) => {
            return json_response(
                StatusCode::BAD_REQUEST,
                &json!({"error": "invalid_request_path", "message": scrub_secrets_in_text(&err.to_string())}),
            );
        }
        Err(err) => {
            return json_response(
                StatusCode::BAD_GATEWAY,
                &json!({"error": "prefixscope_routing_error", "message": scrub_secrets_in_text(&err.to_string())}),
            );
        }
    };

    let raw_body_bytes = match axum::body::to_bytes(body, MAX_REQUEST_BYTES).await {
        Ok(b) => b,
        Err(err) => {
            return json_response(
                StatusCode::BAD_REQUEST,
                &json!({"error": "invalid_request_body", "message": scrub_secrets_in_text(&err.to_string())}),
            );
        }
    };

    let parsed_raw_json: Option<Value> = if raw_body_bytes.is_empty() {
        None
    } else {
        serde_json::from_slice::<Value>(&raw_body_bytes).ok()
    };

    let (forward_bytes, forward_json) = if state.config.stabilize
        && let Some(ref raw_val) = parsed_raw_json
    {
        let stabilized = state.stabilizer.stabilize(raw_val);
        let bytes = Bytes::from(preserve_order_json_string(&stabilized).into_bytes());
        (bytes, Some(stabilized))
    } else {
        (raw_body_bytes.clone(), parsed_raw_json.clone())
    };

    let upstream_url = format!("{upstream_base}{path_and_query}");
    let mut upstream_req = state.client.request(method.clone(), &upstream_url);

    for (name, value) in &headers {
        let lower = name.as_str().to_ascii_lowercase();
        if HOP_BY_HOP_REQUEST_HEADERS.contains(&lower.as_str()) {
            continue;
        }
        upstream_req = upstream_req.header(name, value);
    }

    if !forward_bytes.is_empty() {
        upstream_req = upstream_req.body(forward_bytes);
    }

    let pre_upstream_us = req_start.elapsed().as_micros() as u64;

    let upstream_resp = match upstream_req.send().await {
        Ok(resp) => resp,
        Err(err) => {
            return json_response(
                StatusCode::BAD_GATEWAY,
                &json!({
                    "error": "upstream_unreachable",
                    "message": scrub_secrets_in_text(&err.to_string())
                }),
            );
        }
    };

    let resp_status = upstream_resp.status();
    let resp_headers = upstream_resp.headers().clone();

    let mut out_builder = Response::builder().status(resp_status);
    for (name, value) in &resp_headers {
        let lower = name.as_str().to_ascii_lowercase();
        if HOP_BY_HOP_RESPONSE_HEADERS.contains(&lower.as_str()) {
            continue;
        }
        if let (Ok(hn), Ok(hv)) = (
            HeaderName::from_bytes(name.as_str().as_bytes()),
            HeaderValue::from_bytes(value.as_bytes()),
        ) {
            out_builder = out_builder.header(hn, hv);
        }
    }

    let (tx, rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(64);
    let state_for_task = Arc::clone(&state);
    let req_headers_for_task = headers;
    let path_for_task = path_and_query;
    let raw_json_for_task = parsed_raw_json;
    let forward_json_for_task = forward_json;

    tokio::spawn(async move {
        let mut upstream_stream = upstream_resp.bytes_stream();
        let mut tap = BoundedSseTap::new();
        let mut tap_copy_us: u64 = 0;

        while let Some(chunk_res) = upstream_stream.next().await {
            match chunk_res {
                Ok(chunk) => {
                    let t0 = Instant::now();
                    tap.push(&chunk);
                    tap_copy_us = tap_copy_us.saturating_add(t0.elapsed().as_micros() as u64);
                    if tx.send(Ok(chunk)).await.is_err() {
                        break;
                    }
                }
                Err(err) => {
                    let _ = tx
                        .send(Err(std::io::Error::other(scrub_secrets_in_text(
                            &err.to_string(),
                        ))))
                        .await;
                    break;
                }
            }
        }

        let post_start = Instant::now();
        let tap_bytes = tap.into_bytes();
        if let Some(ref fwd_body) = forward_json_for_task {
            finalize_turn(
                &state_for_task,
                &path_for_task,
                &req_headers_for_task,
                raw_json_for_task.as_ref(),
                fwd_body,
                &tap_bytes,
                pre_upstream_us.saturating_add(tap_copy_us),
            )
            .await;
        }
        let total_overhead_us = pre_upstream_us
            .saturating_add(tap_copy_us)
            .saturating_add(post_start.elapsed().as_micros() as u64);
        {
            let mut samples = state_for_task.overhead_micros.lock().await;
            if samples.len() >= MAX_OVERHEAD_SAMPLES {
                samples.pop_front();
            }
            samples.push_back(total_overhead_us);
        }
        drop(tx);
    });

    let stream = ReceiverStream::new(rx);
    out_builder
        .body(Body::from_stream(stream))
        .unwrap_or_else(|_| {
            json_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                &json!({"error": "response_build_failed"}),
            )
        })
}

async fn finalize_turn(
    state: &ProxyState,
    path_and_query: &str,
    headers: &HeaderMap,
    raw_body: Option<&Value>,
    forwarded_body: &Value,
    tap_buf: &[u8],
    elapsed_before_finalize_us: u64,
) {
    let timestamp = Utc::now();
    let session_id = extract_session_id(headers, forwarded_body);
    let resp_slice = if tap_buf.is_empty() {
        None
    } else {
        Some(tap_buf)
    };

    let mut sessions = state.sessions.lock().await;
    let tracker = sessions.get_or_insert(&session_id);
    let turn_index = tracker.reports.len();

    let Some((turn, report)) = state.inspector.inspect_turn(&InspectRequest {
        path: path_and_query,
        headers,
        session_id: &session_id,
        turn_index,
        timestamp,
        request_body: forwarded_body,
        response_bytes: resp_slice,
        prev: tracker.last_turn.as_ref(),
        hash_only: state.config.hash_only,
    }) else {
        return;
    };

    // When `--stabilize` is active, also inspect the unstabilized payload to log whether
    // stabilization eliminated a cache bust (e.g. PS002 tool JSON key-order drift).
    let (stabilized_diff_eliminated, raw_divergence_path) = if state.config.stabilize
        && let Some(raw_val) = raw_body
    {
        if let Some((raw_turn, raw_rep)) = state.inspector.inspect_turn(&InspectRequest {
            path: path_and_query,
            headers,
            session_id: &session_id,
            turn_index,
            timestamp,
            request_body: raw_val,
            response_bytes: resp_slice,
            prev: tracker.last_raw_turn.as_ref(),
            hash_only: state.config.hash_only,
        }) {
            let raw_div_path = raw_rep.divergence.as_ref().map(|d| {
                if state.config.hash_only {
                    truncate_json_path_to_root(&d.json_path)
                } else {
                    scrub_secrets_in_text(&d.json_path)
                }
            });
            let eliminated = raw_div_path.is_some() && report.divergence.is_none();
            tracker.last_raw_turn = Some(raw_turn);
            (Some(eliminated), raw_div_path)
        } else {
            (None, None)
        }
    } else {
        (None, None)
    };

    tracker.provider = turn.provider.clone();
    tracker.model = turn.model.clone();
    tracker.last_turn = Some(turn.clone());
    tracker.reports.push(report);
    drop(sessions);

    if let Some(writer) = &state.trace_writer {
        let safe_headers = redact_headers_to_map(headers);
        let safe_path = scrub_secrets_in_text(path_and_query);

        // Recursively scrub secrets inside JSON request/segments before persisting to `.jsonl`.
        let persisted_turn = if state.config.hash_only {
            turn
        } else {
            let mut scrubbed = turn;
            scrubbed.session_id = scrub_secrets_in_text(&scrubbed.session_id);
            scrubbed.raw_request = scrubbed.raw_request.as_ref().map(scrub_secrets_in_value);
            scrubbed.segments = scrubbed
                .segments
                .iter()
                .map(scrub_segment_secrets)
                .collect();
            scrubbed
        };

        let record = RawTraceRecord::from_turn(
            &persisted_turn,
            RawRecordMeta {
                path: Some(safe_path),
                redacted_headers: safe_headers,
                hash_only: state.config.hash_only,
                stabilized: state.config.stabilize,
                stabilized_diff_eliminated,
                raw_divergence_path,
                proxy_overhead_us: Some(elapsed_before_finalize_us),
            },
        );

        if let Ok(mut line) = serde_json::to_string(&record) {
            line.push('\n');
            let mut file = writer.lock().await;
            let _ = file.write_all(line.as_bytes()).await;
            let _ = file.flush().await;
        }
    }
}

fn extract_session_id(headers: &HeaderMap, body: &Value) -> String {
    for key in [
        "x-prefixscope-session",
        "x-session-id",
        "anthropic-session-id",
        "x-thread-id",
    ] {
        if let Some(val) = headers.get(key).and_then(|v| v.to_str().ok())
            && !val.trim().is_empty()
        {
            return scrub_secrets_in_text(val.trim());
        }
    }

    if let Some(sid) = body
        .get("metadata")
        .and_then(|m| m.get("session_id").or_else(|| m.get("user_id")))
        .and_then(Value::as_str)
        && !sid.trim().is_empty()
    {
        return scrub_secrets_in_text(sid.trim());
    }

    // Do not fall back to `prompt_cache_key`: rotating keys must stay in one session so PS013
    // can detect them, and raw routing keys must never be copied into `session_id` / `--hash-only` traces.
    "default".to_string()
}

fn json_response(status: StatusCode, payload: &Value) -> Response {
    let body = serde_json::to_string(payload).unwrap_or_else(|_| "{}".to_string());
    Response::builder()
        .status(status)
        .header("content-type", "application/json")
        .body(Body::from(body))
        .expect("valid json error response")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regression_h10_session_store_evicts_fifo_at_max_capacity() {
        let mut store = SessionStore::default();
        for i in 0..(MAX_TRACKED_SESSIONS + 50) {
            let sid = format!("sess-{i}");
            let _ = store.get_or_insert(&sid);
        }
        assert_eq!(store.map.len(), MAX_TRACKED_SESSIONS);
        assert!(!store.map.contains_key("sess-0"));
        assert!(
            store
                .map
                .contains_key(&format!("sess-{}", MAX_TRACKED_SESSIONS + 49))
        );
    }

    #[test]
    fn regression_h10_bounded_sse_tap_preserves_head_and_tail_on_4mib_stream() {
        let mut tap = BoundedSseTap::new();
        tap.push(b"event: message_start\ndata: {\"head\":true}\n\n");
        let chunk = vec![b'a'; 64 * 1024];
        for _ in 0..64 {
            tap.push(&chunk);
            tap.push(b"\n");
        }
        tap.push(b"event: message_delta\ndata: {\"tail\":true}\n\n");
        let bytes = tap.into_bytes();
        assert!(bytes.len() <= MAX_TAP_BYTES + 16);
        let text = String::from_utf8_lossy(&bytes);
        assert!(text.contains("\"head\":true"));
        assert!(text.contains("\"tail\":true"));
    }
}
