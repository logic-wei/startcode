pub mod claude;
pub mod codex;
pub mod convert;

use anyhow::Result;
use axum::{
    extract::Request,
    http::StatusCode,
    middleware::{self, Next},
    response::IntoResponse,
    routing::{any, post},
    Router,
};
use tokio::net::TcpListener;

use crate::config::Config;

#[derive(Clone)]
pub struct AppState {
    pub config: Config,
    pub client: reqwest::Client,
}

async fn log_request(req: Request, next: Next) -> axum::response::Response {
    let method = req.method().clone();
    let path = req.uri().path().to_owned();
    crate::plog!("[proxy] → {} {}", method, path);
    let resp = next.run(req).await;
    crate::plog!("[proxy] ← {} {} ({})", method, path, resp.status());
    resp
}

async fn handle_not_found(req: Request) -> impl IntoResponse {
    crate::plog!("[proxy] 404 unhandled: {} {}", req.method(), req.uri().path());
    (StatusCode::NOT_FOUND, "Not found")
}

/// Start the proxy server on a random available port.
/// Returns the actual port it's listening on.
/// The server runs in a background tokio task.
pub async fn start(config: Config) -> Result<u16> {
    let state = AppState {
        config,
        client: reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(300))
            .build()?,
    };

    let app = Router::new()
        // Health check — claude CLI sends HEAD / on startup
        .route("/", any(|| async { StatusCode::OK }))
        // codex (OpenAI Responses API) — codex appends /responses to base_url,
        // so register both /v1/responses and /responses to handle either form.
        .route("/v1/responses", post(codex::handle))
        .route("/responses", post(codex::handle))
        // claude (Anthropic Messages API)
        .route("/v1/messages", post(claude::handle))
        .route("/v1/messages/count_tokens", post(claude::count_tokens))
        .fallback(handle_not_found)
        .with_state(state)
        .layer(middleware::from_fn(log_request));

    // Bind to port 0 — OS assigns a free port
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let port = listener.local_addr()?.port();

    tokio::spawn(async move {
        axum::serve(listener, app).await.ok();
    });

    Ok(port)
}
