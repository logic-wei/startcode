mod config;
mod launcher;
mod logger;
mod proxy;
mod tui;

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(
    name = "startcode",
    about = "Code agent launcher — converts Chat Completion API to each agent's native protocol",
    version
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Launch codex (OpenAI Codex CLI) with a Chat Completion backend
    Codex {
        /// Extra arguments forwarded to codex
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },
    /// Launch claude (Anthropic Claude CLI) with a Chat Completion backend
    Claude {
        /// Extra arguments forwarded to claude
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },
    /// Open the configuration TUI
    Config,
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Command::Config => {
            let existing = config::load()?;
            match tui::run(existing)? {
                Some(cfg) => {
                    config::save(&cfg)?;
                    eprintln!("Configuration saved to {}", config::config_path().display());
                }
                None => eprintln!("Configuration cancelled."),
            }
        }

        Command::Codex { args } => run_client("codex", &args).await?,
        Command::Claude { args } => run_client("claude", &args).await?,
    }

    Ok(())
}

async fn run_client(client: &str, extra_args: &[String]) -> Result<()> {
    // Load or initialise config
    let cfg = match config::load()? {
        Some(c) if !c.backend.api_key.is_empty() => c,
        existing => {
            eprintln!("No configuration found. Opening setup…");
            match tui::run(existing)? {
                Some(c) => {
                    config::save(&c)?;
                    c
                }
                None => bail!("Configuration is required to continue."),
            }
        }
    };

    // Start proxy
    let log_path = logger::init();
    eprintln!("[startcode] Log: {}", log_path.display());
    let port = proxy::start(cfg.clone()).await.context("Failed to start proxy server")?;
    eprintln!("[startcode] Proxy listening on 127.0.0.1:{port} → {client}");

    // Launch the client
    let mut child = launcher::launch(client, port, &cfg.backend.model, extra_args)?;

    // Wait for it to finish
    let status = child.wait().context("Failed to wait for client process")?;
    if !status.success() {
        std::process::exit(status.code().unwrap_or(1));
    }

    Ok(())
}

