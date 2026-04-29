use anyhow::{bail, Context, Result};
use std::{
    collections::HashMap,
    path::PathBuf,
    process::{Child, Command, Stdio},
};

fn find_binary(name: &str) -> Option<PathBuf> {
    std::env::var_os("PATH").and_then(|path_var| {
        std::env::split_paths(&path_var)
            .filter_map(|dir| {
                let full = dir.join(name);
                if full.is_file() { Some(full) } else { None }
            })
            .next()
    })
}

pub fn launch(client: &str, port: u16, model: &str, extra_args: &[String]) -> Result<Child> {
    let (bin, env_vars): (&str, HashMap<&str, String>) = match client {
        "codex" => {
            let mut env = HashMap::new();
            env.insert("OPENAI_BASE_URL", format!("http://127.0.0.1:{port}"));
            env.insert("OPENAI_API_KEY", "startcode-proxy".to_string());
            ("codex", env)
        }
        "claude" => {
            let base_url = format!("http://127.0.0.1:{port}");
            let mut env = HashMap::new();
            env.insert("ANTHROPIC_BASE_URL", base_url.clone());
            env.insert("ANTHROPIC_AUTH_TOKEN", "startcode-proxy".to_string());
            // Pin all model tiers to the configured backend model so the CLI
            // never tries to route to a different model endpoint.
            env.insert("ANTHROPIC_MODEL", model.to_string());
            env.insert("ANTHROPIC_SMALL_FAST_MODEL", model.to_string());
            env.insert("ANTHROPIC_DEFAULT_OPUS_MODEL", model.to_string());
            env.insert("ANTHROPIC_DEFAULT_SONNET_MODEL", model.to_string());
            env.insert("ANTHROPIC_DEFAULT_HAIKU_MODEL", model.to_string());
            ("claude", env)
        }
        _ => bail!("Unknown client: {}", client),
    };

    if find_binary(bin).is_none() {
        bail!(
            "'{}' not found in PATH.\nPlease install it first:\n  {}",
            bin,
            install_hint(bin)
        );
    }

    let child = Command::new(bin)
        .args(extra_args)
        .envs(&env_vars)
        .stdin(Stdio::inherit())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .spawn()
        .with_context(|| format!("Failed to launch {}", bin))?;

    Ok(child)
}

fn install_hint(bin: &str) -> &'static str {
    match bin {
        "codex" => "npm install -g @openai/codex",
        "claude" => "npm install -g @anthropic-ai/claude-code",
        _ => "check the documentation",
    }
}
