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
    let base_url = format!("http://127.0.0.1:{port}");

    // pre_args: injected before extra_args; env_vars: environment overrides
    let (bin, pre_args, env_vars): (&str, Vec<String>, HashMap<&str, String>) = match client {
        "codex" => {
            // codex ignores OPENAI_BASE_URL / OPENAI_API_KEY entirely.
            // Define a custom provider via -c flags, then select it with
            // model_provider="startcode". The model name is passed separately.
            // Note: the API key field in ModelProviderInfo is `experimental_bearer_token`,
            // not `api_key`. We set a dummy token so codex has something to send;
            // the proxy discards it and adds the real key when forwarding.
            let pre = vec![
                "-c".to_string(),
                r#"model_providers.startcode.name="startcode""#.to_string(),
                "-c".to_string(),
                format!(r#"model_providers.startcode.base_url="{}""#, base_url),
                "-c".to_string(),
                r#"model_providers.startcode.experimental_bearer_token="startcode-proxy""#.to_string(),
                "-c".to_string(),
                r#"model_provider="startcode""#.to_string(),
                "-c".to_string(),
                format!(r#"model="{}""#, model),
            ];
            ("codex", pre, HashMap::new())
        }
        "claude" => {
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
            ("claude", vec![], env)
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
        .args(&pre_args)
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
