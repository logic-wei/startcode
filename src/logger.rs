use std::{
    fs::{File, OpenOptions},
    io::Write,
    path::PathBuf,
    sync::Mutex,
    time::{SystemTime, UNIX_EPOCH},
};

static LOG_FILE: Mutex<Option<File>> = Mutex::new(None);

pub fn init() -> PathBuf {
    let mut path = crate::config::config_path()
        .parent()
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|| PathBuf::from("."));
    path.push("logs");
    let _ = std::fs::create_dir_all(&path);
    path.push(format!("proxy-{}.log", std::process::id()));

    match OpenOptions::new().create(true).append(true).open(&path) {
        Ok(file) => {
            *LOG_FILE.lock().unwrap() = Some(file);
            log_msg("════════════════ session start ════════════════");
        }
        Err(e) => {
            eprintln!("[startcode] Warning: could not open log file {}: {}", path.display(), e);
        }
    }
    path
}

pub fn log_msg(msg: &str) {
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    if let Ok(mut guard) = LOG_FILE.lock() {
        if let Some(ref mut file) = *guard {
            let _ = writeln!(file, "[{ts}] {msg}");
            let _ = file.flush();
        }
    }
}

/// Write a log entry to the log file.
/// Usage: `plog!("[proxy] something happened {}", value);`
#[macro_export]
macro_rules! plog {
    ($($arg:tt)*) => {
        $crate::logger::log_msg(&format!($($arg)*))
    };
}
