// SPDX-License-Identifier: Apache-2.0
//! The verifier runner: runs an external command (the eval suite) as
//! CONTRACT.md's verifier command contract says, and reads the report it wrote.
//!
//! A template names the command with the placeholders `{endpoint}`, `{model}`,
//! `{out}` and `{seed}`, for example
//! `python -m evals.run --endpoint {endpoint} --model {model} --seed {seed} --out {out}`.
//! It is split into arguments the way a POSIX shell would (Python's
//! `shlex.split`), then each argument has its placeholders filled; no shell
//! runs, so a value can never become more than one argument.
//! tests/data/verifier_cases.json holds cases the Python harness answered.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

/// Splits a command line into arguments as a POSIX shell does: whitespace
/// separates, single quotes keep everything, double quotes keep everything but
/// let `\` escape `"` and `\`, and `\` outside quotes takes the next character.
pub fn split(line: &str) -> Result<Vec<String>, String> {
    #[derive(Clone, Copy, PartialEq)]
    enum S {
        Between,
        Word,
        Quote(char),
        Escape,
    }
    let (mut out, mut token, mut quoted, mut state, mut back) = (Vec::new(), String::new(), false, S::Between, S::Word);
    for c in line.chars() {
        match state {
            S::Between | S::Word => {
                if matches!(c, ' ' | '\t' | '\r' | '\n') {
                    if state == S::Word && (!token.is_empty() || quoted) {
                        out.push(core::mem::take(&mut token));
                    }
                    quoted = false;
                    state = S::Between;
                } else if c == '\\' {
                    back = S::Word;
                    state = S::Escape;
                } else if c == '\'' || c == '"' {
                    state = S::Quote(c);
                } else {
                    token.push(c);
                    state = S::Word;
                }
            }
            S::Quote(q) => {
                quoted = true;
                if c == q {
                    state = S::Word;
                } else if c == '\\' && q == '"' {
                    back = state;
                    state = S::Escape;
                } else {
                    token.push(c);
                }
            }
            S::Escape => {
                // Inside double quotes a backslash only escapes a quote or itself.
                if let S::Quote(q) = back {
                    if c != '\\' && c != q {
                        token.push('\\');
                    }
                }
                token.push(c);
                state = back;
            }
        }
    }
    match state {
        S::Quote(_) => Err("No closing quotation".into()),
        S::Escape => Err("No escaped character".into()),
        S::Word if !token.is_empty() || quoted => {
            out.push(token);
            Ok(out)
        }
        _ => Ok(out),
    }
}

/// Fills `{endpoint}`, `{model}`, `{out}` and `{seed}` in one argument; `{{`
/// and `}}` are literal braces. Anything else in braces is an error.
pub fn fill(arg: &str, endpoint: &str, model: &str, out: &str, seed: i64) -> Result<String, String> {
    let (mut res, mut chars) = (String::new(), arg.chars().peekable());
    while let Some(c) = chars.next() {
        match c {
            '{' if chars.peek() == Some(&'{') => {
                chars.next();
                res.push('{');
            }
            '}' if chars.peek() == Some(&'}') => {
                chars.next();
                res.push('}');
            }
            '}' => return Err(format!("{arg}: a lone }} (write }}}} for a brace)")),
            '{' => {
                let mut name = String::new();
                loop {
                    match chars.next() {
                        Some('}') => break,
                        Some(c) => name.push(c),
                        None => return Err(format!("{arg}: a {{ is not closed")),
                    }
                }
                match name.as_str() {
                    "endpoint" => res.push_str(endpoint),
                    "model" => res.push_str(model),
                    "out" => res.push_str(out),
                    "seed" => res.push_str(&format!("{seed}")),
                    _ => return Err(format!("{arg}: unknown placeholder {{{name}}}")),
                }
            }
            c => res.push(c),
        }
    }
    Ok(res)
}

/// The arguments a template runs as.
pub fn argv(template: &str, endpoint: &str, model: &str, out: &str, seed: i64) -> Result<Vec<String>, String> {
    split(template)?.iter().map(|a| fill(a, endpoint, model, out, seed)).collect()
}

/// Checks a template has the placeholders every verifier needs.
pub fn check_template(template: &str) -> Result<(), String> {
    for ph in ["{endpoint}", "{out}"] {
        if !template.contains(ph) {
            return Err(format!("verifier template needs {ph}"));
        }
    }
    Ok(())
}

#[cfg(feature = "std")]
pub use host::CommandVerifier;

#[cfg(feature = "std")]
mod host {
    use super::{argv, check_template};
    use crate::gate::{check_report, Verifier};
    use crate::value::{parse_json, Value};
    use std::io::Read;
    use std::path::PathBuf;
    use std::process::{Command, Stdio};
    use std::time::{Duration, Instant};

    /// Runs the eval suite as an external command and reads the report it wrote.
    pub struct CommandVerifier {
        pub template: String,
        /// Where the command runs; the current folder when `None`.
        pub cwd: Option<PathBuf>,
        pub timeout: Duration,
        /// The whole environment of the command; this process's when `None`.
        pub env: Option<Vec<(String, String)>>,
    }

    impl CommandVerifier {
        /// Six hours of timeout, as the Python harness allows.
        pub fn new(template: &str) -> Result<CommandVerifier, String> {
            check_template(template)?;
            Ok(CommandVerifier { template: template.into(), cwd: None, timeout: Duration::from_secs(6 * 3600), env: None })
        }
    }

    struct Scratch(PathBuf);

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    impl Verifier for CommandVerifier {
        fn run(&self, endpoint: &str, model: &str, seed: i64) -> Result<Value, String> {
            let tmp = Scratch(std::env::temp_dir().join(format!("soma-verify-{}", crate::host::new_id())));
            std::fs::create_dir_all(&tmp.0).map_err(|e| format!("verifier did not complete: {e}"))?;
            let out = tmp.0.join("report.json");
            let args = argv(&self.template, endpoint, model, &out.to_string_lossy(), seed)?;
            let (program, rest) = args.split_first().ok_or("verifier template is empty")?;
            let mut cmd = Command::new(program);
            cmd.args(rest).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::piped());
            if let Some(dir) = &self.cwd {
                cmd.current_dir(dir);
            }
            if let Some(env) = &self.env {
                cmd.env_clear().envs(env.iter().map(|(k, v)| (k, v)));
            }
            let mut child = cmd.spawn().map_err(|e| format!("verifier did not complete: {e}"))?;
            // Drain stderr on its own thread so a chatty command cannot stall on a full pipe.
            let mut pipe = child.stderr.take();
            let reader = std::thread::spawn(move || {
                let mut buf = Vec::new();
                if let Some(p) = pipe.as_mut() {
                    let _ = p.read_to_end(&mut buf);
                }
                String::from_utf8_lossy(&buf).into_owned()
            });
            let (start, mut nap) = (Instant::now(), Duration::from_millis(2));
            let status = loop {
                match child.try_wait() {
                    Ok(Some(s)) => break s,
                    Ok(None) if start.elapsed() >= self.timeout => {
                        let _ = child.kill();
                        let _ = child.wait();
                        return Err(format!("verifier did not complete: timed out after {} seconds", self.timeout.as_secs_f64()));
                    }
                    Ok(None) => {
                        std::thread::sleep(nap);
                        nap = (nap * 2).min(Duration::from_millis(200));
                    }
                    Err(e) => return Err(format!("verifier did not complete: {e}")),
                }
            };
            let stderr = reader.join().unwrap_or_default();
            if !status.success() {
                let code = status.code().map(|c| c.to_string()).unwrap_or_else(|| "on a signal".into());
                let tail: Vec<char> = stderr.trim().chars().collect();
                let tail: String = tail[tail.len().saturating_sub(2000)..].iter().collect();
                return Err(format!("verifier exited {code}: {tail}"));
            }
            let text = std::fs::read_to_string(&out).map_err(|_| "verifier exited 0 but wrote no report".to_string())?;
            let doc = parse_json(&text).map_err(|e| format!("verifier wrote an invalid report: {e}"))?;
            check_report(&doc).map_err(|e| format!("verifier wrote an invalid report: {e}"))?;
            Ok(doc)
        }
    }
}
