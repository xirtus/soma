// SPDX-License-Identifier: Apache-2.0
//! Zero-dependency CLI for reviewing, inspecting, approving, and dropping
//! staged foraging candidates in a `.soma` bundle's `ReviewQueue`.

use soma_runtime::review_queue::ReviewQueue;
use std::env;
use std::path::PathBuf;
use std::process;

#[derive(Debug, Clone, PartialEq, Eq)]
enum Command {
    Help,
    List { bundle: PathBuf },
    Inspect { bundle: PathBuf, id: String },
    Approve { bundle: PathBuf, id: String },
    Drop { bundle: PathBuf, id: String, reason: String },
}

fn print_usage() {
    println!(
        "soma-review — inspect, approve, or drop staged foraging candidates\n\n\
         USAGE:\n\
         \tsoma-review --bundle <path> list\n\
         \tsoma-review --bundle <path> inspect <id>\n\
         \tsoma-review --bundle <path> approve <id>\n\
         \tsoma-review --bundle <path> drop <id> --reason <text>\n\n\
         OPTIONS:\n\
         \t--bundle <path>     Path to .soma bundle directory (default: .)\n\
         \t--reason <text>     Refutation reason required by `drop`\n\
         \t-h, --help          Print this help message and exit"
    );
}

fn parse_args() -> Result<Command, String> {
    let mut bundle: Option<PathBuf> = None;
    let mut reason: Option<String> = None;
    let mut positional: Vec<String> = Vec::new();
    let mut args = env::args().skip(1);

    while let Some(arg) = args.next() {
        if arg == "-h" || arg == "--help" {
            return Ok(Command::Help);
        } else if let Some(val) = arg.strip_prefix("--bundle=") {
            if val.is_empty() {
                return Err("--bundle requires a non-empty <path>".to_string());
            }
            bundle = Some(PathBuf::from(val));
        } else if arg == "--bundle" {
            let val = args
                .next()
                .ok_or_else(|| "--bundle requires a <path> value".to_string())?;
            bundle = Some(PathBuf::from(val));
        } else if let Some(val) = arg.strip_prefix("--reason=") {
            reason = Some(val.to_string());
        } else if arg == "--reason" {
            let val = args
                .next()
                .ok_or_else(|| "--reason requires a <text> value".to_string())?;
            reason = Some(val);
        } else if arg.starts_with('-') {
            return Err(format!("unknown flag: {arg}"));
        } else {
            positional.push(arg);
        }
    }

    let bundle = bundle.unwrap_or_else(|| PathBuf::from("."));
    let Some(subcmd) = positional.first().map(String::as_str) else {
        return Err("missing subcommand (expected: list, inspect, approve, drop)".to_string());
    };

    match subcmd {
        "list" => {
            if positional.len() != 1 {
                return Err("`list` takes no positional arguments".to_string());
            }
            if reason.is_some() {
                return Err("`--reason` is only valid with `drop`".to_string());
            }
            Ok(Command::List { bundle })
        }
        "inspect" => {
            if positional.len() != 2 {
                return Err("usage: soma-review --bundle <path> inspect <id>".to_string());
            }
            if reason.is_some() {
                return Err("`--reason` is only valid with `drop`".to_string());
            }
            Ok(Command::Inspect {
                bundle,
                id: positional[1].clone(),
            })
        }
        "approve" => {
            if positional.len() != 2 {
                return Err("usage: soma-review --bundle <path> approve <id>".to_string());
            }
            if reason.is_some() {
                return Err("`--reason` is only valid with `drop`".to_string());
            }
            Ok(Command::Approve {
                bundle,
                id: positional[1].clone(),
            })
        }
        "drop" => {
            if positional.len() != 2 {
                return Err(
                    "usage: soma-review --bundle <path> drop <id> --reason <text>".to_string()
                );
            }
            let reason = reason
                .map(|r| r.trim().to_string())
                .filter(|r| !r.is_empty())
                .ok_or_else(|| "`drop` requires --reason <text>".to_string())?;
            Ok(Command::Drop {
                bundle,
                id: positional[1].clone(),
                reason,
            })
        }
        other => Err(format!(
            "unknown subcommand '{other}' (expected: list, inspect, approve, drop)"
        )),
    }
}

fn run(cmd: Command) -> anyhow::Result<()> {
    match cmd {
        Command::Help => {
            print_usage();
        }
        Command::List { bundle } => {
            let queue = ReviewQueue::new(bundle);
            let items = queue.list_staged()?;
            if items.is_empty() {
                println!("No staged candidates.");
                return Ok(());
            }
            for item in items {
                let urls = if item.source_urls.is_empty() {
                    "-".to_string()
                } else {
                    item.source_urls.join(",")
                };
                println!(
                    "[{}] {} | surprise={:.3} | sim_delta_bps={} | verifier_passed={} | blast_radius={} | urls={} | reason={}",
                    item.queue,
                    item.capsule_hash,
                    item.surprise_score,
                    item.sim_delta_bps,
                    item.verifier_passed,
                    item.blast_radius,
                    urls,
                    item.reason
                );
            }
        }
        Command::Inspect { bundle, id } => {
            let queue = ReviewQueue::new(bundle);
            let report = queue.inspect_staged(&id)?;
            print!("{report}");
        }
        Command::Approve { bundle, id } => {
            let queue = ReviewQueue::new(bundle);
            let epoch_id = queue.approve_staged(&id)?;
            println!("Approved {id} -> promoted {epoch_id}");
        }
        Command::Drop { bundle, id, reason } => {
            let queue = ReviewQueue::new(bundle);
            queue.reject_staged(&id, &reason)?;
            println!("Dropped {id}: {reason}");
        }
    }
    Ok(())
}

fn main() {
    let cmd = match parse_args() {
        Ok(cmd) => cmd,
        Err(err) => {
            eprintln!("error: {err}");
            eprintln!("run with --help for usage");
            process::exit(2);
        }
    };

    if let Err(err) = run(cmd) {
        eprintln!("error: {err:#}");
        process::exit(1);
    }
}
