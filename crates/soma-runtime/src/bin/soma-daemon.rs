// SPDX-License-Identifier: Apache-2.0
//! Zero-Python native Rust daemon for the Soma online awake runtime.

use std::env;
use std::process;

const DEFAULT_BIND_ADDR: &str = "127.0.0.1:8088";
const DEFAULT_BUNDLE_PATH: &str = ".";
const DEFAULT_DIM: usize = 64;

#[derive(Debug, Clone)]
struct CliConfig {
    bundle: String,
    bind: String,
    dim: usize,
    help: bool,
}

impl Default for CliConfig {
    fn default() -> Self {
        Self {
            bundle: DEFAULT_BUNDLE_PATH.to_string(),
            bind: DEFAULT_BIND_ADDR.to_string(),
            dim: DEFAULT_DIM,
            help: false,
        }
    }
}

fn print_usage() {
    println!(
        "soma-daemon — native Rust online runtime server\n\n\
         USAGE:\n\
         \tsoma-daemon [OPTIONS]\n\n\
         OPTIONS:\n\
         \t--bundle <path>       Path to Soma bundle root (default: .)\n\
         \t--bind <host:port>    HTTP/SSE bind address (default: {DEFAULT_BIND_ADDR})\n\
         \t--dim <usize>         Residual stream hidden dimension (default: {DEFAULT_DIM})\n\
         \t-h, --help            Print this help message and exit"
    );
}

fn parse_args() -> Result<CliConfig, String> {
    let mut cfg = CliConfig::default();
    let mut args = env::args().skip(1);

    while let Some(arg) = args.next() {
        if arg == "-h" || arg == "--help" {
            cfg.help = true;
            return Ok(cfg);
        } else if let Some(val) = arg.strip_prefix("--bundle=") {
            cfg.bundle = val.to_string();
        } else if arg == "--bundle" {
            cfg.bundle = args
                .next()
                .ok_or_else(|| "--bundle requires a <path> value".to_string())?;
        } else if let Some(val) = arg.strip_prefix("--bind=") {
            cfg.bind = val.to_string();
        } else if arg == "--bind" {
            cfg.bind = args
                .next()
                .ok_or_else(|| "--bind requires a <host:port> value".to_string())?;
        } else if let Some(val) = arg.strip_prefix("--dim=") {
            cfg.dim = parse_dim(val)?;
        } else if arg == "--dim" {
            let raw = args
                .next()
                .ok_or_else(|| "--dim requires a <usize> value".to_string())?;
            cfg.dim = parse_dim(&raw)?;
        } else {
            return Err(format!("unknown argument: {arg}"));
        }
    }

    Ok(cfg)
}

fn parse_dim(raw: &str) -> Result<usize, String> {
    let dim = raw
        .parse::<usize>()
        .map_err(|e| format!("invalid --dim value '{raw}': {e}"))?;
    if dim == 0 {
        return Err("--dim must be greater than 0".to_string());
    }
    Ok(dim)
}

#[cfg(feature = "http")]
fn run_daemon(cfg: CliConfig) -> anyhow::Result<()> {
    use std::sync::atomic::Ordering;
    use std::sync::{Arc, Mutex};
    use std::thread;
    use std::time::Duration;

    use soma_runtime::clamp::HandbookClamper;
    use soma_runtime::critic::{BestOfAutoRouter, LiveResidualTap};
    use soma_runtime::pager::CraftPager;
    use soma_runtime::plasticity::RelationalGraph;
    use soma_runtime::server::{GenerateFn, SomaRuntimeServer};

    let pager = Arc::new(CraftPager::open(&cfg.bundle, 8)?);
    let epoch = pager.active_epoch();

    let clamper = Arc::new(Mutex::new(HandbookClamper::from_rules(
        Vec::new(),
        Vec::new(),
        b"soma-daemon",
    )));
    let tap = Arc::new(Mutex::new(LiveResidualTap::with_dim(0, cfg.dim)));
    let graph = Arc::new(Mutex::new(RelationalGraph::new()));
    let router = BestOfAutoRouter::new();
    let generate_fn: GenerateFn =
        Arc::new(|prompt, idx| format!("soma-daemon candidate-{idx}: {prompt}"));

    let server = Arc::new(SomaRuntimeServer::new(
        Arc::clone(&pager),
        clamper,
        tap,
        graph,
        router,
        generate_fn,
    ));
    let handle = Arc::clone(&server).start(&cfg.bind)?;

    println!(
        "soma-daemon listening on {} | epoch_id={} | manifest_hash={} | dim={}",
        handle.addr, epoch.epoch_id, epoch.manifest_hash, cfg.dim
    );

    while !server.shutdown.load(Ordering::Acquire) {
        thread::sleep(Duration::from_millis(250));
    }

    handle.stop();
    Ok(())
}

#[cfg(not(feature = "http"))]
fn run_daemon(_cfg: CliConfig) -> anyhow::Result<()> {
    anyhow::bail!(
        "soma-daemon was compiled without the `http` feature; rebuild with `--features http`"
    );
}

fn main() {
    let cfg = match parse_args() {
        Ok(cfg) => cfg,
        Err(err) => {
            eprintln!("error: {err}");
            eprintln!("run with --help for usage");
            process::exit(2);
        }
    };

    if cfg.help {
        print_usage();
        return;
    }

    if let Err(err) = run_daemon(cfg) {
        eprintln!("soma-daemon failed: {err:#}");
        process::exit(1);
    }
}
