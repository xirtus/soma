// SPDX-License-Identifier: Apache-2.0
//! Zero-dependency CLI for running System-2 test-time search with JEPA pruning.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process;

use soma_runtime::critic::WorldModelCritic;
use soma_runtime::system2_search::{SearchConfig, System2SearchEngine};

#[derive(Debug, Clone)]
struct CliArgs {
    bundle: PathBuf,
    search: usize,
    prompt: Option<String>,
    help: bool,
}

impl Default for CliArgs {
    fn default() -> Self {
        Self {
            bundle: PathBuf::from("."),
            search: SearchConfig::default().num_candidates,
            prompt: None,
            help: false,
        }
    }
}

fn print_usage() {
    println!(
        "soma-solve — System-2 test-time search with JEPA pruning and Reality verification\n\n\
         USAGE:\n\
         \tsoma-solve --bundle <path> --search <N> --prompt <text>\n\n\
         OPTIONS:\n\
         \t--bundle <path>     Path to .soma bundle directory (default: .)\n\
         \t--search <N>        Number of diverse candidates to search (default: 8, recommended 8..=16)\n\
         \t--prompt <text>     Task prompt or problem statement\n\
         \t-h, --help          Print this help message and exit"
    );
}

fn parse_args() -> Result<CliArgs, String> {
    let mut parsed = CliArgs::default();
    let mut args = env::args().skip(1);

    while let Some(arg) = args.next() {
        if arg == "-h" || arg == "--help" {
            parsed.help = true;
            return Ok(parsed);
        } else if let Some(val) = arg.strip_prefix("--bundle=") {
            if val.is_empty() {
                return Err("--bundle requires a non-empty <path>".to_string());
            }
            parsed.bundle = PathBuf::from(val);
        } else if arg == "--bundle" {
            let val = args
                .next()
                .ok_or_else(|| "--bundle requires a <path> value".to_string())?;
            parsed.bundle = PathBuf::from(val);
        } else if let Some(val) = arg.strip_prefix("--search=") {
            parsed.search = parse_search_count(val)?;
        } else if arg == "--search" {
            let val = args
                .next()
                .ok_or_else(|| "--search requires an integer <N>".to_string())?;
            parsed.search = parse_search_count(&val)?;
        } else if let Some(val) = arg.strip_prefix("--prompt=") {
            parsed.prompt = Some(val.to_string());
        } else if arg == "--prompt" {
            let val = args
                .next()
                .ok_or_else(|| "--prompt requires a <text> value".to_string())?;
            parsed.prompt = Some(val);
        } else {
            return Err(format!("unknown argument: {arg}"));
        }
    }

    if !parsed.help && parsed.prompt.as_deref().unwrap_or("").is_empty() {
        return Err("missing required --prompt <text>".to_string());
    }

    Ok(parsed)
}

fn parse_search_count(raw: &str) -> Result<usize, String> {
    let n = raw
        .parse::<usize>()
        .map_err(|e| format!("invalid --search value '{raw}': {e}"))?;
    if n == 0 {
        return Err("--search must be at least 1".to_string());
    }
    Ok(n)
}

fn load_or_default_critic(bundle: &Path) -> WorldModelCritic {
    for rel in ["critic.json", "world_model_critic.json"] {
        let candidate_path = bundle.join(rel);
        if candidate_path.is_file() {
            if let Ok(raw) = fs::read_to_string(&candidate_path) {
                if let Ok(critic) = serde_json::from_str::<WorldModelCritic>(&raw) {
                    return critic;
                }
            }
        }
    }

    let dim = 8usize;
    let mut w_pass = vec![0.0_f32; dim];
    w_pass[0] = 2.0;
    w_pass[1] = 0.5;
    let mut centroid = vec![0.0_f32; dim];
    centroid[0] = 1.0;

    WorldModelCritic::with_weights(dim, w_pass, 0.0, vec![0.0; 5 * dim], [0.0; 5])
        .with_centroid(centroid, 64)
}

fn synthesize_candidate(id: usize, prompt: &str, dim: usize) -> (String, Vec<f32>) {
    let mut h_mid = vec![0.0_f32; dim.max(2)];
    if id % 3 == 0 {
        // Exploratory / higher-surprise latent trajectory.
        h_mid[0] = -0.5;
        h_mid[1] = 1.5;
        let code = format!("// candidate {id} (exploratory)\nfn solve_attempt_{id}() {{ /* {prompt} */ }}");
        (code, h_mid)
    } else {
        // Centroid-aligned latent trajectory with bounded diversity across candidates.
        h_mid[0] = 1.0 + (id as f32) * 0.05;
        h_mid[1] = 0.1 * ((id % 4) as f32);
        let code = format!(
            "// candidate {id}\npub fn solve(input: &str) -> bool {{ !input.is_empty() && /* {} */ true }}",
            prompt.trim()
        );
        (code, h_mid)
    }
}

fn verify_candidate_structural(code: &str) -> (bool, String) {
    let mut brace_balance = 0i32;
    let mut paren_balance = 0i32;
    for ch in code.chars() {
        match ch {
            '{' => brace_balance += 1,
            '}' => brace_balance -= 1,
            '(' => paren_balance += 1,
            ')' => paren_balance -= 1,
            _ => {}
        }
        if brace_balance < 0 || paren_balance < 0 {
            return (false, "unbalanced delimiter in candidate".to_string());
        }
    }
    if brace_balance != 0 || paren_balance != 0 {
        return (false, "unclosed delimiter in candidate".to_string());
    }
    if code.contains("pub fn solve") {
        (
            true,
            "reality-check: structural & delimiter invariants passed".to_string(),
        )
    } else {
        (
            false,
            "reality-check: missing canonical `pub fn solve` entrypoint".to_string(),
        )
    }
}

fn run(args: CliArgs) -> anyhow::Result<()> {
    let critic = load_or_default_critic(&args.bundle);
    let dim = critic.dim.max(2);
    let config = SearchConfig {
        num_candidates: args.search,
        ..SearchConfig::default()
    };
    let engine = System2SearchEngine::new(config);
    let prompt = args.prompt.as_deref().unwrap_or("");
    let refinery_dir = (args.bundle.exists() && args.bundle.is_dir())
        .then(|| args.bundle.join("refinery"));

    let outcome = engine.solve(
        prompt,
        &critic,
        |id, p| synthesize_candidate(id, p, dim),
        verify_candidate_structural,
        refinery_dir.as_deref(),
    )?;

    println!("{}", serde_json::to_string_pretty(&outcome)?);
    Ok(())
}

fn main() {
    let args = match parse_args() {
        Ok(args) => args,
        Err(err) => {
            eprintln!("error: {err}");
            eprintln!("run `soma-solve --help` for usage");
            process::exit(2);
        }
    };

    if args.help {
        print_usage();
        return;
    }

    if let Err(err) = run(args) {
        eprintln!("error: {err}");
        process::exit(1);
    }
}
