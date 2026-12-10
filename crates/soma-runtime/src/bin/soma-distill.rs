// SPDX-License-Identifier: Apache-2.0
//! Pure-`std` CLI entrypoint for the Soma System-2 -> System-1 Distillation Factory.

use std::env;
use std::path::PathBuf;
use std::process;

use soma_runtime::distill_factory::run_distill_campaign;

#[derive(Debug, Clone, Default)]
struct CliArgs {
    source: Option<PathBuf>,
    verifier: Option<String>,
    organ: Option<String>,
    out: Option<PathBuf>,
    bundle: Option<PathBuf>,
    help: bool,
}

fn print_usage() {
    println!(
        "soma-distill — Harvest, skeletonize, verify, and crystallize 16 KB EGM organs\n\n\
         USAGE:\n\
         \tsoma-distill --source <path> --verifier <cargo|blender-bmesh|game-tick> --organ <name> --out <dir> [--bundle <dir>]\n\n\
         OPTIONS:\n\
         \t--source <path>                               JSONL trace file or directory (JSONL / Git repo)\n\
         \t--verifier <cargo|blender-bmesh|game-tick>    Reality verifier gate name\n\
         \t--organ <name>                                Target 16 KB EGM organ name (e.g., egm_blender_mesh)\n\
         \t--out <dir>                                   Output directory for <organ>.egm.safetensors, capsule.json, and distill_70_30.jsonl\n\
         \t--bundle <dir>                                Optional .soma bundle directory for EpochFileLock coordination\n\
         \t-h, --help                                    Print this help message and exit"
    );
}

fn parse_flag_value<'a>(
    arg: &str,
    flag: &str,
    args: &mut impl Iterator<Item = String>,
) -> Result<Option<String>, String> {
    if let Some(rest) = arg.strip_prefix(&format!("{flag}=")) {
        if rest.is_empty() {
            return Err(format!("{flag} requires a non-empty value"));
        }
        return Ok(Some(rest.to_string()));
    }
    if arg == flag {
        let val = args
            .next()
            .ok_or_else(|| format!("{flag} requires a value"))?;
        if val.is_empty() {
            return Err(format!("{flag} requires a non-empty value"));
        }
        return Ok(Some(val));
    }
    Ok(None)
}

fn parse_args() -> Result<CliArgs, String> {
    parse_args_from(env::args().skip(1))
}

fn parse_args_from<I>(mut args: I) -> Result<CliArgs, String>
where
    I: Iterator<Item = String>,
{
    let mut parsed = CliArgs::default();

    while let Some(arg) = args.next() {
        if arg == "-h" || arg == "--help" {
            parsed.help = true;
            return Ok(parsed);
        } else if let Some(val) = parse_flag_value(&arg, "--source", &mut args)? {
            parsed.source = Some(PathBuf::from(val));
        } else if let Some(val) = parse_flag_value(&arg, "--verifier", &mut args)? {
            parsed.verifier = Some(val);
        } else if let Some(val) = parse_flag_value(&arg, "--organ", &mut args)? {
            parsed.organ = Some(val);
        } else if let Some(val) = parse_flag_value(&arg, "--out", &mut args)? {
            parsed.out = Some(PathBuf::from(val));
        } else if let Some(val) = parse_flag_value(&arg, "--bundle", &mut args)? {
            parsed.bundle = Some(PathBuf::from(val));
        } else {
            return Err(format!("unknown argument: {arg}"));
        }
    }

    if parsed.help {
        return Ok(parsed);
    }

    if parsed.source.is_none() {
        return Err("missing required --source <path>".to_string());
    }
    let verifier = parsed
        .verifier
        .as_deref()
        .ok_or_else(|| "missing required --verifier <cargo|blender-bmesh|game-tick>".to_string())?;
    if !matches!(verifier, "cargo" | "blender-bmesh" | "game-tick") {
        return Err(format!(
            "unsupported --verifier '{verifier}' (expected: cargo, blender-bmesh, or game-tick)"
        ));
    }
    if parsed.organ.is_none() {
        return Err("missing required --organ <name>".to_string());
    }
    if parsed.out.is_none() {
        return Err("missing required --out <dir>".to_string());
    }

    Ok(parsed)
}

fn run(args: CliArgs) -> anyhow::Result<bool> {
    let source = args.source.expect("validated --source");
    let verifier = args.verifier.expect("validated --verifier");
    let organ = args.organ.expect("validated --organ");
    let out = args.out.expect("validated --out");

    let report = run_distill_campaign(
        &source,
        &verifier,
        &organ,
        &out,
        args.bundle.as_deref(),
    )?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(report.crystallized)
}

fn main() {
    let args = match parse_args() {
        Ok(args) => args,
        Err(err) => {
            eprintln!("error: {err}");
            eprintln!("run `soma-distill --help` for usage");
            process::exit(2);
        }
    };

    if args.help {
        print_usage();
        return;
    }

    match run(args) {
        Ok(true) => {}
        Ok(false) => process::exit(1),
        Err(err) => {
            eprintln!("error: {err}");
            process::exit(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_parses_required_flags_and_optional_bundle() {
        let args = parse_args_from(
            [
                "--source",
                "/tmp/traces.jsonl",
                "--verifier=blender-bmesh",
                "--organ",
                "egm_blender_mesh",
                "--out",
                "/tmp/out",
                "--bundle=/tmp/bundle",
            ]
            .into_iter()
            .map(String::from),
        )
        .expect("valid flags should parse");

        assert_eq!(args.source, Some(PathBuf::from("/tmp/traces.jsonl")));
        assert_eq!(args.verifier.as_deref(), Some("blender-bmesh"));
        assert_eq!(args.organ.as_deref(), Some("egm_blender_mesh"));
        assert_eq!(args.out, Some(PathBuf::from("/tmp/out")));
        assert_eq!(args.bundle, Some(PathBuf::from("/tmp/bundle")));
        assert!(!args.help);
    }

    #[test]
    fn cli_rejects_unknown_verifier() {
        let err = parse_args_from(
            [
                "--source",
                "/tmp/traces.jsonl",
                "--verifier",
                "unknown-verifier",
                "--organ",
                "egm_test",
                "--out",
                "/tmp/out",
            ]
            .into_iter()
            .map(String::from),
        )
        .expect_err("unknown verifier should fail");
        assert!(err.contains("unsupported --verifier"));
    }
}
