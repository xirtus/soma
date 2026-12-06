// SPDX-License-Identifier: Apache-2.0
//! A small command line over soma-core, used by the Python parity tests.
//!
//! soma-core-cli history BUNDLE | rollback BUNDLE | route BUNDLE PROMPT | verified BUNDLE
//! soma-core-cli promote BUNDLE CRAFT_DIR VERIFIER_TEMPLATE BASELINE_ENDPOINT CANDIDATE_ENDPOINT
//! soma-core-cli sign DOC.json PRIVATE_KEY_HEX | signer DOC.json

use soma_core::host::{now, Dir};
use soma_core::value::parse_json;

fn read_json(path: &str) -> Result<soma_core::value::Value, String> {
    parse_json(&std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?).map_err(|e| format!("{path}: {e}"))
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (cmd, root) = match (args.first(), args.get(1)) {
        (Some(c), Some(r)) => (c.as_str(), r.as_str()),
        _ => {
            eprintln!("usage: soma-core-cli history|rollback|route|verified|promote BUNDLE ..., or sign|signer DOC.json ...");
            std::process::exit(2);
        }
    };
    let fs = Dir::new(root);
    let res = match cmd {
        "history" => soma_core::epoch::history(&fs).and_then(|h| {
            println!("live {} ok {} previous {:?}", h.live, h.live_ok, h.previous);
            for e in &h.epochs {
                println!("epoch {} {} crafts {} chain_ok {} {}", e.n, e.hash, e.crafts.len(), e.chain_ok, e.problem);
            }
            println!("journal {}", soma_core::epoch::journal(&fs)?.len());
            Ok(())
        }),
        "rollback" => soma_core::epoch::rollback(&fs, &now(), "soma-core-cli").map(|b| println!("live {}", b.epoch)),
        "route" => soma_core::bundle::open(&fs).map(|b| {
            for p in soma_core::route::route(&b.crafts, args.get(2).map(|s| s.as_str()).unwrap_or(""), &[], soma_core::route::MAX_ON_DEMAND) {
                println!("{} {} {} ({})", p.name, p.hash, p.scale, p.why);
            }
        }),
        "verified" => soma_core::experience::verified_turns(&fs, Some(true), "").map(|v| {
            println!("verified {}", v.len());
            for (t, _) in v {
                println!("{}", t.id);
            }
        }),
        "promote" => (|| {
            let arg = |i: usize| args.get(i).map(|s| s.as_str()).ok_or("promote BUNDLE CRAFT_DIR VERIFIER_TEMPLATE BASELINE_ENDPOINT CANDIDATE_ENDPOINT");
            let verifier = soma_core::verifier::CommandVerifier::new(arg(3)?)?;
            let candidate = arg(5)?.to_string();
            let trial = soma_core::promote::Trial { baseline_endpoint: arg(4)?, ..Default::default() };
            let out = soma_core::promote::try_promote(&fs, &Dir::new(arg(2)?), ".", &verifier, &mut |_staged| Ok(candidate.clone()), &trial, &now())?;
            match out.epoch.as_ref().and_then(|e| e.get("epoch")).and_then(|n| n.int()) {
                Some(n) => println!("promoted {n}"),
                None => println!("rejected {}", out.reasons.join("; ")),
            }
            Ok(())
        })(),
        "sign" => read_json(root).and_then(|d| soma_core::sig::sign_doc(&d, args.get(2).map(|s| s.as_str()).unwrap_or(""))).and_then(|d| d.pretty()).map(|t| print!("{t}")),
        "signer" => read_json(root).and_then(|d| soma_core::sig::verify_doc(&d, None)).map(|k| println!("{k}")),
        _ => Err(format!("unknown command {cmd}")),
    };
    if let Err(e) = res {
        eprintln!("{e}");
        std::process::exit(1);
    }
}
