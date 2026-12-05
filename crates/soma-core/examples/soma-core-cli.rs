// SPDX-License-Identifier: Apache-2.0
//! A small command line over soma-core, used by the Python parity tests.
//!
//! soma-core-cli history BUNDLE | rollback BUNDLE | route BUNDLE PROMPT | verified BUNDLE

use soma_core::host::{now, Dir};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (cmd, root) = match (args.first(), args.get(1)) {
        (Some(c), Some(r)) => (c.as_str(), r.as_str()),
        _ => {
            eprintln!("usage: soma-core-cli history|rollback|route|verified BUNDLE [PROMPT]");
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
        _ => Err(format!("unknown command {cmd}")),
    };
    if let Err(e) = res {
        eprintln!("{e}");
        std::process::exit(1);
    }
}
