// SPDX-License-Identifier: Apache-2.0
//! Vegavis Desktop entry point with CLI overrides and headless `--self-test`.

mod app;
mod config;
mod diegetic;
mod i18n;
mod runtime;
mod snapshot;
mod soma_view;
mod theme;

use app::{LaunchOptions, VegavisApp, FULL_SIZE, MINI_SIZE};
use config::{normalize_base_url, AppConfig};
use eframe::egui;
use i18n::Language;
use std::path::PathBuf;
use std::process;
use theme::{contrast_ratio, Palette};

const VERSION: &str = env!("CARGO_PKG_VERSION");

fn print_help() {
    println!(
        "vegavis-desktop {VERSION}\n\
         Cross-platform SwiftUI-styled companion for Vegavis, Zebra, Soma, and Fnords\n\n\
         USAGE:\n\
         \tvegavis-desktop [OPTIONS]\n\n\
         OPTIONS:\n\
         \t--mini             Launch in compact Mini / SomaBar mode (360x600)\n\
         \t--full             Launch in full Vegavis Studio workspace (1120x700)\n\
         \t--lang <code>      Override UI language (en, es, ja, fr, de, zh)\n\
         \t--bundle <path>    Open a .soma bundle directory on launch\n\
         \t--url <url>        Override OpenAI-compatible base URL\n\
         \t--snapshot <png>   Render UI, save framebuffer screenshot as PNG, and exit\n\
         \t--demo-telemetry   Populate sample telemetry metrics (explicit demo/snapshot only)\n\
         \t--self-test        Run headless config/i18n/theme validation and exit\n\
         \t-h, --help         Show this help message and exit\n\
         \t-V, --version      Show version and exit"
    );
}

fn run_self_test() -> Result<(), String> {
    // 1. Validate config round-trip & URL normalization
    let cfg = AppConfig::default();
    let encoded = serde_json::to_string(&cfg).map_err(|e| format!("config serialize: {e}"))?;
    let decoded: AppConfig =
        serde_json::from_str(&encoded).map_err(|e| format!("config deserialize: {e}"))?;
    if decoded.zebra_port == 0 || decoded.soma_daemon_port == 0 {
        return Err("default ports must be non-zero".to_string());
    }
    if normalize_base_url("http://127.0.0.1:8080") != "http://127.0.0.1:8080/v1" {
        return Err("normalize_base_url failed".to_string());
    }

    // 2. Validate all 6 languages are complete
    for lang in Language::ALL {
        for (k, v) in lang.strings().all_entries() {
            if v.trim().is_empty() {
                return Err(format!("i18n {} missing key {k}", lang.code()));
            }
        }
    }

    // 3. Validate theme contrast ratios
    for p in [Palette::LIGHT, Palette::DARK] {
        let ratio = contrast_ratio(p.text_primary, p.card_bg);
        if ratio < 7.0 {
            return Err(format!("theme contrast ratio too low: {ratio}"));
        }
    }

    // 4. Report auto-discovered binaries (informational)
    let zebra = runtime::discover_binary("zebra", &cfg.zebra_bin)
        .map(|p| p.display().to_string())
        .unwrap_or_else(|| "not found".to_string());
    let soma = runtime::discover_binary("soma-daemon", &cfg.soma_daemon_bin)
        .map(|p| p.display().to_string())
        .unwrap_or_else(|| "not found".to_string());
    let fnords = runtime::discover_binary("fnords", &cfg.fnords_bin)
        .map(|p| p.display().to_string())
        .unwrap_or_else(|| "not found".to_string());

    println!(
        "vegavis-desktop {VERSION} self-test OK | langs={} | zebra={zebra} | soma-daemon={soma} | fnords={fnords}",
        Language::ALL.len()
    );
    Ok(())
}

fn main() {
    let mut cfg = AppConfig::load();
    let mut self_test = false;
    let mut launch = LaunchOptions::default();
    let mut args = std::env::args().skip(1);

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                print_help();
                return;
            }
            "-V" | "--version" => {
                println!("vegavis-desktop {VERSION}");
                return;
            }
            "--self-test" => {
                self_test = true;
            }
            "--mini" => {
                cfg.mini_mode = true;
            }
            "--full" => {
                cfg.mini_mode = false;
            }
            "--lang" => {
                let code = args.next().unwrap_or_else(|| {
                    eprintln!("error: --lang requires a language code (en, es, ja, fr, de, zh)");
                    process::exit(2);
                });
                match Language::from_code(&code) {
                    Some(lang) => cfg.language = lang,
                    None => {
                        eprintln!("error: unsupported language '{code}' (expected en, es, ja, fr, de, zh)");
                        process::exit(2);
                    }
                }
            }
            "--bundle" => {
                cfg.bundle_path = args.next().unwrap_or_else(|| {
                    eprintln!("error: --bundle requires a path");
                    process::exit(2);
                });
            }
            "--url" => {
                let raw = args.next().unwrap_or_else(|| {
                    eprintln!("error: --url requires a URL");
                    process::exit(2);
                });
                cfg.base_url = normalize_base_url(&raw);
            }
            "--snapshot" => {
                let path = args.next().unwrap_or_else(|| {
                    eprintln!("error: --snapshot requires an output PNG path");
                    process::exit(2);
                });
                launch.snapshot_path = Some(PathBuf::from(path));
            }
            "--demo-telemetry" => {
                launch.demo_telemetry = true;
            }
            other => {
                eprintln!("error: unknown argument '{other}'");
                eprintln!("run with --help for usage");
                process::exit(2);
            }
        }
    }

    if self_test {
        if let Err(err) = run_self_test() {
            eprintln!("self-test failed: {err}");
            process::exit(1);
        }
        return;
    }

    let initial_size = if cfg.mini_mode { MINI_SIZE } else { FULL_SIZE };
    let mut viewport = egui::ViewportBuilder::default()
        .with_title("Vegavis")
        .with_inner_size([initial_size.x, initial_size.y])
        .with_min_inner_size([356.0, 500.0])
        .with_decorations(false)
        .with_transparent(true)
        .with_has_shadow(true);

    #[cfg(target_os = "macos")]
    {
        viewport = viewport
            .with_fullsize_content_view(true)
            .with_title_shown(false)
            .with_titlebar_shown(false)
            .with_titlebar_buttons_shown(false);
    }

    let options = eframe::NativeOptions {
        viewport,
        ..Default::default()
    };

    if let Err(err) = eframe::run_native(
        "vegavis-desktop",
        options,
        Box::new(move |cc| Ok(Box::new(VegavisApp::new(cc, cfg, launch)))),
    ) {
        eprintln!("vegavis-desktop failed to launch: {err}");
        process::exit(1);
    }
}
