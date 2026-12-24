// SPDX-License-Identifier: Apache-2.0
//! Persisted configuration, OS config-dir helper, URL normalization, rig presets,
//! and interactive diegetic fader settings (`temperature`, `search_depth`, `context_tokens`).

use crate::i18n::{Language, Strings};
use crate::theme::ThemeMode;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

pub const TEMP_MIN: f32 = 0.0;
pub const TEMP_MAX: f32 = 1.5;
pub const DEPTH_MIN: u32 = 1;
pub const DEPTH_MAX: u32 = 16;
pub const CTX_MIN: u32 = 512;
pub const CTX_MAX: u32 = 32_768;

fn default_temperature() -> f32 {
    0.4
}
fn default_search_depth() -> u32 {
    4
}
fn default_context_tokens() -> u32 {
    4096
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum RigPreset {
    #[default]
    LocalZebra,
    LocalSomaDaemon,
    ColabA100,
    Ollama,
    Custom,
}

impl RigPreset {
    pub const ALL: [RigPreset; 5] = [
        RigPreset::LocalZebra,
        RigPreset::LocalSomaDaemon,
        RigPreset::ColabA100,
        RigPreset::Ollama,
        RigPreset::Custom,
    ];

    pub fn label(self, s: &Strings) -> &'static str {
        match self {
            RigPreset::LocalZebra => s.preset_local_zebra,
            RigPreset::LocalSomaDaemon => s.preset_local_soma,
            RigPreset::ColabA100 => s.preset_colab_a100,
            RigPreset::Ollama => s.preset_ollama,
            RigPreset::Custom => s.preset_custom,
        }
    }

    pub fn short_label(self, s: &Strings) -> &'static str {
        match self {
            RigPreset::LocalZebra => s.rig_m5,
            RigPreset::LocalSomaDaemon => s.rig_soma,
            RigPreset::ColabA100 => s.rig_a100,
            RigPreset::Ollama => s.rig_ollama,
            RigPreset::Custom => s.preset_custom,
        }
    }

    pub fn description(self, s: &Strings) -> &'static str {
        match self {
            RigPreset::LocalZebra => s.preset_desc_zebra,
            RigPreset::LocalSomaDaemon => s.preset_desc_soma,
            RigPreset::ColabA100 => s.preset_desc_colab,
            RigPreset::Ollama => s.preset_desc_ollama,
            RigPreset::Custom => s.preset_desc_custom,
        }
    }

    pub fn default_base_url(self, zebra_port: u16, soma_port: u16) -> String {
        match self {
            RigPreset::LocalZebra => format!("http://127.0.0.1:{zebra_port}/v1"),
            RigPreset::LocalSomaDaemon => format!("http://127.0.0.1:{soma_port}/v1"),
            RigPreset::ColabA100 => "http://127.0.0.1:8000/v1".to_string(),
            RigPreset::Ollama => "http://127.0.0.1:11434/v1".to_string(),
            RigPreset::Custom => "http://127.0.0.1:8080/v1".to_string(),
        }
    }

    pub fn default_model(self) -> &'static str {
        match self {
            RigPreset::LocalZebra => "Qwen3-1.7B",
            RigPreset::LocalSomaDaemon => "soma-online",
            RigPreset::ColabA100 => "Qwen/Qwen3-8B",
            RigPreset::Ollama => "qwen3:8b",
            RigPreset::Custom => "default",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    pub language: Language,
    pub theme: ThemeMode,
    pub mini_mode: bool,
    pub active_preset: RigPreset,
    pub base_url: String,
    pub model: String,
    pub api_key_env: String,
    pub bundle_path: String,
    pub zebra_bin: String,
    pub zebra_model_path: String,
    pub zebra_port: u16,
    pub soma_daemon_bin: String,
    pub soma_daemon_port: u16,
    pub fnords_bin: String,
    pub auto_start_local: bool,
    // Interactive diegetic Studio fader settings
    #[serde(default = "default_temperature")]
    pub temperature: f32,
    #[serde(default = "default_search_depth")]
    pub search_depth: u32,
    #[serde(default = "default_context_tokens")]
    pub context_tokens: u32,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            language: Language::detect(),
            theme: ThemeMode::Dark,
            mini_mode: false,
            active_preset: RigPreset::LocalZebra,
            base_url: "http://127.0.0.1:8080/v1".to_string(),
            model: "Qwen3-1.7B".to_string(),
            api_key_env: "OPENAI_API_KEY".to_string(),
            bundle_path: String::new(),
            zebra_bin: String::new(),
            zebra_model_path: String::new(),
            zebra_port: 8080,
            soma_daemon_bin: String::new(),
            soma_daemon_port: 8088,
            fnords_bin: String::new(),
            auto_start_local: false,
            temperature: default_temperature(),
            search_depth: default_search_depth(),
            context_tokens: default_context_tokens(),
        }
    }
}

impl AppConfig {
    pub fn apply_preset(&mut self, preset: RigPreset) {
        self.active_preset = preset;
        if preset != RigPreset::Custom {
            self.base_url = preset.default_base_url(self.zebra_port, self.soma_daemon_port);
            self.model = preset.default_model().to_string();
        }
    }

    /// Clamp fader settings into safe runtime bounds.
    pub fn clamp_faders(&mut self) {
        if !self.temperature.is_finite() {
            self.temperature = default_temperature();
        }
        self.temperature = self.temperature.clamp(TEMP_MIN, TEMP_MAX);
        self.search_depth = self.search_depth.clamp(DEPTH_MIN, DEPTH_MAX);
        self.context_tokens = self.context_tokens.clamp(CTX_MIN, CTX_MAX);
    }

    pub fn normalized_base_url(&self) -> String {
        normalize_base_url(&self.base_url)
    }

    pub fn display_endpoint(&self) -> String {
        let norm = self.normalized_base_url();
        norm.strip_prefix("http://")
            .or_else(|| norm.strip_prefix("https://"))
            .unwrap_or(&norm)
            .to_string()
    }

    pub fn load() -> Self {
        let Some(path) = config_path() else {
            return Self::default();
        };
        let Ok(text) = std::fs::read_to_string(path) else {
            return Self::default();
        };
        let mut cfg = serde_json::from_str::<Self>(&text).unwrap_or_default();
        cfg.clamp_faders();
        cfg
    }

    pub fn save(&self) -> Result<PathBuf, String> {
        let path =
            config_path().ok_or_else(|| "could not determine config directory".to_string())?;
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
        }
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| format!("failed to serialize config: {e}"))?;
        std::fs::write(&path, json)
            .map_err(|e| format!("failed to write {}: {e}", path.display()))?;
        Ok(path)
    }

    pub fn env_snippet(&self) -> String {
        let url = self.normalized_base_url();
        let model = self.model.trim();
        let model = if model.is_empty() { "default" } else { model };
        format!("export OPENAI_BASE_URL=\"{url}\"\nexport OPENAI_MODEL=\"{model}\"")
    }

    pub fn curl_snippet(&self) -> String {
        let url = self.normalized_base_url();
        let model = self.model.trim();
        let model = if model.is_empty() { "default" } else { model };
        format!(
            "curl -sS {url}/chat/completions \\\n  -H \"Content-Type: application/json\" \\\n  -d '{{\"model\":\"{model}\",\"temperature\":{:.2},\"max_tokens\":{},\"messages\":[{{\"role\":\"user\",\"content\":\"Hello!\"}}]}}'",
            self.temperature, self.context_tokens
        )
    }
}

/// Normalize any user-supplied URL into `<origin>/v1` (no trailing slash).
pub fn normalize_base_url(raw: &str) -> String {
    let trimmed = raw.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        return String::new();
    }
    let with_scheme = if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        trimmed.to_string()
    } else {
        format!("http://{trimmed}")
    };
    let clean = with_scheme.trim_end_matches('/');
    if let Some(origin) = clean.strip_suffix("/v1/chat/completions") {
        return format!("{origin}/v1");
    }
    if let Some(origin) = clean.strip_suffix("/chat/completions") {
        return format!("{}/v1", origin.trim_end_matches('/'));
    }
    if let Some(origin) = clean.strip_suffix("/v1/models") {
        return format!("{origin}/v1");
    }
    if clean.ends_with("/v1") {
        clean.to_string()
    } else {
        format!("{clean}/v1")
    }
}

/// Cross-platform config file path without pulling in an extra crate.
pub fn config_path() -> Option<PathBuf> {
    config_dir().map(|d| d.join("vegavis-desktop").join("config.json"))
}

pub fn config_dir() -> Option<PathBuf> {
    if cfg!(target_os = "macos") {
        std::env::var_os("HOME")
            .map(|h| PathBuf::from(h).join("Library").join("Application Support"))
    } else if cfg!(target_os = "windows") {
        std::env::var_os("APPDATA")
            .map(PathBuf::from)
            .or_else(|| {
                std::env::var_os("USERPROFILE")
                    .map(|h| PathBuf::from(h).join("AppData").join("Roaming"))
            })
    } else {
        std::env::var_os("XDG_CONFIG_HOME")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_urls() {
        assert_eq!(normalize_base_url("http://127.0.0.1:8080"), "http://127.0.0.1:8080/v1");
        assert_eq!(normalize_base_url("http://127.0.0.1:8080/"), "http://127.0.0.1:8080/v1");
        assert_eq!(normalize_base_url("http://127.0.0.1:8080/v1/"), "http://127.0.0.1:8080/v1");
        assert_eq!(
            normalize_base_url("https://example.ngrok.io/v1/chat/completions"),
            "https://example.ngrok.io/v1"
        );
        assert_eq!(
            normalize_base_url("127.0.0.1:11434"),
            "http://127.0.0.1:11434/v1"
        );
        assert_eq!(normalize_base_url("   "), "");
    }

    #[test]
    fn config_json_roundtrip_and_fader_fields() {
        let mut cfg = AppConfig::default();
        cfg.language = Language::Ja;
        cfg.theme = ThemeMode::Dark;
        cfg.mini_mode = true;
        cfg.zebra_port = 9090;
        cfg.soma_daemon_port = 9099;
        cfg.temperature = 0.72;
        cfg.search_depth = 8;
        cfg.context_tokens = 8192;
        cfg.apply_preset(RigPreset::LocalSomaDaemon);
        let json = serde_json::to_string(&cfg).expect("serialize");
        let back: AppConfig = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(cfg.language, back.language);
        assert_eq!(back.base_url, "http://127.0.0.1:9099/v1");
        assert!((back.temperature - 0.72).abs() < 1e-5);
        assert_eq!(back.search_depth, 8);
        assert_eq!(back.context_tokens, 8192);
    }

    #[test]
    fn legacy_json_without_faders_uses_defaults() {
        let legacy = r#"{"base_url":"http://127.0.0.1:8080/v1","zebra_port":8080}"#;
        let cfg: AppConfig = serde_json::from_str(legacy).expect("deserialize legacy");
        assert!((cfg.temperature - 0.4).abs() < 1e-5);
        assert_eq!(cfg.search_depth, 4);
        assert_eq!(cfg.context_tokens, 4096);
    }

    #[test]
    fn clamp_faders_bounds_values() {
        let mut cfg = AppConfig::default();
        cfg.temperature = f32::NAN;
        cfg.search_depth = 999;
        cfg.context_tokens = 12;
        cfg.clamp_faders();
        assert!((cfg.temperature - 0.4).abs() < 1e-5);
        assert_eq!(cfg.search_depth, DEPTH_MAX);
        assert_eq!(cfg.context_tokens, CTX_MIN);

        cfg.temperature = -5.0;
        cfg.search_depth = 0;
        cfg.context_tokens = 999_999;
        cfg.clamp_faders();
        assert_eq!(cfg.temperature, TEMP_MIN);
        assert_eq!(cfg.search_depth, DEPTH_MIN);
        assert_eq!(cfg.context_tokens, CTX_MAX);
    }

    #[test]
    fn rig_presets_produce_expected_endpoints() {
        let mut cfg = AppConfig::default();
        cfg.apply_preset(RigPreset::LocalZebra);
        assert_eq!(cfg.normalized_base_url(), "http://127.0.0.1:8080/v1");
        cfg.apply_preset(RigPreset::Ollama);
        assert_eq!(cfg.normalized_base_url(), "http://127.0.0.1:11434/v1");
        cfg.apply_preset(RigPreset::ColabA100);
        assert_eq!(cfg.normalized_base_url(), "http://127.0.0.1:8000/v1");
        cfg.base_url = "https://my-rig.local:7777".to_string();
        cfg.apply_preset(RigPreset::Custom);
        assert_eq!(cfg.normalized_base_url(), "https://my-rig.local:7777/v1");
    }
}
