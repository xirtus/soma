// SPDX-License-Identifier: Apache-2.0
//! Smoked-obsidian Liquid Glass Vegavis Studio (`1120x700`) & SomaBar Mini Mode (`360x600`).

use crate::config::{self, AppConfig, RigPreset, CTX_MAX, CTX_MIN, DEPTH_MAX, DEPTH_MIN, TEMP_MAX, TEMP_MIN};
use crate::diegetic::{self, ScopeTileSpec, SpineStageSpec, StageStateKind};
use crate::i18n::Language;
use crate::runtime::{
    self, AsyncEvent, ChatMessageWire, ChatParams, ProcessManager, SomaTelemetry, TelemetryHistory,
};
use crate::soma_view::{self, BundleSnapshot};
use crate::theme::{self, Icon, Palette, ThemeMode};
use eframe::egui::{
    self, Align, Color32, CornerRadius, FontFamily, Key, Layout, Margin, Pos2, RichText,
    ScrollArea, Sense, Stroke, TextEdit, Vec2, ViewportCommand,
};
use std::path::PathBuf;
use std::sync::mpsc;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Default)]
pub struct LaunchOptions {
    pub snapshot_path: Option<PathBuf>,
    pub demo_telemetry: bool,
}

pub const MINI_SIZE: Vec2 = Vec2::new(360.0, 600.0);
pub const FULL_SIZE: Vec2 = Vec2::new(1120.0, 700.0);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FullMode {
    Easy,
    Studio,
    Rigs,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SubView {
    None,
    Bundle,
    Fnords,
    Settings,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ConnectionStatus {
    Checking,
    Online,
    Starting,
    Offline,
}

#[derive(Debug, Clone)]
struct ChatBubble {
    role: String,
    content: String,
    telemetry: Option<SomaTelemetry>,
    is_error: bool,
}

struct RailSlot {
    icon: Icon,
    accent: Color32,
    title: String,
    dot: Color32,
    target_mode: FullMode,
    target_sub: SubView,
}

pub struct VegavisApp {
    pub config: AppConfig,
    full_mode: FullMode,
    sub_view: SubView,
    mini_mode: bool,
    pending_resize: Option<Vec2>,

    procs: ProcessManager,
    tx: mpsc::Sender<AsyncEvent>,
    rx: mpsc::Receiver<AsyncEvent>,

    // Runtime & connection state
    conn_status: ConnectionStatus,
    live_epoch: Option<String>,
    available_models: Vec<String>,
    last_health_poll: Instant,
    telemetry: TelemetryHistory,

    // Chat state
    messages: Vec<ChatBubble>,
    draft: String,
    sending: bool,
    chat_drawer_open: bool,

    // Soma Bundle state
    bundle_snapshot: Option<BundleSnapshot>,
    bundle_error: Option<String>,
    confirm_rollback: bool,

    // Fnords state
    fnords_recipe: String,
    fnords_output: String,
    fnords_error: bool,
    fnords_busy: bool,

    // Toast / feedback & startup
    toast: Option<(String, Instant, bool)>,
    auto_started: bool,
    start_instant: Instant,
    fader_dirty_at: Option<Instant>,

    // Explicit CLI demo/snapshot state
    demo_telemetry: bool,
    snapshot_path: Option<PathBuf>,
    snapshot_frames: u32,
    snapshot_requested: bool,
    snapshot_done: bool,
}

impl VegavisApp {
    pub fn new(cc: &eframe::CreationContext<'_>, config: AppConfig, launch: LaunchOptions) -> Self {
        theme::install_typography(&cc.egui_ctx);
        theme::apply_theme(&cc.egui_ctx, config.theme);

        let (tx, rx) = mpsc::channel();
        let mini_mode = config.mini_mode;
        let bundle_snapshot = if !config.bundle_path.trim().is_empty() {
            soma_view::inspect_bundle(&config.bundle_path).ok()
        } else {
            None
        };
        let live_epoch = bundle_snapshot
            .as_ref()
            .map(|b| format!("{:04}", b.active_epoch));

        let mut app = Self {
            config,
            full_mode: FullMode::Studio,
            sub_view: SubView::None,
            mini_mode,
            pending_resize: None,
            procs: ProcessManager::new(),
            tx,
            rx,
            conn_status: ConnectionStatus::Checking,
            live_epoch,
            available_models: Vec::new(),
            last_health_poll: Instant::now() - Duration::from_secs(60),
            telemetry: TelemetryHistory::default(),
            messages: Vec::new(),
            draft: String::new(),
            sending: false,
            chat_drawer_open: false,
            bundle_snapshot,
            bundle_error: None,
            confirm_rollback: false,
            fnords_recipe: String::new(),
            fnords_output: String::new(),
            fnords_error: false,
            fnords_busy: false,
            toast: None,
            auto_started: false,
            start_instant: Instant::now(),
            fader_dirty_at: None,
            demo_telemetry: launch.demo_telemetry,
            snapshot_path: launch.snapshot_path,
            snapshot_frames: 0,
            snapshot_requested: false,
            snapshot_done: false,
        };

        if app.demo_telemetry {
            app.apply_demo_telemetry();
        } else {
            app.trigger_health_check(&cc.egui_ctx);
        }
        app
    }

    /// Populate sample telemetry ONLY when `--demo-telemetry` is explicitly passed on the CLI.
    fn apply_demo_telemetry(&mut self) {
        self.conn_status = ConnectionStatus::Online;
        self.live_epoch = Some("0042".to_string());
        self.last_health_poll = Instant::now();

        let tok_s = [
            44.0_f32, 48.2, 51.5, 49.8, 54.0, 58.6, 56.3, 61.2, 64.5, 62.1, 66.8, 69.4, 67.0,
            71.3, 73.8, 70.6, 74.2, 76.5, 72.9, 75.8, 78.1, 76.4, 79.2, 78.4,
        ];
        let critic = [
            0.74_f32, 0.76, 0.75, 0.79, 0.81, 0.80, 0.83, 0.85, 0.84, 0.87, 0.86, 0.89, 0.88,
            0.90, 0.91, 0.89, 0.92, 0.91, 0.93, 0.92, 0.94, 0.93, 0.94, 0.94,
        ];
        let surprise = [
            0.62_f32, 0.58, 0.64, 0.55, 0.51, 0.49, 0.53, 0.45, 0.41, 0.43, 0.38, 0.34, 0.36,
            0.31, 0.29, 0.32, 0.27, 0.25, 0.28, 0.24, 0.22, 0.23, 0.21, 0.19,
        ];
        let egm = [
            0.84_f32, 0.85, 0.86, 0.85, 0.88, 0.89, 0.88, 0.90, 0.91, 0.90, 0.92, 0.93, 0.92,
            0.93, 0.94, 0.94, 0.95, 0.94, 0.95, 0.95, 0.96, 0.96, 0.96, 0.962,
        ];
        let drift = [
            0.14_f32, 0.13, 0.15, 0.12, 0.11, 0.12, 0.10, 0.09, 0.11, 0.09, 0.08, 0.09, 0.07,
            0.08, 0.07, 0.06, 0.07, 0.06, 0.05, 0.06, 0.05, 0.05, 0.04, 0.04,
        ];

        for v in tok_s {
            self.telemetry.tok_s.push(v);
        }
        for v in critic {
            self.telemetry.critic.push(v);
        }
        for v in surprise {
            self.telemetry.surprise.push(v);
        }
        for v in egm {
            self.telemetry.egm_recall.push(v);
        }
        for v in drift {
            self.telemetry.drift.push(v);
        }
        self.telemetry.vram_used_gb = Some(5.4);
        self.telemetry.vram_budget_gb = Some(8.0);
        self.telemetry.last_latency_ms = Some(142);
    }

    fn set_toast(&mut self, msg: impl Into<String>, is_error: bool) {
        self.toast = Some((msg.into(), Instant::now(), is_error));
    }

    fn copy_with_toast(&mut self, ctx: &egui::Context, text: String, label: &str) {
        ctx.copy_text(text);
        let s = self.config.language.strings();
        self.set_toast(format!("{}: {label}", s.copied), false);
    }

    fn set_mini_mode(&mut self, mini: bool) {
        if self.mini_mode != mini {
            self.mini_mode = mini;
            self.pending_resize = Some(if mini { MINI_SIZE } else { FULL_SIZE });
        }
    }

    fn open_full_sub(&mut self, sub: SubView) {
        self.sub_view = sub;
        self.set_mini_mode(false);
    }

    fn open_full_mode(&mut self, mode: FullMode) {
        self.full_mode = mode;
        self.sub_view = SubView::None;
        self.set_mini_mode(false);
    }

    fn stage_state(&self) -> StageStateKind {
        match self.conn_status {
            ConnectionStatus::Online => StageStateKind::Live,
            ConnectionStatus::Starting => StageStateKind::Starting,
            ConnectionStatus::Checking => StageStateKind::Standby,
            ConnectionStatus::Offline => StageStateKind::Offline,
        }
    }

    fn epoch_display_code(&self) -> String {
        let s = self.config.language.strings();
        match &self.live_epoch {
            Some(ep) => {
                let clean = ep.trim();
                if clean.to_ascii_lowercase().starts_with("epoch") {
                    clean.to_ascii_uppercase().replace('_', " ")
                } else if let Ok(n) = clean.parse::<u64>() {
                    format!("{} {n:04}", s.epoch_label.to_ascii_uppercase())
                } else {
                    format!("{} {}", s.epoch_label.to_ascii_uppercase(), clean.to_ascii_uppercase())
                }
            }
            None => s.stage_standby.to_string(),
        }
    }

    fn epoch_compact_label(&self) -> String {
        let s = self.config.language.strings();
        match &self.live_epoch {
            Some(ep) => {
                let clean = ep.trim();
                if let Ok(n) = clean.parse::<u64>() {
                    format!("{} {n:04}", s.epoch_label)
                } else if clean.to_ascii_lowercase().starts_with("epoch_") {
                    format!("{} {}", s.epoch_label, &clean[6..])
                } else {
                    format!("{} {clean}", s.epoch_label)
                }
            }
            None => format!("{} —", s.epoch_label),
        }
    }

    fn active_model_label(&self) -> String {
        let m = self.config.model.trim();
        if m.is_empty() || m == "default" {
            self.config.active_preset.default_model().to_string()
        } else {
            m.to_string()
        }
    }

    fn format_tok_s(&self) -> String {
        self.telemetry
            .tok_s
            .last()
            .map(|v| format!("{v:.1}"))
            .unwrap_or_else(|| "—".to_string())
    }

    fn format_critic(&self) -> String {
        self.telemetry
            .critic
            .last()
            .map(|v| format!("{:.0}%", v * 100.0))
            .unwrap_or_else(|| "—".to_string())
    }

    fn format_surprise(&self) -> String {
        self.telemetry
            .surprise
            .last()
            .map(|v| format!("{v:.2}"))
            .unwrap_or_else(|| "—".to_string())
    }

    fn format_egm_recall(&self) -> String {
        self.telemetry
            .egm_recall
            .last()
            .map(|v| format!("{:.1}%", v * 100.0))
            .unwrap_or_else(|| "—".to_string())
    }

    fn format_drift(&self) -> String {
        self.telemetry
            .drift
            .last()
            .map(|v| format!("{v:.2}"))
            .unwrap_or_else(|| "—".to_string())
    }

    fn format_vram(&self) -> String {
        self.telemetry
            .vram_used_gb
            .map(|g| format!("{g:.1}G"))
            .unwrap_or_else(|| "—".to_string())
    }

    fn format_context(tokens: u32) -> String {
        if tokens >= 1024 {
            format!("{}k", (tokens as f32 / 1024.0).round() as u32)
        } else {
            format!("{tokens}")
        }
    }

    fn trigger_health_check(&mut self, ctx: &egui::Context) {
        self.last_health_poll = Instant::now();
        if self.conn_status != ConnectionStatus::Online {
            self.conn_status = if self.procs.any_running() {
                ConnectionStatus::Starting
            } else {
                ConnectionStatus::Checking
            };
        }
        runtime::spawn_health_check(
            self.config.normalized_base_url(),
            self.config.api_key_env.clone(),
            self.tx.clone(),
            ctx.clone(),
        );
    }

    fn trigger_soma_state_poll(&self, ctx: &egui::Context) {
        runtime::spawn_soma_state(
            self.config.normalized_base_url(),
            self.config.api_key_env.clone(),
            self.tx.clone(),
            ctx.clone(),
        );
    }

    fn trigger_fetch_models(&mut self, ctx: &egui::Context) {
        runtime::spawn_list_models(
            self.config.normalized_base_url(),
            self.config.api_key_env.clone(),
            self.tx.clone(),
            ctx.clone(),
        );
    }

    fn start_local_rig(&mut self, ctx: &egui::Context) {
        let mut started_any = false;
        let mut errs = Vec::new();

        if runtime::discover_binary("soma-daemon", &self.config.soma_daemon_bin).is_some() {
            match self.procs.start_soma_daemon(
                &self.config.soma_daemon_bin,
                &self.config.bundle_path,
                self.config.soma_daemon_port,
            ) {
                Ok(()) => started_any = true,
                Err(e) => errs.push(e),
            }
        }

        if runtime::discover_binary("zebra", &self.config.zebra_bin).is_some()
            && !self.config.zebra_model_path.trim().is_empty()
        {
            match self.procs.start_zebra(
                &self.config.zebra_bin,
                &self.config.zebra_model_path,
                self.config.zebra_port,
                &self.config.bundle_path,
            ) {
                Ok(()) => started_any = true,
                Err(e) => errs.push(e),
            }
        }

        if started_any {
            self.conn_status = ConnectionStatus::Starting;
            self.trigger_health_check(ctx);
        } else if !errs.is_empty() {
            self.set_toast(errs.join(" | "), true);
        } else {
            self.set_toast("No local rig binary ready (set paths in Settings)", true);
        }
    }

    fn send_chat(&mut self, ctx: &egui::Context) {
        let s = self.config.language.strings();
        if self.sending {
            return;
        }
        let prompt = self.draft.trim().to_string();
        if prompt.is_empty() {
            self.set_toast(s.err_empty_prompt, true);
            return;
        }
        let base_url = self.config.normalized_base_url();
        if base_url.is_empty() {
            self.set_toast(s.err_no_url, true);
            return;
        }

        self.draft.clear();
        self.sending = true;
        if self.full_mode == FullMode::Studio && self.sub_view == SubView::None {
            self.chat_drawer_open = true;
        }
        self.messages.push(ChatBubble {
            role: "user".to_string(),
            content: prompt,
            telemetry: None,
            is_error: false,
        });

        let wire: Vec<ChatMessageWire> = self
            .messages
            .iter()
            .filter(|m| !m.is_error)
            .map(|m| ChatMessageWire {
                role: m.role.clone(),
                content: m.content.clone(),
            })
            .collect();

        let params = ChatParams {
            temperature: self.config.temperature,
            search_depth: self.config.search_depth,
            context_tokens: self.config.context_tokens,
        };

        runtime::spawn_chat_completion(
            base_url,
            self.config.model.clone(),
            self.config.api_key_env.clone(),
            wire,
            params,
            self.tx.clone(),
            ctx.clone(),
        );
    }

    fn verify_bundle(&mut self) {
        self.confirm_rollback = false;
        match soma_view::inspect_bundle(&self.config.bundle_path) {
            Ok(snap) => {
                self.live_epoch = Some(format!("{:04}", snap.active_epoch));
                self.bundle_error = snap.verify_error.clone();
                self.bundle_snapshot = Some(snap);
            }
            Err(err) => {
                self.bundle_snapshot = None;
                self.bundle_error = Some(err);
            }
        }
    }

    fn perform_rollback(&mut self) {
        self.confirm_rollback = false;
        match soma_view::rollback_bundle(&self.config.bundle_path, "Rollback via vegavis-desktop") {
            Ok(snap) => {
                self.live_epoch = Some(format!("{:04}", snap.active_epoch));
                self.bundle_error = snap.verify_error.clone();
                self.bundle_snapshot = Some(snap);
                self.set_toast("Rolled back to previous verified epoch", false);
            }
            Err(err) => {
                self.bundle_error = Some(err.clone());
                self.set_toast(err, true);
            }
        }
    }

    fn poll_events(&mut self, ctx: &egui::Context) {
        let s = self.config.language.strings();
        while let Ok(evt) = self.rx.try_recv() {
            match evt {
                AsyncEvent::Health(h) => {
                    if h.ok {
                        self.conn_status = ConnectionStatus::Online;
                        if h.epoch.is_some() {
                            self.live_epoch = h.epoch;
                        }
                        self.trigger_soma_state_poll(ctx);
                    } else if self.procs.any_running() {
                        self.conn_status = ConnectionStatus::Starting;
                    } else {
                        self.conn_status = ConnectionStatus::Offline;
                    }
                }
                AsyncEvent::Models(res) => match res {
                    Ok(models) => {
                        let count = models.len();
                        if let Some(first) = models.first() {
                            if self.config.model.trim().is_empty()
                                || self.config.model == "default"
                            {
                                self.config.model = first.clone();
                            }
                        }
                        self.available_models = models;
                        self.set_toast(format!("{}: {count}", s.models_loaded), false);
                    }
                    Err(e) => self.set_toast(format!("{}: {e}", s.conn_fail), true),
                },
                AsyncEvent::Chat(res) => {
                    self.sending = false;
                    match res {
                        Ok(resp) => {
                            self.telemetry.record_chat(&resp);
                            if let Some(ref tel) = resp.telemetry {
                                if let Some(ref ep) = tel.epoch_id {
                                    self.live_epoch = Some(ep.clone());
                                }
                            }
                            self.conn_status = ConnectionStatus::Online;
                            self.messages.push(ChatBubble {
                                role: "assistant".to_string(),
                                content: resp.content,
                                telemetry: resp.telemetry,
                                is_error: false,
                            });
                        }
                        Err(e) => {
                            self.messages.push(ChatBubble {
                                role: "system".to_string(),
                                content: format!("{}: {e}", s.err_request_failed),
                                telemetry: None,
                                is_error: true,
                            });
                        }
                    }
                }
                AsyncEvent::SomaState(res) => {
                    if let Ok(v) = res {
                        self.telemetry.record_state_json(&v);
                        if let Some(ep) = v.get("epoch_id").and_then(serde_json::Value::as_str) {
                            self.live_epoch = Some(ep.to_string());
                        }
                    }
                }
                AsyncEvent::FnordsOutput { label, result } => {
                    self.fnords_busy = false;
                    match result {
                        Ok(text) => {
                            self.fnords_error = false;
                            self.fnords_output = format!("$ fnords {label}\n{text}");
                        }
                        Err(err) => {
                            self.fnords_error = true;
                            self.fnords_output = format!("$ fnords {label}\nERROR: {err}");
                        }
                    }
                }
            }
        }

        if let Some((_, ts, _)) = &self.toast {
            if ts.elapsed() > Duration::from_secs(4) {
                self.toast = None;
            }
        }

        // Debounced fader persistence
        if let Some(dirty_at) = self.fader_dirty_at {
            if dirty_at.elapsed() > Duration::from_millis(600) {
                self.fader_dirty_at = None;
                let _ = self.config.save();
            }
        }

        if !self.demo_telemetry && self.last_health_poll.elapsed() > Duration::from_secs(12) {
            self.trigger_health_check(ctx);
        }
    }

    fn rail_slots(&self, p: &Palette) -> Vec<RailSlot> {
        let s = self.config.language.strings();
        let live_dot = match self.conn_status {
            ConnectionStatus::Online => p.accent_mint,
            ConnectionStatus::Starting => p.accent_amber,
            ConnectionStatus::Checking => p.accent_cyan,
            ConnectionStatus::Offline => p.text_dim,
        };

        if let Some(ref snap) = self.bundle_snapshot {
            let mut slots = Vec::new();
            let palette_cycle = [p.accent_cyan, p.copper_amber, p.accent_mint, p.accent_indigo];
            let icon_cycle = [Icon::Core, Icon::Egm, Icon::Verifier, Icon::Teacher];

            for (i, craft) in snap.crafts.iter().take(3).enumerate() {
                slots.push(RailSlot {
                    icon: icon_cycle[i % icon_cycle.len()],
                    accent: palette_cycle[i % palette_cycle.len()],
                    title: craft.name.clone(),
                    dot: if craft.receipt_count > 0 && craft.receipts_ok == craft.receipt_count {
                        p.accent_mint
                    } else {
                        palette_cycle[i % palette_cycle.len()]
                    },
                    target_mode: FullMode::Studio,
                    target_sub: SubView::Bundle,
                });
            }
            for hb in snap.handbooks.iter().take(4usize.saturating_sub(slots.len())) {
                let i = slots.len();
                slots.push(RailSlot {
                    icon: icon_cycle[i % icon_cycle.len()],
                    accent: palette_cycle[i % palette_cycle.len()],
                    title: hb.name.clone(),
                    dot: palette_cycle[i % palette_cycle.len()],
                    target_mode: FullMode::Studio,
                    target_sub: SubView::Bundle,
                });
            }
            if !slots.is_empty() {
                return slots;
            }
        }

        vec![
            RailSlot {
                icon: Icon::Core,
                accent: p.copper_amber,
                title: s.rail_rust_core.to_string(),
                dot: p.accent_cyan,
                target_mode: FullMode::Studio,
                target_sub: SubView::None,
            },
            RailSlot {
                icon: Icon::Egm,
                accent: p.accent_amber,
                title: s.rail_egm.to_string(),
                dot: p.copper_amber,
                target_mode: FullMode::Studio,
                target_sub: SubView::Bundle,
            },
            RailSlot {
                icon: Icon::Verifier,
                accent: p.accent_mint,
                title: s.rail_verifier.to_string(),
                dot: live_dot,
                target_mode: FullMode::Studio,
                target_sub: SubView::Fnords,
            },
            RailSlot {
                icon: Icon::Teacher,
                accent: p.accent_indigo,
                title: s.rail_teacher.to_string(),
                dot: p.accent_indigo,
                target_mode: FullMode::Rigs,
                target_sub: SubView::None,
            },
        ]
    }

    // -------------------------------------------------------------------------
    // Top Bars (Frameless, Draggable)
    // -------------------------------------------------------------------------

    fn render_full_header(&mut self, ui: &mut egui::Ui, p: &Palette, ctx: &egui::Context) {
        let s = self.config.language.strings();
        let bar_h = 46.0;
        let (bar_rect, bar_resp) =
            ui.allocate_exact_size(Vec2::new(ui.available_width(), bar_h), Sense::click_and_drag());
        if bar_resp.drag_started() {
            ctx.send_viewport_cmd(ViewportCommand::StartDrag);
        }
        if bar_resp.double_clicked() {
            self.set_mini_mode(true);
        }

        // Subtle horizontal bottom hairline
        ui.painter().line_segment(
            [
                Pos2::new(bar_rect.left() - 12.0, bar_rect.bottom()),
                Pos2::new(bar_rect.right() + 12.0, bar_rect.bottom()),
            ],
            Stroke::new(1.0, p.hairline),
        );

        let mut row = ui.new_child(egui::UiBuilder::new().max_rect(bar_rect));
        row.horizontal_centered(|ui| {
            // Subtle frameless window controls
            for (col, act) in [
                (Color32::from_rgb(255, 95, 87), "close"),
                (Color32::from_rgb(254, 188, 46), "min"),
                (Color32::from_rgb(40, 200, 64), "mini"),
            ] {
                let (dr, dresp) = ui.allocate_exact_size(Vec2::splat(11.0), Sense::click());
                ui.painter().circle_filled(
                    dr.center(),
                    4.4,
                    if dresp.hovered() { col } else { Palette::rim_alpha(col, 150) },
                );
                if dresp.clicked() {
                    match act {
                        "close" => ctx.send_viewport_cmd(ViewportCommand::Close),
                        "min" => ctx.send_viewport_cmd(ViewportCommand::Minimized(true)),
                        _ => self.set_mini_mode(true),
                    }
                }
            }
            ui.add_space(10.0);

            // Glowing Vegavis geodesic emblem + Brand + model chip
            let (mark_r, _) = ui.allocate_exact_size(Vec2::splat(26.0), Sense::hover());
            theme::draw_vegavis_mark(ui.painter(), mark_r, p.copper_amber);
            ui.add_space(2.0);
            ui.label(
                RichText::new(s.app_title)
                    .size(18.0)
                    .family(theme::bold_family())
                    .color(p.text_primary),
            );
            ui.add_space(4.0);
            let model_label = self.active_model_label();
            egui::Frame::new()
                .fill(p.elevated_bg)
                .stroke(Stroke::new(1.0, p.hairline))
                .corner_radius(CornerRadius::same(7))
                .inner_margin(Margin::symmetric(8, 3))
                .show(ui, |ui| {
                    ui.label(
                        RichText::new(model_label)
                            .size(11.5)
                            .family(FontFamily::Monospace)
                            .color(p.text_secondary),
                    );
                });

            // Right cluster
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.spacing_mut().item_spacing.x = 8.0;

                // Gear Settings button
                let (gear_r, gear_resp) = ui.allocate_exact_size(Vec2::splat(28.0), Sense::click());
                if gear_resp.hovered() || self.sub_view == SubView::Settings {
                    ui.painter().rect_filled(gear_r, CornerRadius::same(8), p.elevated_bg);
                }
                theme::paint_icon(
                    ui.painter(),
                    gear_r.shrink(4.0),
                    Icon::Settings,
                    if self.sub_view == SubView::Settings {
                        p.accent_cyan
                    } else if gear_resp.hovered() {
                        p.text_primary
                    } else {
                        p.text_secondary
                    },
                );
                if gear_resp.on_hover_text(s.tab_settings).clicked() {
                    self.sub_view = if self.sub_view == SubView::Settings {
                        SubView::None
                    } else {
                        SubView::Settings
                    };
                }

                // Mini-mode toggle
                let (mini_r, mini_resp) = ui.allocate_exact_size(Vec2::splat(28.0), Sense::click());
                if mini_resp.hovered() {
                    ui.painter().rect_filled(mini_r, CornerRadius::same(8), p.elevated_bg);
                }
                theme::paint_icon(
                    ui.painter(),
                    mini_r.shrink(5.0),
                    Icon::Mini,
                    if mini_resp.hovered() { p.accent_cyan } else { p.text_secondary },
                );
                if mini_resp.on_hover_text(s.mini_mode).clicked() {
                    self.set_mini_mode(true);
                }

                // Endpoint copy pill (`127.0.0.1:8080/v1`)
                let ep_text = self.config.display_endpoint();
                let ep_resp = egui::Frame::new()
                    .fill(p.elevated_bg)
                    .stroke(Stroke::new(1.0, p.hairline))
                    .corner_radius(CornerRadius::same(255))
                    .inner_margin(Margin::symmetric(10, 4))
                    .show(ui, |ui| {
                        ui.label(
                            RichText::new(&ep_text)
                                .size(11.0)
                                .family(FontFamily::Monospace)
                                .color(p.text_secondary),
                        );
                    })
                    .response
                    .interact(Sense::click());
                if ep_resp.on_hover_text(s.copy_api).clicked() {
                    let url = self.config.normalized_base_url();
                    self.copy_with_toast(ctx, url, s.copy_api);
                }

                // `● LIVE · <tok/s>` pill
                let (pill_col, pill_text) = match self.conn_status {
                    ConnectionStatus::Online => {
                        let text = match self.telemetry.tok_s.last() {
                            Some(tps) => format!("{} · {:.0} tok/s", s.live_badge, tps),
                            None => s.live_badge.to_string(),
                        };
                        (p.accent_mint, text)
                    }
                    ConnectionStatus::Starting => (p.accent_amber, s.status_starting.to_string()),
                    ConnectionStatus::Checking => (p.accent_cyan, s.status_checking.to_string()),
                    ConnectionStatus::Offline => (p.text_dim, s.off_badge.to_string()),
                };
                theme::status_pill(ui, p, pill_col, &pill_text);
            });
        });

        // Centered floating glass pill switcher (`Easy` | `Studio` | `Rigs`)
        let pill_w = 248.0;
        let pill_h = 34.0;
        let pill_rect = egui::Rect::from_center_size(
            Pos2::new(bar_rect.center().x, bar_rect.center().y),
            Vec2::new(pill_w, pill_h),
        );
        ui.painter()
            .rect_filled(pill_rect, CornerRadius::same(255), Color32::from_rgba_unmultiplied(12, 18, 28, 230));
        ui.painter().rect_stroke(
            pill_rect,
            CornerRadius::same(255),
            Stroke::new(1.0, p.hairline),
            egui::StrokeKind::Inside,
        );
        let modes = [
            (FullMode::Easy, s.mode_easy),
            (FullMode::Studio, s.mode_studio),
            (FullMode::Rigs, s.mode_rigs),
        ];
        let seg_w = (pill_w - 6.0) / 3.0;
        for (i, (mode, label)) in modes.iter().enumerate() {
            let seg = egui::Rect::from_min_size(
                Pos2::new(pill_rect.left() + 3.0 + i as f32 * seg_w, pill_rect.top() + 3.0),
                Vec2::new(seg_w, pill_h - 6.0),
            );
            let resp = ui.interact(seg, ui.id().with(("mode_seg", i)), Sense::click());
            let active = self.sub_view == SubView::None && self.full_mode == *mode;
            if active {
                ui.painter().rect_filled(
                    seg,
                    CornerRadius::same(255),
                    Color32::from_rgba_unmultiplied(56, 189, 248, 34),
                );
                ui.painter().rect_stroke(
                    seg,
                    CornerRadius::same(255),
                    Stroke::new(1.0, Palette::rim_alpha(p.accent_cyan, 145)),
                    egui::StrokeKind::Inside,
                );
                // Subtle warm amber left sheen matching reference Studio pill
                ui.painter().line_segment(
                    [
                        Pos2::new(seg.left() + 12.0, seg.bottom() - 1.2),
                        Pos2::new(seg.right() - 12.0, seg.bottom() - 1.2),
                    ],
                    Stroke::new(1.2, Palette::rim_alpha(p.copper_amber, 140)),
                );
            } else if resp.hovered() {
                ui.painter().rect_filled(
                    seg,
                    CornerRadius::same(255),
                    Color32::from_rgba_unmultiplied(170, 190, 225, 18),
                );
            }
            ui.painter().text(
                seg.center(),
                egui::Align2::CENTER_CENTER,
                *label,
                egui::FontId::new(12.5, theme::semibold_family()),
                if active {
                    p.text_primary
                } else if resp.hovered() {
                    p.text_primary
                } else {
                    p.text_secondary
                },
            );
            if resp.clicked() {
                self.full_mode = *mode;
                self.sub_view = SubView::None;
            }
        }
    }

    fn render_mini_header(&mut self, ui: &mut egui::Ui, p: &Palette, ctx: &egui::Context) {
        let s = self.config.language.strings();
        let (bar_rect, bar_resp) =
            ui.allocate_exact_size(Vec2::new(ui.available_width(), 38.0), Sense::click_and_drag());
        if bar_resp.drag_started() {
            ctx.send_viewport_cmd(ViewportCommand::StartDrag);
        }
        if bar_resp.double_clicked() {
            self.set_mini_mode(false);
        }

        ui.painter().line_segment(
            [
                Pos2::new(bar_rect.left() - 12.0, bar_rect.bottom()),
                Pos2::new(bar_rect.right() + 12.0, bar_rect.bottom()),
            ],
            Stroke::new(1.0, p.hairline),
        );

        let status_dot = match self.conn_status {
            ConnectionStatus::Online => p.accent_mint,
            ConnectionStatus::Starting => p.accent_amber,
            ConnectionStatus::Checking => p.accent_cyan,
            ConnectionStatus::Offline => p.text_dim,
        };

        let mut row = ui.new_child(egui::UiBuilder::new().max_rect(bar_rect));
        row.horizontal_centered(|ui| {
            let (dr, _) = ui.allocate_exact_size(Vec2::splat(14.0), Sense::hover());
            ui.painter()
                .circle_filled(dr.center(), 6.5, Palette::rim_alpha(status_dot, 52));
            ui.painter().circle_filled(dr.center(), 4.2, status_dot);
            ui.add_space(2.0);
            ui.label(
                RichText::new("Soma")
                    .size(16.5)
                    .family(theme::bold_family())
                    .color(p.text_primary),
            );

            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                // Gear Settings
                let (gr, gresp) = ui.allocate_exact_size(Vec2::splat(26.0), Sense::click());
                if gresp.hovered() {
                    ui.painter().rect_filled(gr, CornerRadius::same(7), p.elevated_bg);
                }
                theme::paint_icon(
                    ui.painter(),
                    gr.shrink(4.0),
                    Icon::Settings,
                    if gresp.hovered() { p.accent_cyan } else { p.text_secondary },
                );
                if gresp.on_hover_text(s.tab_settings).clicked() {
                    self.open_full_sub(SubView::Settings);
                }

                // Expand ↗
                let (er, eresp) = ui.allocate_exact_size(Vec2::splat(26.0), Sense::click());
                if eresp.hovered() {
                    ui.painter().rect_filled(er, CornerRadius::same(7), p.elevated_bg);
                }
                theme::paint_icon(
                    ui.painter(),
                    er.shrink(5.0),
                    Icon::Expand,
                    if eresp.hovered() { p.accent_cyan } else { p.text_secondary },
                );
                if eresp.on_hover_text(s.expand_to_vegavis).clicked() {
                    self.set_mini_mode(false);
                }
            });
        });
    }

    // -------------------------------------------------------------------------
    // Mini Mode (`SomaBar` 360x600)
    // -------------------------------------------------------------------------

    fn render_mini(&mut self, ui: &mut egui::Ui, p: &Palette, ctx: &egui::Context) {
        let s = self.config.language.strings();
        let time = self.start_instant.elapsed().as_secs_f64();
        let stage_state = self.stage_state();
        let running = self.procs.any_running();

        // 1. Hero Orb + LIVE Power Toggle Pill
        let hero = egui::Frame::new()
            .fill(Color32::from_rgba_unmultiplied(16, 22, 34, 215))
            .stroke(Stroke::new(1.0, p.hairline))
            .corner_radius(CornerRadius::same(16))
            .inner_margin(Margin::symmetric(14, 12))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal(|ui| {
                    diegetic::draw_mini_orb(ui, p, Vec2::new(136.0, 108.0), stage_state, time);
                    ui.add_space(6.0);
                    ui.vertical(|ui| {
                        ui.add_space(22.0);
                        if diegetic::draw_power_pill(ui, p, stage_state, s.live_badge, s.off_badge) {
                            if running {
                                self.procs.stop_all();
                                self.conn_status = ConnectionStatus::Offline;
                                self.trigger_health_check(ctx);
                            } else {
                                self.start_local_rig(ctx);
                            }
                        }
                        ui.add_space(6.0);
                        let sub = match self.telemetry.tok_s.last() {
                            Some(tps) => format!(
                                "{tps:.0} tok/s · {}",
                                self.config.active_preset.short_label(s)
                            ),
                            None => format!(
                                "{} · {}",
                                if matches!(stage_state, StageStateKind::Live) {
                                    s.status_online
                                } else {
                                    s.status_offline
                                },
                                self.config.active_preset.short_label(s)
                            ),
                        };
                        ui.label(
                            RichText::new(sub)
                                .size(11.5)
                                .color(p.text_secondary),
                        );
                    });
                });
            });
        theme::card_highlight_stroke(ui.painter(), hero.response.rect, p);

        ui.add_space(10.0);

        // 2. 3-Tile Micro Telemetry Strip: Tok/s (cyan), Critic (mint), VRAM (amber LED bar)
        let tok_samples = self.telemetry.tok_s.as_vec();
        let critic_samples: Vec<f32> = self.telemetry.critic.as_vec();
        ui.columns(3, |cols| {
            cols[0].spacing_mut().item_spacing.x = 6.0;
            diegetic::draw_scope_tile(
                &mut cols[0],
                p,
                &ScopeTileSpec {
                    dot_color: p.accent_cyan,
                    label: s.metric_tok_s,
                    value_text: self.format_tok_s(),
                    samples: &tok_samples,
                    fixed_range: None,
                    compact: true,
                    height: 92.0,
                },
            );
            diegetic::draw_scope_tile(
                &mut cols[1],
                p,
                &ScopeTileSpec {
                    dot_color: p.accent_mint,
                    label: s.metric_critic,
                    value_text: self.format_critic(),
                    samples: &critic_samples,
                    fixed_range: Some((0.0, 1.0)),
                    compact: true,
                    height: 92.0,
                },
            );
            diegetic::draw_led_meter_horizontal(
                &mut cols[2],
                p,
                p.accent_amber,
                s.metric_vram,
                self.format_vram(),
                self.telemetry.vram_fraction(),
                92.0,
            );
        });

        ui.add_space(10.0);

        // 3. 4-Segment Rig Bank Pill Bar (`M5` | `Soma` | `A100` | `Ollama` — amber active rim!)
        let bank = [
            (RigPreset::LocalZebra, s.rig_m5),
            (RigPreset::LocalSomaDaemon, s.rig_soma),
            (RigPreset::ColabA100, s.rig_a100),
            (RigPreset::Ollama, s.rig_ollama),
        ];
        let bar_w = ui.available_width();
        let bar_h = 34.0;
        let (bar_rect, _) = ui.allocate_exact_size(Vec2::new(bar_w, bar_h), Sense::hover());
        ui.painter().rect_filled(
            bar_rect,
            CornerRadius::same(10),
            Color32::from_rgba_unmultiplied(12, 17, 26, 225),
        );
        ui.painter().rect_stroke(
            bar_rect,
            CornerRadius::same(10),
            Stroke::new(1.0, p.hairline),
            egui::StrokeKind::Inside,
        );
        let seg_w = bar_w / 4.0;
        for (i, (preset, label)) in bank.iter().enumerate() {
            let seg = egui::Rect::from_min_size(
                Pos2::new(bar_rect.left() + i as f32 * seg_w, bar_rect.top()),
                Vec2::new(seg_w, bar_h),
            );
            if i > 0 {
                ui.painter().line_segment(
                    [
                        Pos2::new(seg.left(), seg.top() + 8.0),
                        Pos2::new(seg.left(), seg.bottom() - 8.0),
                    ],
                    Stroke::new(1.0, p.hairline),
                );
            }
            let resp = ui.interact(seg, ui.id().with(("mini_rig", i)), Sense::click());
            let active = self.config.active_preset == *preset;
            if active {
                ui.painter().rect_filled(
                    seg.shrink(1.0),
                    CornerRadius::same(9),
                    Palette::rim_alpha(p.copper_amber, 32),
                );
                ui.painter().rect_stroke(
                    seg.shrink(1.0),
                    CornerRadius::same(9),
                    Stroke::new(1.4, p.copper_amber),
                    egui::StrokeKind::Inside,
                );
            } else if resp.hovered() {
                ui.painter().rect_filled(
                    seg.shrink(1.0),
                    CornerRadius::same(9),
                    Color32::from_rgba_unmultiplied(170, 190, 225, 18),
                );
            }
            ui.painter().text(
                seg.center(),
                egui::Align2::CENTER_CENTER,
                *label,
                egui::FontId::new(12.5, theme::semibold_family()),
                if active { p.text_primary } else { p.text_secondary },
            );
            if resp.clicked() {
                self.config.apply_preset(*preset);
                let _ = self.config.save();
                self.trigger_health_check(ctx);
            }
        }

        ui.add_space(10.0);

        // 4. Recessed `API OUT` Glass Module
        let jack_col = if matches!(stage_state, StageStateKind::Live) {
            p.accent_mint
        } else {
            p.text_dim
        };
        let api_card = egui::Frame::new()
            .fill(Color32::from_rgba_unmultiplied(14, 20, 30, 225))
            .stroke(Stroke::new(1.0, p.hairline))
            .corner_radius(CornerRadius::same(13))
            .inner_margin(Margin::symmetric(12, 10))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal(|ui| {
                    // Glowing jack dot
                    let (jr, _) = ui.allocate_exact_size(Vec2::splat(20.0), Sense::hover());
                    ui.painter()
                        .circle_filled(jr.center(), 9.0, Palette::rim_alpha(jack_col, 32));
                    ui.painter().circle_stroke(
                        jr.center(),
                        8.0,
                        Stroke::new(1.0, Palette::rim_alpha(jack_col, 85)),
                    );
                    ui.painter().circle_filled(jr.center(), 3.6, jack_col);
                    ui.add_space(4.0);
                    ui.vertical(|ui| {
                        ui.spacing_mut().item_spacing.y = 1.0;
                        ui.label(
                            RichText::new(s.api_out_label)
                                .size(10.0)
                                .family(theme::semibold_family())
                                .color(p.text_secondary),
                        );
                        ui.label(
                            RichText::new(self.config.display_endpoint())
                                .size(13.5)
                                .family(FontFamily::Monospace)
                                .color(p.text_primary),
                        );
                    });
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let (cr, cresp) = ui.allocate_exact_size(Vec2::splat(28.0), Sense::click());
                        if cresp.hovered() {
                            ui.painter().rect_filled(cr, CornerRadius::same(7), p.elevated_bg);
                        }
                        theme::paint_icon(
                            ui.painter(),
                            cr.shrink(5.0),
                            Icon::Copy,
                            if cresp.hovered() { p.accent_cyan } else { p.text_secondary },
                        );
                        if cresp.on_hover_text(s.copy_api).clicked() {
                            let url = self.config.normalized_base_url();
                            self.copy_with_toast(ctx, url, s.copy_api);
                        }
                    });
                });
            });
        theme::card_highlight_stroke(ui.painter(), api_card.response.rect, p);

        ui.add_space(10.0);

        // 5. Compact Quick Chat Glass Slot
        let qc = egui::Frame::new()
            .fill(Color32::from_rgba_unmultiplied(14, 20, 30, 215))
            .stroke(Stroke::new(1.0, p.hairline))
            .corner_radius(CornerRadius::same(13))
            .inner_margin(Margin::same(11))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal(|ui| {
                    let (dr, _) = ui.allocate_exact_size(Vec2::splat(10.0), Sense::hover());
                    ui.painter().circle_filled(
                        dr.center(),
                        3.5,
                        if self.sending { p.accent_cyan } else { p.text_dim },
                    );
                    let status_line = if self.sending {
                        s.sending.to_string()
                    } else if let Some(last) = self.messages.iter().rev().find(|m| m.role == "assistant") {
                        let one_line = last.content.replace('\n', " ");
                        if one_line.chars().count() > 42 {
                            format!("{}…", one_line.chars().take(41).collect::<String>())
                        } else {
                            one_line
                        }
                    } else {
                        format!(
                            "{} {} · {}",
                            s.ready_on_prefix,
                            self.active_model_label(),
                            self.epoch_compact_label()
                        )
                    };
                    ui.label(
                        RichText::new(status_line)
                            .size(11.5)
                            .color(p.text_secondary),
                    );
                });
                ui.add_space(7.0);

                let mut send_now = false;
                egui::Frame::new()
                    .fill(Color32::from_rgba_unmultiplied(8, 12, 19, 240))
                    .stroke(Stroke::new(1.0, p.hairline))
                    .corner_radius(CornerRadius::same(9))
                    .inner_margin(Margin::symmetric(9, 4))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            let resp = ui.add(
                                TextEdit::singleline(&mut self.draft)
                                    .frame(egui::Frame::NONE)
                                    .hint_text(s.prompt_mini_hint)
                                    .desired_width(ui.available_width() - 38.0),
                            );
                            if resp.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter)) {
                                send_now = true;
                            }
                            if diegetic::draw_send_arrow(ui, p, !self.sending, p.accent_cyan) {
                                send_now = true;
                            }
                        });
                    });
                if send_now {
                    self.send_chat(ctx);
                }
            });
        theme::card_highlight_stroke(ui.painter(), qc.response.rect, p);

        self.render_toast(ui, p);

        // 6. Minimal Footer: `Epoch XXXX ↺` pill on left, `Fnords` and `Studio ↗` on right
        ui.with_layout(Layout::bottom_up(Align::Min), |ui| {
            ui.add_space(2.0);
            ui.horizontal(|ui| {
                let ep_label = self.epoch_compact_label();
                let ep_pill = egui::Frame::new()
                    .fill(p.elevated_bg)
                    .stroke(Stroke::new(1.0, p.hairline))
                    .corner_radius(CornerRadius::same(255))
                    .inner_margin(Margin::symmetric(10, 5))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 5.0;
                            ui.label(
                                RichText::new(&ep_label)
                                    .size(11.5)
                                    .color(p.text_secondary),
                            );
                            theme::draw_icon(ui, Icon::Rollback, 12.0, p.text_secondary);
                        });
                    })
                    .response
                    .interact(Sense::click());
                if ep_pill.clicked() {
                    self.open_full_sub(SubView::Bundle);
                }

                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = 12.0;
                    if ui
                        .add(
                            egui::Button::new(
                                RichText::new(s.studio_expand)
                                    .size(12.0)
                                    .color(p.text_secondary),
                            )
                            .frame(false),
                        )
                        .clicked()
                    {
                        self.open_full_mode(FullMode::Studio);
                    }
                    if ui
                        .add(
                            egui::Button::new(
                                RichText::new(s.tab_fnords)
                                    .size(12.0)
                                    .color(p.text_secondary),
                            )
                            .frame(false),
                        )
                        .clicked()
                    {
                        self.open_full_sub(SubView::Fnords);
                    }
                });
            });
        });
    }

    // -------------------------------------------------------------------------
    // Full Studio Mode (`1120x700`)
    // -------------------------------------------------------------------------

    fn render_full(&mut self, ui: &mut egui::Ui, p: &Palette, ctx: &egui::Context) {
        let s = self.config.language.strings();
        let slots = self.rail_slots(p);

        ui.horizontal(|ui| {
            let full_h = ui.available_height();

            // Left compact glass rail
            p.sidebar_rail().show(ui, |ui| {
                ui.set_width(156.0);
                ui.set_min_height((full_h - 26.0).max(220.0));

                for slot in &slots {
                    let tile_h = 48.0;
                    let (rect, resp) = ui.allocate_exact_size(
                        Vec2::new(ui.available_width(), tile_h),
                        Sense::click(),
                    );
                    let active = (slot.target_sub != SubView::None
                        && self.sub_view == slot.target_sub)
                        || (slot.target_sub == SubView::None
                            && self.sub_view == SubView::None
                            && self.full_mode == slot.target_mode
                            && slot.title == s.rail_rust_core);

                    let fill = if active {
                        Palette::soft_fill(slot.accent, p.dark)
                    } else if resp.hovered() {
                        Color32::from_rgba_unmultiplied(170, 190, 225, 22)
                    } else {
                        Color32::from_rgba_unmultiplied(14, 20, 31, 185)
                    };
                    let stroke_col = if active || resp.hovered() {
                        Palette::rim_alpha(slot.accent, 110)
                    } else {
                        p.hairline
                    };
                    ui.painter().rect_filled(rect, CornerRadius::same(11), fill);
                    ui.painter().rect_stroke(
                        rect,
                        CornerRadius::same(11),
                        Stroke::new(1.0, stroke_col),
                        egui::StrokeKind::Inside,
                    );

                    // Badge icon box
                    let icon_box = egui::Rect::from_center_size(
                        Pos2::new(rect.left() + 22.0, rect.center().y),
                        Vec2::splat(26.0),
                    );
                    ui.painter().rect_filled(
                        icon_box,
                        CornerRadius::same(7),
                        Palette::soft_fill(slot.accent, p.dark),
                    );
                    theme::paint_icon(ui.painter(), icon_box.shrink(3.5), slot.icon, slot.accent);

                    // Title
                    let display = if slot.title.chars().count() > 14 {
                        format!("{}…", slot.title.chars().take(13).collect::<String>())
                    } else {
                        slot.title.clone()
                    };
                    ui.painter().text(
                        Pos2::new(rect.left() + 42.0, rect.center().y),
                        egui::Align2::LEFT_CENTER,
                        display,
                        egui::FontId::new(12.0, theme::semibold_family()),
                        p.text_primary,
                    );

                    // Status dot
                    let dot_c = Pos2::new(rect.right() - 13.0, rect.center().y);
                    ui.painter()
                        .circle_filled(dot_c, 5.0, Palette::rim_alpha(slot.dot, 48));
                    ui.painter().circle_filled(dot_c, 3.0, slot.dot);

                    if resp.clicked() {
                        self.full_mode = slot.target_mode;
                        self.sub_view = slot.target_sub;
                    }
                    ui.add_space(6.0);
                }

                // Bottom quick access to Bundle / Fnords / Language
                ui.with_layout(Layout::bottom_up(Align::Min), |ui| {
                    egui::ComboBox::from_id_salt("rail_lang")
                        .width(ui.available_width())
                        .selected_text(self.config.language.native_name())
                        .show_ui(ui, |ui| {
                            for lang in Language::ALL {
                                if ui
                                    .selectable_value(
                                        &mut self.config.language,
                                        lang,
                                        lang.native_name(),
                                    )
                                    .clicked()
                                {
                                    let _ = self.config.save();
                                }
                            }
                        });
                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        let b_act = self.sub_view == SubView::Bundle;
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new(s.tab_soma)
                                        .size(11.0)
                                        .color(if b_act { p.accent_cyan } else { p.text_secondary }),
                                )
                                .fill(if b_act {
                                    Palette::soft_fill(p.accent_cyan, p.dark)
                                } else {
                                    p.elevated_bg
                                }),
                            )
                            .clicked()
                        {
                            self.sub_view = if b_act { SubView::None } else { SubView::Bundle };
                        }
                    });
                });
            });

            ui.add_space(10.0);

            // Main Right Canvas
            ui.vertical(|ui| {
                ui.set_width(ui.available_width());
                ui.set_min_height(full_h);

                self.render_toast(ui, p);

                match self.sub_view {
                    SubView::Bundle => self.render_soma_tab(ui, p),
                    SubView::Fnords => self.render_fnords_tab(ui, p, ctx),
                    SubView::Settings => self.render_settings_tab(ui, p, ctx),
                    SubView::None => match self.full_mode {
                        FullMode::Studio => self.render_studio_canvas(ui, p, ctx),
                        FullMode::Easy => self.render_easy_canvas(ui, p, ctx),
                        FullMode::Rigs => self.render_rigs_tab(ui, p, ctx),
                    },
                }
            });
        });
    }

    fn render_telemetry_strip(&self, ui: &mut egui::Ui, p: &Palette, height: f32) {
        let s = self.config.language.strings();
        let tok_s = self.telemetry.tok_s.as_vec();
        let critic = self.telemetry.critic.as_vec();
        let surprise = self.telemetry.surprise.as_vec();
        let egm = self.telemetry.egm_recall.as_vec();
        let drift = self.telemetry.drift.as_vec();

        ui.columns(5, |cols| {
            diegetic::draw_scope_tile(
                &mut cols[0],
                p,
                &ScopeTileSpec {
                    dot_color: p.accent_cyan,
                    label: s.metric_tok_s,
                    value_text: self.format_tok_s(),
                    samples: &tok_s,
                    fixed_range: None,
                    compact: false,
                    height,
                },
            );
            diegetic::draw_scope_tile(
                &mut cols[1],
                p,
                &ScopeTileSpec {
                    dot_color: p.accent_indigo,
                    label: s.metric_critic,
                    value_text: self.format_critic(),
                    samples: &critic,
                    fixed_range: Some((0.0, 1.0)),
                    compact: false,
                    height,
                },
            );
            diegetic::draw_scope_tile(
                &mut cols[2],
                p,
                &ScopeTileSpec {
                    dot_color: p.accent_pink,
                    label: s.metric_surprise,
                    value_text: self.format_surprise(),
                    samples: &surprise,
                    fixed_range: None,
                    compact: false,
                    height,
                },
            );
            diegetic::draw_scope_tile(
                &mut cols[3],
                p,
                &ScopeTileSpec {
                    dot_color: p.accent_mint,
                    label: s.metric_egm_recall,
                    value_text: self.format_egm_recall(),
                    samples: &egm,
                    fixed_range: Some((0.0, 1.0)),
                    compact: false,
                    height,
                },
            );
            diegetic::draw_scope_tile(
                &mut cols[4],
                p,
                &ScopeTileSpec {
                    dot_color: p.accent_amber,
                    label: s.metric_drift,
                    value_text: self.format_drift(),
                    samples: &drift,
                    fixed_range: None,
                    compact: false,
                    height,
                },
            );
        });
    }

    fn render_studio_canvas(&mut self, ui: &mut egui::Ui, p: &Palette, ctx: &egui::Context) {
        let s = self.config.language.strings();

        // 1. 5-Tile Live Telemetry Strip
        self.render_telemetry_strip(ui, p, 102.0);
        ui.add_space(10.0);

        // 2. Center Diegetic Hero Stage flanked by interactive glass faders + LED meter
        let drawer_h = if self.chat_drawer_open && !self.messages.is_empty() {
            110.0
        } else {
            0.0
        };
        let prompt_reserve = 56.0 + drawer_h;
        let stage_h = (ui.available_height() - prompt_reserve).max(250.0);

        let stage_shell = egui::Frame::new()
            .fill(Color32::from_rgb(7, 11, 18))
            .stroke(Stroke::new(1.0, p.hairline))
            .corner_radius(CornerRadius::same(14))
            .inner_margin(Margin::symmetric(12, 8))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.set_height(stage_h - 16.0);
                let inner_h = (stage_h - 24.0).max(220.0);

                ui.horizontal(|ui| {
                    // Left glass faders: Temp, Depth
                    let temp_norm = (self.config.temperature - TEMP_MIN) / (TEMP_MAX - TEMP_MIN);
                    let temp_label = format!("{:.1}", self.config.temperature);
                    if let Some(new_norm) = diegetic::draw_glass_fader(
                        ui,
                        p,
                        "fader_temp",
                        s.fader_temp,
                        &temp_label,
                        temp_norm,
                        inner_h,
                    ) {
                        self.config.temperature =
                            ((TEMP_MIN + new_norm * (TEMP_MAX - TEMP_MIN)) * 10.0).round() / 10.0;
                        self.fader_dirty_at = Some(Instant::now());
                    }

                    let depth_norm = (self.config.search_depth as f32 - DEPTH_MIN as f32)
                        / (DEPTH_MAX as f32 - DEPTH_MIN as f32);
                    let depth_label = format!("{}", self.config.search_depth);
                    if let Some(new_norm) = diegetic::draw_glass_fader(
                        ui,
                        p,
                        "fader_depth",
                        s.fader_depth,
                        &depth_label,
                        depth_norm,
                        inner_h,
                    ) {
                        self.config.search_depth = (DEPTH_MIN as f32
                            + new_norm * (DEPTH_MAX as f32 - DEPTH_MIN as f32))
                            .round() as u32;
                        self.fader_dirty_at = Some(Instant::now());
                    }

                    // Center Spine diegetic stage
                    let center_w = (ui.available_width() - 116.0).max(260.0);
                    let (stage_rect, _) =
                        ui.allocate_exact_size(Vec2::new(center_w, inner_h), Sense::hover());
                    let time = self.start_instant.elapsed().as_secs_f64();
                    let egm_label = self
                        .bundle_snapshot
                        .as_ref()
                        .and_then(|b| b.crafts.first().map(|c| c.name.as_str()))
                        .unwrap_or(s.stage_egm);
                    let epoch_code = self.epoch_display_code();
                    diegetic::draw_spine_stage(
                        ui,
                        p,
                        stage_rect,
                        &SpineStageSpec {
                            state: self.stage_state(),
                            time,
                            label_spine: s.stage_spine,
                            label_egm: egm_label,
                            label_epoch: &epoch_code,
                            tok_s: self.telemetry.tok_s.last(),
                        },
                    );

                    // Right: Budget / VRAM vertical LED bar + Context fader
                    diegetic::draw_led_meter_vertical(
                        ui,
                        p,
                        s.metric_budget_top,
                        s.metric_vram,
                        self.telemetry.vram_fraction(),
                        inner_h,
                    );

                    let ctx_norm = (self.config.context_tokens as f32 - CTX_MIN as f32)
                        / (CTX_MAX as f32 - CTX_MIN as f32);
                    let ctx_label = Self::format_context(self.config.context_tokens);
                    if let Some(new_norm) = diegetic::draw_glass_fader(
                        ui,
                        p,
                        "fader_ctx",
                        s.fader_context,
                        &ctx_label,
                        ctx_norm,
                        inner_h,
                    ) {
                        let raw = CTX_MIN as f32 + new_norm * (CTX_MAX as f32 - CTX_MIN as f32);
                        let snapped = ((raw / 512.0).round() * 512.0) as u32;
                        self.config.context_tokens = snapped.clamp(CTX_MIN, CTX_MAX);
                        self.fader_dirty_at = Some(Instant::now());
                    }
                });
            });
        theme::card_highlight_stroke(ui.painter(), stage_shell.response.rect, p);

        // 3. Collapsible recent reply drawer above the prompt bar
        if self.chat_drawer_open && !self.messages.is_empty() {
            ui.add_space(6.0);
            p.sub_tile().show(ui, |ui| {
                ui.set_width(ui.available_width());
                ScrollArea::vertical()
                    .id_salt("studio_reply_drawer")
                    .max_height(84.0)
                    .stick_to_bottom(true)
                    .show(ui, |ui| {
                        for msg in self.messages.iter().rev().take(4).rev() {
                            self.render_bubble(ui, p, msg, true);
                            ui.add_space(4.0);
                        }
                    });
            });
        }

        ui.add_space(8.0);
        self.render_bottom_prompt_bar(ui, p, ctx);
    }

    fn render_easy_canvas(&mut self, ui: &mut egui::Ui, p: &Palette, ctx: &egui::Context) {
        let s = self.config.language.strings();

        // Compact telemetry bar at top
        self.render_telemetry_strip(ui, p, 86.0);
        ui.add_space(10.0);

        let transcript_h = (ui.available_height() - 62.0).max(200.0);
        let card = p.glass_tile().show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.set_height(transcript_h - 24.0);
            ScrollArea::vertical()
                .id_salt("easy_chat_scroll")
                .stick_to_bottom(true)
                .show(ui, |ui| {
                    if self.messages.is_empty() {
                        ui.add_space(34.0);
                        ui.vertical_centered(|ui| {
                            theme::draw_icon(ui, Icon::Spark, 28.0, p.accent_cyan);
                            ui.add_space(8.0);
                            ui.label(
                                RichText::new(s.chat_empty_title)
                                    .size(18.0)
                                    .family(theme::bold_family())
                                    .color(p.text_primary),
                            );
                            ui.add_space(4.0);
                            ui.label(
                                RichText::new(s.chat_empty_body)
                                    .size(12.5)
                                    .color(p.text_secondary),
                            );
                            ui.add_space(14.0);
                            let mut picked = None;
                            for qp in [s.quick_prompt_1, s.quick_prompt_2, s.quick_prompt_3] {
                                if ui.button(qp).clicked() {
                                    picked = Some(qp.to_string());
                                }
                            }
                            if let Some(text) = picked {
                                self.draft = text;
                                self.send_chat(ctx);
                            }
                        });
                    } else {
                        for msg in &self.messages {
                            self.render_bubble(ui, p, msg, false);
                            ui.add_space(8.0);
                        }
                        if self.sending {
                            ui.label(
                                RichText::new(s.sending)
                                    .size(12.0)
                                    .italics()
                                    .color(p.text_secondary),
                            );
                        }
                    }
                });
        });
        theme::card_highlight_stroke(ui.painter(), card.response.rect, p);

        ui.add_space(8.0);
        self.render_bottom_prompt_bar(ui, p, ctx);
    }

    fn render_bottom_prompt_bar(&mut self, ui: &mut egui::Ui, p: &Palette, ctx: &egui::Context) {
        let s = self.config.language.strings();
        let mut send_now = false;

        ui.horizontal(|ui| {
            let right_chips_w = if self.full_mode == FullMode::Studio && !self.messages.is_empty() {
                326.0
            } else {
                252.0
            };
            let input_w = (ui.available_width() - right_chips_w).max(200.0);

            egui::Frame::new()
                .fill(Color32::from_rgba_unmultiplied(11, 16, 25, 235))
                .stroke(Stroke::new(1.0, p.hairline))
                .corner_radius(CornerRadius::same(11))
                .inner_margin(Margin::symmetric(12, 5))
                .show(ui, |ui| {
                    ui.set_width(input_w);
                    ui.horizontal(|ui| {
                        let resp = ui.add(
                            TextEdit::singleline(&mut self.draft)
                                .frame(egui::Frame::NONE)
                                .hint_text(s.prompt_studio_hint)
                                .desired_width(ui.available_width() - 42.0),
                        );
                        if resp.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter)) {
                            send_now = true;
                        }
                        if diegetic::draw_send_arrow(ui, p, !self.sending, p.accent_cyan) {
                            send_now = true;
                        }
                    });
                });

            if self.full_mode == FullMode::Studio && !self.messages.is_empty() {
                if ui
                    .add(
                        egui::Button::new(
                            RichText::new(s.replies_toggle)
                                .size(11.5)
                                .color(if self.chat_drawer_open {
                                    p.accent_cyan
                                } else {
                                    p.text_secondary
                                }),
                        )
                        .min_size(Vec2::new(66.0, 32.0)),
                    )
                    .clicked()
                {
                    self.chat_drawer_open = !self.chat_drawer_open;
                }
            }

            if ui
                .add(
                    egui::Button::new(RichText::new(s.copy_api).size(11.5))
                        .min_size(Vec2::new(76.0, 32.0)),
                )
                .clicked()
            {
                let url = self.config.normalized_base_url();
                self.copy_with_toast(ctx, url, s.copy_api);
            }

            if ui
                .add(
                    egui::Button::new(RichText::new(format!("{} ↺", s.rollback)).size(11.5))
                        .min_size(Vec2::new(84.0, 32.0)),
                )
                .clicked()
            {
                self.sub_view = SubView::Bundle;
            }

            if ui
                .add(
                    egui::Button::new(RichText::new(s.tab_fnords).size(11.5))
                        .min_size(Vec2::new(66.0, 32.0)),
                )
                .clicked()
            {
                self.sub_view = SubView::Fnords;
            }
        });

        if send_now {
            self.send_chat(ctx);
        }
    }

    // -------------------------------------------------------------------------
    // Shared Panels (Rigs, Soma Bundle, Fnords, Settings)
    // -------------------------------------------------------------------------

    fn render_toast(&self, ui: &mut egui::Ui, p: &Palette) {
        if let Some((msg, _, is_err)) = &self.toast {
            let color = if *is_err { p.danger_red } else { p.accent_mint };
            egui::Frame::new()
                .fill(Palette::soft_fill(color, p.dark))
                .stroke(Stroke::new(1.0, color))
                .corner_radius(CornerRadius::same(10))
                .inner_margin(Margin::symmetric(10, 5))
                .show(ui, |ui| {
                    ui.label(RichText::new(msg).size(11.5).strong().color(color));
                });
            ui.add_space(6.0);
        }
    }

    fn render_header(&self, ui: &mut egui::Ui, p: &Palette, title: &str, subtitle: &str) {
        ui.label(
            RichText::new(title)
                .size(20.0)
                .family(theme::bold_family())
                .color(p.text_primary),
        );
        ui.label(RichText::new(subtitle).size(12.0).color(p.text_secondary));
        ui.add_space(8.0);
    }

    fn render_bubble(&self, ui: &mut egui::Ui, p: &Palette, msg: &ChatBubble, compact: bool) {
        let s = self.config.language.strings();
        let is_user = msg.role == "user";
        let role_label = match msg.role.as_str() {
            "user" => s.role_user,
            "assistant" => s.role_assistant,
            _ => s.role_system,
        };
        let fill = if msg.is_error {
            Palette::soft_fill(p.danger_red, p.dark)
        } else if is_user {
            p.user_bubble
        } else {
            p.elevated_bg
        };
        let text_color = if msg.is_error {
            p.danger_red
        } else if is_user {
            p.user_bubble_text
        } else {
            p.text_primary
        };
        let max_w = if compact {
            ui.available_width() - 12.0
        } else {
            (ui.available_width() * 0.78).max(260.0)
        };

        let frame = egui::Frame::new()
            .fill(fill)
            .stroke(if is_user {
                Stroke::NONE
            } else {
                Stroke::new(1.0, if msg.is_error { p.danger_red } else { p.hairline })
            })
            .corner_radius(CornerRadius::same(12))
            .inner_margin(Margin::symmetric(11, 7));

        let align = if is_user {
            Layout::right_to_left(Align::TOP)
        } else {
            Layout::left_to_right(Align::TOP)
        };

        ui.with_layout(align, |ui| {
            frame.show(ui, |ui| {
                ui.set_max_width(max_w);
                ui.with_layout(Layout::top_down(Align::LEFT), |ui| {
                    ui.label(
                        RichText::new(role_label)
                            .size(10.0)
                            .strong()
                            .color(if is_user {
                                Color32::from_white_alpha(205)
                            } else {
                                p.text_secondary
                            }),
                    );
                    ui.label(
                        RichText::new(&msg.content)
                            .size(if compact { 12.0 } else { 13.0 })
                            .color(text_color),
                    );
                    if !compact {
                        if let Some(ref tel) = msg.telemetry {
                            ui.add_space(4.0);
                            ui.horizontal_wrapped(|ui| {
                                if let Some(ref ep) = tel.epoch_id {
                                    theme::chip(ui, p, &format!("{}: {ep}", s.tel_epoch), p.accent_indigo);
                                }
                                if let Some(b) = tel.budget_used {
                                    theme::chip(ui, p, &format!("{}: {b}", s.tel_budget), p.text_secondary);
                                }
                                if let Some(pp) = tel.pass_prob {
                                    theme::chip(ui, p, &format!("{}: {:.0}%", s.tel_pass, pp * 100.0), p.accent_mint);
                                }
                                if let Some(su) = tel.epistemic_surprise {
                                    theme::chip(ui, p, &format!("{}: {su:.2}", s.tel_surprise), p.accent_pink);
                                }
                                if !tel.routed_crafts.is_empty() {
                                    theme::chip(
                                        ui,
                                        p,
                                        &format!("{}: {}", s.tel_crafts, tel.routed_crafts.join(", ")),
                                        p.accent_cyan,
                                    );
                                }
                                if let Some(ref fm) = tel.failure_mode {
                                    if fm != "none" {
                                        theme::chip(ui, p, &format!("{}: {fm}", s.tel_failure), p.danger_red);
                                    }
                                }
                            });
                        }
                    }
                });
            });
        });
    }

    fn render_rigs_tab(&mut self, ui: &mut egui::Ui, p: &Palette, ctx: &egui::Context) {
        let s = self.config.language.strings();
        ScrollArea::vertical().id_salt("rigs_scroll").show(ui, |ui| {
            self.render_header(ui, p, s.rigs_title, s.rigs_subtitle);

            ui.horizontal_wrapped(|ui| {
                for preset in RigPreset::ALL {
                    let active = self.config.active_preset == preset;
                    let frame = egui::Frame::new()
                        .fill(if active {
                            Palette::soft_fill(p.copper_amber, p.dark)
                        } else {
                            p.card_glass
                        })
                        .stroke(Stroke::new(
                            if active { 1.5 } else { 1.0 },
                            if active { p.copper_amber } else { p.hairline },
                        ))
                        .corner_radius(CornerRadius::same(12))
                        .inner_margin(Margin::same(11));
                    let resp = frame.show(ui, |ui| {
                        ui.set_width(142.0);
                        ui.label(
                            RichText::new(preset.label(s))
                                .size(12.5)
                                .strong()
                                .color(if active { p.copper_amber } else { p.text_primary }),
                        );
                        ui.label(
                            RichText::new(preset.description(s))
                                .size(10.5)
                                .color(p.text_secondary),
                        );
                    });
                    theme::card_highlight_stroke(ui.painter(), resp.response.rect, p);
                    if resp.response.interact(Sense::click()).clicked() {
                        self.config.apply_preset(preset);
                        let _ = self.config.save();
                        self.trigger_health_check(ctx);
                    }
                }
            });

            ui.add_space(10.0);

            let card = p.glass_tile().show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal(|ui| {
                    ui.label(RichText::new(s.active_endpoint).size(13.5).strong());
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if ui.button(s.copy_curl).clicked() {
                            let curl = self.config.curl_snippet();
                            self.copy_with_toast(ctx, curl, s.copy_curl);
                        }
                        if ui.button(s.copy_env).clicked() {
                            let env = self.config.env_snippet();
                            self.copy_with_toast(ctx, env, s.copy_env);
                        }
                        if ui.button(s.copy_url).clicked() {
                            let url = self.config.normalized_base_url();
                            self.copy_with_toast(ctx, url, s.copy_url);
                        }
                    });
                });
                ui.add_space(6.0);
                egui::Grid::new("endpoint_grid")
                    .num_columns(2)
                    .spacing([12.0, 8.0])
                    .show(ui, |ui| {
                        ui.label(s.base_url);
                        ui.add(TextEdit::singleline(&mut self.config.base_url).desired_width(420.0));
                        ui.end_row();
                        ui.label(s.model_name);
                        ui.add(TextEdit::singleline(&mut self.config.model).desired_width(420.0));
                        ui.end_row();
                    });
                if !self.available_models.is_empty() {
                    ui.add_space(4.0);
                    ui.horizontal_wrapped(|ui| {
                        for m in self.available_models.clone() {
                            if ui.small_button(&m).clicked() {
                                self.config.model = m;
                            }
                        }
                    });
                }
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    if ui
                        .add(
                            egui::Button::new(
                                RichText::new(s.test_connection)
                                    .color(Color32::from_rgb(7, 10, 17))
                                    .strong(),
                            )
                            .fill(p.accent_cyan),
                        )
                        .clicked()
                    {
                        self.config.base_url = self.config.normalized_base_url();
                        let _ = self.config.save();
                        self.trigger_health_check(ctx);
                    }
                    if ui.button(s.fetch_models).clicked() {
                        self.trigger_fetch_models(ctx);
                    }
                });
            });
            theme::card_highlight_stroke(ui.painter(), card.response.rect, p);

            ui.add_space(10.0);

            ui.columns(2, |cols| {
                let zebra_running = self.procs.zebra_running();
                let zebra_bin = runtime::discover_binary("zebra", &self.config.zebra_bin);
                let zc = p.glass_tile().show(&mut cols[0], |ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(s.zebra_service).size(13.5).strong());
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            theme::status_pill(
                                ui,
                                p,
                                if zebra_running { p.accent_mint } else { p.text_secondary },
                                if zebra_running { s.status_running } else { s.status_stopped },
                            );
                        });
                    });
                    ui.add_space(4.0);
                    theme::chip(
                        ui,
                        p,
                        if zebra_bin.is_some() { s.status_found } else { s.status_missing },
                        if zebra_bin.is_some() { p.accent_cyan } else { p.accent_amber },
                    );
                    ui.add_space(6.0);
                    ui.add(
                        TextEdit::singleline(&mut self.config.zebra_model_path)
                            .hint_text("/path/to/model.gguf")
                            .desired_width(f32::INFINITY),
                    );
                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        ui.label(s.port_label);
                        let mut port_s = self.config.zebra_port.to_string();
                        if ui.add(TextEdit::singleline(&mut port_s).desired_width(64.0)).changed() {
                            if let Ok(port) = port_s.parse::<u16>() {
                                self.config.zebra_port = port;
                            }
                        }
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if zebra_running {
                                if ui.button(s.stop).clicked() {
                                    self.procs.stop_zebra();
                                }
                            } else if ui.button(s.start).clicked() {
                                if let Err(e) = self.procs.start_zebra(
                                    &self.config.zebra_bin,
                                    &self.config.zebra_model_path,
                                    self.config.zebra_port,
                                    &self.config.bundle_path,
                                ) {
                                    self.set_toast(e, true);
                                }
                            }
                        });
                    });
                });
                theme::card_highlight_stroke(cols[0].painter(), zc.response.rect, p);

                let soma_running = self.procs.soma_daemon_running();
                let soma_bin = runtime::discover_binary("soma-daemon", &self.config.soma_daemon_bin);
                let sc = p.glass_tile().show(&mut cols[1], |ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(s.soma_daemon_service).size(13.5).strong());
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            theme::status_pill(
                                ui,
                                p,
                                if soma_running { p.accent_mint } else { p.text_secondary },
                                if soma_running { s.status_running } else { s.status_stopped },
                            );
                        });
                    });
                    ui.add_space(4.0);
                    theme::chip(
                        ui,
                        p,
                        if soma_bin.is_some() { s.status_found } else { s.status_missing },
                        if soma_bin.is_some() { p.accent_cyan } else { p.accent_amber },
                    );
                    ui.add_space(6.0);
                    if let Some(ref bin) = soma_bin {
                        ui.label(RichText::new(bin.display().to_string()).size(11.0).color(p.text_secondary));
                    } else {
                        ui.label(RichText::new(s.auto_discovered).size(11.0).color(p.text_secondary));
                    }
                    ui.add_space(10.0);
                    ui.horizontal(|ui| {
                        ui.label(s.port_label);
                        let mut port_s = self.config.soma_daemon_port.to_string();
                        if ui.add(TextEdit::singleline(&mut port_s).desired_width(64.0)).changed() {
                            if let Ok(port) = port_s.parse::<u16>() {
                                self.config.soma_daemon_port = port;
                            }
                        }
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if soma_running {
                                if ui.button(s.stop).clicked() {
                                    self.procs.stop_soma_daemon();
                                }
                            } else if ui.button(s.start).clicked() {
                                if let Err(e) = self.procs.start_soma_daemon(
                                    &self.config.soma_daemon_bin,
                                    &self.config.bundle_path,
                                    self.config.soma_daemon_port,
                                ) {
                                    self.set_toast(e, true);
                                }
                            }
                        });
                    });
                });
                theme::card_highlight_stroke(cols[1].painter(), sc.response.rect, p);
            });

            ui.add_space(10.0);

            p.glass_tile().show(ui, |ui| {
                ui.set_width(ui.available_width());
                egui::CollapsingHeader::new(RichText::new(s.process_logs).size(13.0).strong())
                    .default_open(false)
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                if ui.small_button(s.clear).clicked() {
                                    self.procs.clear_logs();
                                }
                            });
                        });
                        let logs = self.procs.log_snapshot();
                        p.sub_tile().show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ScrollArea::vertical()
                                .id_salt("logs_scroll")
                                .max_height(140.0)
                                .stick_to_bottom(true)
                                .show(ui, |ui| {
                                    if logs.is_empty() {
                                        ui.label(RichText::new(s.no_logs_yet).size(11.5).color(p.text_secondary));
                                    } else {
                                        for line in logs {
                                            ui.label(RichText::new(line).monospace().size(11.0).color(p.text_primary));
                                        }
                                    }
                                });
                        });
                    });
            });
        });
    }

    fn render_soma_tab(&mut self, ui: &mut egui::Ui, p: &Palette) {
        let s = self.config.language.strings();
        ScrollArea::vertical().id_salt("soma_scroll").show(ui, |ui| {
            self.render_header(ui, p, s.soma_title, s.soma_subtitle);

            let bar = p.glass_tile().show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal(|ui| {
                    ui.label(s.bundle_path);
                    ui.add(
                        TextEdit::singleline(&mut self.config.bundle_path)
                            .hint_text("/path/to/my.soma")
                            .desired_width(420.0),
                    );
                    if ui
                        .add(
                            egui::Button::new(RichText::new(s.verify).color(Color32::WHITE).strong())
                                .fill(p.accent_indigo),
                        )
                        .clicked()
                    {
                        let _ = self.config.save();
                        self.verify_bundle();
                    }
                });
            });
            theme::card_highlight_stroke(ui.painter(), bar.response.rect, p);
            ui.add_space(10.0);

            if let Some(ref err) = self.bundle_error {
                p.sub_tile().show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.label(RichText::new(err).color(p.danger_red).size(12.0));
                });
                ui.add_space(10.0);
            }

            let Some(snap) = self.bundle_snapshot.clone() else {
                p.glass_tile().show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.label(RichText::new(s.no_bundle_hint).color(p.text_secondary));
                });
                return;
            };

            let hero = p.glass_tile().show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal(|ui| {
                    ui.label(RichText::new(&snap.name).size(17.0).strong());
                    theme::status_pill(
                        ui,
                        p,
                        if snap.verified { p.accent_mint } else { p.danger_red },
                        if snap.verified { s.bundle_verified } else { s.bundle_unverified },
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if self.confirm_rollback {
                            if ui
                                .add(
                                    egui::Button::new(RichText::new(s.confirm).color(Color32::WHITE).strong())
                                        .fill(p.danger_red),
                                )
                                .clicked()
                            {
                                self.perform_rollback();
                            }
                            if ui.button(s.cancel).clicked() {
                                self.confirm_rollback = false;
                            }
                        } else {
                            let can_rollback = snap.previous_epoch.is_some()
                                || snap.epochs.iter().any(|e| e.is_live && e.parent.is_some());
                            if ui.add_enabled(can_rollback, egui::Button::new(s.rollback)).clicked() {
                                self.confirm_rollback = true;
                            }
                        }
                    });
                });

                if self.confirm_rollback {
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new(format!("{}: {}", s.rollback_confirm_title, s.rollback_confirm_body))
                            .size(11.5)
                            .color(p.accent_amber),
                    );
                }

                ui.add_space(6.0);
                ui.horizontal_wrapped(|ui| {
                    theme::chip(ui, p, &format!("{}: {}", s.active_epoch_label, snap.active_epoch), p.accent_indigo);
                    if let Some(prev) = snap.previous_epoch {
                        theme::chip(ui, p, &format!("{}: {prev}", s.previous_epoch_label), p.text_secondary);
                    }
                    if !snap.spine_model.is_empty() {
                        theme::chip(
                            ui,
                            p,
                            &format!("{}: {} {}", s.spine_label, snap.spine_model, snap.spine_quant),
                            p.accent_mint,
                        );
                    }
                    if !snap.epoch_hash_short.is_empty() {
                        theme::chip(ui, p, &snap.epoch_hash_short, p.text_secondary);
                    }
                });
            });
            theme::card_highlight_stroke(ui.painter(), hero.response.rect, p);
            ui.add_space(10.0);

            ui.columns(2, |cols| {
                p.glass_tile().show(&mut cols[0], |ui| {
                    ui.set_width(ui.available_width());
                    ui.label(RichText::new(s.crafts_heading).size(13.5).strong());
                    ui.add_space(4.0);
                    if snap.crafts.is_empty() {
                        ui.label(RichText::new(s.no_crafts).color(p.text_secondary));
                    } else {
                        for c in &snap.crafts {
                            p.sub_tile().show(ui, |ui| {
                                ui.set_width(ui.available_width());
                                ui.horizontal(|ui| {
                                    ui.label(RichText::new(&c.name).strong());
                                    theme::chip(ui, p, &c.version, p.accent_cyan);
                                    if !c.mount.is_empty() {
                                        theme::chip(ui, p, &c.mount, p.text_secondary);
                                    }
                                });
                                ui.label(
                                    RichText::new(format!(
                                        "{} · {} · receipts {}/{}",
                                        c.kind, c.hash_short, c.receipts_ok, c.receipt_count
                                    ))
                                    .size(11.0)
                                    .color(p.text_secondary),
                                );
                            });
                            ui.add_space(4.0);
                        }
                    }
                });

                p.glass_tile().show(&mut cols[1], |ui| {
                    ui.set_width(ui.available_width());
                    ui.label(RichText::new(s.handbooks_heading).size(13.5).strong());
                    ui.add_space(4.0);
                    if snap.handbooks.is_empty() {
                        ui.label(RichText::new(s.no_handbooks).color(p.text_secondary));
                    } else {
                        for h in &snap.handbooks {
                            p.sub_tile().show(ui, |ui| {
                                ui.set_width(ui.available_width());
                                ui.label(RichText::new(&h.name).strong());
                                ui.label(RichText::new(&h.dir).size(11.0).color(p.text_secondary));
                            });
                            ui.add_space(4.0);
                        }
                    }
                });
            });

            ui.add_space(10.0);

            p.glass_tile().show(ui, |ui| {
                ui.set_width(ui.available_width());
                egui::CollapsingHeader::new(RichText::new(s.epoch_history).size(13.0).strong())
                    .default_open(true)
                    .show(ui, |ui| {
                        for e in &snap.epochs {
                            p.sub_tile().show(ui, |ui| {
                                ui.set_width(ui.available_width());
                                ui.horizontal(|ui| {
                                    ui.label(RichText::new(format!("epoch_{:04}", e.n)).strong().monospace());
                                    if e.is_live {
                                        theme::chip(ui, p, "LIVE", p.accent_mint);
                                    }
                                    theme::chip(
                                        ui,
                                        p,
                                        if e.chain_ok { s.chain_ok } else { s.chain_broken },
                                        if e.chain_ok { p.accent_mint } else { p.danger_red },
                                    );
                                    if let Some(parent) = e.parent {
                                        theme::chip(ui, p, &format!("<- {parent:04}"), p.text_secondary);
                                    }
                                    ui.label(
                                        RichText::new(format!(
                                            "{} crafts · {} handbooks · {}",
                                            e.craft_count, e.handbook_count, e.hash_short
                                        ))
                                        .size(11.0)
                                        .color(p.text_secondary),
                                    );
                                });
                                if !e.reason.is_empty() || !e.created_at.is_empty() {
                                    ui.label(
                                        RichText::new(format!("{}  {}", e.created_at, e.reason))
                                            .size(11.0)
                                            .color(p.text_secondary),
                                    );
                                }
                                if !e.problem.is_empty() {
                                    ui.label(RichText::new(&e.problem).size(11.0).color(p.danger_red));
                                }
                            });
                            ui.add_space(4.0);
                        }
                        if !snap.journal.is_empty() {
                            ui.add_space(4.0);
                            ui.separator();
                            for j in snap.journal.iter().take(6) {
                                ui.label(
                                    RichText::new(format!(
                                        "{} · {} ({} -> {}) {}",
                                        j.ts,
                                        j.action,
                                        j.from.map(|f| f.to_string()).unwrap_or_else(|| "-".into()),
                                        j.to,
                                        j.reason
                                    ))
                                    .monospace()
                                    .size(10.5)
                                    .color(p.text_secondary),
                                );
                            }
                        }
                    });
            });
        });
    }

    fn render_fnords_tab(&mut self, ui: &mut egui::Ui, p: &Palette, ctx: &egui::Context) {
        let s = self.config.language.strings();
        ScrollArea::vertical().id_salt("fnords_scroll").show(ui, |ui| {
            self.render_header(ui, p, s.fnords_title, s.fnords_subtitle);

            let fnords_bin = runtime::discover_binary("fnords", &self.config.fnords_bin);
            let top = p.glass_tile().show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal(|ui| {
                    theme::draw_icon(ui, Icon::Fnords, 18.0, p.accent_amber);
                    ui.label(RichText::new(s.fnords_binary_status).strong());
                    theme::status_pill(
                        ui,
                        p,
                        if fnords_bin.is_some() { p.accent_mint } else { p.accent_amber },
                        if fnords_bin.is_some() { s.status_found } else { s.status_missing },
                    );
                });
                if let Some(ref bin) = fnords_bin {
                    ui.label(RichText::new(bin.display().to_string()).monospace().size(11.5).color(p.accent_cyan));
                } else {
                    ui.label(RichText::new(s.fnords_missing_note).size(11.5).color(p.accent_amber));
                }
                ui.label(RichText::new(s.fnords_ui_note).size(11.0).color(p.text_secondary));
            });
            theme::card_highlight_stroke(ui.painter(), top.response.rect, p);
            ui.add_space(10.0);

            p.glass_tile().show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal(|ui| {
                    ui.label(s.recipe_path);
                    ui.add(
                        TextEdit::singleline(&mut self.fnords_recipe)
                            .hint_text("recipes/example.toml")
                            .desired_width(400.0),
                    );
                });
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    if ui.add_enabled(!self.fnords_busy, egui::Button::new(s.fnords_check)).clicked() {
                        self.fnords_busy = true;
                        runtime::spawn_fnords_command(
                            "--version".to_string(),
                            self.config.fnords_bin.clone(),
                            vec!["--version".to_string()],
                            self.tx.clone(),
                            ctx.clone(),
                        );
                    }
                    if ui
                        .add_enabled(
                            !self.fnords_busy && !self.fnords_recipe.trim().is_empty(),
                            egui::Button::new(s.fnords_plan),
                        )
                        .clicked()
                    {
                        self.fnords_busy = true;
                        let recipe = self.fnords_recipe.trim().to_string();
                        runtime::spawn_fnords_command(
                            format!("plan {recipe}"),
                            self.config.fnords_bin.clone(),
                            vec!["plan".to_string(), recipe],
                            self.tx.clone(),
                            ctx.clone(),
                        );
                    }
                    if ui
                        .add_enabled(
                            !self.fnords_busy && !self.fnords_recipe.trim().is_empty(),
                            egui::Button::new(
                                RichText::new(s.fnords_run)
                                    .color(Color32::from_rgb(7, 10, 17))
                                    .strong(),
                            )
                            .fill(p.accent_cyan),
                        )
                        .clicked()
                    {
                        self.fnords_busy = true;
                        let recipe = self.fnords_recipe.trim().to_string();
                        runtime::spawn_fnords_command(
                            format!("run {recipe}"),
                            self.config.fnords_bin.clone(),
                            vec!["run".to_string(), recipe],
                            self.tx.clone(),
                            ctx.clone(),
                        );
                    }
                    if ui.add_enabled(!self.fnords_busy, egui::Button::new(s.fnords_launch_ui)).clicked() {
                        self.fnords_busy = true;
                        runtime::spawn_fnords_command(
                            "ui".to_string(),
                            self.config.fnords_bin.clone(),
                            vec!["ui".to_string()],
                            self.tx.clone(),
                            ctx.clone(),
                        );
                    }
                });
            });
            ui.add_space(10.0);

            p.glass_tile().show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.label(RichText::new(s.fnords_output).size(13.5).strong());
                ui.add_space(6.0);
                p.sub_tile().show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ScrollArea::vertical().id_salt("fnords_out_scroll").max_height(240.0).show(ui, |ui| {
                        let text = if self.fnords_output.is_empty() {
                            s.no_logs_yet
                        } else {
                            &self.fnords_output
                        };
                        ui.label(
                            RichText::new(text).monospace().size(11.5).color(if self.fnords_error {
                                p.danger_red
                            } else {
                                p.text_primary
                            }),
                        );
                    });
                });
            });
        });
    }

    fn render_settings_tab(&mut self, ui: &mut egui::Ui, p: &Palette, ctx: &egui::Context) {
        let s = self.config.language.strings();
        ScrollArea::vertical().id_salt("settings_scroll").show(ui, |ui| {
            self.render_header(ui, p, s.settings_title, s.settings_subtitle);

            let a = p.glass_tile().show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.label(RichText::new(s.section_appearance).size(13.5).strong());
                ui.add_space(6.0);
                egui::Grid::new("settings_appearance")
                    .num_columns(2)
                    .spacing([16.0, 10.0])
                    .show(ui, |ui| {
                        ui.label(s.language_label);
                        egui::ComboBox::from_id_salt("settings_lang")
                            .selected_text(self.config.language.native_name())
                            .show_ui(ui, |ui| {
                                for lang in Language::ALL {
                                    ui.selectable_value(&mut self.config.language, lang, lang.native_name());
                                }
                            });
                        ui.end_row();

                        ui.label(s.theme_label);
                        ui.horizontal(|ui| {
                            for mode in ThemeMode::ALL {
                                let label = match mode {
                                    ThemeMode::System => s.theme_system,
                                    ThemeMode::Light => s.theme_light,
                                    ThemeMode::Dark => s.theme_dark,
                                };
                                ui.selectable_value(&mut self.config.theme, mode, label);
                            }
                        });
                        ui.end_row();
                    });
                ui.add_space(6.0);
                ui.checkbox(&mut self.config.mini_mode, s.start_in_mini);
                ui.checkbox(&mut self.config.auto_start_local, s.auto_start_local);
            });
            theme::card_highlight_stroke(ui.painter(), a.response.rect, p);
            ui.add_space(10.0);

            p.glass_tile().show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.label(RichText::new(s.section_paths).size(13.5).strong());
                ui.add_space(6.0);
                egui::Grid::new("settings_paths")
                    .num_columns(2)
                    .spacing([16.0, 8.0])
                    .show(ui, |ui| {
                        ui.label(s.zebra_bin);
                        ui.add(TextEdit::singleline(&mut self.config.zebra_bin).hint_text(s.auto_discovered).desired_width(400.0));
                        ui.end_row();
                        ui.label(s.soma_daemon_bin);
                        ui.add(TextEdit::singleline(&mut self.config.soma_daemon_bin).hint_text(s.auto_discovered).desired_width(400.0));
                        ui.end_row();
                        ui.label(s.fnords_bin);
                        ui.add(TextEdit::singleline(&mut self.config.fnords_bin).hint_text(s.auto_discovered).desired_width(400.0));
                        ui.end_row();
                        ui.label(s.bundle_path);
                        ui.add(TextEdit::singleline(&mut self.config.bundle_path).desired_width(400.0));
                        ui.end_row();
                    });
            });
            ui.add_space(10.0);

            p.glass_tile().show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.label(RichText::new(s.section_network).size(13.5).strong());
                ui.add_space(6.0);
                egui::Grid::new("settings_network")
                    .num_columns(2)
                    .spacing([16.0, 8.0])
                    .show(ui, |ui| {
                        ui.label(s.api_key_env);
                        ui.add(TextEdit::singleline(&mut self.config.api_key_env).desired_width(280.0));
                        ui.end_row();
                        ui.label(s.config_file_label);
                        let path_str = config::config_path()
                            .map(|p| p.display().to_string())
                            .unwrap_or_else(|| "-".to_string());
                        ui.label(RichText::new(path_str).monospace().size(11.0).color(p.text_secondary));
                        ui.end_row();
                    });
            });
            ui.add_space(12.0);

            ui.horizontal(|ui| {
                if ui
                    .add(
                        egui::Button::new(
                            RichText::new(s.save)
                                .color(Color32::from_rgb(7, 10, 17))
                                .strong(),
                        )
                        .fill(p.accent_cyan)
                        .min_size(Vec2::new(100.0, 32.0)),
                    )
                    .clicked()
                {
                    self.config.clamp_faders();
                    self.config.base_url = self.config.normalized_base_url();
                    match self.config.save() {
                        Ok(_) => {
                            theme::apply_theme(ctx, self.config.theme);
                            self.set_toast(s.saved_ok, false);
                        }
                        Err(e) => self.set_toast(e, true),
                    }
                }
                if ui.button(s.reset).clicked() {
                    self.config = AppConfig::default();
                    theme::apply_theme(ctx, self.config.theme);
                }
            });
        });
    }
}

impl eframe::App for VegavisApp {
    fn clear_color(&self, _visuals: &egui::Visuals) -> [f32; 4] {
        [0.0, 0.0, 0.0, 0.0]
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();

        if !self.auto_started {
            self.auto_started = true;
            if self.config.auto_start_local && !self.demo_telemetry && self.snapshot_path.is_none() {
                self.start_local_rig(&ctx);
            }
        }

        if let Some(ref target) = self.snapshot_path {
            if !self.snapshot_done {
                let captured = ctx.input(|i| {
                    i.events.iter().find_map(|e| match e {
                        egui::Event::Screenshot { image, .. } => Some(image.clone()),
                        _ => None,
                    })
                });
                if let Some(image) = captured {
                    let w = image.size[0] as u32;
                    let h = image.size[1] as u32;
                    match crate::snapshot::write_png_rgba(target, w, h, image.as_raw()) {
                        Ok(()) => {
                            println!("snapshot saved: {} ({w}x{h})", target.display());
                            self.snapshot_done = true;
                            ctx.send_viewport_cmd(ViewportCommand::Close);
                        }
                        Err(err) => {
                            eprintln!("snapshot failed: {err}");
                            std::process::exit(1);
                        }
                    }
                } else {
                    self.snapshot_frames = self.snapshot_frames.saturating_add(1);
                    if self.snapshot_frames >= 6 && !self.snapshot_requested {
                        self.snapshot_requested = true;
                        ctx.send_viewport_cmd(ViewportCommand::Screenshot(egui::UserData::default()));
                    }
                    ctx.request_repaint();
                }
            }
        }

        self.poll_events(&ctx);

        if let Some(size) = self.pending_resize.take() {
            ctx.send_viewport_cmd(ViewportCommand::InnerSize(size));
        }

        // Smooth animation when diegetic stage / mini orb is visible
        let animating = self.mini_mode
            || (self.full_mode == FullMode::Studio && self.sub_view == SubView::None);
        if animating {
            let interval_ms = match self.stage_state() {
                StageStateKind::Live | StageStateKind::Starting => 16,
                StageStateKind::Standby => 65,
                StageStateKind::Offline => 180,
            };
            ctx.request_repaint_after(Duration::from_millis(interval_ms));
        }

        let palette = theme::apply_theme(&ctx, self.config.theme);
        let full_rect = ui.max_rect();

        egui::CentralPanel::default()
            .frame(egui::Frame::NONE)
            .show(ui, |ui| {
                theme::paint_glass_shell(ui, full_rect, &palette);
                egui::Frame::NONE
                    .inner_margin(Margin::symmetric(12, 8))
                    .show(ui, |ui| {
                        if self.mini_mode {
                            self.render_mini_header(ui, &palette, &ctx);
                            ui.add_space(10.0);
                            self.render_mini(ui, &palette, &ctx);
                        } else {
                            self.render_full_header(ui, &palette, &ctx);
                            ui.add_space(10.0);
                            self.render_full(ui, &palette, &ctx);
                        }
                    });
            });
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        self.procs.stop_all();
    }
}
