// SPDX-License-Identifier: Apache-2.0
//! Smoked-obsidian Liquid Glass design system for Vegavis Desktop & SomaBar.
//!
//! Features:
//! - Deep navy-obsidian glass palette (`#0a0f18` -> `#070a11`) with crisp cool rims
//! - 5-tile telemetry accent tokens (cyan, indigo, pink, mint, amber)
//! - Bundled Geist Sans (Medium/SemiBold/Bold) & Geist Mono + OS CJK fallback
//! - Procedural vector icons & geometric Vegavis emblem

use eframe::egui::{
    self, Color32, CornerRadius, FontData, FontDefinitions, FontFamily, FontId, Margin, Pos2,
    Rect, Shadow, Stroke, TextStyle, ThemePreference, Vec2,
};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum ThemeMode {
    System,
    Light,
    #[default]
    Dark,
}

impl ThemeMode {
    pub const ALL: [ThemeMode; 3] = [ThemeMode::System, ThemeMode::Light, ThemeMode::Dark];
}

/// Semantic Liquid Glass surface & accent palette.
#[derive(Debug, Clone, Copy)]
pub struct Palette {
    pub dark: bool,
    /// Outer translucent glass shell backdrop.
    pub window_glass: Color32,
    /// Bottom obsidian fade stop for backdrop gradient.
    pub window_bg_deep: Color32,
    /// Solid-equivalent reference background (for contrast verification).
    #[cfg(test)]
    pub window_bg: Color32,
    /// Floating translucent left rail fill.
    pub sidebar_glass: Color32,
    /// Frosted dark glass tile fill.
    pub card_glass: Color32,
    /// Solid-equivalent card background (for contrast verification).
    pub card_bg: Color32,
    /// Recessed inset well / track / input fill.
    pub elevated_bg: Color32,
    /// Subtle hairline border for cards/wells.
    pub hairline: Color32,
    /// Cool top/outer specular rim (`rgba(170,190,225,0.16..0.22)`).
    pub specular_hi: Color32,
    /// Ambient cool spotlight sheen inside shell & diegetic stage.
    pub glass_sheen: Color32,
    // Exact 5-tile telemetry & rig accent tokens
    pub accent_cyan: Color32,   // #38bdf8 — Tok/s, right lobe, send arrow
    pub accent_indigo: Color32, // #818cf8 — Critic, A100 Teacher
    pub accent_pink: Color32,   // #f472b6 — Surprise, peak LED
    pub accent_mint: Color32,   // #34d399 — EGM Recall, Live LED, API jack
    pub accent_amber: Color32,  // #fbbf24 — Drift, VRAM
    pub copper_amber: Color32,  // #f59e0b — Active rig rim, 16KB EGM lobe
    pub danger_red: Color32,
    pub text_primary: Color32,
    pub text_secondary: Color32,
    pub text_dim: Color32,
    pub user_bubble: Color32,
    pub user_bubble_text: Color32,
}

impl Palette {
    pub const LIGHT: Palette = Palette {
        dark: false,
        window_glass: Color32::from_rgba_premultiplied(238, 241, 247, 238),
        window_bg_deep: Color32::from_rgb(228, 233, 242),
        #[cfg(test)]
        window_bg: Color32::from_rgb(240, 242, 247),
        sidebar_glass: Color32::from_rgba_premultiplied(255, 255, 255, 175),
        card_glass: Color32::from_rgba_premultiplied(255, 255, 255, 210),
        card_bg: Color32::from_rgb(252, 253, 255),
        elevated_bg: Color32::from_rgba_premultiplied(226, 232, 242, 195),
        hairline: Color32::from_rgba_premultiplied(15, 23, 42, 30),
        specular_hi: Color32::from_rgba_premultiplied(255, 255, 255, 220),
        glass_sheen: Color32::from_rgba_premultiplied(56, 189, 248, 22),
        accent_cyan: Color32::from_rgb(2, 132, 199),
        accent_indigo: Color32::from_rgb(79, 70, 229),
        accent_pink: Color32::from_rgb(219, 39, 119),
        accent_mint: Color32::from_rgb(5, 150, 105),
        accent_amber: Color32::from_rgb(217, 119, 6),
        copper_amber: Color32::from_rgb(217, 119, 6),
        danger_red: Color32::from_rgb(220, 50, 56),
        text_primary: Color32::from_rgb(15, 23, 42),
        text_secondary: Color32::from_rgb(71, 85, 105),
        text_dim: Color32::from_rgb(120, 132, 152),
        user_bubble: Color32::from_rgb(2, 116, 196),
        user_bubble_text: Color32::WHITE,
    };

    /// Smoked Obsidian Glass (`#0a0f18` -> `#070a11`) matching the approved renders.
    pub const DARK: Palette = Palette {
        dark: true,
        window_glass: Color32::from_rgba_unmultiplied_const(10, 15, 24, 246),
        window_bg_deep: Color32::from_rgb(7, 10, 17),
        #[cfg(test)]
        window_bg: Color32::from_rgb(10, 15, 24),
        sidebar_glass: Color32::from_rgba_unmultiplied_const(18, 24, 36, 195),
        card_glass: Color32::from_rgba_unmultiplied_const(18, 25, 38, 210),
        card_bg: Color32::from_rgb(18, 25, 38),
        elevated_bg: Color32::from_rgba_unmultiplied_const(10, 14, 22, 220),
        hairline: Color32::from_rgba_unmultiplied_const(170, 190, 225, 36),
        specular_hi: Color32::from_rgba_unmultiplied_const(170, 190, 225, 56),
        glass_sheen: Color32::from_rgba_unmultiplied_const(56, 189, 248, 26),
        accent_cyan: Color32::from_rgb(56, 189, 248),    // #38bdf8
        accent_indigo: Color32::from_rgb(129, 140, 248), // #818cf8
        accent_pink: Color32::from_rgb(244, 114, 182),   // #f472b6
        accent_mint: Color32::from_rgb(52, 211, 153),    // #34d399
        accent_amber: Color32::from_rgb(251, 191, 36),   // #fbbf24
        copper_amber: Color32::from_rgb(245, 158, 11),   // #f59e0b
        danger_red: Color32::from_rgb(248, 113, 113),
        text_primary: Color32::from_rgb(241, 245, 252),
        text_secondary: Color32::from_rgb(154, 168, 192),
        text_dim: Color32::from_rgb(100, 116, 140),
        user_bubble: Color32::from_rgb(14, 116, 178),
        user_bubble_text: Color32::WHITE,
    };

    pub fn for_mode(mode: ThemeMode, system_dark: bool) -> Self {
        let use_dark = match mode {
            ThemeMode::Light => false,
            ThemeMode::Dark => true,
            ThemeMode::System => system_dark,
        };
        if use_dark {
            Self::DARK
        } else {
            Self::LIGHT
        }
    }

    pub fn active(ctx: &egui::Context, mode: ThemeMode) -> Self {
        let sys_dark = match ctx.system_theme() {
            Some(egui::Theme::Light) => false,
            Some(egui::Theme::Dark) => true,
            None => matches!(ctx.theme(), egui::Theme::Dark),
        };
        Self::for_mode(mode, sys_dark)
    }

    pub fn soft_fill(color: Color32, dark: bool) -> Color32 {
        let alpha = if dark { 38 } else { 24 };
        Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), alpha)
    }

    pub fn rim_alpha(color: Color32, alpha: u8) -> Color32 {
        Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), alpha)
    }

    /// Rounded frosted smoked-glass card with subtle specular border.
    pub fn glass_tile(&self) -> egui::Frame {
        egui::Frame::new()
            .fill(self.card_glass)
            .stroke(Stroke::new(1.0, self.hairline))
            .corner_radius(CornerRadius::same(14))
            .inner_margin(Margin::same(13))
            .shadow(Shadow {
                offset: [0, 6],
                blur: if self.dark { 18 } else { 12 },
                spread: 0,
                color: Color32::from_black_alpha(if self.dark { 90 } else { 12 }),
            })
    }

    /// Recessed dark inset well (telemetry floor, inputs, nested modules).
    pub fn sub_tile(&self) -> egui::Frame {
        egui::Frame::new()
            .fill(self.elevated_bg)
            .stroke(Stroke::new(1.0, self.hairline))
            .corner_radius(CornerRadius::same(11))
            .inner_margin(Margin::same(10))
    }

    /// Floating translucent left glass rail.
    pub fn sidebar_rail(&self) -> egui::Frame {
        egui::Frame::new()
            .fill(self.sidebar_glass)
            .stroke(Stroke::new(1.0, self.hairline))
            .corner_radius(CornerRadius::same(14))
            .inner_margin(Margin::symmetric(10, 12))
    }
}

/// Paint the frameless rounded smoked-obsidian Liquid Glass shell backdrop + cool specular rim.
pub fn paint_glass_shell(ui: &egui::Ui, rect: Rect, p: &Palette) {
    let painter = ui.painter();
    let radius = CornerRadius::same(18);

    // Base deep glass body
    painter.rect_filled(rect, radius, p.window_glass);

    // Vertical obsidian gradient deepening toward `#070a11` at bottom
    if p.dark {
        let bands = 14;
        for i in 0..bands {
            let t0 = i as f32 / bands as f32;
            let t1 = (i + 1) as f32 / bands as f32;
            let a = (t0 * t0 * 170.0) as u8;
            if a == 0 {
                continue;
            }
            let band = Rect::from_min_max(
                Pos2::new(rect.left() + 1.0, rect.top() + rect.height() * t0),
                Pos2::new(rect.right() - 1.0, rect.top() + rect.height() * t1 + 0.5),
            );
            let r = if i == bands - 1 {
                CornerRadius {
                    nw: 0,
                    ne: 0,
                    sw: 17,
                    se: 17,
                }
            } else {
                CornerRadius::ZERO
            };
            painter.rect_filled(
                band,
                r,
                Color32::from_rgba_unmultiplied(
                    p.window_bg_deep.r(),
                    p.window_bg_deep.g(),
                    p.window_bg_deep.b(),
                    a,
                ),
            );
        }
    }

    // Subtle top ambient cool radial-like sheen
    let sheen_bands = 10;
    let sheen_h = (rect.height() * 0.34).max(110.0);
    for i in 0..sheen_bands {
        let t0 = i as f32 / sheen_bands as f32;
        let t1 = (i + 1) as f32 / sheen_bands as f32;
        let a = (p.glass_sheen.a() as f32 * (1.0 - t0).powf(2.2)) as u8;
        if a == 0 {
            continue;
        }
        let band = Rect::from_min_max(
            Pos2::new(rect.left() + 1.0, rect.top() + 1.0 + sheen_h * t0),
            Pos2::new(rect.right() - 1.0, rect.top() + 1.0 + sheen_h * t1),
        );
        let band_r = if i == 0 {
            CornerRadius {
                nw: 17,
                ne: 17,
                sw: 0,
                se: 0,
            }
        } else {
            CornerRadius::ZERO
        };
        painter.rect_filled(
            band,
            band_r,
            Color32::from_rgba_unmultiplied(
                p.glass_sheen.r(),
                p.glass_sheen.g(),
                p.glass_sheen.b(),
                a,
            ),
        );
    }

    // Crisp outer specular rim
    painter.rect_stroke(
        rect.shrink(0.5),
        radius,
        Stroke::new(1.0, p.specular_hi),
        egui::StrokeKind::Inside,
    );

    // Subtle bright top rim highlight line
    painter.line_segment(
        [
            Pos2::new(rect.left() + 28.0, rect.top() + 1.2),
            Pos2::new(rect.right() - 28.0, rect.top() + 1.2),
        ],
        Stroke::new(
            1.0,
            Color32::from_rgba_unmultiplied(210, 226, 250, if p.dark { 72 } else { 190 }),
        ),
    );
}

/// Subtle top specular highlight across a card rect.
pub fn card_highlight_stroke(painter: &egui::Painter, rect: Rect, p: &Palette) {
    painter.line_segment(
        [
            Pos2::new(rect.left() + 14.0, rect.top() + 0.8),
            Pos2::new(rect.right() - 14.0, rect.top() + 0.8),
        ],
        Stroke::new(
            1.0,
            Color32::from_rgba_unmultiplied(
                p.specular_hi.r(),
                p.specular_hi.g(),
                p.specular_hi.b(),
                if p.dark { 58 } else { 160 },
            ),
        ),
    );
}

/// Apply smoked-obsidian Liquid Glass visuals and Geist typography styles.
pub fn apply_theme(ctx: &egui::Context, mode: ThemeMode) -> Palette {
    let pref = match mode {
        ThemeMode::System => ThemePreference::System,
        ThemeMode::Light => ThemePreference::Light,
        ThemeMode::Dark => ThemePreference::Dark,
    };
    ctx.set_theme(pref);

    let p = Palette::active(ctx, mode);
    let mut visuals = if p.dark {
        egui::Visuals::dark()
    } else {
        egui::Visuals::light()
    };

    visuals.window_fill = Color32::TRANSPARENT;
    visuals.panel_fill = Color32::TRANSPARENT;
    visuals.faint_bg_color = p.elevated_bg;
    visuals.extreme_bg_color = p.elevated_bg;
    visuals.code_bg_color = p.elevated_bg;
    visuals.window_corner_radius = CornerRadius::same(18);
    visuals.menu_corner_radius = CornerRadius::same(12);
    visuals.window_stroke = Stroke::new(1.0, p.specular_hi);

    visuals.selection.bg_fill = p.accent_cyan;
    visuals.selection.stroke = Stroke::new(1.0, Color32::WHITE);

    visuals.widgets.noninteractive.bg_fill = Color32::TRANSPARENT;
    visuals.widgets.noninteractive.weak_bg_fill = Color32::TRANSPARENT;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0, p.hairline);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0, p.text_primary);
    visuals.widgets.noninteractive.corner_radius = CornerRadius::same(10);

    visuals.widgets.inactive.bg_fill = p.elevated_bg;
    visuals.widgets.inactive.weak_bg_fill = p.card_glass;
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0, p.hairline);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0, p.text_primary);
    visuals.widgets.inactive.corner_radius = CornerRadius::same(10);

    visuals.widgets.hovered.bg_fill = if p.dark {
        Color32::from_rgba_unmultiplied(170, 190, 225, 28)
    } else {
        Color32::from_rgba_unmultiplied(255, 255, 255, 235)
    };
    visuals.widgets.hovered.weak_bg_fill = visuals.widgets.hovered.bg_fill;
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0, Palette::rim_alpha(p.accent_cyan, 160));
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.0, p.text_primary);
    visuals.widgets.hovered.corner_radius = CornerRadius::same(10);

    visuals.widgets.active.bg_fill = p.accent_cyan;
    visuals.widgets.active.weak_bg_fill = p.accent_cyan;
    visuals.widgets.active.bg_stroke = Stroke::new(1.0, p.accent_cyan);
    visuals.widgets.active.fg_stroke = Stroke::new(1.0, Color32::from_rgb(7, 10, 17));
    visuals.widgets.active.corner_radius = CornerRadius::same(10);

    visuals.widgets.open.bg_fill = p.card_glass;
    visuals.widgets.open.weak_bg_fill = p.card_glass;
    visuals.widgets.open.bg_stroke = Stroke::new(1.0, p.specular_hi);
    visuals.widgets.open.corner_radius = CornerRadius::same(10);

    let target_theme = if p.dark {
        egui::Theme::Dark
    } else {
        egui::Theme::Light
    };
    ctx.set_visuals_of(target_theme, visuals);

    ctx.global_style_mut(|style| {
        style.spacing.item_spacing = Vec2::new(8.0, 8.0);
        style.spacing.button_padding = Vec2::new(11.0, 6.0);
        style.spacing.interact_size = Vec2::new(32.0, 26.0);
        style.spacing.window_margin = Margin::same(10);
        style.text_styles.insert(
            TextStyle::Small,
            FontId::new(11.0, FontFamily::Proportional),
        );
        style.text_styles.insert(
            TextStyle::Body,
            FontId::new(13.0, FontFamily::Proportional),
        );
        style.text_styles.insert(
            TextStyle::Button,
            FontId::new(12.5, semibold_family()),
        );
        style.text_styles.insert(
            TextStyle::Heading,
            FontId::new(19.0, bold_family()),
        );
        style.text_styles.insert(
            TextStyle::Monospace,
            FontId::new(12.0, FontFamily::Monospace),
        );
    });

    p
}

/// Crisp status pill with glowing LED dot and label.
pub fn status_pill(ui: &mut egui::Ui, p: &Palette, color: Color32, text: &str) {
    let frame = egui::Frame::new()
        .fill(Palette::soft_fill(color, p.dark))
        .stroke(Stroke::new(1.0, Palette::rim_alpha(color, 115)))
        .corner_radius(CornerRadius::same(255))
        .inner_margin(Margin::symmetric(10, 4));
    frame.show(ui, |ui| {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            let (rect, _) = ui.allocate_exact_size(Vec2::splat(8.0), egui::Sense::hover());
            ui.painter()
                .circle_filled(rect.center(), 4.6, Palette::rim_alpha(color, 55));
            ui.painter().circle_filled(rect.center(), 2.8, color);
            ui.label(
                egui::RichText::new(text)
                    .size(11.5)
                    .family(semibold_family())
                    .color(color),
            );
        });
    });
}

/// Compact rounded metadata badge.
pub fn chip(ui: &mut egui::Ui, p: &Palette, text: &str, color: Color32) {
    let frame = egui::Frame::new()
        .fill(Palette::soft_fill(color, p.dark))
        .stroke(Stroke::new(1.0, Palette::rim_alpha(color, 65)))
        .corner_radius(CornerRadius::same(255))
        .inner_margin(Margin::symmetric(8, 2));
    frame.show(ui, |ui| {
        ui.label(
            egui::RichText::new(text)
                .size(11.0)
                .family(semibold_family())
                .color(color),
        );
    });
}

/// Faceted copper-amber geodesic emblem matching the Vegavis Full Mode header.
pub fn draw_vegavis_mark(painter: &egui::Painter, rect: Rect, color: Color32) {
    let c = rect.center();
    let r = rect.width().min(rect.height()) * 0.44;
    // Soft ambient amber halo
    painter.circle_filled(c, r * 1.15, Palette::rim_alpha(color, 26));
    painter.circle_filled(c, r * 0.72, Palette::rim_alpha(color, 44));

    let outer: Vec<Pos2> = (0..6)
        .map(|i| {
            let a = -std::f32::consts::FRAC_PI_2 + i as f32 * std::f32::consts::TAU / 6.0;
            Pos2::new(c.x + a.cos() * r, c.y + a.sin() * r)
        })
        .collect();
    let inner: Vec<Pos2> = (0..6)
        .map(|i| {
            let a = -std::f32::consts::FRAC_PI_2
                + (i as f32 + 0.5) * std::f32::consts::TAU / 6.0;
            Pos2::new(c.x + a.cos() * r * 0.52, c.y + a.sin() * r * 0.52)
        })
        .collect();

    let st_outer = Stroke::new(1.3, color);
    let st_inner = Stroke::new(0.95, Color32::from_rgb(255, 224, 165));
    painter.add(egui::Shape::closed_line(outer.clone(), st_outer));
    painter.add(egui::Shape::closed_line(inner.clone(), st_inner));
    for i in 0..6 {
        painter.line_segment([outer[i], inner[i]], st_inner);
        painter.line_segment([outer[(i + 1) % 6], inner[i]], st_inner);
        painter.line_segment([c, inner[i]], Stroke::new(0.75, Palette::rim_alpha(color, 170)));
    }
    painter.circle_filled(c, 1.8, Color32::from_rgb(255, 240, 200));
}

/// Symbolic vector icons (drawn directly with egui::Painter — sharp at HiDPI, zero tofu).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Icon {
    Fnords,
    Settings,
    Copy,
    Expand,
    Mini,
    Rollback,
    Spark,
    Core,
    Egm,
    Verifier,
    Teacher,
}

pub fn draw_icon(ui: &mut egui::Ui, icon: Icon, size: f32, color: Color32) {
    let (rect, _) = ui.allocate_exact_size(Vec2::splat(size), egui::Sense::hover());
    paint_icon(ui.painter(), rect, icon, color);
}

pub fn paint_icon(painter: &egui::Painter, rect: Rect, icon: Icon, color: Color32) {
    let c = rect.center();
    let r = rect.width().min(rect.height()) * 0.36;
    let sw = (rect.width() * 0.105).clamp(1.2, 1.9);
    let st = Stroke::new(sw, color);

    match icon {
        Icon::Core => {
            // Rosette / CPU core badge
            let outer = r * 0.92;
            let pts: Vec<Pos2> = (0..8)
                .map(|i| {
                    let a = i as f32 * std::f32::consts::TAU / 8.0;
                    Pos2::new(c.x + a.cos() * outer, c.y + a.sin() * outer)
                })
                .collect();
            painter.add(egui::Shape::closed_line(pts, st));
            painter.circle_stroke(c, r * 0.45, st);
            painter.circle_filled(c, sw * 0.85, color);
        }
        Icon::Egm => {
            // Concentric geometric seal for 16 KB EGM
            let pts: Vec<Pos2> = (0..6)
                .map(|i| {
                    let a = i as f32 * std::f32::consts::TAU / 6.0;
                    Pos2::new(c.x + a.cos() * r * 0.92, c.y + a.sin() * r * 0.92)
                })
                .collect();
            painter.add(egui::Shape::closed_line(pts, st));
            let inner: Vec<Pos2> = (0..6)
                .map(|i| {
                    let a = (i as f32 + 0.5) * std::f32::consts::TAU / 6.0;
                    Pos2::new(c.x + a.cos() * r * 0.52, c.y + a.sin() * r * 0.52)
                })
                .collect();
            painter.add(egui::Shape::closed_line(inner, Stroke::new(sw * 0.85, color)));
            painter.circle_filled(c, r * 0.18, color);
        }
        Icon::Verifier => {
            // Shield / verified loop
            let pts: Vec<Pos2> = (0..10)
                .map(|i| {
                    let a = i as f32 * std::f32::consts::TAU / 10.0;
                    let rr = if i % 2 == 0 { r * 0.96 } else { r * 0.72 };
                    Pos2::new(c.x + a.cos() * rr, c.y + a.sin() * rr)
                })
                .collect();
            painter.add(egui::Shape::closed_line(pts, st));
            painter.circle_stroke(c, r * 0.42, st);
        }
        Icon::Teacher => {
            // Orbital node ring for A100 Teacher
            let pts: Vec<Pos2> = (0..12)
                .map(|i| {
                    let a = i as f32 * std::f32::consts::TAU / 12.0;
                    let rr = if i % 2 == 0 { r * 0.96 } else { r * 0.62 };
                    Pos2::new(c.x + a.cos() * rr, c.y + a.sin() * rr)
                })
                .collect();
            painter.add(egui::Shape::closed_line(pts, Stroke::new(sw * 0.9, color)));
            painter.circle_stroke(c, r * 0.36, st);
        }
        Icon::Fnords => {
            let pts = vec![
                Pos2::new(c.x, c.y - r * 0.95),
                Pos2::new(c.x + r * 0.38, c.y - r * 0.25),
                Pos2::new(c.x + r * 0.92, c.y),
                Pos2::new(c.x + r * 0.38, c.y + r * 0.25),
                Pos2::new(c.x, c.y + r * 0.95),
                Pos2::new(c.x - r * 0.38, c.y + r * 0.25),
                Pos2::new(c.x - r * 0.92, c.y),
                Pos2::new(c.x - r * 0.38, c.y - r * 0.25),
            ];
            painter.add(egui::Shape::closed_line(pts, st));
        }
        Icon::Settings => {
            // Clean gear silhouette matching reference headers
            let teeth = 8;
            let pts: Vec<Pos2> = (0..(teeth * 2))
                .map(|i| {
                    let a = i as f32 * std::f32::consts::TAU / (teeth * 2) as f32;
                    let rr = if i % 2 == 0 { r * 1.0 } else { r * 0.72 };
                    Pos2::new(c.x + a.cos() * rr, c.y + a.sin() * rr)
                })
                .collect();
            painter.add(egui::Shape::closed_line(pts, Stroke::new(sw * 0.95, color)));
            painter.circle_stroke(c, r * 0.34, st);
        }
        Icon::Copy => {
            let back = Rect::from_center_size(
                c - Vec2::new(r * 0.22, r * 0.22),
                Vec2::splat(r * 1.15),
            );
            let front = Rect::from_center_size(
                c + Vec2::new(r * 0.22, r * 0.22),
                Vec2::splat(r * 1.15),
            );
            painter.rect_stroke(back, CornerRadius::same(2), st, egui::StrokeKind::Middle);
            painter.rect_stroke(front, CornerRadius::same(2), st, egui::StrokeKind::Middle);
        }
        Icon::Expand => {
            let o = r * 0.85;
            painter.line_segment(
                [Pos2::new(c.x + o * 0.15, c.y - o), Pos2::new(c.x + o, c.y - o)],
                st,
            );
            painter.line_segment(
                [Pos2::new(c.x + o, c.y - o), Pos2::new(c.x + o, c.y - o * 0.15)],
                st,
            );
            painter.line_segment(
                [Pos2::new(c.x + o, c.y - o), Pos2::new(c.x + o * 0.18, c.y - o * 0.18)],
                st,
            );
            painter.line_segment(
                [Pos2::new(c.x - o * 0.15, c.y + o), Pos2::new(c.x - o, c.y + o)],
                st,
            );
            painter.line_segment(
                [Pos2::new(c.x - o, c.y + o), Pos2::new(c.x - o, c.y + o * 0.15)],
                st,
            );
            painter.line_segment(
                [Pos2::new(c.x - o, c.y + o), Pos2::new(c.x - o * 0.18, c.y + o * 0.18)],
                st,
            );
        }
        Icon::Mini => {
            let outer = Rect::from_center_size(c, Vec2::new(r * 1.9, r * 1.55));
            painter.rect_stroke(outer, CornerRadius::same(3), st, egui::StrokeKind::Middle);
            let pip = Rect::from_min_max(
                Pos2::new(c.x, c.y),
                Pos2::new(outer.right() - sw * 0.9, outer.bottom() - sw * 0.9),
            );
            painter.rect_filled(pip, CornerRadius::same(1), color);
        }
        Icon::Rollback => {
            let steps = 14;
            let start = -std::f32::consts::FRAC_PI_2 - 0.9;
            let end = std::f32::consts::FRAC_PI_2 + 1.05;
            let pts: Vec<Pos2> = (0..=steps)
                .map(|i| {
                    let a = start + (end - start) * (i as f32 / steps as f32);
                    Pos2::new(c.x + a.cos() * r * 0.8, c.y + a.sin() * r * 0.8)
                })
                .collect();
            painter.add(egui::Shape::line(pts, st));
            painter.line_segment(
                [
                    Pos2::new(c.x - r * 0.72, c.y - r * 0.55),
                    Pos2::new(c.x - r * 0.72, c.y - r * 0.05),
                ],
                st,
            );
            painter.line_segment(
                [
                    Pos2::new(c.x - r * 0.72, c.y - r * 0.55),
                    Pos2::new(c.x - r * 0.18, c.y - r * 0.55),
                ],
                st,
            );
        }
        Icon::Spark => {
            painter.circle_filled(c, r * 0.36, color);
            for (dx, dy) in [(0.0, -1.0), (0.0, 1.0), (-1.0, 0.0), (1.0, 0.0)] {
                painter.line_segment(
                    [
                        Pos2::new(c.x + dx * r * 0.56, c.y + dy * r * 0.56),
                        Pos2::new(c.x + dx * r * 0.96, c.y + dy * r * 0.96),
                    ],
                    st,
                );
            }
        }
    }
}

const GEIST_MEDIUM: &[u8] = include_bytes!("../assets/fonts/Geist-Medium.ttf");
const GEIST_SEMIBOLD: &[u8] = include_bytes!("../assets/fonts/Geist-SemiBold.ttf");
const GEIST_BOLD: &[u8] = include_bytes!("../assets/fonts/Geist-Bold.ttf");
const GEIST_MONO_MEDIUM: &[u8] = include_bytes!("../assets/fonts/GeistMono-Medium.ttf");

pub fn semibold_family() -> FontFamily {
    FontFamily::Name("geist_semibold".into())
}

pub fn bold_family() -> FontFamily {
    FontFamily::Name("geist_bold".into())
}

/// Embed bundled SIL OFL Geist Sans (Medium / SemiBold / Bold) & Geist Mono Medium,
/// plus best-effort OS CJK fallback so `ja`/`zh` render cleanly when system fonts exist.
pub fn install_typography(ctx: &egui::Context) {
    let mut fonts = FontDefinitions::default();

    fonts
        .font_data
        .insert("geist_medium".to_owned(), Arc::new(FontData::from_static(GEIST_MEDIUM)));
    fonts
        .font_data
        .insert("geist_semibold".to_owned(), Arc::new(FontData::from_static(GEIST_SEMIBOLD)));
    fonts
        .font_data
        .insert("geist_bold".to_owned(), Arc::new(FontData::from_static(GEIST_BOLD)));
    fonts.font_data.insert(
        "geist_mono_medium".to_owned(),
        Arc::new(FontData::from_static(GEIST_MONO_MEDIUM)),
    );

    fonts
        .families
        .entry(FontFamily::Proportional)
        .or_default()
        .insert(0, "geist_medium".to_owned());

    fonts
        .families
        .entry(FontFamily::Monospace)
        .or_default()
        .insert(0, "geist_mono_medium".to_owned());

    fonts.families.insert(
        semibold_family(),
        vec!["geist_semibold".to_owned(), "geist_medium".to_owned()],
    );
    fonts.families.insert(
        bold_family(),
        vec![
            "geist_bold".to_owned(),
            "geist_semibold".to_owned(),
            "geist_medium".to_owned(),
        ],
    );

    let cjk_candidates: &[&str] = if cfg!(target_os = "macos") {
        &[
            "/System/Library/Fonts/Hiragino Sans GB.ttc",
            "/System/Library/Fonts/STHeiti Light.ttc",
            "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        ]
    } else if cfg!(target_os = "windows") {
        &[
            r"C:\Windows\Fonts\msyh.ttc",
            r"C:\Windows\Fonts\YuGothM.ttc",
            r"C:\Windows\Fonts\msgothic.ttc",
        ]
    } else {
        &[
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        ]
    };

    for path in cjk_candidates {
        if let Ok(bytes) = std::fs::read(path) {
            fonts
                .font_data
                .insert("system_cjk".to_owned(), Arc::new(FontData::from_owned(bytes)));
            for fam in [
                FontFamily::Proportional,
                FontFamily::Monospace,
                semibold_family(),
                bold_family(),
            ] {
                fonts
                    .families
                    .entry(fam)
                    .or_default()
                    .push("system_cjk".to_owned());
            }
            break;
        }
    }

    ctx.set_fonts(fonts);
}

/// Relative luminance per WCAG 2.1.
pub fn relative_luminance(c: Color32) -> f32 {
    fn channel(v: u8) -> f32 {
        let s = v as f32 / 255.0;
        if s <= 0.03928 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        }
    }
    0.2126 * channel(c.r()) + 0.7152 * channel(c.g()) + 0.0722 * channel(c.b())
}

/// WCAG contrast ratio between two colors (`1.0` to `21.0`).
pub fn contrast_ratio(a: Color32, b: Color32) -> f32 {
    let la = relative_luminance(a);
    let lb = relative_luminance(b);
    let (hi, lo) = if la >= lb { (la, lb) } else { (lb, la) };
    (hi + 0.05) / (lo + 0.05)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn light_and_dark_text_contrast_is_readable() {
        for p in [Palette::LIGHT, Palette::DARK] {
            let primary_card = contrast_ratio(p.text_primary, p.card_bg);
            let primary_win = contrast_ratio(p.text_primary, p.window_bg);
            let secondary_card = contrast_ratio(p.text_secondary, p.card_bg);
            let bubble = contrast_ratio(p.user_bubble_text, p.user_bubble);
            assert!(primary_card >= 7.0, "primary/card too low: {primary_card}");
            assert!(primary_win >= 7.0, "primary/win too low: {primary_win}");
            assert!(secondary_card >= 4.5, "secondary/card too low: {secondary_card}");
            assert!(bubble >= 3.0, "bubble contrast too low: {bubble}");
        }
    }

    #[test]
    fn palette_mode_selection() {
        assert!(!Palette::for_mode(ThemeMode::Light, true).dark);
        assert!(Palette::for_mode(ThemeMode::Dark, false).dark);
        assert!(Palette::for_mode(ThemeMode::System, true).dark);
        assert!(!Palette::for_mode(ThemeMode::System, false).dark);
    }
}
