// SPDX-License-Identifier: Apache-2.0
//! Pure `egui::Painter` procedural diegetic instrument graphics for Vegavis Studio
//! and SomaBar Mini Mode. Resolution-independent at HiDPI.

use crate::theme::{self, Palette};
use eframe::egui::epaint::{Mesh, Vertex};
use eframe::egui::{
    self, Align2, Color32, CornerRadius, FontFamily, FontId, Painter, Pos2, Rect, Sense, Shape,
    Stroke, Vec2,
};
use std::f32::consts::{PI, TAU};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StageStateKind {
    Live,
    Starting,
    Standby,
    Offline,
}

pub struct SpineStageSpec<'a> {
    pub state: StageStateKind,
    pub time: f64,
    pub label_spine: &'a str,
    pub label_egm: &'a str,
    pub label_epoch: &'a str,
    pub tok_s: Option<f32>,
}

pub struct ScopeTileSpec<'a> {
    pub dot_color: Color32,
    pub label: &'a str,
    pub value_text: String,
    pub samples: &'a [f32],
    /// Optional fixed y-axis range `(min, max)`. Auto-scaled when `None`.
    pub fixed_range: Option<(f32, f32)>,
    pub compact: bool,
    pub height: f32,
}

fn lerp_color(a: Color32, b: Color32, t: f32) -> Color32 {
    let t = t.clamp(0.0, 1.0);
    let r = a.r() as f32 + (b.r() as f32 - a.r() as f32) * t;
    let g = a.g() as f32 + (b.g() as f32 - a.g() as f32) * t;
    let bl = a.b() as f32 + (b.b() as f32 - a.b() as f32) * t;
    let al = a.a() as f32 + (b.a() as f32 - a.a() as f32) * t;
    Color32::from_rgba_unmultiplied(r as u8, g as u8, bl as u8, al as u8)
}

fn with_alpha(c: Color32, a: f32) -> Color32 {
    Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), (a.clamp(0.0, 1.0) * 255.0) as u8)
}

fn draw_ellipse_points(center: Pos2, rx: f32, ry: f32, rot: f32, t0: f32, t1: f32, steps: usize) -> Vec<Pos2> {
    let (sr, cr) = rot.sin_cos();
    (0..=steps)
        .map(|i| {
            let a = t0 + (t1 - t0) * (i as f32 / steps as f32);
            let lx = a.cos() * rx;
            let ly = a.sin() * ry;
            Pos2::new(center.x + lx * cr - ly * sr, center.y + lx * sr + ly * cr)
        })
        .collect()
}

fn cubic_bezier(p0: Pos2, p1: Pos2, p2: Pos2, p3: Pos2, t: f32) -> Pos2 {
    let u = 1.0 - t;
    let tt = t * t;
    let uu = u * u;
    let uuu = uu * u;
    let ttt = tt * t;
    Pos2::new(
        uuu * p0.x + 3.0 * uu * t * p1.x + 3.0 * u * tt * p2.x + ttt * p3.x,
        uuu * p0.y + 3.0 * uu * t * p1.y + 3.0 * u * tt * p2.y + ttt * p3.y,
    )
}

fn draw_glow_bezier(
    painter: &Painter,
    p0: Pos2,
    p1: Pos2,
    p2: Pos2,
    p3: Pos2,
    color: Color32,
    core_color: Color32,
    intensity: f32,
    steps: usize,
) {
    let pts: Vec<Pos2> = (0..=steps)
        .map(|i| cubic_bezier(p0, p1, p2, p3, i as f32 / steps as f32))
        .collect();
    painter.add(Shape::line(pts.clone(), Stroke::new(8.5, with_alpha(color, 0.08 * intensity))));
    painter.add(Shape::line(pts.clone(), Stroke::new(4.2, with_alpha(color, 0.20 * intensity))));
    painter.add(Shape::line(pts.clone(), Stroke::new(1.8, with_alpha(color, 0.72 * intensity))));
    painter.add(Shape::line(pts, Stroke::new(0.85, with_alpha(core_color, 0.85 * intensity))));
}

/// Sculpted crystalline Spine sphere with inner dark obsidian core, caustic crescents,
/// and sharp specular rim highlight.
fn draw_crystal_sphere(painter: &Painter, center: Pos2, radius: f32, p: &Palette, intensity: f32, phase: f32) {
    // Wide ambient radial halo
    for i in (0..8).rev() {
        let t = i as f32 / 7.0;
        let rr = radius * (1.12 + t * 1.15);
        let a = (1.0 - t).powf(2.1) * 0.14 * intensity;
        let tint = if i % 2 == 0 {
            p.accent_cyan
        } else {
            p.accent_indigo
        };
        painter.circle_filled(center, rr, with_alpha(tint, a));
    }

    // Dark obsidian sphere base
    painter.circle_filled(center, radius, Color32::from_rgb(9, 13, 21));

    // Layered inner depth shading (slight cool bottom-right bounce + warm left hint)
    let layers = 14;
    for i in 0..layers {
        let t = i as f32 / (layers - 1) as f32;
        let r = radius * (1.0 - t * 0.62);
        let offset = Vec2::new(-radius * 0.14 * t, -radius * 0.16 * t);
        let shade = lerp_color(
            Color32::from_rgb(20, 31, 48),
            Color32::from_rgb(52, 74, 102),
            t * 0.65,
        );
        let a = (0.14 + t * 0.16) * (0.45 + 0.55 * intensity);
        painter.circle_filled(center + offset, r, with_alpha(shade, a));
    }

    // Warm copper internal reflection on left edge (from left amber .lobe)
    painter.circle_filled(
        center + Vec2::new(-radius * 0.44, radius * 0.06),
        radius * 0.42,
        with_alpha(p.copper_amber, 0.14 * intensity),
    );
    // Cool cyan internal reflection on right edge (from right cyan .lobe)
    painter.circle_filled(
        center + Vec2::new(radius * 0.42, -radius * 0.04),
        radius * 0.46,
        with_alpha(p.accent_cyan, 0.18 * intensity),
    );

    // Deep glossy core shadow
    painter.circle_filled(
        center + Vec2::new(radius * 0.04, radius * 0.12),
        radius * 0.64,
        Color32::from_rgba_unmultiplied(4, 7, 13, 195),
    );

    // Inner caustic specular arc (subtle animated shimmer)
    let shim = 0.08 * (phase * 1.4).sin();
    let arc_pts = draw_ellipse_points(
        center,
        radius * 0.84,
        radius * 0.84,
        0.0,
        -2.45 + shim,
        -1.05 + shim,
        24,
    );
    painter.add(Shape::line(
        arc_pts.clone(),
        Stroke::new(4.0, with_alpha(Color32::from_rgb(190, 224, 255), 0.14 * intensity)),
    ));
    painter.add(Shape::line(
        arc_pts,
        Stroke::new(1.4, with_alpha(Color32::from_rgb(235, 245, 255), 0.72 * intensity)),
    ));

    // Bottom-right cyan rim bounce
    let rim_br = draw_ellipse_points(center, radius * 0.92, radius * 0.92, 0.0, 0.15, 1.45, 20);
    painter.add(Shape::line(
        rim_br,
        Stroke::new(1.8, with_alpha(p.accent_cyan, 0.48 * intensity)),
    ));

    // Top-left bright specular glass dot
    let spec_pos = center + Vec2::new(-radius * 0.34, -radius * 0.38);
    painter.circle_filled(spec_pos, radius * 0.16, with_alpha(Color32::WHITE, 0.18 * intensity));
    painter.circle_filled(spec_pos, radius * 0.075, with_alpha(Color32::WHITE, 0.70 * intensity));

    // Sharp outer glass shell outline
    painter.circle_stroke(
        center,
        radius,
        Stroke::new(1.2, with_alpha(Color32::from_rgb(200, 220, 248), 0.38 + 0.18 * intensity)),
    );
}

/// Multi-layered metallic/glass torus ring for `.lobe` cartridges.
fn draw_lobe_ring(
    painter: &Painter,
    center: Pos2,
    rx: f32,
    ry: f32,
    rot: f32,
    base: Color32,
    hi: Color32,
    intensity: f32,
) {
    // Ambient halo glow
    for (w, a) in [(18.0, 0.04), (11.0, 0.09), (6.0, 0.16)] {
        let pts = draw_ellipse_points(center, rx, ry, rot, 0.0, TAU, 48);
        painter.add(Shape::closed_line(pts, Stroke::new(w, with_alpha(base, a * intensity))));
    }

    // Thick metallic bevel ring
    let pts = draw_ellipse_points(center, rx, ry, rot, 0.0, TAU, 56);
    painter.add(Shape::closed_line(pts.clone(), Stroke::new(10.0, Color32::from_rgba_unmultiplied(12, 16, 24, 210))));
    painter.add(Shape::closed_line(pts.clone(), Stroke::new(7.4, with_alpha(base, 0.62 * intensity))));
    painter.add(Shape::closed_line(pts, Stroke::new(2.2, with_alpha(hi, 0.78 * intensity))));

    // Outer razor specular rim
    let outer = draw_ellipse_points(center, rx + 3.4, ry + 3.4, rot, -PI * 0.85, PI * 0.25, 32);
    painter.add(Shape::line(outer, Stroke::new(1.1, with_alpha(Color32::WHITE, 0.68 * intensity))));

    // Inner recessed metallic rim
    let inner = draw_ellipse_points(center, (rx - 4.0).max(2.0), (ry - 4.0).max(2.0), rot, 0.0, TAU, 40);
    painter.add(Shape::closed_line(inner, Stroke::new(1.2, with_alpha(hi, 0.42 * intensity))));
}

/// Draw one half of an etched glass orbital ring around the Spine sphere.
fn draw_orbital_half(
    painter: &Painter,
    center: Pos2,
    rx: f32,
    ry: f32,
    rot: f32,
    t0: f32,
    t1: f32,
    tint: Color32,
    thickness: f32,
    intensity: f32,
    front: bool,
) {
    let pts = draw_ellipse_points(center, rx, ry, rot, t0, t1, 44);
    let alpha_mul = if front { 1.0 } else { 0.45 };
    painter.add(Shape::line(
        pts.clone(),
        Stroke::new(thickness + 5.0, with_alpha(tint, 0.07 * intensity * alpha_mul)),
    ));
    painter.add(Shape::line(
        pts.clone(),
        Stroke::new(thickness, with_alpha(Color32::from_rgb(170, 196, 228), 0.22 * intensity * alpha_mul)),
    ));
    painter.add(Shape::line(
        pts,
        Stroke::new(
            (thickness * 0.26).max(1.0),
            with_alpha(lerp_color(tint, Color32::WHITE, 0.55), 0.65 * intensity * alpha_mul),
        ),
    ));
}

/// Full Studio Mode diegetic hero stage:
/// radial obsidian chamber, concentric harmonic floor ripples, flanking copper-amber & cyan
/// `.lobe` cartridge rings, flowing ribbon wave mesh, animated Bézier filaments, central
/// crystalline Spine sphere with tilted glass orbital rings, and crisp Geist Mono micro-labels.
pub fn draw_spine_stage(ui: &mut egui::Ui, p: &Palette, rect: Rect, spec: &SpineStageSpec<'_>) {
    let painter = ui.painter().with_clip_rect(rect);
    let radius = CornerRadius::same(14);

    let (intensity, speed, breathe) = match spec.state {
        StageStateKind::Live => (1.0, 1.0, 1.0 + 0.06 * (spec.time as f32 * 2.2).sin()),
        StageStateKind::Starting => (0.82, 0.72, 1.0 + 0.09 * (spec.time as f32 * 3.0).sin()),
        StageStateKind::Standby => (0.62, 0.22, 1.0 + 0.04 * (spec.time as f32 * 1.1).sin()),
        StageStateKind::Offline => (0.34, 0.05, 1.0),
    };
    let t = spec.time as f32 * speed;

    // Chamber backdrop
    painter.rect_filled(rect, radius, Color32::from_rgb(7, 11, 18));

    let center = Pos2::new(rect.center().x, rect.center().y - rect.height() * 0.04);
    let scale = (rect.width() / 560.0).min(rect.height() / 310.0).clamp(0.65, 1.35);

    // Radial spotlight glow behind the Spine
    for i in (0..12).rev() {
        let f = i as f32 / 11.0;
        let rr = (70.0 + f * 220.0) * scale;
        let a = (1.0 - f).powf(2.0) * 0.085 * intensity * breathe;
        painter.circle_filled(center, rr, with_alpha(Color32::from_rgb(48, 86, 128), a));
    }

    // Concentric glowing harmonic ripple ellipses on the glass floor plane
    let floor_c = Pos2::new(center.x, rect.bottom() - 48.0 * scale);
    for i in 0..7 {
        let f = i as f32 / 6.0;
        let pulse = (t * 0.65 + f * 2.0).sin() * 2.5 * scale;
        let rx = (34.0 + f * 155.0) * scale + pulse;
        let ry = rx * 0.22;
        let a = (1.0 - f * 0.82) * 0.28 * intensity;
        let pts = draw_ellipse_points(floor_c, rx, ry, 0.0, 0.0, TAU, 56);
        painter.add(Shape::closed_line(
            pts,
            Stroke::new(if i < 2 { 1.4 } else { 1.0 }, with_alpha(p.accent_cyan, a)),
        ));
    }
    // Soft floor core glow under the Spine
    for i in (0..4).rev() {
        let f = i as f32 / 3.0;
        painter.circle_filled(
            floor_c,
            (22.0 + f * 48.0) * scale,
            with_alpha(p.accent_cyan, (1.0 - f) * 0.06 * intensity),
        );
    }

    // Flowing subtle harmonic wave mesh strands linking left -> under spine -> right
    let left_c = Pos2::new(center.x - 168.0 * scale, center.y + 8.0 * scale + (t * 1.1).sin() * 3.0 * scale);
    let right_c = Pos2::new(center.x + 168.0 * scale, center.y + 8.0 * scale - (t * 1.0).sin() * 3.0 * scale);
    for k in 0..6 {
        let off = (k as f32 - 2.5) * 7.0 * scale;
        let blend = k as f32 / 5.0;
        let col = lerp_color(p.copper_amber, p.accent_cyan, blend);
        let p0 = Pos2::new(left_c.x - 4.0 * scale, left_c.y + 34.0 * scale + off * 0.35);
        let p1 = Pos2::new(center.x - 102.0 * scale, center.y + 98.0 * scale + off);
        let p2 = Pos2::new(center.x + 32.0 * scale, center.y + 52.0 * scale - off * 0.8);
        let p3 = Pos2::new(right_c.x + 10.0 * scale, right_c.y + 24.0 * scale + off * 0.3);
        let pts: Vec<Pos2> = (0..=36)
            .map(|i| cubic_bezier(p0, p1, p2, p3, i as f32 / 36.0))
            .collect();
        painter.add(Shape::line(pts, Stroke::new(0.85, with_alpha(col, 0.22 * intensity))));
    }

    // Flanking subtle ambient glow beneath each lobe ring
    painter.circle_filled(left_c, 64.0 * scale, with_alpha(p.copper_amber, 0.08 * intensity));
    painter.circle_filled(right_c, 64.0 * scale, with_alpha(p.accent_cyan, 0.09 * intensity));

    // Back orbital glass rings (drawn behind Spine sphere for 3D occlusion)
    let orb1_rx = 94.0 * scale;
    let orb1_ry = 48.0 * scale;
    let orb1_rot = -0.34 + 0.05 * (t * 0.45).sin();
    draw_orbital_half(&painter, center, orb1_rx, orb1_ry, orb1_rot, PI, TAU, p.accent_cyan, 6.2 * scale, intensity, false);

    let orb2_rx = 72.0 * scale;
    let orb2_ry = 76.0 * scale;
    let orb2_rot = 0.28 + 0.06 * (t * 0.38).cos();
    draw_orbital_half(&painter, center, orb2_rx, orb2_ry, orb2_rot, PI * 0.85, TAU * 0.92, p.accent_indigo, 4.6 * scale, intensity, false);

    // Animated Bézier filaments (back leg) connecting lobes -> Spine
    let l_p0 = Pos2::new(left_c.x + 8.0 * scale, left_c.y - 26.0 * scale);
    let l_p1 = Pos2::new(left_c.x + 56.0 * scale, center.y - 52.0 * scale + (t * 1.6).sin() * 8.0 * scale);
    let l_p2 = Pos2::new(center.x - 74.0 * scale, center.y + 30.0 * scale - (t * 1.3).cos() * 6.0 * scale);
    let l_p3 = Pos2::new(center.x - 16.0 * scale, center.y + 2.0 * scale);
    draw_glow_bezier(&painter, l_p0, l_p1, l_p2, l_p3, p.copper_amber, Color32::from_rgb(255, 240, 200), intensity, 32);

    let r_p0 = Pos2::new(center.x + 26.0 * scale, center.y + 8.0 * scale);
    let r_p1 = Pos2::new(center.x + 88.0 * scale, center.y + 24.0 * scale + (t * 1.4).sin() * 7.0 * scale);
    let r_p2 = Pos2::new(right_c.x - 62.0 * scale, right_c.y - 22.0 * scale - (t * 1.7).cos() * 6.0 * scale);
    let r_p3 = Pos2::new(right_c.x - 8.0 * scale, right_c.y + 2.0 * scale);
    draw_glow_bezier(&painter, r_p0, r_p1, r_p2, r_p3, p.accent_cyan, Color32::from_rgb(220, 248, 255), intensity, 32);

    // Traveling energy pulse beads along filaments when live/starting
    if matches!(spec.state, StageStateKind::Live | StageStateKind::Starting) {
        let u_l = (t * 0.42).fract();
        let bead_l = cubic_bezier(l_p0, l_p1, l_p2, l_p3, u_l);
        painter.circle_filled(bead_l, 5.5 * scale, with_alpha(p.copper_amber, 0.35));
        painter.circle_filled(bead_l, 2.2 * scale, Color32::from_rgb(255, 244, 214));

        let u_r = (t * 0.48 + 0.35).fract();
        let bead_r = cubic_bezier(r_p0, r_p1, r_p2, r_p3, u_r);
        painter.circle_filled(bead_r, 5.5 * scale, with_alpha(p.accent_cyan, 0.38));
        painter.circle_filled(bead_r, 2.2 * scale, Color32::from_rgb(226, 250, 255));
    }

    // Central sculpted crystalline Spine sphere
    draw_crystal_sphere(&painter, center, 44.0 * scale * (0.98 + 0.02 * breathe), p, intensity, t);

    // Front orbital glass rings (drawn over sphere for true depth)
    draw_orbital_half(&painter, center, orb1_rx, orb1_ry, orb1_rot, 0.0, PI, p.accent_cyan, 6.2 * scale, intensity, true);
    draw_orbital_half(&painter, center, orb2_rx, orb2_ry, orb2_rot, -0.08 * PI, PI * 0.85, p.accent_indigo, 4.6 * scale, intensity, true);

    // Flanking glowing .lobe cartridge rings (left brushed copper-amber, right luminous cyan)
    draw_lobe_ring(&painter, left_c, 22.0 * scale, 34.0 * scale, -0.48, p.copper_amber, p.accent_amber, intensity);
    draw_lobe_ring(&painter, right_c, 22.0 * scale, 34.0 * scale, 0.48, p.accent_cyan, Color32::from_rgb(160, 232, 255), intensity);

    // Micro-labels with crisp hairline leader lines in Geist Mono
    let mono = FontId::new((10.5 * scale).clamp(9.5, 11.5), FontFamily::Monospace);
    let label_col = with_alpha(p.text_secondary, 0.88);
    let leader_col = with_alpha(p.specular_hi, 0.65);

    // SPINE (top-left)
    let spine_anchor = center + Vec2::new(-38.0 * scale, -34.0 * scale);
    let spine_elbow = center + Vec2::new(-76.0 * scale, -74.0 * scale);
    painter.line_segment([spine_anchor, spine_elbow], Stroke::new(0.9, leader_col));
    painter.circle_filled(spine_anchor, 1.8, with_alpha(Color32::WHITE, 0.72));
    let spine_box = Rect::from_min_size(spine_elbow + Vec2::new(-56.0, -22.0), Vec2::new(56.0, 20.0));
    painter.rect_filled(spine_box, CornerRadius::same(4), Color32::from_rgba_unmultiplied(18, 25, 38, 190));
    painter.rect_stroke(spine_box, CornerRadius::same(4), Stroke::new(0.8, p.hairline), egui::StrokeKind::Inside);
    painter.text(spine_box.center(), Align2::CENTER_CENTER, spec.label_spine, mono.clone(), label_col);

    // 16KB EGM (top-right)
    let egm_anchor = center + Vec2::new(36.0 * scale, -34.0 * scale);
    let egm_elbow = center + Vec2::new(72.0 * scale, -76.0 * scale);
    painter.line_segment([egm_anchor, egm_elbow], Stroke::new(0.9, leader_col));
    painter.circle_filled(egm_anchor, 1.8, with_alpha(Color32::WHITE, 0.72));
    let egm_box = Rect::from_min_size(egm_elbow + Vec2::new(2.0, -20.0), Vec2::new(74.0, 20.0));
    painter.rect_filled(egm_box, CornerRadius::same(4), Color32::from_rgba_unmultiplied(18, 25, 38, 190));
    painter.rect_stroke(egm_box, CornerRadius::same(4), Stroke::new(0.8, p.hairline), egui::StrokeKind::Inside);
    painter.text(egm_box.center(), Align2::CENTER_CENTER, spec.label_egm, mono.clone(), label_col);

    // EPOCH XXXX / STANDBY (bottom-right)
    let ep_anchor = center + Vec2::new(40.0 * scale, 48.0 * scale);
    let ep_elbow = center + Vec2::new(78.0 * scale, 78.0 * scale);
    painter.line_segment([ep_anchor, ep_elbow], Stroke::new(0.9, leader_col));
    painter.circle_filled(ep_anchor, 1.8, with_alpha(p.accent_cyan, 0.78));
    let ep_col = match spec.state {
        StageStateKind::Live => p.accent_mint,
        StageStateKind::Starting => p.accent_amber,
        StageStateKind::Standby => p.text_secondary,
        StageStateKind::Offline => p.text_dim,
    };
    painter.text(
        ep_elbow + Vec2::new(4.0, 0.0),
        Align2::LEFT_CENTER,
        spec.label_epoch,
        mono,
        ep_col,
    );

    // Subtle live tok/s watermark at bottom-center only when real metric exists
    if let Some(tps) = spec.tok_s {
        painter.text(
            Pos2::new(center.x, rect.bottom() - 12.0),
            Align2::CENTER_CENTER,
            format!("{tps:.1} tok/s"),
            FontId::new(10.0, FontFamily::Monospace),
            with_alpha(p.accent_cyan, 0.65),
        );
    }

    // Chamber specular border rim
    painter.rect_stroke(
        rect.shrink(0.5),
        radius,
        Stroke::new(1.0, p.hairline),
        egui::StrokeKind::Inside,
    );
    theme::card_highlight_stroke(&painter, rect, p);
}

/// Compact Mini Mode crystal Spine orb with interlocked amber + cyan tilted glass rings
/// and soft floor reflection — faithfully matching the `SomaBar` render.
pub fn draw_mini_orb(ui: &mut egui::Ui, p: &Palette, size: Vec2, state: StageStateKind, time: f64) {
    let (rect, _) = ui.allocate_exact_size(size, Sense::hover());
    let painter = ui.painter();

    let (intensity, speed) = match state {
        StageStateKind::Live => (1.0, 1.0),
        StageStateKind::Starting => (0.85, 0.75),
        StageStateKind::Standby => (0.65, 0.25),
        StageStateKind::Offline => (0.36, 0.04),
    };
    let t = time as f32 * speed;
    let center = Pos2::new(rect.center().x, rect.center().y - rect.height() * 0.06);
    let r = (size.x.min(size.y) * 0.27).clamp(18.0, 38.0);

    // Soft glass floor reflection ellipse underneath
    let refl_c = Pos2::new(center.x, center.y + r * 1.48);
    painter.add(Shape::convex_polygon(
        draw_ellipse_points(refl_c, r * 1.45, r * 0.22, 0.0, 0.0, TAU, 32),
        with_alpha(p.accent_cyan, 0.09 * intensity),
        Stroke::NONE,
    ));
    painter.add(Shape::convex_polygon(
        draw_ellipse_points(refl_c, r * 0.95, r * 0.14, 0.0, 0.0, TAU, 28),
        with_alpha(p.copper_amber, 0.10 * intensity),
        Stroke::NONE,
    ));

    let rx = r * 1.56;
    let ry = r * 0.56;
    let rot_amber = 0.54 + 0.05 * (t * 0.8).sin();
    let rot_cyan = -0.54 + 0.05 * (t * 0.7).cos();

    // Back halves
    draw_orbital_half(painter, center, rx, ry, rot_amber, PI, TAU, p.copper_amber, 5.2, intensity, false);
    draw_orbital_half(painter, center, rx, ry, rot_cyan, PI, TAU, p.accent_cyan, 5.2, intensity, false);

    // Crystal sphere
    draw_crystal_sphere(painter, center, r, p, intensity, t);

    // Front interlocked ring halves with glowing accents
    draw_orbital_half(painter, center, rx, ry, rot_amber, 0.0, PI, p.copper_amber, 5.2, intensity, true);
    draw_orbital_half(painter, center, rx, ry, rot_cyan, 0.0, PI, p.accent_cyan, 5.2, intensity, true);
}

/// Build smooth Catmull-Rom subdivided polyline points through normalized `(0..=1, 0..=1)` samples.
fn smooth_curve(points: &[Pos2], subdivisions: usize) -> Vec<Pos2> {
    if points.len() < 2 {
        return points.to_vec();
    }
    let mut out = Vec::with_capacity(points.len() * subdivisions);
    for i in 0..(points.len() - 1) {
        let p0 = points[i.saturating_sub(1)];
        let p1 = points[i];
        let p2 = points[i + 1];
        let p3 = points[(i + 2).min(points.len() - 1)];
        for s in 0..subdivisions {
            let t = s as f32 / subdivisions as f32;
            let tt = t * t;
            let ttt = tt * t;
            let x = 0.5
                * ((2.0 * p1.x)
                    + (-p0.x + p2.x) * t
                    + (2.0 * p0.x - 5.0 * p1.x + 4.0 * p2.x - p3.x) * tt
                    + (-p0.x + 3.0 * p1.x - 3.0 * p2.x + p3.x) * ttt);
            let y = 0.5
                * ((2.0 * p1.y)
                    + (-p0.y + p2.y) * t
                    + (2.0 * p0.y - 5.0 * p1.y + 4.0 * p2.y - p3.y) * tt
                    + (-p0.y + 3.0 * p1.y - 3.0 * p2.y + p3.y) * ttt);
            out.push(Pos2::new(x, y));
        }
    }
    out.push(*points.last().unwrap());
    out
}

/// Sleek recessed glass telemetry scope tile with colored patch dot, big Geist Bold readout,
/// and smooth anti-aliased glowing curve + soft translucent gradient fill underneath.
/// Shows flat dim baseline and `—` when `samples` is empty.
pub fn draw_scope_tile(ui: &mut egui::Ui, p: &Palette, spec: &ScopeTileSpec<'_>) {
    let w = ui.available_width();
    let (rect, _) = ui.allocate_exact_size(Vec2::new(w, spec.height), Sense::hover());
    let painter = ui.painter().with_clip_rect(rect);

    let radius = CornerRadius::same(if spec.compact { 12 } else { 13 });
    let fill = if p.dark {
        Color32::from_rgba_unmultiplied(15, 22, 34, 215)
    } else {
        p.card_glass
    };
    painter.rect_filled(rect, radius, fill);
    painter.rect_stroke(rect, radius, Stroke::new(1.0, p.hairline), egui::StrokeKind::Inside);
    theme::card_highlight_stroke(&painter, rect, p);

    let pad_x = if spec.compact { 10.0 } else { 12.0 };
    let pad_top = if spec.compact { 8.0 } else { 10.0 };

    // Header patch dot + label
    let dot_c = Pos2::new(rect.left() + pad_x + 3.5, rect.top() + pad_top + 5.5);
    painter.circle_filled(dot_c, 5.2, with_alpha(spec.dot_color, 0.22));
    painter.circle_filled(dot_c, 3.0, spec.dot_color);
    painter.text(
        Pos2::new(dot_c.x + 9.0, dot_c.y),
        Align2::LEFT_CENTER,
        spec.label,
        FontId::new(if spec.compact { 10.5 } else { 11.5 }, theme::semibold_family()),
        p.text_secondary,
    );

    if spec.compact {
        // Mini Mode layout: curve in middle, bold readout at bottom-left
        let spark_rect = Rect::from_min_max(
            Pos2::new(rect.left() + pad_x, rect.top() + 26.0),
            Pos2::new(rect.right() - pad_x, rect.bottom() - 28.0),
        );
        paint_sparkline(&painter, spark_rect, spec.samples, spec.dot_color, spec.fixed_range, true);
        painter.text(
            Pos2::new(rect.left() + pad_x, rect.bottom() - 10.0),
            Align2::LEFT_BOTTOM,
            &spec.value_text,
            FontId::new(16.0, theme::bold_family()),
            if spec.samples.is_empty() { p.text_dim } else { p.text_primary },
        );
    } else {
        // Full Studio layout: bold readout upper-left, smooth glowing curve across bottom half
        painter.text(
            Pos2::new(rect.left() + pad_x, rect.top() + 26.0),
            Align2::LEFT_TOP,
            &spec.value_text,
            FontId::new(22.0, theme::bold_family()),
            if spec.samples.is_empty() { p.text_dim } else { p.text_primary },
        );
        let spark_rect = Rect::from_min_max(
            Pos2::new(rect.left() + pad_x, rect.top() + 56.0),
            Pos2::new(rect.right() - pad_x, rect.bottom() - 10.0),
        );
        paint_sparkline(&painter, spark_rect, spec.samples, spec.dot_color, spec.fixed_range, true);
    }
}

fn paint_sparkline(
    painter: &Painter,
    rect: Rect,
    samples: &[f32],
    color: Color32,
    fixed_range: Option<(f32, f32)>,
    endpoint_dot: bool,
) {
    if samples.is_empty() {
        // Flat dim honest baseline when no real samples exist yet
        let y = rect.bottom() - 2.0;
        painter.line_segment(
            [Pos2::new(rect.left(), y), Pos2::new(rect.right(), y)],
            Stroke::new(1.2, with_alpha(color, 0.24)),
        );
        return;
    }

    let (min_v, max_v) = if let Some((lo, hi)) = fixed_range {
        (lo, hi.max(lo + 0.0001))
    } else {
        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        for &v in samples {
            lo = lo.min(v);
            hi = hi.max(v);
        }
        let span = (hi - lo).max(hi.abs() * 0.18).max(0.05);
        (lo - span * 0.12, hi + span * 0.14)
    };

    let raw_pts: Vec<Pos2> = if samples.len() == 1 {
        let norm = ((samples[0] - min_v) / (max_v - min_v)).clamp(0.05, 0.95);
        let y = rect.bottom() - norm * rect.height();
        vec![Pos2::new(rect.left(), y), Pos2::new(rect.right(), y)]
    } else {
        samples
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                let x = rect.left() + rect.width() * (i as f32 / (samples.len() - 1) as f32);
                let norm = ((v - min_v) / (max_v - min_v)).clamp(0.04, 0.96);
                let y = rect.bottom() - norm * rect.height();
                Pos2::new(x, y)
            })
            .collect()
    };

    let pts = smooth_curve(&raw_pts, 5);

    // Soft vertical translucent gradient mesh fill under the curve
    let mut mesh = Mesh::default();
    let bottom_col = with_alpha(color, 0.0);
    for pt in &pts {
        let h_frac = ((rect.bottom() - pt.y) / rect.height().max(1.0)).clamp(0.0, 1.0);
        let top_col = with_alpha(color, 0.24 * (0.35 + 0.65 * h_frac));
        let idx = mesh.vertices.len() as u32;
        mesh.vertices.push(Vertex {
            pos: *pt,
            uv: egui::epaint::WHITE_UV,
            color: top_col,
        });
        mesh.vertices.push(Vertex {
            pos: Pos2::new(pt.x, rect.bottom()),
            uv: egui::epaint::WHITE_UV,
            color: bottom_col,
        });
        if idx >= 2 {
            mesh.indices.extend_from_slice(&[idx - 2, idx - 1, idx, idx - 1, idx + 1, idx]);
        }
    }
    painter.add(Shape::mesh(mesh));

    // Soft outer glow + crisp core stroke
    painter.add(Shape::line(pts.clone(), Stroke::new(5.0, with_alpha(color, 0.16))));
    painter.add(Shape::line(pts.clone(), Stroke::new(2.0, color)));

    if endpoint_dot {
        if let Some(&last) = pts.last() {
            painter.circle_filled(last, 4.6, with_alpha(color, 0.30));
            painter.circle_filled(last, 2.4, lerp_color(color, Color32::WHITE, 0.45));
        }
    }
}

/// Vertical segmented LED meter bar (`mint` -> `amber` -> `pink`) for `Budget / VRAM`.
pub fn draw_led_meter_vertical(
    ui: &mut egui::Ui,
    p: &Palette,
    label_top: &str,
    label_bottom: &str,
    fraction: Option<f32>,
    height: f32,
) {
    let col_w = 52.0;
    let (rect, _) = ui.allocate_exact_size(Vec2::new(col_w, height), Sense::hover());
    let painter = ui.painter();

    painter.text(
        Pos2::new(rect.center().x, rect.top() + 8.0),
        Align2::CENTER_TOP,
        label_top,
        FontId::new(10.5, theme::semibold_family()),
        p.text_secondary,
    );
    painter.text(
        Pos2::new(rect.center().x, rect.top() + 21.0),
        Align2::CENTER_TOP,
        label_bottom,
        FontId::new(10.5, theme::semibold_family()),
        p.text_secondary,
    );

    let bar_rect = Rect::from_min_max(
        Pos2::new(rect.center().x - 8.5, rect.top() + 40.0),
        Pos2::new(rect.center().x + 8.5, rect.bottom() - 22.0),
    );
    painter.rect_filled(bar_rect, CornerRadius::same(4), Color32::from_rgba_unmultiplied(6, 9, 15, 220));
    painter.rect_stroke(bar_rect, CornerRadius::same(4), Stroke::new(0.8, p.hairline), egui::StrokeKind::Inside);

    let segments = 24usize;
    let inner = bar_rect.shrink(3.0);
    let gap = 2.0;
    let seg_h = ((inner.height() - gap * (segments as f32 - 1.0)) / segments as f32).max(1.5);
    let lit_count = fraction
        .map(|f| (f.clamp(0.0, 1.0) * segments as f32).round() as usize)
        .unwrap_or(0);

    for i in 0..segments {
        let t = i as f32 / (segments - 1) as f32; // 0 = bottom, 1 = top
        let y_bottom = inner.bottom() - i as f32 * (seg_h + gap);
        let seg_r = Rect::from_min_max(
            Pos2::new(inner.left(), y_bottom - seg_h),
            Pos2::new(inner.right(), y_bottom),
        );
        let col = if t < 0.56 {
            lerp_color(p.accent_mint, Color32::from_rgb(134, 239, 172), t / 0.56)
        } else if t < 0.84 {
            lerp_color(p.accent_amber, p.copper_amber, (t - 0.56) / 0.28)
        } else {
            p.accent_pink
        };
        if i < lit_count {
            painter.rect_filled(seg_r, CornerRadius::same(1), col);
        } else {
            painter.rect_filled(seg_r, CornerRadius::same(1), with_alpha(col, 0.10));
        }
    }

    let pct_text = fraction
        .map(|f| format!("{:.0}%", f.clamp(0.0, 1.0) * 100.0))
        .unwrap_or_else(|| "—".to_string());
    painter.text(
        Pos2::new(rect.center().x, rect.bottom() - 4.0),
        Align2::CENTER_BOTTOM,
        pct_text,
        FontId::new(10.5, FontFamily::Monospace),
        if fraction.is_some() { p.text_secondary } else { p.text_dim },
    );
}

/// Compact Mini Mode horizontal amber LED meter tile (`VRAM`).
pub fn draw_led_meter_horizontal(
    ui: &mut egui::Ui,
    p: &Palette,
    dot_color: Color32,
    label: &str,
    value_text: String,
    fraction: Option<f32>,
    height: f32,
) {
    let w = ui.available_width();
    let (rect, _) = ui.allocate_exact_size(Vec2::new(w, height), Sense::hover());
    let painter = ui.painter().with_clip_rect(rect);

    let radius = CornerRadius::same(12);
    let fill = if p.dark {
        Color32::from_rgba_unmultiplied(15, 22, 34, 215)
    } else {
        p.card_glass
    };
    painter.rect_filled(rect, radius, fill);
    painter.rect_stroke(rect, radius, Stroke::new(1.0, p.hairline), egui::StrokeKind::Inside);
    theme::card_highlight_stroke(&painter, rect, p);

    let pad_x = 10.0;
    let dot_c = Pos2::new(rect.left() + pad_x + 3.5, rect.top() + 13.5);
    painter.circle_filled(dot_c, 5.0, with_alpha(dot_color, 0.22));
    painter.circle_filled(dot_c, 3.0, dot_color);
    painter.text(
        Pos2::new(dot_c.x + 9.0, dot_c.y),
        Align2::LEFT_CENTER,
        label,
        FontId::new(10.5, theme::semibold_family()),
        p.text_secondary,
    );

    // Horizontal segmented LED bar
    let segments = 10usize;
    let bar_rect = Rect::from_min_max(
        Pos2::new(rect.left() + pad_x, rect.top() + 33.0),
        Pos2::new(rect.right() - pad_x, rect.top() + 44.0),
    );
    let gap = 2.5;
    let seg_w = ((bar_rect.width() - gap * (segments as f32 - 1.0)) / segments as f32).max(2.0);
    let lit = fraction
        .map(|f| (f.clamp(0.0, 1.0) * segments as f32).round() as usize)
        .unwrap_or(0);

    for i in 0..segments {
        let x0 = bar_rect.left() + i as f32 * (seg_w + gap);
        let seg_r = Rect::from_min_max(Pos2::new(x0, bar_rect.top()), Pos2::new(x0 + seg_w, bar_rect.bottom()));
        let col = if i < 7 {
            p.accent_amber
        } else if i < 9 {
            p.copper_amber
        } else {
            p.accent_pink
        };
        if i < lit {
            painter.rect_filled(seg_r, CornerRadius::same(2), col);
        } else {
            painter.rect_filled(seg_r, CornerRadius::same(2), Color32::from_rgba_unmultiplied(150, 165, 190, 26));
        }
    }

    painter.text(
        Pos2::new(rect.left() + pad_x, rect.bottom() - 10.0),
        Align2::LEFT_BOTTOM,
        &value_text,
        FontId::new(16.0, theme::bold_family()),
        if fraction.is_some() { p.text_primary } else { p.text_dim },
    );
}

/// Interactive vertical smoked-glass fader slider with thin metallic handle cap
/// and Geist Mono numeric readout. Returns `Some(new_normalized)` (`0.0..=1.0`) when changed.
pub fn draw_glass_fader(
    ui: &mut egui::Ui,
    p: &Palette,
    id: &str,
    label: &str,
    value_text: &str,
    normalized: f32,
    height: f32,
) -> Option<f32> {
    let col_w = 48.0;
    let (rect, _) = ui.allocate_exact_size(Vec2::new(col_w, height), Sense::hover());
    let track_rect = Rect::from_min_max(
        Pos2::new(rect.center().x - 14.0, rect.top() + 30.0),
        Pos2::new(rect.center().x + 14.0, rect.bottom() - 24.0),
    );
    let resp = ui.interact(track_rect, ui.id().with(id), Sense::click_and_drag());
    let painter = ui.painter();

    painter.text(
        Pos2::new(rect.center().x, rect.top() + 10.0),
        Align2::CENTER_TOP,
        label,
        FontId::new(10.5, theme::semibold_family()),
        p.text_secondary,
    );

    // Subtle smoked glass slot rail
    let groove_w = 5.0;
    let groove = Rect::from_center_size(track_rect.center(), Vec2::new(groove_w, track_rect.height()));
    painter.rect_filled(groove, CornerRadius::same(255), Color32::from_rgba_unmultiplied(6, 9, 15, 230));
    painter.rect_stroke(groove, CornerRadius::same(255), Stroke::new(0.8, p.hairline), egui::StrokeKind::Inside);

    // Tick marks along slot flanks
    for i in 0..=8 {
        let y = groove.top() + groove.height() * (i as f32 / 8.0);
        let len = if i % 4 == 0 { 5.0 } else { 3.0 };
        painter.line_segment(
            [Pos2::new(groove.left() - 2.0 - len, y), Pos2::new(groove.left() - 2.0, y)],
            Stroke::new(0.7, with_alpha(p.text_dim, 0.45)),
        );
        painter.line_segment(
            [Pos2::new(groove.right() + 2.0, y), Pos2::new(groove.right() + 2.0 + len, y)],
            Stroke::new(0.7, with_alpha(p.text_dim, 0.45)),
        );
    }

    let mut norm = normalized.clamp(0.0, 1.0);
    let mut changed = false;
    if (resp.dragged() || resp.clicked()) && resp.interact_pointer_pos().is_some() {
        let py = resp.interact_pointer_pos().unwrap().y;
        let travel_top = groove.top() + 8.0;
        let travel_bot = groove.bottom() - 8.0;
        let new_norm = (1.0 - (py - travel_top) / (travel_bot - travel_top).max(1.0)).clamp(0.0, 1.0);
        if (new_norm - norm).abs() > 0.002 {
            norm = new_norm;
            changed = true;
        }
    }

    let travel_top = groove.top() + 8.0;
    let travel_bot = groove.bottom() - 8.0;
    let knob_y = travel_bot - norm * (travel_bot - travel_top);

    // Soft illuminated active fill stem below thumb
    let active_stem = Rect::from_min_max(Pos2::new(groove.left() + 1.0, knob_y), Pos2::new(groove.right() - 1.0, groove.bottom() - 1.0));
    painter.rect_filled(
        active_stem,
        CornerRadius::same(255),
        with_alpha(if resp.hovered() || resp.dragged() { p.accent_cyan } else { Color32::from_rgb(120, 142, 175) }, 0.62),
    );

    // Metallic horizontal pill handle cap
    let cap_w = if resp.hovered() || resp.dragged() { 20.0 } else { 18.0 };
    let cap = Rect::from_center_size(Pos2::new(groove.center().x, knob_y), Vec2::new(cap_w, 8.0));
    painter.rect_filled(cap.translate(Vec2::new(0.0, 2.0)), CornerRadius::same(3), Color32::from_black_alpha(120));
    painter.rect_filled(cap, CornerRadius::same(3), Color32::from_rgb(108, 120, 140));
    painter.rect_stroke(cap, CornerRadius::same(3), Stroke::new(0.9, Color32::from_rgb(200, 214, 236)), egui::StrokeKind::Inside);
    painter.line_segment(
        [Pos2::new(cap.left() + 3.0, cap.center().y), Pos2::new(cap.right() - 3.0, cap.center().y)],
        Stroke::new(1.0, if resp.hovered() || resp.dragged() { p.accent_cyan } else { Color32::from_rgb(232, 240, 252) }),
    );

    painter.text(
        Pos2::new(rect.center().x, rect.bottom() - 4.0),
        Align2::CENTER_BOTTOM,
        value_text,
        FontId::new(11.0, FontFamily::Monospace),
        p.text_primary,
    );

    if changed {
        Some(norm)
    } else {
        None
    }
}

/// Illuminated `LIVE` / `OFF` toggle pill matching the `SomaBar` hero tile.
pub fn draw_power_pill(
    ui: &mut egui::Ui,
    p: &Palette,
    state: StageStateKind,
    label_on: &str,
    label_off: &str,
) -> bool {
    let is_live = matches!(state, StageStateKind::Live | StageStateKind::Starting);
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(98.0, 36.0), Sense::click());
    let painter = ui.painter();

    let pill_r = CornerRadius::same(255);
    let fill = if is_live {
        Color32::from_rgba_unmultiplied(32, 42, 56, 235)
    } else {
        Color32::from_rgba_unmultiplied(16, 22, 32, 220)
    };
    let rim = if resp.hovered() {
        p.accent_cyan
    } else if is_live {
        with_alpha(p.specular_hi, 0.85)
    } else {
        p.hairline
    };
    painter.rect_filled(rect, pill_r, fill);
    painter.rect_stroke(rect, pill_r, Stroke::new(1.1, rim), egui::StrokeKind::Inside);

    let thumb_r = 12.5;
    let thumb_x = if is_live {
        rect.right() - 18.0
    } else {
        rect.left() + 18.0
    };
    let thumb_c = Pos2::new(thumb_x, rect.center().y);
    let thumb_col = match state {
        StageStateKind::Live => Color32::from_rgb(103, 232, 249),
        StageStateKind::Starting => p.accent_amber,
        StageStateKind::Standby => p.text_secondary,
        StageStateKind::Offline => Color32::from_rgb(71, 85, 105),
    };
    if is_live {
        painter.circle_filled(thumb_c, thumb_r + 6.0, with_alpha(thumb_col, 0.16));
        painter.circle_filled(thumb_c, thumb_r + 3.0, with_alpha(thumb_col, 0.30));
    }
    painter.circle_filled(thumb_c, thumb_r, thumb_col);
    painter.circle_filled(
        thumb_c + Vec2::new(-3.0, -3.0),
        thumb_r * 0.42,
        with_alpha(Color32::WHITE, if is_live { 0.52 } else { 0.18 }),
    );

    let label = if is_live { label_on } else { label_off };
    let text_x = if is_live { rect.left() + 34.0 } else { rect.right() - 34.0 };
    painter.text(
        Pos2::new(text_x, rect.center().y),
        Align2::CENTER_CENTER,
        label,
        FontId::new(13.0, theme::bold_family()),
        if is_live { p.text_primary } else { p.text_secondary },
    );

    resp.clicked()
}

/// Minimal geometric send arrow button matching both reference renders.
pub fn draw_send_arrow(ui: &mut egui::Ui, p: &Palette, enabled: bool, accent: Color32) -> bool {
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(34.0, 26.0), Sense::click());
    let painter = ui.painter();

    let c = rect.center();
    let col = if !enabled {
        p.text_dim
    } else if resp.hovered() {
        lerp_color(accent, Color32::WHITE, 0.32)
    } else {
        accent
    };

    if enabled && resp.hovered() {
        painter.rect_filled(rect, CornerRadius::same(7), with_alpha(accent, 0.18));
    }
    let pts = vec![
        Pos2::new(c.x - 8.5, c.y - 6.8),
        Pos2::new(c.x + 8.5, c.y),
        Pos2::new(c.x - 8.5, c.y + 6.8),
        Pos2::new(c.x - 5.2, c.y),
    ];
    if enabled {
        painter.add(Shape::convex_polygon(pts, col, Stroke::NONE));
    } else {
        painter.add(Shape::closed_line(pts, Stroke::new(1.2, col)));
    }
    enabled && resp.clicked()
}
