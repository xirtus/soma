// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Touchpad gestures, from frames of contacts.
//!
//! One finger moves the pointer. Two fingers scroll (content follows the fingers, as on
//! Windows and macOS touchpads) or pinch to zoom. A tap clicks: one finger left, two right,
//! three middle. Pressing a clickpad clicks left, or right with two fingers down. Three or
//! more fingers swiping sideways change workspace; up opens the overview.
use crate::touch::{Contact, Frame};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    /// Pointer motion in screen pixels.
    Move(i32, i32),
    /// Button 1 left, 2 right, 3 middle; true when pressed.
    Button(u8, bool),
    /// Wheel steps, positive up (away from the user), like a mouse wheel.
    Scroll(i8),
    SwipeLeft,
    SwipeRight,
    SwipeUp,
    SwipeDown,
    /// Continuous 3-finger horizontal swipe delta: `(dx_q12, dt_ms)` where
    /// `4096` equals one full screen-width slide (negative = fingers moved left).
    SwipeDelta(i32, u16),
    /// End of a continuous 3-finger horizontal swipe with release velocity (`q12/s`).
    SwipeEnd(i32),
    ZoomIn,
    ZoomOut,
}

#[derive(Clone, Copy, Debug)]
pub struct Config {
    /// Pointer pixels per touchpad unit, times 256.
    pub pointer_q8: i32,
    /// Touchpad units of two-finger travel per wheel step.
    pub scroll_step: i32,
    /// A touch shorter than this, that moved less than `tap_slop`, is a tap.
    pub tap_ms: u64,
    pub tap_slop: i32,
    /// Three-finger travel that changes workspace.
    pub swipe_distance: i32,
    /// Finger spread change, in percent, for one zoom step.
    pub pinch_percent: i32,
    /// Pointer acceleration: a frame's travel (touchpad units) at which motion is
    /// twice as fast; 0 turns acceleration off. Slow motion keeps the base speed.
    pub accel_units: i32,
    /// A tap clicks (Tatami: Tap to click).
    pub tap: bool,
    /// Two fingers moving down move the content down (Tatami: Natural scrolling).
    pub natural_scroll: bool,
    /// Three-finger swipes and pinch to zoom (Tatami: Gestures).
    pub gestures: bool,
}

/// What the person picked in Tatami (`pointer.*`), the pad's defaults scaled by it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tuning {
    /// Tenths of the default pointer speed (1..=20, 10 as shipped).
    pub speed: u8,
    /// Acceleration 0 (off) ..= 10, 5 as shipped: higher speeds up sooner.
    pub accel: u8,
    /// Tenths of the default scrolling speed (1..=20).
    pub scroll: u8,
    pub tap: bool,
    pub natural_scroll: bool,
    pub gestures: bool,
}
impl Tuning {
    pub const DEFAULT: Self = Self { speed: 10, accel: 5, scroll: 10, tap: true, natural_scroll: true, gestures: true };
}

impl Config {
    /// The pad's defaults ([`Config::for_extent`]) with the person's tuning.
    pub fn tuned(x_max: i32, t: Tuning) -> Self {
        let mut c = Self::for_extent(x_max);
        let (speed, scroll) = (t.speed.clamp(1, 20) as i32, t.scroll.clamp(1, 20) as i32);
        c.pointer_q8 = (c.pointer_q8 * speed / 10).max(1);
        c.scroll_step = (c.scroll_step * 10 / scroll).max(1);
        c.accel_units = if t.accel == 0 { 0 } else { (c.accel_units * 5 / t.accel.min(10) as i32).max(1) };
        c.tap = t.tap;
        c.natural_scroll = t.natural_scroll;
        c.gestures = t.gestures;
        c
    }

    /// Defaults scaled to the pad: crossing its width slowly moves the pointer ~2000
    /// pixels (a whole 1920-wide screen, as on the x17), a quick flick up to three
    /// times as far.
    pub fn for_extent(x_max: i32) -> Self {
        let w = x_max.max(64);
        Self { pointer_q8: (2800 * 256 / w).max(1), scroll_step: (w / 40).max(1), tap_ms: 180, tap_slop: (w / 60).max(1), swipe_distance: w / 5, pinch_percent: 25, accel_units: (w / 60).max(1), tap: true, natural_scroll: true, gestures: true }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode { Undecided, Pointer, Scroll, Pinch, Swipe }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SwipeAxis { None, Horizontal, Vertical }

pub struct Recognizer {
    pub config: Config,
    last: Option<Frame>,
    mode: Mode,
    /// The current touch (first finger down to last finger up).
    started_ms: Option<u64>,
    most_fingers: usize,
    travel: i32,
    /// Two-finger and swipe accumulators.
    acc: (i32, i32),
    spread_base: i32,
    swipe_done: bool,
    swipe_axis: SwipeAxis,
    swipe_active: bool,
    swipe_last_ms: Option<u64>,
    swipe_rem: i64,
    swipe_vel_q12: i32,
    /// Sub-pixel pointer remainder (q8).
    rem: (i32, i32),
    button: Option<u8>,
}

const COORD_LIMIT: i32 = 1 << 20;

fn centroid(cs: &[Contact]) -> (i32, i32) {
    let n = cs.len().max(1) as i32;
    (cs.iter().map(|c| c.x).sum::<i32>() / n, cs.iter().map(|c| c.y).sum::<i32>() / n)
}
fn spread(cs: &[Contact]) -> i32 {
    if cs.len() < 2 { return 0; }
    let (dx, dy) = ((cs[0].x - cs[1].x) as i64, (cs[0].y - cs[1].y) as i64);
    isqrt((dx * dx + dy * dy) as u64) as i32
}
fn isqrt(v: u64) -> u64 {
    if v < 2 { return v; }
    let mut x = v;
    let mut y = (x + 1) / 2;
    while y < x { x = y; y = (x + v / x) / 2; }
    x
}
fn down(f: &Frame, out: &mut [Contact; 5]) -> usize {
    let mut n = 0;
    // Coordinates come from the device and may be any i32: keep them to +-2^20 (well
    // past any real surface) so the arithmetic below cannot overflow.
    for c in f.down() {
        if n < out.len() {
            out[n] = *c;
            out[n].x = c.x.clamp(-COORD_LIMIT, COORD_LIMIT);
            out[n].y = c.y.clamp(-COORD_LIMIT, COORD_LIMIT);
            n += 1;
        }
    }
    out[..n].sort_unstable_by_key(|c| c.id);
    n
}

impl Recognizer {
    pub fn new(config: Config) -> Self {
        Self {
            config,
            last: None,
            mode: Mode::Undecided,
            started_ms: None,
            most_fingers: 0,
            travel: 0,
            acc: (0, 0),
            spread_base: 0,
            swipe_done: false,
            swipe_axis: SwipeAxis::None,
            swipe_active: false,
            swipe_last_ms: None,
            swipe_rem: 0,
            swipe_vel_q12: 0,
            rem: (0, 0),
            button: None,
        }
    }

    fn finish_swipe(&mut self, now_ms: u64, emit: &mut impl FnMut(Event)) {
        if self.swipe_active {
            let stale = self
                .swipe_last_ms
                .is_some_and(|t| now_ms.saturating_sub(t) >= 50);
            let vel = if stale { 0 } else { self.swipe_vel_q12 };
            self.swipe_active = false;
            self.swipe_last_ms = None;
            self.swipe_rem = 0;
            self.swipe_vel_q12 = 0;
            emit(Event::SwipeEnd(vel));
        }
    }

    pub fn feed(&mut self, frame: &Frame, now_ms: u64, mut emit: impl FnMut(Event)) {
        let mut cur = [Contact::default(); 5];
        let n = down(frame, &mut cur);
        let cur = &cur[..n];

        // Clickpad button.
        match (frame.button, self.button) {
            (true, None) => { let b = if n >= 2 { 2 } else { 1 }; self.button = Some(b); emit(Event::Button(b, true)); }
            (false, Some(b)) => { self.button = None; emit(Event::Button(b, false)); }
            _ => {}
        }

        if n == 0 {
            self.finish_swipe(now_ms, &mut emit);
            if let Some(start) = self.started_ms.take() {
                let slop = if self.most_fingers >= 2 {
                    self.config.tap_slop.saturating_mul(2)
                } else {
                    self.config.tap_slop
                };
                let tap = self.config.tap
                    && now_ms.saturating_sub(start) <= self.config.tap_ms
                    && self.travel <= slop
                    && matches!(self.mode, Mode::Undecided | Mode::Pointer)
                    && !self.swipe_done
                    && !frame.button;
                if tap {
                    let b = match self.most_fingers { 1 => 1, 2 => 2, _ => 3 };
                    emit(Event::Button(b, true));
                    emit(Event::Button(b, false));
                }
            }
            self.reset_touch();
            self.last = Some(*frame);
            return;
        }
        if self.started_ms.is_none() { self.started_ms = Some(now_ms); }

        let mut prev = [Contact::default(); 5];
        let pn = self.last.as_ref().map_or(0, |l| down(l, &mut prev));
        let prev = &prev[..pn];
        if pn >= 3 && n < 3 {
            self.finish_swipe(now_ms, &mut emit);
        }
        let same = pn == n && prev.iter().zip(cur).all(|(a, b)| a.id == b.id);
        if n > self.most_fingers {
            self.most_fingers = n;
            // More fingers landed: the gesture starts over with them.
            if self.mode == Mode::Undecided {
                self.travel = 0;
            }
            if self.mode != Mode::Swipe {
                self.mode = Mode::Undecided;
                self.acc = (0, 0);
                self.swipe_axis = SwipeAxis::None;
                self.swipe_rem = 0;
                self.swipe_vel_q12 = 0;
            }
            self.spread_base = spread(cur);
        }
        if same {
            let (c0, c1) = (centroid(prev), centroid(cur));
            let (dx, dy) = (c1.0 - c0.0, c1.1 - c0.1);
            match n {
                1 => {
                    // During staggered multi-finger liftoff, ignore the last residual finger so
                    // it neither drifts the pointer nor spoils a 2/3-finger tap.
                    if self.most_fingers <= 1 {
                        self.travel = self.travel.saturating_add(dx.abs() + dy.abs());
                        if self.mode == Mode::Undecided && self.travel > self.config.tap_slop {
                            self.mode = Mode::Pointer;
                        }
                        if self.mode == Mode::Pointer || self.mode == Mode::Undecided {
                            self.pointer(dx, dy, &mut emit);
                        }
                    }
                }
                2 => {
                    if self.most_fingers <= 2 {
                        self.travel = self.travel.saturating_add(dx.abs() + dy.abs());
                        self.two_fingers(cur, dx, dy, &mut emit);
                    }
                }
                _ => {
                    self.travel = self.travel.saturating_add(dx.abs() + dy.abs());
                    self.three_fingers(dx, dy, now_ms, &mut emit);
                }
            }
        }
        self.last = Some(*frame);
    }

    fn pointer(&mut self, dx: i32, dy: i32, emit: &mut impl FnMut(Event)) {
        // Gain grows with this frame's travel: x1 when still, x2 at `accel_units`, at most x4.
        let travel = dx.unsigned_abs().max(dy.unsigned_abs()) as i64;
        let a = self.config.accel_units as i64;
        let boost = if a > 0 { (256 + travel * 256 / a).min(1024) } else { 256 };
        let q = self.config.pointer_q8 as i64 * boost / 256;
        let (x, y) = (dx as i64 * q + self.rem.0 as i64, dy as i64 * q + self.rem.1 as i64);
        let (px, py) = (x / 256, y / 256);
        self.rem = ((x - px * 256) as i32, (y - py * 256) as i32);
        let clamp = |v: i64| v.clamp(i32::MIN as i64, i32::MAX as i64) as i32;
        if px != 0 || py != 0 { emit(Event::Move(clamp(px), clamp(py))); }
    }

    fn two_fingers(&mut self, cur: &[Contact], _dx: i32, dy: i32, emit: &mut impl FnMut(Event)) {
        let s = spread(cur);
        let ds = (s - self.spread_base).abs();
        if self.mode == Mode::Undecided || self.mode == Mode::Pointer {
            let change = ((s as i64 - self.spread_base as i64).abs() * 100 / self.spread_base.max(1) as i64).min(i32::MAX as i64) as i32;
            if self.config.gestures
                && change >= self.config.pinch_percent / 2
                && self.spread_base > self.config.tap_slop * 2
                && ds >= self.config.tap_slop / 2
                && ds >= dy.abs()
            {
                self.mode = Mode::Pinch;
            } else if self.travel > self.config.tap_slop {
                self.mode = Mode::Scroll;
            }
        }
        match self.mode {
            Mode::Scroll => {
                // Clear opposite-sign remainder immediately on direction reversal.
                if (self.acc.1 > 0 && dy < 0) || (self.acc.1 < 0 && dy > 0) {
                    self.acc.1 = 0;
                }
                self.acc.1 = self.acc.1.saturating_add(dy);
                let step = self.config.scroll_step;
                let steps = (self.acc.1 / step).clamp(-127, 127);
                if steps != 0 {
                    self.acc.1 -= steps * step;
                    // Natural: fingers moving down pull the content down (the view goes up).
                    let steps = if self.config.natural_scroll { steps } else { -steps };
                    emit(Event::Scroll(steps as i8));
                }
            }
            Mode::Pinch => {
                let (s64, base) = (s as i64, self.spread_base.max(1) as i64);
                let p = self.config.pinch_percent as i64;
                if s64 * 100 >= base * (100 + p) { emit(Event::ZoomIn); self.spread_base = s; }
                else if s64 * 100 <= base * (100 - p) { emit(Event::ZoomOut); self.spread_base = s; }
            }
            _ => {}
        }
    }

    fn three_fingers(&mut self, dx: i32, dy: i32, now_ms: u64, emit: &mut impl FnMut(Event)) {
        if !self.config.gestures { return; }
        self.acc.0 = self.acc.0.saturating_add(dx);
        self.acc.1 = self.acc.1.saturating_add(dy);
        let first_horizontal = if self.swipe_axis == SwipeAxis::None {
            if self.acc.0.abs() >= self.config.tap_slop || self.acc.1.abs() >= self.config.tap_slop {
                if self.acc.0.abs() >= self.acc.1.abs() {
                    self.swipe_axis = SwipeAxis::Horizontal;
                    true
                } else {
                    self.swipe_axis = SwipeAxis::Vertical;
                    false
                }
            } else {
                return;
            }
        } else {
            false
        };

        let d = self.config.swipe_distance;
        match self.swipe_axis {
            SwipeAxis::None => {}
            SwipeAxis::Vertical => {
                if !self.swipe_done {
                    if self.acc.1 <= -d {
                        self.swipe_done = true;
                        self.mode = Mode::Swipe;
                        emit(Event::SwipeUp);
                    } else if self.acc.1 >= d {
                        self.swipe_done = true;
                        self.mode = Mode::Swipe;
                        emit(Event::SwipeDown);
                    }
                }
            }
            SwipeAxis::Horizontal => {
                self.mode = Mode::Swipe;
                let step_dx = if first_horizontal { self.acc.0 } else { dx };
                let dt = self.swipe_last_ms.map_or(8, |t| now_ms.saturating_sub(t).clamp(1, 250)) as u16;
                let span = ((d.max(1) as i64 * 8) / 5).max(1);
                let total = (step_dx as i64) * 4096 + self.swipe_rem;
                let dx_q12 = (total / span) as i32;
                self.swipe_rem = total - (dx_q12 as i64) * span;
                if dx_q12 != 0 {
                    let inst_vel = ((dx_q12 as i64 * 1000) / (dt as i64).max(1)).clamp(-65536, 65536) as i32;
                    self.swipe_vel_q12 = if self.swipe_active {
                        (self.swipe_vel_q12 * 3 + inst_vel) / 4
                    } else {
                        inst_vel
                    };
                    self.swipe_active = true;
                    self.swipe_last_ms = Some(now_ms);
                    emit(Event::SwipeDelta(dx_q12, dt));
                } else if self.swipe_last_ms.is_some_and(|t| now_ms.saturating_sub(t) >= 35) {
                    self.swipe_vel_q12 = 0;
                }
                if !self.swipe_done {
                    if self.acc.0 <= -d {
                        self.swipe_done = true;
                        emit(Event::SwipeLeft);
                    } else if self.acc.0 >= d {
                        self.swipe_done = true;
                        emit(Event::SwipeRight);
                    }
                }
            }
        }
    }

    fn reset_touch(&mut self) {
        self.mode = Mode::Undecided;
        self.most_fingers = 0;
        self.travel = 0;
        self.acc = (0, 0);
        self.spread_base = 0;
        self.swipe_done = false;
        self.swipe_axis = SwipeAxis::None;
        self.swipe_active = false;
        self.swipe_last_ms = None;
        self.swipe_rem = 0;
        self.swipe_vel_q12 = 0;
        self.rem = (0, 0);
    }
}
