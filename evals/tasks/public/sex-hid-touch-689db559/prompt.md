The pointer settings page (Tatami) lets the person pick pointer speed, acceleration, scrolling speed,
tap to click, natural scrolling and gestures, but `src/gesture.rs` has no way to take these settings:
every touchpad uses the fixed defaults of `Config::for_extent`. Add the settings.

New public type in `src/gesture.rs` (derive at least `Clone, Copy, Debug, PartialEq, Eq`):

```rust
pub struct Tuning {
    pub speed: u8,        // tenths of the default pointer speed, 1..=20 (10 = default)
    pub accel: u8,        // acceleration 0 (off) ..= 10, 5 = default; higher speeds up sooner
    pub scroll: u8,       // tenths of the default scrolling speed, 1..=20 (10 = default)
    pub tap: bool,        // tap to click
    pub natural_scroll: bool,
    pub gestures: bool,   // three-finger swipes and pinch to zoom
}
```

with `pub const DEFAULT: Tuning` = speed 10, accel 5, scroll 10, and all three switches `true`.

New public `bool` fields on `Config`: `tap`, `natural_scroll`, `gestures`; `Config::for_extent` sets
all three to `true` (so current behaviour is unchanged).

New `pub fn Config::tuned(x_max: i32, t: Tuning) -> Config`: start from `Config::for_extent(x_max)`,
then (speed and scroll first clamped to 1..=20, accel to at most 10):

- `pointer_q8` is multiplied by speed / 10 (integer arithmetic, at least 1);
- `scroll_step` (units per wheel step) is multiplied by 10 / scroll (so scroll 20 halves it, integer
  arithmetic, at least 1);
- `accel_units` becomes 0 when accel is 0, else it is multiplied by 5 / accel (at least 1);
- the three switches are copied.

So `Config::tuned(w, Tuning::DEFAULT)` equals the defaults of `for_extent(w)`.

Behaviour of the recognizer:

- `tap == false`: tapping never clicks. Pressing the clickpad still clicks as before.
- `natural_scroll == false`: two-finger scrolling emits the same number of steps in the opposite
  direction (a drag down that now gives +4 gives -4).
- `gestures == false`: no three-finger swipe events (`SwipeLeft/Right/Up/Down`, `SwipeDelta`) and no
  pinch zoom (`ZoomIn`/`ZoomOut`) are ever emitted.

With all switches on, nothing changes.

Change only: `src/gesture.rs`.
