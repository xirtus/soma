The touchpad pointer in `src/gesture.rs` is still too slow on a 1920-pixel-wide screen: crossing the
pad's width slowly moves the pointer only about 1100 pixels, so it takes several strokes to cross the
screen.

Change the base speed so that crossing the pad's width slowly moves the pointer about 2000 pixels (the
default `pointer_q8` from `Config::for_extent`). Acceleration keeps working as now on top of the base
speed (same `accel_units` default, same x3 cap).

Nothing else about gestures changes.

Change only: `src/gesture.rs`.
