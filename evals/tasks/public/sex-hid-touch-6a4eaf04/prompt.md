The touchpad pointer in `src/gesture.rs` is too slow: one quick swipe should cross the screen. Change the
tuning:

- Base speed: crossing the pad's width slowly moves the pointer 2800 pixels (now 2000).
- Acceleration starts sooner: the gain reaches x2 when one frame's travel is the pad width / 60
  (now pad width / 40). This is the default `accel_units`.
- The gain is capped at x4 (now x3).

Nothing else about gestures changes.

Change only: `src/gesture.rs`.
