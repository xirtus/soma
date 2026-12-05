The touchpad pointer in `src/gesture.rs` is too slow: crossing the pad moves the pointer only about 700
pixels, and quick motion goes no further than slow motion. Make it faster and add acceleration.

- Base speed: crossing the pad's width slowly moves the pointer about 1100 pixels (now 700). This is the
  default `pointer_q8` from `Config::for_extent`.
- Add a public field `pub accel_units: i32` to `Config`: the travel, in touchpad units, of one frame at
  which the pointer moves twice as fast. 0 turns acceleration off (pointer speed is then exactly the base
  speed). `Config::for_extent(w)` defaults it to the pad width / 40 (at least 1).
- With acceleration on, a frame's gain is 1 + travel / `accel_units`, where travel is the larger of that
  frame's |dx| and |dy|, capped at x3. The gain multiplies the base speed for that frame's motion;
  still or slow motion keeps (close to) the base speed.

Scrolling, taps, clicks, pinch and swipes do not change.

Change only: `src/gesture.rs`.
