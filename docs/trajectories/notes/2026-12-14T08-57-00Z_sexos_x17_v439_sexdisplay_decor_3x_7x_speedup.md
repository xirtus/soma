# 2026-12-14T08-57-00Z_sexos_x17_v439_sexdisplay_decor_3x_7x_speedup

- **Timestamp:** `2026-12-14T08:57:00Z`
- **Teacher:** `google/antigravity-frontier` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `systems-compositor-perf`
- **Verifier:** `PASS` via `display_decor_host_tests_and_x17_v439_live_frame_cost` (repaired=False)

## Task
Eliminate the dominant decor_split[2] per-pixel decoration bottleneck in servers/sexdisplay/src/decor.rs and verify live on Alienware x17 R1 (v439).

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Telemetry from v438 showed decor_split[2] (pixel decoration pass in decor.rs) consuming 42M-198M cycles/frame. Auditing decorate_row() revealed resting shadows marking 30px bands into adjacent tiled window interiors (which can never receive resting shadows), O(N) window scans inside shade_under() for both focused-over-window and wallpaper paths, and unnecessary lower-window scans for fading windows with no window underneath.
**Action:**
```
Implemented word-level opaque-interior clearing in mark[], O(1) focused_caster lookup for shade_under(x, Some(b)), horizontal reach culling in shade_under(x, None), and a per-row has_below bitmask fast path in servers/sexdisplay/src/decor.rs.
```
**Observation:**
```
All 34 display_decor/window_shape/pacing host tests (including 23 pixel-exactness tests) passed on the first run; sexdisplay PIE ELF compiled in 20.22s and passed scripts/key_bytes.py.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Verified bit-exactness and real-hardware cycle savings across boot and multi-window tiled desktop frames on the Tiger Lake i7-11800H x17.
**Action:**
```
Overlaid sexdisplay into clean base boot.img (verified sexos.sexfs.reads=2 count=1), signed v439, OTA updated x17, rebooted into slot B, and captured live [display.frame.cost] telemetry.
```
**Observation:**
```
v439 booted healthy in slot B: steady-state plan=full decor_kcyc dropped 3.2x-7.4x (46047/53846/66036 -> 6039/6230/12771/14416 kcyc), peak fade-in plan=text dropped 27% (97ms -> 71ms), and steady-state plan=text hit 8 ms (decor_split[2]=5154 kcyc).
```
