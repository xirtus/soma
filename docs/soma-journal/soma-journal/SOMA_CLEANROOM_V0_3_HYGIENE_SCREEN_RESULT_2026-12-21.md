# SomaCleanroom v0.3 H1 hygiene probe — cheap-kill screen: **KILL**

Pre-registered G3 (`SOMA_CLEANROOM_V0_3_G3_PREREG_2026-12-21.md`, sha 819af167…):
Qwen2.5-Coder-7B-Instruct 4-bit NF4, greedy, same system message; Arm A plain prompt,
Arm B prompt + frozen 5-line C-hygiene checklist; A then B. 20-min clock per arm.
- Arm A: 91.2 s. Arm B: 123.4 s. Generation files under
  `.soma-colab-runtime/wave338-recovery/somac_v03_hygiene_screen_results.json`.
- Blind reviewers h1-reviewer-a and h1-reviewer-b: **anchors 8/8 both**, exact agreement:
  - Arm A: **2/4** CORRECT — `sc3_product_except_self_i64`, `sc3_euler_totient_u32`
  - Arm B: **1/4** CORRECT — `sc3_product_except_self_i64`
  - both fail the ≥3/4 screen threshold.
- **H1 KILL at the screen.** No remaining-12, no paired comparison, no claim.
  Applying the checklist did not pass even the gate; this is a KILL of the hygiene
  hypothesis per the frozen rule (both arms had to pass). Do not promote or retune.
