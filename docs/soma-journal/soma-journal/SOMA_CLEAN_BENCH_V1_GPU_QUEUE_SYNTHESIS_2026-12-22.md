# Clean Bench v1 GPU queue — synthesis for the spine decision (exploratory, no claim)

- Qwen3-1.7B Step A: 7/32 (21.875%); sampled T=.8 seeds1-4: 3,8,3,4 (18/128); feedback recovers 3/25 → 10/32 distinct with Step A.
- Spine scan (greedy, fp16, same dev): Qwen3-4B 10/32 (31.25%) and Qwen2.5-Coder-3B-Instruct 11/32 (34.375%) are inside the 30–70% band; Qwen2.5-Coder-1.5B-Instruct 0/32 is a response-format failure (prose + `path=src/lib.rs` in Rust fence).
- The two in-band spines: intersection 6, union 15. Qwen3-4B-only: rle, gcd-all, top-word, palindrome. Qwen2.5-Coder-3B-only: second-largest, balanced, adler32, max-subarray, cancel-pairs.
- Observations for Andreas (not a switch): both fit the band; Qwen2.5-Coder-3B is smaller/code-specialised and +1 task over Qwen3-4B (n=32 — not a meaningful difference by itself). Spine choice is Andreas's; this is data only.
