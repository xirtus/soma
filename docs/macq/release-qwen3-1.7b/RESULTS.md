# Release recipe rehearsal: Qwen3-1.7B

Commit: c1be706. mlx 0.32.5 mlx-lm 0.32.2. macOS 27.0.1, Apple M5.

Run exit code: 0, 538 s wall.

```
gate         model   adapter  bpw    MB    ppl_ratio  kl      top1   peak_GB
gate_base    base    -        16.00  0     1.000      0.0000  1.000  4.3    
gate_u4      u4      -        4.50   968   0.898      0.1986  0.820  6.6    
gate_u4_dwq  u4_dwq  -        4.50   968   0.967      0.1455  0.859  6.6    
gate_final   u4_dwq  yes      4.66   1003  0.978      0.1312  0.871  6.6    
```

## Sizes

```
934M	/Users/xmacbookm5/Projects/soma/fnords-runs/release-qwen3-1.7b/stages/u4_dwq/model
 33M	/Users/xmacbookm5/Projects/soma/fnords-runs/release-qwen3-1.7b/qwen3-1.7b-recover.craft
total 1913352
-rw-r--r--  1 xmacbookm5  staff         81 Dec  6 10:18 README.md
-rw-r--r--  1 xmacbookm5  staff       4168 Dec  6 10:18 chat_template.jinja
-rw-r--r--  1 xmacbookm5  staff      55003 Dec  6 10:18 config.json
-rw-r--r--  1 xmacbookm5  staff        239 Dec  6 10:18 generation_config.json
-rw-r--r--  1 xmacbookm5  staff  968080366 Dec  6 10:18 model.safetensors
-rw-r--r--  1 xmacbookm5  staff      49771 Dec  6 10:18 model.safetensors.index.json
-rw-r--r--  1 xmacbookm5  staff   11422650 Dec  6 10:18 tokenizer.json
-rw-r--r--  1 xmacbookm5  staff        728 Dec  6 10:18 tokenizer_config.json
```

## Per-stage results

```
  teacher_dump             done
    {"targets": "/Users/xmacbookm5/Projects/soma/fnords-runs/release-qwen3-1.7b/stages/teacher_dump/targets", "mode": "whole", "fingerprint": "1ce6432739414829", "top_k": 256, "dtype": "float16", "batches": {"valid": 8, "test": 16, "train": 128}, "teacher": "Qwen/Qwen3-1.7B"}
  gate_base                done
    {"metrics": {"ppl": 19.668066024780273, "tokens": 13604, "kl": 0.0, "top1_agreement": 1.0, "bits_per_weight": 16.0, "eval_split": "test", "weights_mb": 0.0}, "passed": true, "failures": [], "adapter": null}
  u4                       done
    {"bits_per_weight": 4.5008, "layers_by_bits": {"4": 197}, "requantized_layers": 0, "model": "/Users/xmacbookm5/Projects/soma/fnords-runs/release-qwen3-1.7b/stages/u4/model"}
  gate_u4                  done
    {"metrics": {"ppl": 17.660537719726562, "tokens": 13604, "kl": 0.19858552301256, "top1_agreement": 0.8198324022346368, "bits_per_weight": 4.5008, "eval_split": "test", "weights_mb": 968.1, "ppl_ratio": 0.8979295522740072}, "passed": true, "failures": [], "adapter": null}
  u4_dwq                   done
    {"kl_before": 0.18555363360221672, "kl_after": 0.13774741791749068, "improved": true, "model": "/Users/xmacbookm5/Projects/soma/fnords-runs/release-qwen3-1.7b/stages/u4_dwq/model", "train_loss_first": 0.215027317404747, "train_loss_last": 0.07724122703075409}
  gate_u4_dwq              done
    {"metrics": {"ppl": 19.01015281677246, "tokens": 13604, "kl": 0.14549032333001638, "top1_agreement": 0.8585710085269038, "bits_per_weight": 4.5008, "eval_split": "test", "weights_mb": 968.1, "ppl_ratio": 0.9665491661875198}, "passed": true, "failures": [], "adapter": null}
  u4_lora                  done
    {"targets": 196, "trainable_params": 8716288, "kl_before": 0.13774741791749068, "kl_after": 0.1214399967352992, "improved": true, "adapter": "/Users/xmacbookm5/Projects/soma/fnords-runs/release-qwen3-1.7b/stages/u4_lora/adapter"}
  gate_final               done
    {"metrics": {"ppl": 19.237157821655273, "tokens": 13604, "kl": 0.13116189515860563, "top1_agreement": 0.8714348720964422, "bits_per_weight": 4.6629, "eval_split": "test", "weights_mb": 1003.0, "ppl_ratio": 0.9780909723110504}, "passed": true, "failures": [], "adapter": "/Users/xmacbookm5/Projects/soma/fnords-runs/release-qwen3-1.7b/stages/u4_lora/adapter"}
  package                  done
    {"craft": "/Users/xmacbookm5/Projects/soma/fnords-runs/release-qwen3-1.7b/qwen3-1.7b-recover.craft", "craft_hash": "blake3:1d00cc6b51a89de26503296631462386e6a14e765310208569b94087e58f3242", "base": {"model_id": "local/release-qwen3-1.7b-u4_dwq", "hash": "blake3:08d165f1c508c02788ecc118ad07c7b09091133710634b5177fa1ea3ed36da96", "quantization": "mlx-mixed-4.50bpw"}, "receipts": []}
```

## Generation check (stock mlx_lm, base + adapter)

```
==========
<think>
Okay, I need to write a Rust function that returns the nth Fibonacci number. Let me think about how to approach this.

First, the Fibonacci sequence is 0, 1, 1, 2, 3, 5, 8, etc. So the first few numbers are 0-indexed or 1-indexed? Well, the problem says "nth Fibonacci number," so I need to define what the indices are. Let me check common definitions. Usually, the Fibonacci sequence starts with F(0) = 0, F(1) = 1, F(2) = 1, F(3) = 2, and so on. Or sometimes it starts with F(1) = 1, F(2) = 1. But the problem doesn't specify, so maybe I should check common implementations.

But since the user hasn't specified, maybe I should use the standard starting point. Let me think. For example
==========
Prompt: 19 tokens, 121.105 tokens-per-sec
Generation: 200 tokens, 41.897 tokens-per-sec
Peak memory: 1.039 GB
```

## Craft verification

```
verify_craft_dir: ok
craft hash blake3:1d00cc6b51a89de26503296631462386e6a14e765310208569b94087e58f3242
base hash blake3:08d165f1c508c02788ecc118ad07c7b09091133710634b5177fa1ea3ed36da96
```

## Publishable folders (kept on the Mac in /Users/xmacbookm5/Projects/soma/release-publish)

```
934M	/Users/xmacbookm5/Projects/soma/release-publish/Qwen3-1.7B-4bit-fnords
 33M	/Users/xmacbookm5/Projects/soma/release-publish/Qwen3-1.7B-4bit-fnords-craft
4.0K	/Users/xmacbookm5/Projects/soma/release-publish/Qwen3-1.7B-4bit-fnords.export.json
exported craft verifies against exported base blake3:475c577d9be04746954803237a22e66523ad3d3e38c8f9bb2388f1aa690510c8
```
