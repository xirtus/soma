# Release recipe rehearsal: Qwen3-0.6B

Commit: 879fa0b. mlx 0.32.5 mlx-lm 0.32.2. macOS 27.0.1, Apple M5.

Run exit code: 0, 276 s wall.

```
gate         model   adapter  bpw    MB   ppl_ratio  kl      top1   peak_GB
gate_base    base    -        16.00  0    1.000      0.0000  1.000  2.2    
gate_u4      u4      -        4.50   336  1.125      0.2491  0.758  3.2    
gate_u4_dwq  u4_dwq  -        4.50   336  1.075      0.1648  0.806  3.2    
gate_final   u4_dwq  yes      4.77   356  1.071      0.1435  0.824  3.2    
```

## Sizes

```
331M	/Users/xmacbookm5/Projects/soma/fnords-runs/release-qwen3-0.6b/stages/u4_dwq/model
 19M	/Users/xmacbookm5/Projects/soma/fnords-runs/release-qwen3-0.6b/qwen3-0.6b-recover.craft
total 677752
-rw-r--r--@ 1 xmacbookm5  staff         81 Dec  6 10:10 README.md
-rw-r--r--@ 1 xmacbookm5  staff       4168 Dec  6 10:10 chat_template.jinja
-rw-r--r--@ 1 xmacbookm5  staff      55003 Dec  6 10:10 config.json
-rw-r--r--@ 1 xmacbookm5  staff        239 Dec  6 10:10 generation_config.json
-rw-r--r--@ 1 xmacbookm5  staff  335450998 Dec  6 10:10 model.safetensors
-rw-r--r--@ 1 xmacbookm5  staff      49770 Dec  6 10:10 model.safetensors.index.json
-rw-r--r--@ 1 xmacbookm5  staff   11422650 Dec  6 10:10 tokenizer.json
-rw-r--r--@ 1 xmacbookm5  staff        728 Dec  6 10:10 tokenizer_config.json
```

## Per-stage results

```
  teacher_dump             done
    {"targets": "/Users/xmacbookm5/Projects/soma/fnords-runs/release-qwen3-0.6b/stages/teacher_dump/targets", "mode": "whole", "fingerprint": "1ce6432739414829", "top_k": 256, "dtype": "float16", "batches": {"valid": 8, "test": 16, "train": 128}, "teacher": "Qwen/Qwen3-0.6B"}
  gate_base                done
    {"metrics": {"ppl": 15.680330276489258, "tokens": 13604, "kl": 0.0, "top1_agreement": 1.0, "bits_per_weight": 16.0, "eval_split": "test", "weights_mb": 0.0}, "passed": true, "failures": [], "adapter": null}
  u4                       done
    {"bits_per_weight": 4.5013, "layers_by_bits": {"4": 197}, "requantized_layers": 0, "model": "/Users/xmacbookm5/Projects/soma/fnords-runs/release-qwen3-0.6b/stages/u4/model"}
  gate_u4                  done
    {"metrics": {"ppl": 17.63835906982422, "tokens": 13604, "kl": 0.249106706082558, "top1_agreement": 0.7583063804763305, "bits_per_weight": 4.5013, "eval_split": "test", "weights_mb": 335.5, "ppl_ratio": 1.1248716550486686}, "passed": true, "failures": [], "adapter": null}
  u4_dwq                   done
    {"kl_before": 0.2195321168076029, "kl_after": 0.1418053486221016, "improved": true, "model": "/Users/xmacbookm5/Projects/soma/fnords-runs/release-qwen3-0.6b/stages/u4_dwq/model", "train_loss_first": 0.1702849417924881, "train_loss_last": 0.08861592411994934}
  gate_u4_dwq              done
    {"metrics": {"ppl": 16.852092742919922, "tokens": 13604, "kl": 0.1647864146570499, "top1_agreement": 0.8061599529550132, "bits_per_weight": 4.5013, "eval_split": "test", "weights_mb": 335.5, "ppl_ratio": 1.0747281750938358}, "passed": true, "failures": [], "adapter": null}
  u4_lora                  done
    {"targets": 196, "trainable_params": 5046272, "kl_before": 0.1418053486221016, "kl_after": 0.12351226992593835, "improved": true, "adapter": "/Users/xmacbookm5/Projects/soma/fnords-runs/release-qwen3-0.6b/stages/u4_lora/adapter"}
  gate_final               done
    {"metrics": {"ppl": 16.799400329589844, "tokens": 13604, "kl": 0.14352548686731076, "top1_agreement": 0.8238018229932372, "bits_per_weight": 4.7722, "eval_split": "test", "weights_mb": 355.7, "ppl_ratio": 1.0713677603320955}, "passed": true, "failures": [], "adapter": "/Users/xmacbookm5/Projects/soma/fnords-runs/release-qwen3-0.6b/stages/u4_lora/adapter"}
  package                  done
    {"craft": "/Users/xmacbookm5/Projects/soma/fnords-runs/release-qwen3-0.6b/qwen3-0.6b-recover.craft", "craft_hash": "blake3:4df693c0ae5274b42c8fa7e5988ca0372231cb97b059c95ccd73c744379d1cd9", "base": {"model_id": "local/release-qwen3-0.6b-u4_dwq", "hash": "blake3:2f0cb87776645452c217deee0506c21045c715a1aedd63fcf61327bc1bb2c115", "quantization": "mlx-mixed-4.50bpw"}, "receipts": []}
```

## Generation check (stock mlx_lm, base + adapter)

```
==========
<think>
Okay, I need to write a Rust function that returns the nth Fibonacci number. Let me think about how to approach this.

First, what's the Fibonacci sequence? It's a sequence where each number is the sum of the two preceding ones. The first two numbers are 0 and 1. So the sequence goes 0, 1, 1, 2, 3, 5, etc.

So, for the nth term, if n is 1, it's 0, if n is 2, it's 1, and so on. So the function needs to calculate the nth term based on that.

Now, how to implement this in Rust. Let's think about the base cases. If n is 0, return 0. If n is 1, return 0. If n is 2, return 1. For higher values, we can use recursion, but recursion might be inefficient for large n. But since the
==========
Prompt: 19 tokens, 154.650 tokens-per-sec
Generation: 200 tokens, 41.669 tokens-per-sec
Peak memory: 0.391 GB
```

## Craft verification

```
verify_craft_dir: ok
craft hash blake3:4df693c0ae5274b42c8fa7e5988ca0372231cb97b059c95ccd73c744379d1cd9
base hash blake3:2f0cb87776645452c217deee0506c21045c715a1aedd63fcf61327bc1bb2c115
```

## Publishable folders (kept on the Mac in /Users/xmacbookm5/Projects/soma/release-publish)

```
331M	/Users/xmacbookm5/Projects/soma/release-publish/Qwen3-0.6B-4bit-fnords
 19M	/Users/xmacbookm5/Projects/soma/release-publish/Qwen3-0.6B-4bit-fnords-craft
4.0K	/Users/xmacbookm5/Projects/soma/release-publish/Qwen3-0.6B-4bit-fnords.export.json
exported craft verifies against exported base blake3:342e544f945d6b982a4838998a7b4b73c82d44af25e339f88a085142dea07587
```
