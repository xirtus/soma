# Fnords comparison on Qwen3-1.7B

Commit: e82947b. mlx 0.32.5 mlx-lm 0.32.2

Run exit code: 0

```
gate            model      adapter  bpw    MB    ppl_ratio  kl      top1   peak_GB
gate_base       base       -        16.00  0     1.000      0.0000  1.000  12.7   
gate_u4         u4         -        4.50   968   1.050      0.1591  0.830  6.6    
gate_u4_dwq     u4_dwq     -        4.50   968   1.022      0.1026  0.866  6.6    
gate_u4_lora    u4_dwq     yes      4.69   1008  1.002      0.0864  0.878  6.6    
gate_p45_dwq    p45_dwq    -        4.50   968   1.052      0.1544  0.841  6.6    
gate_p40_dwq    p40_dwq    -        4.00   860   1.105      0.2191  0.807  6.5    
gate_p40_lora   p40_dwq    yes      4.08   878   1.055      0.1789  0.830  6.5    
gate_u3g32_dwq  u3g32_dwq  -        4.00   861   1.233      0.3388  0.768  7.2    
```

## Per-stage results

```
  teacher_dump             done
    {"targets": "/Users/xmacbookm5/Projects/soma/fnords-runs/compare-qwen3-1.7b/stages/teacher_dump/targets", "mode": "whole", "fingerprint": "5725ed41206d5ed3", "top_k": 256, "dtype": "float16", "batches": {"valid": 8, "test": 16, "train": 128}, "teacher": "Qwen/Qwen3-1.7B"}
  gate_base                done
    {"metrics": {"ppl": 13.332226753234863, "tokens": 15552, "kl": 0.0, "top1_agreement": 1.0, "bits_per_weight": 16.0, "eval_split": "test", "weights_mb": 0.0}, "passed": true, "failures": [], "adapter": null}
  u4                       done
    {"bits_per_weight": 4.5008, "layers_by_bits": {"4": 197}, "requantized_layers": 0, "model": "/Users/xmacbookm5/Projects/soma/fnords-runs/compare-qwen3-1.7b/stages/u4/model"}
  gate_u4                  done
    {"metrics": {"ppl": 13.992496490478516, "tokens": 15552, "kl": 0.15905787090583104, "top1_agreement": 0.8298611111111112, "bits_per_weight": 4.5008, "eval_split": "test", "weights_mb": 968.1, "ppl_ratio": 1.0495243404919923}, "passed": true, "failures": [], "adapter": null}
  u4_dwq                   done
    {"kl_before": 0.15847587660305915, "kl_after": 0.1034741865783883, "improved": true, "model": "/Users/xmacbookm5/Projects/soma/fnords-runs/compare-qwen3-1.7b/stages/u4_dwq/model", "train_loss_first": 0.10343364626169205, "train_loss_last": 0.0564986914396286}
  gate_u4_dwq              done
    {"metrics": {"ppl": 13.623066902160645, "tokens": 15552, "kl": 0.10256107292548129, "top1_agreement": 0.8663194444444444, "bits_per_weight": 4.5008, "eval_split": "test", "weights_mb": 968.1, "ppl_ratio": 1.0218148216579959}, "passed": true, "failures": [], "adapter": null}
  u4_lora                  done
    {"targets": 197, "trainable_params": 9948160, "kl_before": 0.1034741865783883, "kl_after": 0.08679634061301335, "improved": true, "adapter": "/Users/xmacbookm5/Projects/soma/fnords-runs/compare-qwen3-1.7b/stages/u4_lora/adapter"}
  gate_u4_lora             done
    {"metrics": {"ppl": 13.36255168914795, "tokens": 15552, "kl": 0.08635900813488313, "top1_agreement": 0.8775077160493827, "bits_per_weight": 4.6858, "eval_split": "test", "weights_mb": 1007.9, "ppl_ratio": 1.0022745589671078}, "passed": true, "failures": [], "adapter": "/Users/xmacbookm5/Projects/soma/fnords-runs/compare-qwen3-1.7b/stages/u4_lora/adapter"}
  plan_45                  done
    {"plan": "/Users/xmacbookm5/Projects/soma/fnords-runs/compare-qwen3-1.7b/stages/plan_45/bit_plan.json", "layers": 197, "high_bit_layers": 129, "low_bit_layers": 68, "planned_bpw": 4.5, "batches": 8}
  p45                      done
    {"bits_per_weight": 4.5004, "layers_by_bits": {"3": 68, "5": 129}, "requantized_layers": 0, "model": "/Users/xmacbookm5/Projects/soma/fnords-runs/compare-qwen3-1.7b/stages/p45/model"}
  p45_dwq                  done
    {"kl_before": 0.265366185965306, "kl_after": 0.16008691123990348, "improved": true, "model": "/Users/xmacbookm5/Projects/soma/fnords-runs/compare-qwen3-1.7b/stages/p45_dwq/model", "train_loss_first": 0.16599856317043304, "train_loss_last": 0.09216511249542236}
  gate_p45_dwq             done
    {"metrics": {"ppl": 14.029385566711426, "tokens": 15552, "kl": 0.15438321447421494, "top1_agreement": 0.8411136831275721, "bits_per_weight": 4.5004, "eval_split": "test", "weights_mb": 968.0, "ppl_ratio": 1.0522912508450555}, "passed": true, "failures": [], "adapter": null}
  plan_40                  done
    {"plan": "/Users/xmacbookm5/Projects/soma/fnords-runs/compare-qwen3-1.7b/stages/plan_40/bit_plan.json", "layers": 197, "high_bit_layers": 128, "low_bit_layers": 69, "planned_bpw": 4.0, "batches": 8}
  p40                      done
    {"bits_per_weight": 4.0006, "layers_by_bits": {"3": 69, "4": 128}, "requantized_layers": 0, "model": "/Users/xmacbookm5/Projects/soma/fnords-runs/compare-qwen3-1.7b/stages/p40/model"}
  p40_dwq                  done
    {"kl_before": 0.33959893267046154, "kl_after": 0.2224594430110019, "improved": true, "model": "/Users/xmacbookm5/Projects/soma/fnords-runs/compare-qwen3-1.7b/stages/p40_dwq/model", "train_loss_first": 0.25043749809265137, "train_loss_last": 0.125639870762825}
  gate_p40_dwq             done
    {"metrics": {"ppl": 14.73489761352539, "tokens": 15552, "kl": 0.21907881601357165, "top1_agreement": 0.807227366255144, "bits_per_weight": 4.0006, "eval_split": "test", "weights_mb": 860.5, "ppl_ratio": 1.1052090461895414}, "passed": true, "failures": [], "adapter": null}
  p40_lora                 done
    {"targets": 69, "trainable_params": 4492288, "kl_before": 0.2224594430110019, "kl_after": 0.18026006939147918, "improved": true, "adapter": "/Users/xmacbookm5/Projects/soma/fnords-runs/compare-qwen3-1.7b/stages/p40_lora/adapter"}
  gate_p40_lora            done
    {"metrics": {"ppl": 14.06056022644043, "tokens": 15552, "kl": 0.1789224773277471, "top1_agreement": 0.830054012345679, "bits_per_weight": 4.0842, "eval_split": "test", "weights_mb": 878.5, "ppl_ratio": 1.054629544387913}, "passed": true, "failures": [], "adapter": "/Users/xmacbookm5/Projects/soma/fnords-runs/compare-qwen3-1.7b/stages/p40_lora/adapter"}
  u3g32                    done
    {"bits_per_weight": 4.0009, "layers_by_bits": {"3": 197}, "requantized_layers": 0, "model": "/Users/xmacbookm5/Projects/soma/fnords-runs/compare-qwen3-1.7b/stages/u3g32/model"}
  u3g32_dwq                done
    {"kl_before": 0.5442781114004346, "kl_after": 0.37502489733733413, "improved": true, "model": "/Users/xmacbookm5/Projects/soma/fnords-runs/compare-qwen3-1.7b/stages/u3g32_dwq/model", "train_loss_first": 0.30679839849472046, "train_loss_last": 0.18528220057487488}
  gate_u3g32_dwq           done
    {"metrics": {"ppl": 16.441160202026367, "tokens": 15552, "kl": 0.338803225216061, "top1_agreement": 0.767554012345679, "bits_per_weight": 4.0009, "eval_split": "test", "weights_mb": 860.6, "ppl_ratio": 1.2331893618623886}, "passed": true, "failures": [], "adapter": null}
```
