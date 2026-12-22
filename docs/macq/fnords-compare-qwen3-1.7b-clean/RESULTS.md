# Fnords comparison on Qwen3-1.7B

Commit: c740df8. mlx 0.32.5 mlx-lm 0.32.2

Run exit code: 0

```
gate            model      adapter  bpw    MB    ppl_ratio  kl      top1   peak_GB
gate_base       base       -        16.00  0     1.000      0.0000  1.000  12.7   
gate_u4         u4         -        4.50   968   1.057      0.1621  0.823  6.6    
gate_u4_dwq     u4_dwq     -        4.50   968   1.015      0.1058  0.866  6.6    
gate_u4_lora    u4_dwq     yes      4.69   1008  1.004      0.0887  0.875  6.6    
gate_p45_dwq    p45_dwq    -        4.50   968   1.056      0.1526  0.842  6.6    
gate_p40_dwq    p40_dwq    -        4.00   860   1.112      0.2178  0.810  6.5    
gate_p40_lora   p40_dwq    yes      4.08   879   1.062      0.1773  0.832  6.5    
gate_u3g32_dwq  u3g32_dwq  -        4.00   861   1.215      0.3556  0.762  7.2    
```

## Per-stage results

```
  teacher_dump             done
    {"targets": "/Users/xmacbookm5/Projects/soma/fnords-runs/compare-qwen3-1.7b/stages/teacher_dump/targets", "mode": "layerwise", "fingerprint": "b1d4f7783cfaeef4", "top_k": 256, "dtype": "float16", "batches": {"valid": 8, "test": 16, "train": 128}, "teacher": "Qwen/Qwen3-1.7B"}
  gate_base                done
    {"metrics": {"ppl": 13.422772407531738, "tokens": 15995, "kl": 0.0, "top1_agreement": 1.0, "bits_per_weight": 16.0, "eval_split": "test", "weights_mb": 0.0}, "passed": true, "failures": [], "adapter": null}
  u4                       done
    {"bits_per_weight": 4.5008, "layers_by_bits": {"4": 197}, "requantized_layers": 0, "model": "/Users/xmacbookm5/Projects/soma/fnords-runs/compare-qwen3-1.7b/stages/u4/model"}
  gate_u4                  done
    {"metrics": {"ppl": 14.19252872467041, "tokens": 15995, "kl": 0.1621265008919833, "top1_agreement": 0.823319787433573, "bits_per_weight": 4.5008, "eval_split": "test", "weights_mb": 968.1, "ppl_ratio": 1.0573470437975057}, "passed": true, "failures": [], "adapter": null}
  u4_dwq                   done
    {"kl_before": 0.17011304728057253, "kl_after": 0.09820353675016275, "improved": true, "model": "/Users/xmacbookm5/Projects/soma/fnords-runs/compare-qwen3-1.7b/stages/u4_dwq/model", "train_loss_first": 0.1312955915927887, "train_loss_last": 0.04330623522400856}
  gate_u4_dwq              done
    {"metrics": {"ppl": 13.625860214233398, "tokens": 15995, "kl": 0.10577887385738906, "top1_agreement": 0.8659581119099719, "bits_per_weight": 4.5008, "eval_split": "test", "weights_mb": 968.1, "ppl_ratio": 1.0151300938834145}, "passed": true, "failures": [], "adapter": null}
  u4_lora                  done
    {"targets": 197, "trainable_params": 9948160, "kl_before": 0.09820353675016275, "kl_after": 0.07605679427205823, "improved": true, "adapter": "/Users/xmacbookm5/Projects/soma/fnords-runs/compare-qwen3-1.7b/stages/u4_lora/adapter"}
  gate_u4_lora             done
    {"metrics": {"ppl": 13.482525825500488, "tokens": 15995, "kl": 0.08869692115867164, "top1_agreement": 0.87527352297593, "bits_per_weight": 4.6858, "eval_split": "test", "weights_mb": 1007.9, "ppl_ratio": 1.0044516450219496}, "passed": true, "failures": [], "adapter": "/Users/xmacbookm5/Projects/soma/fnords-runs/compare-qwen3-1.7b/stages/u4_lora/adapter"}
  plan_45                  done
    {"plan": "/Users/xmacbookm5/Projects/soma/fnords-runs/compare-qwen3-1.7b/stages/plan_45/bit_plan.json", "layers": 197, "high_bit_layers": 126, "low_bit_layers": 71, "planned_bpw": 4.5, "batches": 8}
  p45                      done
    {"bits_per_weight": 4.5004, "layers_by_bits": {"3": 71, "5": 126}, "requantized_layers": 0, "model": "/Users/xmacbookm5/Projects/soma/fnords-runs/compare-qwen3-1.7b/stages/p45/model"}
  p45_dwq                  done
    {"kl_before": 0.26068878024368913, "kl_after": 0.1474431842367036, "improved": true, "model": "/Users/xmacbookm5/Projects/soma/fnords-runs/compare-qwen3-1.7b/stages/p45_dwq/model", "train_loss_first": 0.17430232465267181, "train_loss_last": 0.06692250072956085}
  gate_p45_dwq             done
    {"metrics": {"ppl": 14.172513961791992, "tokens": 15995, "kl": 0.15256537729294906, "top1_agreement": 0.8423257267896218, "bits_per_weight": 4.5004, "eval_split": "test", "weights_mb": 968.0, "ppl_ratio": 1.055855938810343}, "passed": true, "failures": [], "adapter": null}
  plan_40                  done
    {"plan": "/Users/xmacbookm5/Projects/soma/fnords-runs/compare-qwen3-1.7b/stages/plan_40/bit_plan.json", "layers": 197, "high_bit_layers": 126, "low_bit_layers": 71, "planned_bpw": 4.0, "batches": 8}
  p40                      done
    {"bits_per_weight": 4.0006, "layers_by_bits": {"3": 71, "4": 126}, "requantized_layers": 0, "model": "/Users/xmacbookm5/Projects/soma/fnords-runs/compare-qwen3-1.7b/stages/p40/model"}
  p40_dwq                  done
    {"kl_before": 0.32680122183184096, "kl_after": 0.1993170595362119, "improved": true, "model": "/Users/xmacbookm5/Projects/soma/fnords-runs/compare-qwen3-1.7b/stages/p40_dwq/model", "train_loss_first": 0.2512429654598236, "train_loss_last": 0.08926189690828323}
  gate_p40_dwq             done
    {"metrics": {"ppl": 14.919426918029785, "tokens": 15995, "kl": 0.2177586606458859, "top1_agreement": 0.8100031259768677, "bits_per_weight": 4.0006, "eval_split": "test", "weights_mb": 860.5, "ppl_ratio": 1.1115011463398015}, "passed": true, "failures": [], "adapter": null}
  p40_lora                 done
    {"targets": 71, "trainable_params": 4525056, "kl_before": 0.1993170595362119, "kl_after": 0.15508045103370294, "improved": true, "adapter": "/Users/xmacbookm5/Projects/soma/fnords-runs/compare-qwen3-1.7b/stages/p40_lora/adapter"}
  gate_p40_lora            done
    {"metrics": {"ppl": 14.260270118713379, "tokens": 15995, "kl": 0.17727241528037938, "top1_agreement": 0.8319474835886215, "bits_per_weight": 4.0848, "eval_split": "test", "weights_mb": 878.6, "ppl_ratio": 1.0623937950934568}, "passed": true, "failures": [], "adapter": "/Users/xmacbookm5/Projects/soma/fnords-runs/compare-qwen3-1.7b/stages/p40_lora/adapter"}
  u3g32                    done
    {"bits_per_weight": 4.0009, "layers_by_bits": {"3": 197}, "requantized_layers": 0, "model": "/Users/xmacbookm5/Projects/soma/fnords-runs/compare-qwen3-1.7b/stages/u3g32/model"}
  u3g32_dwq                done
    {"kl_before": 0.5052165748463671, "kl_after": 0.33714641428062275, "improved": true, "model": "/Users/xmacbookm5/Projects/soma/fnords-runs/compare-qwen3-1.7b/stages/u3g32_dwq/model", "train_loss_first": 0.3417775332927704, "train_loss_last": 0.13948681950569153}
  gate_u3g32_dwq           done
    {"metrics": {"ppl": 16.314260482788086, "tokens": 15995, "kl": 0.3555924119558808, "top1_agreement": 0.761925601750547, "bits_per_weight": 4.0009, "eval_split": "test", "weights_mb": 860.6, "ppl_ratio": 1.2154166060085982}, "passed": true, "failures": [], "adapter": null}
```
