# Fnords comparison on Qwen3-0.6B

Commit: 6c20233. mlx 0.32.5 mlx-lm 0.32.2

Run exit code: 0

```
gate            model      adapter  bpw    MB   ppl_ratio  kl      top1   peak_GB
gate_base       base       -        16.00  0    1.000      0.0000  1.000  4.9    
gate_u4         u4         -        4.50   336  1.132      0.2020  0.797  2.8    
gate_u4_dwq     u4_dwq     -        4.50   336  1.052      0.1257  0.839  4.9    
gate_p45        p45        -        4.50   335  1.197      0.2887  0.750  2.8    
gate_p45_dwq    p45_dwq    -        4.50   335  1.085      0.1718  0.812  2.8    
gate_p40_dwq    p40_dwq    -        4.00   298  1.152      0.2523  0.773  4.0    
gate_p40_lora   p40_dwq    yes      4.15   309  1.107      0.2095  0.793  4.0    
gate_u3_dwq     u3_dwq     -        3.50   261  1.597      0.6131  0.655  2.8    
gate_u3g32_dwq  u3g32_dwq  -        4.00   298  1.332      0.4259  0.707  3.0    
gate_p45e_dwq   p45e_dwq   -        4.50   336  1.081      0.1837  0.805  2.8    
gate_p40e_dwq   p40e_dwq   -        4.13   308  1.150      0.2577  0.772  3.0    
gate_p40e_lora  p40e_dwq   yes      4.26   318  1.107      0.2207  0.789  3.0    
gate_u4_lora    u4_dwq     yes      4.84   361  1.031      0.1036  0.850  4.9    
```

## Per-stage results

```
  teacher_dump             done
    {"targets": "/Users/xmacbookm5/Projects/soma/fnords-runs/compare-qwen3-0.6b/stages/teacher_dump/targets", "fingerprint": "5725ed41206d5ed3", "top_k": 256, "dtype": "float16", "batches": {"valid": 8, "test": 16, "train": 128}, "teacher": "Qwen/Qwen3-0.6B"}
  gate_base                done
    {"metrics": {"ppl": 15.571920394897461, "tokens": 15552, "kl": 0.0, "top1_agreement": 1.0, "bits_per_weight": 16.0, "eval_split": "test", "weights_mb": 0.0}, "passed": true, "failures": [], "adapter": null}
  u4                       done
    {"bits_per_weight": 4.5013, "layers_by_bits": {"4": 197}, "requantized_layers": 0, "model": "/Users/xmacbookm5/Projects/soma/fnords-runs/compare-qwen3-0.6b/stages/u4/model"}
  gate_u4                  done
    {"metrics": {"ppl": 17.624113082885742, "tokens": 15552, "kl": 0.20200814827970026, "top1_agreement": 0.7968106995884774, "bits_per_weight": 4.5013, "eval_split": "test", "weights_mb": 335.5, "ppl_ratio": 1.1317880284477138}, "passed": true, "failures": [], "adapter": null}
  u4_dwq                   done
    {"kl_before": 0.21167079819739645, "kl_after": 0.13443308859704864, "improved": true, "model": "/Users/xmacbookm5/Projects/soma/fnords-runs/compare-qwen3-0.6b/stages/u4_dwq/model"}
  gate_u4_dwq              done
    {"metrics": {"ppl": 16.385910034179688, "tokens": 15552, "kl": 0.12574242270041885, "top1_agreement": 0.8389274691358025, "bits_per_weight": 4.5013, "eval_split": "test", "weights_mb": 335.5, "ppl_ratio": 1.0522729129509905}, "passed": true, "failures": [], "adapter": null}
  plan_45                  done
    {"plan": "/Users/xmacbookm5/Projects/soma/fnords-runs/compare-qwen3-0.6b/stages/plan_45/bit_plan.json", "layers": 197, "high_bit_layers": 141, "low_bit_layers": 56, "planned_bpw": 4.499, "batches": 8}
  p45                      done
    {"bits_per_weight": 4.5006, "layers_by_bits": {"3": 56, "5": 141}, "requantized_layers": 0, "model": "/Users/xmacbookm5/Projects/soma/fnords-runs/compare-qwen3-0.6b/stages/p45/model"}
  gate_p45                 done
    {"metrics": {"ppl": 18.63326072692871, "tokens": 15552, "kl": 0.2887398146798091, "top1_agreement": 0.7499356995884774, "bits_per_weight": 4.5006, "eval_split": "test", "weights_mb": 335.4, "ppl_ratio": 1.19659362842841}, "passed": true, "failures": [], "adapter": null}
  p45_dwq                  done
    {"kl_before": 0.30009957896920786, "kl_after": 0.1844419382555456, "improved": true, "model": "/Users/xmacbookm5/Projects/soma/fnords-runs/compare-qwen3-0.6b/stages/p45_dwq/model"}
  gate_p45_dwq             done
    {"metrics": {"ppl": 16.902067184448242, "tokens": 15552, "kl": 0.1717652077537505, "top1_agreement": 0.8115354938271605, "bits_per_weight": 4.5006, "eval_split": "test", "weights_mb": 335.4, "ppl_ratio": 1.0854195729119342}, "passed": true, "failures": [], "adapter": null}
  plan_40                  done
    {"plan": "/Users/xmacbookm5/Projects/soma/fnords-runs/compare-qwen3-0.6b/stages/plan_40/bit_plan.json", "layers": 197, "high_bit_layers": 140, "low_bit_layers": 57, "planned_bpw": 4.0, "batches": 8}
  p40                      done
    {"bits_per_weight": 4.001, "layers_by_bits": {"3": 57, "4": 140}, "requantized_layers": 0, "model": "/Users/xmacbookm5/Projects/soma/fnords-runs/compare-qwen3-0.6b/stages/p40/model"}
  p40_dwq                  done
    {"kl_before": 0.42185867125921883, "kl_after": 0.2717504715931971, "improved": true, "model": "/Users/xmacbookm5/Projects/soma/fnords-runs/compare-qwen3-0.6b/stages/p40_dwq/model"}
  gate_p40_dwq             done
    {"metrics": {"ppl": 17.940231323242188, "tokens": 15552, "kl": 0.2522893373858291, "top1_agreement": 0.7725051440329218, "bits_per_weight": 4.001, "eval_split": "test", "weights_mb": 298.2, "ppl_ratio": 1.1520885586546388}, "passed": true, "failures": [], "adapter": null}
  p40_lora                 done
    {"targets": 57, "trainable_params": 2796544, "kl_before": 0.2717504715931971, "kl_after": 0.22565560213624963, "improved": true, "adapter": "/Users/xmacbookm5/Projects/soma/fnords-runs/compare-qwen3-0.6b/stages/p40_lora/adapter"}
  gate_p40_lora            done
    {"metrics": {"ppl": 17.23997688293457, "tokens": 15552, "kl": 0.2095284304991671, "top1_agreement": 0.7926311728395061, "bits_per_weight": 4.1511, "eval_split": "test", "weights_mb": 309.4, "ppl_ratio": 1.1071195103581246}, "passed": true, "failures": [], "adapter": "/Users/xmacbookm5/Projects/soma/fnords-runs/compare-qwen3-0.6b/stages/p40_lora/adapter"}
  u3                       done
    {"bits_per_weight": 3.5014, "layers_by_bits": {"3": 197}, "requantized_layers": 0, "model": "/Users/xmacbookm5/Projects/soma/fnords-runs/compare-qwen3-0.6b/stages/u3/model"}
  u3_dwq                   done
    {"kl_before": 1.0782301267487162, "kl_after": 0.6346670656788106, "improved": true, "model": "/Users/xmacbookm5/Projects/soma/fnords-runs/compare-qwen3-0.6b/stages/u3_dwq/model"}
  gate_u3_dwq              done
    {"metrics": {"ppl": 24.875709533691406, "tokens": 15552, "kl": 0.6130621070233883, "top1_agreement": 0.6549639917695473, "bits_per_weight": 3.5014, "eval_split": "test", "weights_mb": 261.0, "ppl_ratio": 1.5974721744559246}, "passed": true, "failures": [], "adapter": null}
  u3g32                    done
    {"bits_per_weight": 4.0013, "layers_by_bits": {"3": 197}, "requantized_layers": 0, "model": "/Users/xmacbookm5/Projects/soma/fnords-runs/compare-qwen3-0.6b/stages/u3g32/model"}
  u3g32_dwq                done
    {"kl_before": 0.768111819312686, "kl_after": 0.4625349658624718, "improved": true, "model": "/Users/xmacbookm5/Projects/soma/fnords-runs/compare-qwen3-0.6b/stages/u3g32_dwq/model"}
  gate_u3g32_dwq           done
    {"metrics": {"ppl": 20.74307632446289, "tokens": 15552, "kl": 0.4259461247871933, "top1_agreement": 0.7069187242798354, "bits_per_weight": 4.0013, "eval_split": "test", "weights_mb": 298.2, "ppl_ratio": 1.3320820938218958}, "passed": true, "failures": [], "adapter": null}
  plan_45e                 done
    {"plan": "/Users/xmacbookm5/Projects/soma/fnords-runs/compare-qwen3-0.6b/stages/plan_45e/bit_plan.json", "layers": 196, "high_bit_layers": 113, "low_bit_layers": 83, "planned_bpw": 4.5, "batches": 8}
  p45e                     done
    {"bits_per_weight": 4.5013, "layers_by_bits": {"3": 83, "4": 1, "5": 113}, "requantized_layers": 0, "model": "/Users/xmacbookm5/Projects/soma/fnords-runs/compare-qwen3-0.6b/stages/p45e/model"}
  p45e_dwq                 done
    {"kl_before": 0.30727721034139316, "kl_after": 0.19727764598740638, "improved": true, "model": "/Users/xmacbookm5/Projects/soma/fnords-runs/compare-qwen3-0.6b/stages/p45e_dwq/model"}
  gate_p45e_dwq            done
    {"metrics": {"ppl": 16.832509994506836, "tokens": 15552, "kl": 0.18370417312339501, "top1_agreement": 0.8050411522633745, "bits_per_weight": 4.5013, "eval_split": "test", "weights_mb": 335.5, "ppl_ratio": 1.0809527384960458}, "passed": true, "failures": [], "adapter": null}
  plan_40e                 done
    {"plan": "/Users/xmacbookm5/Projects/soma/fnords-runs/compare-qwen3-0.6b/stages/plan_40e/bit_plan.json", "layers": 196, "high_bit_layers": 109, "low_bit_layers": 87, "planned_bpw": 4.0, "batches": 8}
  p40e                     done
    {"bits_per_weight": 4.1318, "layers_by_bits": {"3": 87, "4": 110}, "requantized_layers": 0, "model": "/Users/xmacbookm5/Projects/soma/fnords-runs/compare-qwen3-0.6b/stages/p40e/model"}
  p40e_dwq                 done
    {"kl_before": 0.4126341623638638, "kl_after": 0.27171641479045044, "improved": true, "model": "/Users/xmacbookm5/Projects/soma/fnords-runs/compare-qwen3-0.6b/stages/p40e_dwq/model"}
  gate_p40e_dwq            done
    {"metrics": {"ppl": 17.902868270874023, "tokens": 15552, "kl": 0.25769907554971827, "top1_agreement": 0.7716692386831275, "bits_per_weight": 4.1318, "eval_split": "test", "weights_mb": 307.9, "ppl_ratio": 1.1496891723605496}, "passed": true, "failures": [], "adapter": null}
  p40e_lora                done
    {"targets": 87, "trainable_params": 2433024, "kl_before": 0.27171641479045044, "kl_after": 0.23237598285445488, "improved": true, "adapter": "/Users/xmacbookm5/Projects/soma/fnords-runs/compare-qwen3-0.6b/stages/p40e_lora/adapter"}
  gate_p40e_lora           done
    {"metrics": {"ppl": 17.233497619628906, "tokens": 15552, "kl": 0.22068475842966465, "top1_agreement": 0.7889660493827161, "bits_per_weight": 4.2625, "eval_split": "test", "weights_mb": 317.7, "ppl_ratio": 1.1067034240218634}, "passed": true, "failures": [], "adapter": "/Users/xmacbookm5/Projects/soma/fnords-runs/compare-qwen3-0.6b/stages/p40e_lora/adapter"}
  u4_lora                  done
    {"targets": 197, "trainable_params": 6269952, "kl_before": 0.13443308859704864, "kl_after": 0.11102210483521083, "improved": true, "adapter": "/Users/xmacbookm5/Projects/soma/fnords-runs/compare-qwen3-0.6b/stages/u4_lora/adapter"}
  gate_u4_lora             done
    {"metrics": {"ppl": 16.05817413330078, "tokens": 15552, "kl": 0.10363055575531696, "top1_agreement": 0.8499871399176955, "bits_per_weight": 4.8379, "eval_split": "test", "weights_mb": 360.6, "ppl_ratio": 1.0312263180180816}, "passed": true, "failures": [], "adapter": "/Users/xmacbookm5/Projects/soma/fnords-runs/compare-qwen3-0.6b/stages/u4_lora/adapter"}
```
