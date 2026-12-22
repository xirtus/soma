# A100 run inventory

One row per closed job. Full worker wall includes loading, failed attempts and CPU-only work on a GPU worker. Inherited timing can be partial. These are neither utilization integrals nor billed hours. Missing revisions are unknown. Cached snapshots are circumstantial. Sampling may miss peaks. Supplemental files are hashed at inventory time. Outputs have independent receipt digests.

[Decisions](BOARD.md) · [CSV](runs.csv) · [Hashes and receipts](runs.json) · [Mesh evaluation](../../../a100-forge/mesh_bench/REPORT.md)

| Worker | Closed | Complete | Worker seconds | Inherited seconds | Untimed | Decisions |
|---|---:|---:|---:|---:|---:|---:|
| NVIDIA A100-SXM4-40GB | 121 | 118 | 31276.21 | 795.20 | 0 | 127 |
| NVIDIA A100-SXM4-80GB | 40 | 38 | 8561.07 | 527.91 | 0 | 44 |

Results appear in reverse completion order. The two inherited jobs have no wall clock timestamps. A dash marks missing telemetry or a zero sample count. Validation outcomes and qualifications are in the decisions log.

| Job | GPU | Seconds | Sampled max MiB | Result | Scoring |
|---|---|---:|---:|---|---|
| [064s-qwen4-trace-fresh14-40g-resume](064s-qwen4-trace-fresh14-40g-resume/result.json) | 40GB | 2049.88 | — | QWEN4-35B-A3B-TRACE-FRESH-40S KILL | — |
| [062-mb181-best-of-k14](062-mb181-best-of-k14/result.json) | 40GB | 614.63 | 29574 | MB181-BEST-OF-K REPAIR | [1](../../../a100-forge/best_of_k/062-mb181-best-of-k14.json) |
| [061-mb181-trace-fresh14](061-mb181-trace-fresh14/result.json) | 40GB | 139.93 | 29652 | MB181-TRACE-FRESH KEEP | [1](../../../a100-forge/trace_fresh/061-mb181-trace-fresh14.json) |
| [060-mb181-trace-flag14](060-mb181-trace-flag14/result.json) | 40GB | 138.91 | 29574 | MB181-TRACE-FLAG KEEP | [1](../../../a100-forge/trace_flag/060-mb181-trace-flag14.json) |
| [059-mesh-crop-width](059-mesh-crop-width/result.json) | 40GB | 361.33 | 31116 | MESH-CROP-WIDTH REPAIR | [1](../../../a100-forge/mesh_bench/crop_width/059-mesh-crop-width.json) |
| [058-mb181-state-trace14](058-mb181-state-trace14/result.json) | 40GB | 91.22 | 29446 | MB181-STATE-TRACE KILL | [1](../../../a100-forge/state_trace/058-mb181-state-trace14.json) [2](../../../a100-forge/state_trace/public-keep-audit.json) |
| [057-mesh-crop-pressure](057-mesh-crop-pressure/result.json) | 40GB | 371.28 | 32164 | MESH-CROP-PRESSURE REPAIR | [1](../../../a100-forge/mesh_bench/crop_pressure/057-mesh-crop-pressure.json) |
| [056-mesh-crop-observer](056-mesh-crop-observer/result.json) | 40GB | 281.35 | 29714 | MESH-CROP-OBSERVER KEEP | [1](../../../a100-forge/mesh_bench/crop_observer/056-mesh-crop-observer.json) |
| [054-mesh-crop-bridge](054-mesh-crop-bridge/result.json) | 40GB | 287.89 | 29790 | MESH-CROP-BRIDGE KILL | [1](../../../a100-forge/dispatch_bridge/slope.json) [2](../../../a100-forge/mesh_bench/crop_bridge/054-mesh-crop-bridge.json) |
| [053-mesh-crop-status](053-mesh-crop-status/result.json) | 40GB | 199.83 | 29030 | MESH-CROP-BOUNDED-STATUS KILL, MESH-CROP-PUBLIC-CLEAN-BYPASS KEEP | [1](../../../a100-forge/mesh_bench/crop_status/053-mesh-crop-status.json) |
| [052-mesh-crop-selective](052-mesh-crop-selective/result.json) | 40GB | 429.55 | 32374 | MESH-CROP-SELECTIVE-B4 KEEP | [1](../../../a100-forge/mesh_bench/crop_selective/052-mesh-crop-selective.json) |
| [051-mesh-crop-evidence](051-mesh-crop-evidence/result.json) | 40GB | 577.33 | 29798 | MESH-CROP-INCIDENCE-ONLY KILL, MESH-CROP-FACTORIAL KEEP | [1](../../../a100-forge/mesh_bench/crop_evidence/051-mesh-crop-evidence.json) [2](../../../a100-forge/mesh_bench/crop_evidence/public-status-051.json) |
| [050-mesh-crop-queue](050-mesh-crop-queue/result.json) | 40GB | 487.81 | 32458 | MESH-CROP-TIMED-QUEUE KEEP | [1](../../../a100-forge/mesh_bench/crop_queue/050-mesh-crop-queue.json) |
| [049-mesh-crop-numeric](049-mesh-crop-numeric/result.json) | 40GB | 367.31 | 30118 | MESH-CROP-NUMERIC-COUNTERS KILL, MESH-CROP-RETRY-TRANSFER KEEP | [1](../../../a100-forge/mesh_bench/crop_numeric/049-mesh-crop-numeric.json) |
| [048-mesh-crop-hash-cross](048-mesh-crop-hash-cross/result.json) | 40GB | 397.59 | 31706 | MESH-CROP-CHECKPOINT KEEP | [1](../../../a100-forge/mesh_bench/crop_hash_cross/048-mesh-crop-hash-cross.json) |
| [047-mesh-crop-retry](047-mesh-crop-retry/result.json) | 40GB | 298.87 | 31572 | MESH-CROP-STRUCTURAL-FILTER KEEP, MESH-CROP-RETRY-FULL KEEP, MESH-CROP-RETRY-COST REPAIR | [1](../../../a100-forge/mesh_bench/crop_retry/047-mesh-crop-retry.json) [2](../../../a100-forge/mesh_bench/crop_retry/diagnostic-cost-047.json) [3](../../../a100-forge/mesh_bench/crop_retry/failure-audit-047.json) |
| [046-mesh-crop-hash](046-mesh-crop-hash/result.json) | 40GB | 198.11 | 30972 | MESH KEEP | [1](../../../a100-forge/mesh_bench/crop_hash/046-mesh-crop-hash.json) |
| [045-mesh-crop-dual](045-mesh-crop-dual/result.json) | 40GB | 342.68 | 32386 | MESH-CROP-GRAPH14 KEEP | [1](../../../a100-forge/mesh_bench/crop_dual/045-mesh-crop-dual.json) |
| [044b-mb181-sha14](044b-mb181-sha14/result.json) | 40GB | 460.22 | — | MB181-CHECKPOINT KEEP | [1](044b-mb181-sha14/scored.json) |
| [044-mb181-sha14](044-mb181-sha14/receipt.json) | 40GB | 0.34 | — | MB181-CHECKPOINT REPAIR | — |
| [043-mesh-crop-b1](043-mesh-crop-b1/result.json) | 40GB | 391.40 | 29760 | MESH-CROP-GRAPH14 KEEP | [1](../../../a100-forge/mesh_bench/crop_b1/043-mesh-crop-b1.json) |
| [042-mesh-crop-serial](042-mesh-crop-serial/result.json) | 40GB | 448.95 | 32340 | MESH-CROP-GRAPH14 KEEP | [1](../../../a100-forge/mesh_bench/crop_serial/042-mesh-crop-serial.json) |
| [041-mb181-b1-graph14](041-mb181-b1-graph14/result.json) | 40GB | 547.77 | 29366 | MB181 KEEP | [1](../../../a100-forge/dispatch_single/041-mb181-b1-graph14.json) |
| [040-mesh-crop-graph](040-mesh-crop-graph/result.json) | 40GB | 100.82 | 448 | MESH-CROP-GRAPH14 REPAIR | — |
| [039-mb058-r012](039-mb058-r012/result.json) | 40GB | 124.36 | 29400 | MB058 KILL | [1](039-mb058-r012/scored.json) |
| [038-mb181-b8-graph14](038-mb181-b8-graph14/result.json) | 40GB | 527.21 | 30344 | MB181 KEEP | [1](../../../a100-forge/dispatch_graph/038-mb181-b8-graph14.json) |
| [037-mb058-r011](037-mb058-r011/result.json) | 40GB | 132.39 | 29628 | MB058 KEEP | [1](037-mb058-r011/scored.json) |
| [036-mb058-r010](036-mb058-r010/result.json) | 40GB | 169.24 | 30802 | MB058 KEEP | [1](036-mb058-r010/scored.json) |
| [035-mb181-static-width14](035-mb181-static-width14/result.json) | 40GB | 534.68 | 31548 | MB181 REPAIR | [1](../../../a100-forge/dispatch_width/035-mb181-static-width14.json) |
| [034-mb058-r009](034-mb058-r009/result.json) | 40GB | 130.83 | 29628 | MB058 KILL | [1](034-mb058-r009/scored.json) |
| [033b-transfer-14b-whole-40g](033b-transfer-14b-whole-40g/result.json) | 40GB | 98.57 | 40436 | MESH-016-14B40-whole-reverse KEEP | [1](../../../a100-forge/mesh_bench/replication/reports/033b-transfer-14b-whole-40g.json) [2](../../../a100-forge/mesh_bench/replication/reports/paired-14B-40g-reversed.json) |
| [033a-transfer-14b-crop-40g](033a-transfer-14b-crop-40g/result.json) | 40GB | 113.03 | 40436 | MESH-016-14B40-crop-reverse KEEP | [1](../../../a100-forge/mesh_bench/replication/reports/033a-transfer-14b-crop-40g.json) [2](../../../a100-forge/mesh_bench/replication/reports/paired-14B-40g-reversed.json) |
| [032-mb058-r008](032-mb058-r008/result.json) | 40GB | 130.74 | 29462 | MB058 REPAIR | [1](032-mb058-r008/scored.json) |
| [031-mb181-public-witness14](031-mb181-public-witness14/result.json) | 40GB | 289.87 | 30794 | MB181 REPAIR | [1](../../../a100-forge/public_witness/031-mb181-public-witness14.json) |
| [030-mb177-r008](030-mb177-r008/result.json) | 40GB | 209.76 | 29542 | MB177 KILL | [1](030-mb177-r008/scored.json) |
| [028b-mb181-fresh-infill14](028b-mb181-fresh-infill14/result.json) | 40GB | 219.24 | 30470 | MB181 KILL | [1](../../../a100-forge/fresh_infill/028b-mb181-fresh-infill14.json) |
| [029-mesh-luma-cascade-cost](029-mesh-luma-cascade-cost/result.json) | 40GB | 12.63 | — | MESH-LUMA-CASCADE KEEP | [1](029-mesh-luma-cascade-cost/scored.json) |
| [028-mb181-fresh-infill14](028-mb181-fresh-infill14/receipt.json) | 40GB | 17.07 | — | MB181 REPAIR | — |
| [027-mesh-luma-cost](027-mesh-luma-cost/result.json) | 40GB | 10.61 | — | MESH-023-luma-linear KEEP | [1](027-mesh-luma-cost/scored.json) |
| [026-mb060-r009-curve](026-mb060-r009-curve/result.json) | 40GB | 199.59 | 15214 | MB-060_r009 REPAIR | [1](026-mb060-r009-curve/scored.json) |
| [025-mesh-ray-cost](025-mesh-ray-cost/result.json) | 40GB | 17.50 | 600 | MESH-022-ray-cost KEEP | [1](025-mesh-ray-cost/scored.json) |
| [024-mb060-r008-balance](024-mb060-r008-balance/result.json) | 40GB | 119.17 | 15768 | MB-060_r008 REPAIR | [1](024-mb060-r008-balance/scored.json) |
| [023-mb181-infill14](023-mb181-infill14/result.json) | 40GB | 177.43 | 36092 | MB-181_infill14 REPAIR | [1](../../../a100-forge/body_infill/023-mb181-infill14.json) |
| [022-mb181-budget14](022-mb181-budget14/result.json) | 40GB | 489.43 | 35866 | MB-181_budget14 KILL | [1](../../../a100-forge/decode_budget/022-mb181-budget14.json) |
| [021-mb060-r007-crossfit](021-mb060-r007-crossfit/result.json) | 40GB | 72.48 | 7812 | MB-060_r007 REPAIR | [1](021-mb060-r007-crossfit/scored.json) |
| [020-mb181-retry14](020-mb181-retry14/result.json) | 40GB | 967.97 | 39320 | MB-181_retry14 KILL | [1](../../../a100-forge/coding_repair/reports/020-mb181-retry14.json) |
| [019b2-transfer-14b-crop-40g](019b2-transfer-14b-crop-40g/result.json) | 40GB | 112.49 | 40436 | MESH-016-14B40-crop KEEP | [1](../../../a100-forge/mesh_bench/replication/reports/019b2-transfer-14b-crop-40g.json) [2](../../../a100-forge/mesh_bench/replication/reports/paired-14B-40g-reversed.json) [3](../../../a100-forge/mesh_bench/replication/reports/paired-14B-40g.json) |
| [019b1-transfer-14b-whole-40g](019b1-transfer-14b-whole-40g/result.json) | 40GB | 98.80 | 40436 | MESH-016-14B40-whole KEEP | [1](../../../a100-forge/mesh_bench/replication/reports/019b1-transfer-14b-whole-40g.json) [2](../../../a100-forge/mesh_bench/replication/reports/paired-14B-40g-reversed.json) [3](../../../a100-forge/mesh_bench/replication/reports/paired-14B-40g.json) |
| [012-coding-adapt-14b](012-coding-adapt-14b/result.json) | 40GB | 3423.30 | 36924 | MESH-011-rust14 REPAIR | [1](../../../a100-forge/mesh_bench/extended14/reports/012-coding-adapt-14b.json) |
| [019-mb060-r006-40g](019-mb060-r006-40g/result.json) | 40GB | 402.44 | 32830 | MB-060_r006 KILL | [1](019-mb060-r006-40g/scored.json) |
| [018-mb107-r004](018-mb107-r004/result.json) | 40GB | 232.55 | 7870 | MB-107_r004 KILL | [1](018-mb107-r004/scored.json) |
| [017-mb019-r005-40g](017-mb019-r005-40g/result.json) | 40GB | 855.35 | 30978 | MB-019_r005 KILL | [1](017-mb019-r005-40g/scored.json) |
| [016-mb181-function3](016-mb181-function3/result.json) | 40GB | 219.27 | 13016 | MB-181_r003-function REPAIR | [1](../../../a100-forge/function_edit/reports/016-mb181-function3.json) |
| [015d-mb172-r004](015d-mb172-r004/result.json) | 40GB | 509.50 | 7272 | MB-172_r004 KILL | [1](015d-mb172-r004/scored.json) |
| [015c-mb072-r008](015c-mb072-r008/result.json) | 40GB | 225.33 | 8670 | MB-072_r008 KEEP | [1](015c-mb072-r008/scored.json) |
| [015aa-mirror-rank-serve](015aa-mirror-rank-serve/result.json) | 40GB | 4.91 | — | MESH-021-rank-serve REPAIR | [1](015aa-mirror-rank-serve/scored.json) |
| [015b-mb107-r003](015b-mb107-r003/result.json) | 40GB | 326.87 | 7380 | MB-107_r003 KILL | — |
| [015a-mirror-rank-train](015a-mirror-rank-train/result.json) | 40GB | 4.91 | — | MESH-021-rank-fit KEEP | — |
| [015-mb181-edits3](015-mb181-edits3/result.json) | 40GB | 868.84 | 10810 | MB-181_r002-lines KILL | [1](../../../a100-forge/edit_format/reports/015-mb181-edits3.json) |
| [014b-mb120-r004](014b-mb120-r004/result.json) | 40GB | 266.40 | 12156 | MB-120_r004 REPAIR | [1](014b-mb120-r004/scored.json) |
| [014a-mb072-r007](014a-mb072-r007/result.json) | 40GB | 185.72 | 11804 | MB-072_r007 REPAIR | [1](014a-mb072-r007/scored.json) |
| [014-mb172-r003](014-mb172-r003/result.json) | 40GB | 133.16 | 7304 | MB-172_r003 KEEP | [1](014-mb172-r003/scored.json) |
| [012gb-mirror-serve-15](012gb-mirror-serve-15/result.json) | 40GB | 64.65 | 6610 | MESH-020-serve15 KILL | [1](012gb-mirror-serve-15/scored.json) |
| [013a-mb068-r006](013a-mb068-r006/result.json) | 40GB | 469.64 | 7534 | MB-068_r006 KILL | [1](013a-mb068-r006/scored.json) |
| [013-mb177-r007-3b](013-mb177-r007-3b/result.json) | 40GB | 24.09 | 6644 | MB-177_r007-3b KILL | — |
| [012ga-mirror-train-15](012ga-mirror-train-15/result.json) | 40GB | 146.81 | 8848 | MESH-020-fit15 KEEP | — |
| [012g-mb060-r006](012g-mb060-r006/receipt.json) | 40GB | 3.60 | — | MB-060_r006_cache REPAIR | — |
| [012f-mb118-r002](012f-mb118-r002/result.json) | 40GB | 64.53 | 6502 | MB-118_r002 KILL | — |
| [011-mb179-r004](011-mb179-r004/result.json) | 80GB | 315.07 | 36948 | MB-179_r004 KILL | — |
| [012e-mb113-r002](012e-mb113-r002/result.json) | 40GB | 269.74 | 7264 | MB-113_r002 KILL | — |
| [012d-mb180-r001](012d-mb180-r001/result.json) | 40GB | 111.17 | 6644 | MB-180_r001 KILL | [1](012d-mb180-r001/scored.json) |
| [010-mb177-r007-14b](010-mb177-r007-14b/result.json) | 80GB | 65.82 | 31244 | MB-177_r007-14b KILL | — |
| [009u-concave-14b](009u-concave-14b/result.json) | 80GB | 137.53 | 41208 | MESH-015-concave14 KILL | [1](../../../a100-forge/mesh_bench/concave_holdout/reports/009u-concave-14b.json) |
| [012c-mb107-r002](012c-mb107-r002/result.json) | 40GB | 362.56 | 7888 | MB-107_r002 KEEP | [1](012c-mb107-r002/scored.json) |
| [009s-shell-14b](009s-shell-14b/result.json) | 80GB | 215.98 | 44928 | MESH-014-shell14 KILL | [1](../../../a100-forge/mesh_bench/reports/secondary/009s-shell-14b.json) [2](../../../a100-forge/mesh_bench/shell_holdout/reports/009s-shell-14b.json) |
| [009eb2-transfer-14b-whole](009eb2-transfer-14b-whole/result.json) | 80GB | 97.32 | 40436 | MESH-016-14B-whole KEEP | [1](../../../a100-forge/mesh_bench/replication/reports/009eb2-transfer-14b-whole.json) [2](../../../a100-forge/mesh_bench/replication/reports/paired-14B.json) |
| [012a2-mirror-serve-05](012a2-mirror-serve-05/result.json) | 40GB | 35.44 | 2816 | MESH-020-serve05 REPAIR | [1](012a2-mirror-serve-05/scored.json) |
| [012b-mb058-r007](012b-mb058-r007/result.json) | 40GB | 149.71 | 7546 | MB-058_r007 KILL | — |
| [009eb1-transfer-14b-crop](009eb1-transfer-14b-crop/result.json) | 80GB | 110.80 | 40436 | MESH-016-14B-crop KEEP | [1](../../../a100-forge/mesh_bench/replication/reports/009eb1-transfer-14b-crop.json) [2](../../../a100-forge/mesh_bench/replication/reports/paired-14B.json) |
| [012a1-mirror-train-05](012a1-mirror-train-05/result.json) | 40GB | 110.88 | 4556 | MESH-020-fit05 KEEP | — |
| [009ea-components-14b](009ea-components-14b/result.json) | 80GB | 269.54 | 39024 | MESH-012-crop14 KEEP | [1](../../../a100-forge/mesh_bench/components/reports/009ea-components-14b.json) |
| [012-mb057-r004](012-mb057-r004/result.json) | 40GB | 243.82 | 7386 | MB-057_r004 KILL, MB-057_r004_select KEEP | [1](012-mb057-r004/scored.json) |
| [009db-mb019-r004](009db-mb019-r004/result.json) | 80GB | 953.63 | 30782 | MB-019_r004 KILL | — |
| [011b-connected-15](011b-connected-15/result.json) | 40GB | 15.59 | — | MESH-019-residual REPAIR | [1](../../../a100-forge/mesh_bench/connected/reports/connected.json) |
| [010c-tiny-serve](010c-tiny-serve/result.json) | 40GB | 85.96 | 8564 | MESH-018-serve05 REPAIR | [1](../../../a100-forge/mesh_bench/tiny/reports/010c-tiny-serve.json) |
| [011a-mb181-retry3](011a-mb181-retry3/result.json) | 40GB | 582.28 | 12420 | MB-181_retry3 KILL | [1](../../../a100-forge/coding_repair/reports/011a-mb181-retry3.json) |
| [011-mb157-r005](011-mb157-r005/result.json) | 40GB | 33.42 | 7194 | MB-157_r005 KILL | — |
| [010b-tiny-train](010b-tiny-train/result.json) | 40GB | 66.40 | 5552 | MESH-018-fit05 KEEP | [1](../../../a100-forge/mesh_bench/tiny/reports/010c-tiny-serve.json) |
| [010a-mb072-r006](010a-mb072-r006/result.json) | 40GB | 169.84 | 10412 | MB-072_r006 KILL | [1](010a-mb072-r006/scored.json) |
| [009e-tool-adapt-14b](009e-tool-adapt-14b/result.json) | 80GB | 330.53 | 72898 | MESH-005-fit14 REPAIR | [1](../../../a100-forge/mesh_bench/extended14/reports/009e-tool-adapt-14b-secondary.json) [2](../../../a100-forge/mesh_bench/extended14/reports/009e-tool-adapt-14b.json) |
| [010-mb068-r005](010-mb068-r005/result.json) | 40GB | 32.77 | 6344 | MB-068_r005 REPAIR | [1](010-mb068-r005/scored.json) |
| [009w2-local-grouped](009w2-local-grouped/result.json) | 40GB | 35.22 | 3944 | MESH-017-group KEEP | [1](../../../a100-forge/mesh_bench/local_groups/reports/local_groups-secondary.json) [2](../../../a100-forge/mesh_bench/local_groups/reports/local_groups.json) |
| [009w1-local-whole](009w1-local-whole/result.json) | 40GB | 32.82 | 3944 | MESH-017-whole KEEP | [1](../../../a100-forge/mesh_bench/local_groups/reports/local_groups-secondary.json) [2](../../../a100-forge/mesh_bench/local_groups/reports/local_groups.json) |
| [009v4-transfer-3b-whole](009v4-transfer-3b-whole/result.json) | 40GB | 46.06 | 9876 | MESH-016-3B-4 KEEP | [1](../../../a100-forge/mesh_bench/replication/reports/009v4-transfer-3b-whole.json) [2](../../../a100-forge/mesh_bench/replication/reports/paired-3B.json) |
| [009v3-transfer-3b-crop](009v3-transfer-3b-crop/result.json) | 40GB | 53.79 | 14526 | MESH-016-3B-3 KEEP | [1](../../../a100-forge/mesh_bench/replication/reports/009v3-transfer-3b-crop.json) [2](../../../a100-forge/mesh_bench/replication/reports/paired-3B.json) |
| [009v2-transfer-3b-crop](009v2-transfer-3b-crop/result.json) | 40GB | 53.95 | 14526 | MESH-016-3B-2 KEEP | [1](../../../a100-forge/mesh_bench/replication/reports/009v2-transfer-3b-crop.json) [2](../../../a100-forge/mesh_bench/replication/reports/paired-3B.json) |
| [009v1-transfer-3b-whole](009v1-transfer-3b-whole/result.json) | 40GB | 46.16 | 9876 | MESH-016-3B-1 KEEP | [1](../../../a100-forge/mesh_bench/replication/reports/009v1-transfer-3b-whole.json) [2](../../../a100-forge/mesh_bench/replication/reports/paired-3B.json) |
| [009da-online-matched](009da-online-matched/result.json) | 80GB | 179.86 | 48938 | MESH-006-online KEEP | [1](../../../a100-forge/mesh_bench/online/009da-online-matched.json) |
| [009u-concave-3b](009u-concave-3b/result.json) | 40GB | 42.06 | 12262 | MESH-015-concave3 KILL | [1](../../../a100-forge/mesh_bench/concave_holdout/reports/009u-concave-3b.json) |
| [009r-locality-serve-15](009r-locality-serve-15/result.json) | 40GB | 85.81 | 25358 | MESH-013-local KEEP | [1](../../../a100-forge/mesh_bench/locality/reports/009r-locality-serve-15.json) |
| [009t-mb120-r003](009t-mb120-r003/result.json) | 40GB | 306.22 | 14838 | MB-120_r003 KILL | [1](009t-mb120-r003/scored.json) |
| [009d-mb019-r004](009d-mb019-r004/receipt.json) | 80GB | 17.60 | — | MB-019_r004_cache REPAIR | — |
| [009c-mb060-r005](009c-mb060-r005/result.json) | 80GB | 376.80 | 32422 | MB-060_r005 KILL | [1](009c-mb060-r005/scored.json) |
| [009s-shell-3b](009s-shell-3b/result.json) | 40GB | 49.61 | 12322 | MESH-014-shell3 KILL | [1](../../../a100-forge/mesh_bench/reports/secondary/009s-shell-3b.json) [2](../../../a100-forge/mesh_bench/shell_holdout/reports/009s-shell-3b.json) |
| [009q-locality-train-15](009q-locality-train-15/result.json) | 40GB | 77.75 | 11030 | MESH-013-train REPAIR | — |
| [009ba-resident-matched](009ba-resident-matched/result.json) | 80GB | 441.77 | 53230 | MESH-006-resident KEEP | [1](../../../a100-forge/mesh_bench/resident/009ba-resident-matched.json) |
| [009ea-components-3b](009ea-components-3b/result.json) | 40GB | 117.16 | 11560 | MESH-012-crop3 KEEP | [1](../../../a100-forge/mesh_bench/components/reports/009ea-components-3b.json) |
| [009p-mb072-r005](009p-mb072-r005/result.json) | 40GB | 205.15 | 10412 | MB-072_r005 REPAIR | [1](009p-mb072-r005/scored.json) |
| [008l-tool-step3](008l-tool-step3/result.json) | 40GB | 11.88 | — | MESH-010-step3 KILL | [1](../../../a100-forge/mesh_bench/iterative/through-step3.json) |
| [008z-mesh-coding-3b](008z-mesh-coding-3b/result.json) | 40GB | 1367.51 | 9640 | MESH-011-rust3 KILL | [1](../../../a100-forge/mesh_bench/reports/coding-3b.json) |
| [009b-patch-14b](009b-patch-14b/result.json) | 80GB | 227.17 | 42150 | MESH-009-patch14 KILL | [1](../../../a100-forge/mesh_bench/patch_holdout/reports/009b-patch-14b.json) [2](../../../a100-forge/mesh_bench/reports/secondary/009b-patch-14b.json) |
| [007za-adapt14-test](007za-adapt14-test/result.json) | 80GB | 112.84 | 48178 | MESH-006-test KEEP | [1](../../../a100-forge/mesh_bench/reports/007za-adapt14-test-secondary.json) [2](../../../a100-forge/mesh_bench/reports/007za-adapt14-test.json) |
| [007z9-adapt14-val](007z9-adapt14-val/result.json) | 80GB | 60.17 | 42066 | MESH-006-val KEEP | [1](../../../a100-forge/mesh_bench/reports/007z9-adapt14-val-secondary.json) [2](../../../a100-forge/mesh_bench/reports/007z9-adapt14-val.json) |
| [007z8-adapt14-retry](007z8-adapt14-retry/result.json) | 80GB | 52.94 | 41962 | MESH-006-cascade REPAIR | [1](../../../a100-forge/mesh_bench/reports/007z8-adapt14-retry-secondary.json) [2](../../../a100-forge/mesh_bench/reports/007z8-adapt14-retry.json) |
| [007z7-adapt14-all](007z7-adapt14-all/result.json) | 80GB | 73.16 | 47884 | MESH-006-large KEEP | [1](../../../a100-forge/mesh_bench/reports/007z7-adapt14-all-secondary.json) [2](../../../a100-forge/mesh_bench/reports/007z7-adapt14-all.json) |
| [009a-tool-stock-14b](009a-tool-stock-14b/result.json) | 80GB | 443.68 | 78522 | MESH-005-stock14 KILL | [1](../../../a100-forge/mesh_bench/tool_holdout/reports/009a-tool-stock-14b-secondary.json) [2](../../../a100-forge/mesh_bench/tool_holdout/reports/009a-tool-stock-14b.json) |
| [007z6-mesh-train-14b](007z6-mesh-train-14b/result.json) | 80GB | 906.59 | 54638 | MESH-006-fit REPAIR | — |
| [008k-tool-step2](008k-tool-step2/result.json) | 40GB | 18.21 | 6484 | MESH-010-step2 REPAIR | [1](../../../a100-forge/mesh_bench/iterative/through-step2.json) |
| [008j-patch-3b](008j-patch-3b/result.json) | 40GB | 203.47 | 13332 | MESH-009-patch3 KILL | [1](../../../a100-forge/mesh_bench/patch_holdout/reports/008j-patch-3b.json) [2](../../../a100-forge/mesh_bench/reports/secondary/008j-patch-3b.json) |
| [008i4-mix-tool](008i4-mix-tool/result.json) | 40GB | 124.63 | 22980 | MESH-008-tool KILL | [1](../../../a100-forge/mesh_bench/mixed/reports/008i4-mix-tool-secondary.json) [2](../../../a100-forge/mesh_bench/mixed/reports/008i4-mix-tool.json) |
| [008i3-mix-test](008i3-mix-test/result.json) | 40GB | 63.78 | 18922 | MESH-008-test KILL | [1](../../../a100-forge/mesh_bench/mixed/reports/008i3-mix-test-secondary.json) [2](../../../a100-forge/mesh_bench/mixed/reports/008i3-mix-test.json) |
| [008i2-mix-val](008i2-mix-val/result.json) | 40GB | 31.20 | 11026 | MESH-008-val REPAIR | [1](../../../a100-forge/mesh_bench/mixed/reports/008i2-mix-val-secondary.json) [2](../../../a100-forge/mesh_bench/mixed/reports/008i2-mix-val.json) |
| [008i-compact-tool](008i-compact-tool/result.json) | 40GB | 205.10 | 33618 | MESH-007-tool KILL | [1](../../../a100-forge/mesh_bench/reports/008i-compact-tool.json) [2](../../../a100-forge/mesh_bench/reports/secondary/008i-compact-tool.json) |
| [009-mb019-r003](009-mb019-r003/result.json) | 80GB | 309.92 | 30784 | MB020_r003 KEEP, MB022_r003 KEEP, MB019_r003 KILL | — |
| [008h2-mixed-train-3b](008h2-mixed-train-3b/result.json) | 40GB | 306.02 | 37424 | MESH-008-train REPAIR | — |
| [007z5-mesh-train-14b](007z5-mesh-train-14b/receipt.json) | 80GB | 2.85 | — | MESH-006-cache REPAIR | — |
| [007y2-ambiguity-adapt](007y2-ambiguity-adapt/result.json) | 80GB | 17.25 | 6488 | MESH-003-adapt3 KILL | [1](../../../a100-forge/mesh_bench/reports/007y2-ambiguity-adapt.json) [2](../../../a100-forge/mesh_bench/reports/secondary/007y2-ambiguity-adapt.json) |
| [007v2-retry-full](007v2-retry-full/result.json) | 80GB | 63.18 | 42524 | MESH-004-cascade KILL | [1](../../../a100-forge/mesh_bench/reports/007v2-retry-full-secondary.json) [2](../../../a100-forge/mesh_bench/reports/007v2-retry-full.json) |
| [008h-compact-val](008h-compact-val/result.json) | 40GB | 46.65 | 8444 | MESH-007-val REPAIR | [1](../../../a100-forge/mesh_bench/reports/008h-compact-val.json) [2](../../../a100-forge/mesh_bench/reports/secondary/008h-compact-val.json) |
| [008-mb060-r004](008-mb060-r004/result.json) | 80GB | 534.08 | 30728 | MB060_r004 REPAIR | [1](008-mb060-r004/scored.json) |
| [008g-tool-adapt-3b](008g-tool-adapt-3b/result.json) | 40GB | 111.11 | 37056 | MESH-005-adapt3 REPAIR | [1](../../../a100-forge/mesh_bench/tool_holdout/reports/008g-tool-adapt-3b-secondary.json) [2](../../../a100-forge/mesh_bench/tool_holdout/reports/008g-tool-adapt-3b.json) |
| [008f-tool-stock-3b](008f-tool-stock-3b/result.json) | 40GB | 175.21 | 37050 | MESH-005-stock3 KILL | [1](../../../a100-forge/mesh_bench/tool_holdout/reports/008f-tool-stock-3b-secondary.json) [2](../../../a100-forge/mesh_bench/tool_holdout/reports/008f-tool-stock-3b.json) |
| [008e-ambiguity-3b](008e-ambiguity-3b/result.json) | 40GB | 30.90 | — | MESH-003-3b KILL | [1](../../../a100-forge/mesh_bench/reports/008e-ambiguity-3b.json) [2](../../../a100-forge/mesh_bench/reports/secondary/008e-ambiguity-3b.json) |
| [008d-mesh-test-3b](008d-mesh-test-3b/result.json) | 40GB | 47.38 | 10942 | MESH-001-test3 KILL | [1](../../../a100-forge/mesh_bench/reports/008d-mesh-test-3b-secondary.json) [2](../../../a100-forge/mesh_bench/reports/008d-mesh-test-3b.json) |
| [008c-mesh-val-3b](008c-mesh-val-3b/result.json) | 40GB | 26.19 | 11020 | MESH-001-val3 KILL | [1](../../../a100-forge/mesh_bench/reports/008c-mesh-val-3b-secondary.json) [2](../../../a100-forge/mesh_bench/reports/008c-mesh-val-3b.json) |
| [008b-polyamour-smoke](008b-polyamour-smoke/result.json) | 40GB | 9.68 | — | MESH-001-Linux KEEP | — |
| [009-mb072-r004](009-mb072-r004/result.json) | 40GB | 1096.13 | 10414 | MB072_r004 KILL | — |
| [007y-mesh-adapt-test](007y-mesh-adapt-test/result.json) | 80GB | 43.05 | 20734 | MESH-002-test REPAIR | [1](../../../a100-forge/mesh_bench/reports/007y-mesh-adapt-test-secondary.json) [2](../../../a100-forge/mesh_bench/reports/007y-mesh-adapt-test.json) |
| [007x-mesh-adapt-val](007x-mesh-adapt-val/result.json) | 80GB | 25.73 | — | MESH-002-val REPAIR | [1](../../../a100-forge/mesh_bench/reports/007x-mesh-adapt-val-secondary.json) [2](../../../a100-forge/mesh_bench/reports/007x-mesh-adapt-val.json) |
| [007v-small-compact](007v-small-compact/result.json) | 80GB | 21.56 | 10008 | MESH-004-first REPAIR | [1](../../../a100-forge/mesh_bench/reports/007v-small-compact-secondary.json) [2](../../../a100-forge/mesh_bench/reports/007v-small-compact.json) |
| [007w5-ambiguity-14b](007w5-ambiguity-14b/result.json) | 80GB | 46.66 | — | MESH-003-14b KILL | [1](../../../a100-forge/mesh_bench/reports/007w5-ambiguity-14b.json) [2](../../../a100-forge/mesh_bench/reports/secondary/007w5-ambiguity-14b.json) |
| [007u-mesh-large-only](007u-mesh-large-only/result.json) | 80GB | 91.29 | 44030 | MESH-004-large KILL | [1](../../../a100-forge/mesh_bench/reports/007u-mesh-large-only-secondary.json) [2](../../../a100-forge/mesh_bench/reports/007u-mesh-large-only.json) |
| [007t-mesh-train-3b](007t-mesh-train-3b/result.json) | 80GB | 281.35 | 48478 | MESH-002-train REPAIR | — |
| [007-mesh-test-14b](007-mesh-test-14b/result.json) | 80GB | 162.01 | 51106 | MESH-001-test-14B KILL | [1](../../../a100-forge/mesh_bench/reports/007-mesh-test-14b-secondary.json) [2](../../../a100-forge/mesh_bench/reports/007-mesh-test-14b.json) |
| [006-mesh-val-14b](006-mesh-val-14b/result.json) | 80GB | 79.68 | 38762 | MESH-001-val-14B REPAIR | [1](../../../a100-forge/mesh_bench/reports/006-mesh-val-14b-secondary.json) [2](../../../a100-forge/mesh_bench/reports/006-mesh-val-14b.json) |
| [005-mb179-r003-s188](005-mb179-r003-s188/result.json) | 80GB | 158.11 | 30384 | MB-179_r003 KEEP | — |
| [004-mb159-r009](004-mb159-r009/result.json) | 80GB | 146.43 | 29560 | MB-159_r009 KILL | — |
| [008-mb172-r002](008-mb172-r002/result.json) | 40GB | 100.07 | 7188 | MB-172_r002 KILL | — |
| [003-mb019-r002](003-mb019-r002/result.json) | 80GB | 180.26 | 30870 | MB-019_r002 REPAIR | — |
| [007-mb178-r004](007-mb178-r004/result.json) | 40GB | 411.16 | 7230 | MB-178_r004 KILL | — |
| [002-mb060-r003](002-mb060-r003/result.json) | 80GB | 93.33 | 30770 | MB-060_r003 REPAIR | — |
| [001b-mb179-r002-pilot](001b-mb179-r002-pilot/result.json) | 80GB | 151.59 | 30600 | MB-179_r002 REPAIR | — |
| [001-mb179-s179](001-mb179-s179/result.json) | 80GB | 763.94 | 29004 | MB-179 REPAIR | — |
| [006-mb178-r003](006-mb178-r003/result.json) | 40GB | 266.16 | 7230 | MB-178_r003 KILL | — |
| [005-mb057-r003-p3](005-mb057-r003-p3/result.json) | 40GB | 62.27 | 7198 | MB-057_r003-p3 KILL | — |
| [004-mb057-r003-p2](004-mb057-r003-p2/result.json) | 40GB | 73.46 | 7200 | MB-057_r003-p2 KILL | — |
| [003-mb177-r006](003-mb177-r006/result.json) | 40GB | 21.96 | — | MB-177_r006 REPAIR | — |
| [002-mb177-r005](002-mb177-r005/result.json) | 40GB | 21.81 | 4328 | MB-177_r005 KILL | — |
| [001-mb068-r004](001-mb068-r004/result.json) | 40GB | 30.97 | 14318 | MB-068_r004 REPAIR | — |
| [000-mb157-r004](000-mb157-r004/result.json) | 40GB | 795.20 | 7204 | MB-157_r004 KILL | — |
| [000-mb019-020-022](000-mb019-020-022/result.json) | 80GB | 527.91 | 28952 | MB-019 KILL, MB-020 REPAIR, MB-022 REPAIR | — |
