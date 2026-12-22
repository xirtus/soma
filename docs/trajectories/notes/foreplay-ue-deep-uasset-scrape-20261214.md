# foreplay-ue-deep-uasset-scrape-20261214

- **Timestamp:** `2026-12-14T12:18:00Z`
- **Teacher:** `google/gemini-frontier` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `binary-reverse-engineering`
- **Verifier:** `PASS` via `py_compile_and_json_size_validation` (repaired=False)

## Task
Build zero-dependency UE4/UE5 binary .uasset + Config INI + C++ scraper (scripts/ue_deep_uasset_scrape.py) and archive all 6 static UE projects under docs/ports/ within <=5 MB each.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Probed FPackageFileSummary across legacy_ver -7, -8, -9 (UE5.0 through UE5.8) in all 6 UE projects. Discovered legacy=-9 inserts a 20-byte SavedHash before TotalHeaderSize and CustomVersionContainer, ue5>=1008 adds SoftObjectPathsCount/Offset before LocalizationId, and FObjectImport stride is 36B (UE4) vs 40B (UE5) while FObjectExport stride is 104B/108B/112B.
**Action:**
```
Probed binary headers, NameMap, ImportMap, ExportMap, and DataTable/Struct/Enum body strings on real .uasset samples.
```
**Observation:**
```
Parsed 2,000 header-only .uasset files in 0.58s with 0 errors; identified UserDefinedEnum display names and UserDefinedStruct default values inside export body ASCII/UTF-16 strings.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Built scripts/ue_deep_uasset_scrape.py with balanced-paren C++ UCLASS/USTRUCT/UENUM/UPROPERTY/UFUNCTION parser (covering Plugins/**/Source/), recursive Config/**/*.ini archiver, header-only .uasset NameMap/ImportMap/ExportMap parser, and adaptive <=4.85 MB serializer. First 6-project run produced 0 parse errors across 33,545 .uassets, but revealed 2 gaps: ControlRigBlueprint RigVM pin paths (e.g., RerouteNode_28.Value.0.Name) inflated gameplay_tags to 16k+ false positives, and 3 archives exceeded 5 MB (up to 8.69 MB).
**Action:**
```
Ran initial 6-project scrape and inspected per-class/per-field byte sizes and tag samples.
```
**Observation:**
```
HyperGameDevSuiteCoreGDSC was 8.69 MB with 16,350 tags; Voyager 5.79 MB; ModernRPG 6.65 MB.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Added RigVM/Niagara pin-path exclusions and strict GameplayTag root/context validation, expanded UE Blueprint/UMG/RigVM boilerplate skip list, filtered random binary punctuation from export body strings, and fixed serialize_bounded progressive compaction on non-core assets.
**Action:**
```
Updated scripts/ue_deep_uasset_scrape.py and re-ran across all 6 UE projects.
```
**Observation:**
```
All 6 archives completed in 11s with 0 parse errors: Hyper 4.58 MB (2,259 real tags, 70 INIs, 286 C++ classes, 302 C++ structs), Moore 3.64 MB, Voyager 4.43 MB (24 tags), ModernRPG 4.57 MB, Survival 0.36 MB, ProceduralCaves 0.08 MB.
```
