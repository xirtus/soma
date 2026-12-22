# 2026-12-13T19-30-00Z_doumicore_v2_simplification

- **Timestamp:** `2026-12-13T19:30:00Z`
- **Teacher:** `google/gemini-3-pro` (`cot_access=summary`, `effort=medium`)
- **Domain:** `swift-macos-automation`
- **Verifier:** `PASS` via `cd /Users/xmacbookm5/Projects/doumi/Mac && swift test -Xswiftc -warnings-as-errors && swift build -Xswiftc -warnings-as-errors` (repaired=False)

## Task
Refactor DoumiCore and CLI.swift for Doumi 2.0: cut total LOC from 3,710 to <=2,000 while preserving 100% public API/YAML/test compatibility, unify Engine helpers, add RuleMatchPreview + Engine.previewFile/previewFileAcrossWatchers/runSingleFile, add QuickRuleParser natural-language DSL, and add doumi add/test CLI commands under Swift 6 strict concurrency (-warnings-as-errors).

## Context
Repo: /Users/xmacbookm5/Projects/doumi/Mac (Swift 6.0, macOS 14+, ExistentialAny, InternalImportsByDefault, MemberImportVisibility, InferIsolatedConformances, NonisolatedNonsendingByDefault)

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Audit all 6 existing source files, Package.swift, DoumiCoreTests, and DoumiApp usages of DoumiCore to ensure every public type, YAML CodingKey, preset ID, and concurrency annotation is preserved before refactoring.
**Action:**
```
read_file(Package.swift, Config.swift, Template.swift, Watcher.swift, Engine.swift, Presets.swift, CLI.swift, DoumiCoreTests.swift) && wc -l
```
**Observation:**
```
Baseline total is 3,710 LOC (Config 492, Engine 1,140, Presets 1,334, Template 155, Watcher 192, CLI 392, main 5). All 39 presets and 6 packs identified.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Rewrite Config.swift (removing redundant Encodable boilerplate since Swift synthesizes encodeIfPresent for optionals), Template.swift, Watcher.swift, Presets.swift (internal fluent DSL with Condition/Action factories + auto-derived destinationPreview), Engine.swift (unifying transferFile for move/copy/rename, matchesString, matchesInt, mutateTags, TemplateContext.fileKindCategory reuse, readPlistXattr, parseScaled, plus v2.0 RuleMatchPreview & previewFile/previewFileAcrossWatchers/runSingleFile), new QuickRuleParser.swift, and CLI.swift v2.0.0 with add/test subcommands.
**Action:**
```
write_file(Config.swift, Template.swift, Watcher.swift, Presets.swift, Engine.swift, QuickRuleParser.swift, CLI.swift) && swift test -Xswiftc -warnings-as-errors
```
**Observation:**
```
Built cleanly with 0 warnings and all 10 DoumiCoreTests passed on first compile; initial LOC was 2,350.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Tighten repetitive boilerplate in Config, Presets (auto-deriving destinationPreview from move/rename actions), Engine (unifying rename into transferFile, sharing TemplateContext.fileKindCategory instead of duplicating extSets, unifying archive/unarchive and parseScaled), QuickRuleParser (table-driven name predicates), and CLI to hit every per-file LOC target and <=2,000 total.
**Action:**
```
write_file/edit_file(Config.swift, Presets.swift, Engine.swift, QuickRuleParser.swift, CLI.swift) && swift test -Xswiftc -warnings-as-errors && swift build -Xswiftc -warnings-as-errors && wc -l
```
**Observation:**
```
All 10 tests passed, full build (DoumiCore, doumi, DoumiApp) succeeded with 0 warnings. Final LOC: 1,823 total (-50.9%): Config 255, Engine 593, Presets 337, QuickRuleParser 153, Template 113, Watcher 145, CLI 222, main 5.
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** Smoke-test the compiled doumi 2.0.0 binary end-to-end across all QuickRuleParser examples (move+contains+tag, trash+age, copy+size, sourceURL, rename+in-folder, multi-extension+home-dir auto-prefix), config validation, and doumi test preview across watchers.
**Action:**
```
doumi --version && doumi add (6 rules) && doumi validate && doumi test (3 files)
```
**Observation:**
```
Version 2.0.0; all 6 rules parsed and validated with 0 errors/0 warnings; doumi test accurately matched and predicted expanded destination paths and Finder tags.
```

## Verifier Notes
10/10 DoumiCoreTests passed, full workspace build (DoumiCore, doumi, DoumiApp) clean with -warnings-as-errors, CLI smoke tests passed, LOC reduced from 3,710 to 1,823 (-50.9%).
