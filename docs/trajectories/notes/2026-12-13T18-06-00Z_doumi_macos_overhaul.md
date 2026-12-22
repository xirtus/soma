# 2026-12-13T18-06-00Z_doumi_macos_overhaul

- **Timestamp:** `2026-12-13T18:06:00Z`
- **Teacher:** `google/gemini-4-neon` (`cot_access=summary`, `effort=high`)
- **Domain:** `swift-macos-automation`
- **Verifier:** `PASS` via `cd Mac && swift test -Xswiftc -warnings-as-errors && ./build-app.sh && codesign --verify --deep --strict Doumi.app` (repaired=True)

## Task
Audit xirtus/doumi Mac app, produce an improvement report, and fan out parallel agents to transform it into a bug-free, zero-dock-icon menu-bar-only macOS file organizer with logical file-tree preset packs, native macOS metadata APIs, undoable moves, and verified tests + signed .app bundle.

## Context
Repo: xirtus/doumi (Mac/ Swift 6.4.2, SwiftUI macOS 14+, SwiftPM with strict concurrency and upcoming features)

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Clone xirtus/doumi into workspace and read all Mac/ Swift sources, Package.swift, and build/install scripts to map bugs and architecture before designing parallel subagent contracts.
**Action:**
```
git clone https://github.com/xirtus/doumi.git . && read_file(Mac/Package.swift, Mac/Sources/DoumiCore/*, Mac/Sources/DoumiApp/*, Mac/Sources/doumi/CLI.swift, Mac/build-app.sh, Mac/install.sh)
```
**Observation:**
```
Found critical bugs: missing LSUIElement (shows in Dock), broken MenuBarContent Open button, non-recursive FSEvents infinite loop, self-move loop, overwrite crash, subprocess pipe deadlock, broken external tag CLI dependency, broken install.sh doumi->doumi-cli symlink, sidebar multi-highlight bug, and missing Rule CRUD.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Write comprehensive improvement report artifact and launch Phase 1 parallel agents on disjoint files: Core Engine Architect (DoumiCore + Package.swift) and Packaging & Build Architect (build-app.sh, install.sh, run.sh, make-dmg.sh, examples, README).
**Action:**
```
write_file(doumi_improvement_report.md) && invoke_subagent(Core Engine Architect) && invoke_subagent(Packaging & Build Architect)
```
**Observation:**
```
DoumiCore compiled with -warnings-as-errors (0 warnings, 0 errors); packaging scripts passed bash -n with LSUIElement=true, ad-hoc codesign, and fixed doumi-cli symlink.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Define exact shared Swift API contracts for PresetLibrary and AppState/ActivityItem so Phase 2 can fan out 3 parallel agents cleanly with zero merge conflicts: Presets & CLI, Menu Bar & Lifecycle, and Rules/Presets/Activity Studio UI.
**Action:**
```
invoke_subagent(Presets & CLI Architect) && invoke_subagent(Menu Bar & Lifecycle Architect) && invoke_subagent(Rules, Presets & Activity Studio Architect)
```
**Observation:**
```
All 3 agents completed: 39 native presets across 6 priority-ordered PresetPacks, doumi presets/init/validate CLI, true zero-dock accessory app lifecycle, full Rule/Folder CRUD, and undoable Activity log. Full swift build -Xswiftc -warnings-as-errors passed with 0 errors and 0 warnings.
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** Write comprehensive DoumiCoreTests covering self-move guard, overwrite/rename conflicts, in-progress download filter, chained move+native tags+undo, native PDFKit contents matching, kind negation, continue_matching, templates, and preset validation/ordering.
**Action:**
```
write_file(Mac/Tests/DoumiCoreTests/DoumiCoreTests.swift) && swift test -Xswiftc -warnings-as-errors
```
**Observation:**
```
Test caught a real macOS Foundation URLResourceValues in-memory caching quirk on tagNamesKey after removeTags: updatedTags still returned cached value until removeAllCachedResourceValues() is called.
```

### Turn 5
**Reasoning Summary (CoT-Proxy):** Clear cached URLResourceValues in Engine.swift (checkTags, addTags, removeTags) and DoumiCoreTests.swift, then re-run swift test.
**Action:**
```
edit_file(Engine.swift, DoumiCoreTests.swift) && swift test -Xswiftc -warnings-as-errors
```
**Observation:**
```
10/10 tests in DoumiCoreTests passed in 0.268s with -warnings-as-errors.
```

### Turn 6
**Reasoning Summary (CoT-Proxy):** Run ./build-app.sh end-to-end to build and sign Doumi.app; caught hardcoded .build/${ARCH}-apple-macosx/release path failing on Swift 6.4 SwiftBuild backend (.build/out/Products/Release). Fix build-app.sh to use swift build --show-bin-path and re-verify bundle, Info.plist LSUIElement, codesign, and bundled CLI.
**Action:**
```
edit_file(Mac/build-app.sh) && ./build-app.sh && plutil -p Doumi.app/Contents/Info.plist && codesign --verify --deep --strict Doumi.app && Doumi.app/Contents/MacOS/doumi-cli presets
```
**Observation:**
```
Doumi.app v0.2.0 built, signed, verified (codesign exit 0, LSUIElement=true, LSMinimumSystemVersion=14.0), and bundled doumi-cli presets/validate passed cleanly.
```

## Verifier Notes
Caught and repaired both URLResourceValues tag cache staleness in Engine.swift and Swift 6.4 --show-bin-path binary staging in build-app.sh; 10/10 tests pass with warnings-as-errors and signed Doumi.app verified.
