# 2026-12-14T02-07-00Z_sexos_tether_app_root_cause_fix

- **Timestamp:** `2026-12-14T02:07:00Z`
- **Teacher:** `google/gemini-3-pro` (`cot_access=summary`, `effort=medium`)
- **Domain:** `sexos-networking-and-launchd`
- **Verifier:** `PASS` via `TTH2 mutual auth handshake on 127.0.0.1:7278 + lsof :7288 + rustc --test startup.rs & app_permissions.rs + cargo check silk-shell --target x86_64-sex.json` (repaired=False)

## Task
Investigate and fix why the SexOS Tether GUI app on Alienware x17 R1 (192.168.1.43) cannot connect to the Mac (192.168.1.236) while tether_host.py on :7177 works.

## Context
Repo: Xaebia/sexos (isolated worktree .worktrees/agent-tether-app); Mac LaunchAgents org.xirtus.fax.tether-stage (:7278) and org.xirtus.fax.native-tether (:7288); x17 boot logs in sexwork/tether/logs/current.log.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Inspect LaunchAgents, listening TCP ports, tether-stage/native-tether stderr logs, and x17 current.log to identify which port the x17 Tether GUI app dials and where the handshake fails.
**Action:**
```
launchctl list; lsof -iTCP -sTCP:LISTEN; read fax-parallel/stderr.log, native/relay.err, sexwork/tether/logs/current.log
```
**Observation:**
```
tether-stage listens on *:7278 and logs repeated 'handshake failed with 192.168.1.43:*: invalid pairing PIN'. native-tether crash-loops on expired chat grant (expiresAt 2026-12-01T15:26:06Z). x17 current.log shows [tether.boot] cfg=ok host=192.168.1.236 port=7278 pin=1.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Compare SHA-256 hashes (without printing secrets) of pairing.pin vs bridge.json and sexwork/bridge/serve.log, and inspect session logs around Dec 8-12 to see how port=7278 got paired with the old PIN.
**Action:**
```
hash-compare pairing.pin vs bridge.json and serve.log; scan Dec 8-12 session-*.log for [tether.boot], event=live, and event=auth_err
```
**Observation:**
```
Dec 8 connected live on :7178 with bridge.json PIN (sha8=41d59ff0). On Dec 12 /connect 192.168.1.236:7278 kept the old PIN while fax-parallel/pairing.pin held a different PIN (sha8=b2dbd78f). Also, after x17 rebooted at 19:58:54, Tether got err=Offline before Wi-Fi and then err=NotAllowed once Wi-Fi came up.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Trace Error::NotAllowed in sexnet/src/web.rs:410 and silk-shell/src/startup.rs to find why boot-autostarted Tether has no network grant.
**Action:**
```
read servers/sexnet/src/web.rs, servers/silk-shell/src/startup.rs, spotlight_glue.rs, shell/programs.rs
```
**Observation:**
```
sexnet checks self.bound[k] == who.task (returning w::DENIED when unbound). current.log shows [shell.startup.run] program=tether and [files.program.bound] target=43 without [net.program.bound]. startup.rs calls program_start_own(packed) (which sets PROGRAM_NETWORK=false) and never sets PROGRAM_NETWORK=true via program_needs_network(name), unlike Spotlight/SilkBar/MetaHub.
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** Fix all three issues: sync fax-parallel/pairing.pin to x17 saved PIN and verify TTH2 mutual auth on :7278; renew x17-fax chat grant via local Fax hub API and restart native-tether on :7288; patch silk-shell/src/startup.rs + tests/app_permissions.rs in an isolated worktree and open PR #1473.
**Action:**
```
update pairing.pin + kickstart tether-stage + TTH2 handshake test; issue grant via 127.0.0.1:7331/api + kickstart native-tether; edit startup.rs & app_permissions.rs; run rustc --test and cargo check --target x86_64-sex.json; push & open PR #1473; remove worktree and /tmp target
```
**Observation:**
```
MUTUAL AUTH OK on 127.0.0.1:7278; native-tether listening on 192.168.1.236:7288 with 0 new relay.err lines; startup.rs tests 4 passed, app_permissions.rs tests 11 passed; silk-shell x86_64-sex.json cargo check succeeded; PR https://github.com/Xaebia/sexos/pull/1473 created and worktree cleaned.
```

## Verifier Notes
Verified all three root causes (Mac PIN mismatch on :7278, expired Fax grant on :7288, and missing +net grant in silk-shell startup.rs -> PR #1473).
