# Gortex and adjacent "skill graph" ideas — scout report (2026-12-19)

Read-only scouts: `gortex`, `gortexrel`. Sources include GitHub code/README, issues/advisories, and linked papers. Claims not independently reproduced.

## Verdict

**Gortex is not a SOMA breakthrough.** It is a serious Apache-2.0 Go code-intelligence engine/MCP server, not a learning method: no gradient training, no distillation, no DoRA, no adapter composition. Its "skills" are generated Markdown prompt files. For our self-contained 448-task suite (only 21 final misses), direct applicability is ~zero.

The useful part is *not the repo* but the surrounding **skill-graph / provenance / contract-routing** research cluster.

## Gortex facts

- https://github.com/zzet/gortex — ~9,400 Go files, ~1.0M non-test LOC, ~6,184 test files, ~2,970 stars, 310 open issues (one maintainer dominates).
- Toolchain: tree-sitter parsers (many are shallow), LSP/SCIP optional, persistent SQLite property graph, BM25 + optional embeddings + 21-signal reranker, graph-distance/token-budgeted context packing, MCP/CLI/API.
- Evidence: README's "up to 50x fewer tokens" is from 8 hand-picked queries on its own repo (BENCHMARK.md); 156-case retrieval fixture has lexical R@5 55.1%; SWE-bench results page says "Last run: TBD". No independent controlled outcome benchmark.
- Risks: reported write amplification / 20GB+ SQLite stores, 13 advisories (10 high) warning that hostile repo configs can lead to code execution. Use read-only, no LSP, no repo-local configs, sandbox if ever tried.
- Only conditional use: if SOMA adds repository-level tasks, A/B a Gortex context sidecar against naive file RAG at matched token budget (RepoGraph only shows +2-3 absolute points on SWE-bench Lite with frontier models). For current function-level tasks, do not integrate.

## Adjacent research worth borrowing (links)

- **SkillRC / Routing by Contract** (CIKM'26): task graph x skill graph over input/output contracts, query-only QueryRuleSpec, evidence-gated reranking; 120-query ContractBench. Code: https://github.com/ShouZhengCoder/SkillRC (MIT).
- **SkillNet** (zjunlp/OpenKG): 600k skill ontology; compose_with/similar_to; SkillNet-Fabric hybrid search + graph expansion. https://github.com/zjunlp/SkillNet ; arXiv:2603.04448
- **GraSP**: compile flat retrieved skills into a task-specific typed DAG, verify each node, typed repairs. arXiv:2604.17870 (paper only, no code found).
- **SkillWeaver / Compositional Skill Routing**: decompose -> retrieve -> compose; planning-only. arXiv:2606.18051 ; code https://github.com/hellogxp/skillweaver-research
- **RepoGraph** (ICLR'25): line-level repo graph + k-hop ego-graph retrieval. https://arxiv.org/abs/2410.14684 ; code https://github.com/ozyyshr/RepoGraph
- **LocAgent** (ACL'25): heterogeneous directed graph search; uses Qwen2.5-Coder-32B fine-tune (>24GB) — borrow graph only. https://arxiv.org/abs/2503.09089
- **Skill-it!** (NeurIPS'23): skill dependency graph -> training order/sampling. https://arxiv.org/abs/2307.14430 (paper only)
- **Aider repo map**: tree-sitter tags -> personalized PageRank -> token-budgeted skeleton. https://aider.chat/docs/repomap.html

Caveat: these skill-contract papers operate on prompt skills/agents, not rank-4 weight cartridges. Transfer to SOMA is an untested hypothesis.

## Six derived SOMA tests (ranked)

1. **Evidence ledger for the 21 final misses (0 GPU).** Join task x skill x cartridge x router decision x verifier receipt x stage outcome. Bucket: routing error, multi-skill failure, spec/verifier mismatch, format, true capability. If >=7/21 are routing/verifier, fix that before training. This is the cheapest highest-info step.
2. **Cartridge blast-radius map.** Run every cartridge i on the 21 miss tasks (44x21=924 1.5B generations), then selected blocks. Build compatibility graph; correlate with rank-4 subspace principal angles. If no simple geometry-interference correlation, stop blaming stacking geometry.
3. **Typed skill-contract DAG + verifier-gated repair** (GraSP/SkillRC idea). Only if E1 shows >=5 multi-skill misses. Decompose ambiguous task into <=3 nodes, apply each skill contract/cartridge, verify each node, repair failed subtree. Inference only.
4. **Contract-aware rerouter** (SkillRC/SkillNet). Only if E1 says routing errors actually reach final misses; current router 440/448=98.21% and oracle Stage1 is only 358 vs 355 (+3), so this is small now.
5. **Skill-graph curriculum for 8-shot distillation** (Skill-it!). Prerequisite/co-failure graph -> order data; add 1-2 prerequisite exemplars; match compute.
6. **preview_stack counterfactual stack predictor.** After E2 gives >=30 measured stack outcomes, fit tiny model using individual gains/router confidence/#cartridges/principal angles/cross-effects to predict full-cascade result before spending 30 min.
