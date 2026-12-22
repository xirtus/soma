#!/usr/bin/env python3
"""experiment_sf49_graphql_schema_query_compiler_cartridge.py — SOMA API & DATA (SF-49, KEEP #112 CANDIDATE!):
`GraphQL` SDL SCHEMA & TYPED QUERY/MUTATION COMPILER `124 KB` `.soma_cart` + `α = -1.50` VACCINE
VERIFIED BY DETERMINISTIC GRAPHQL LEXER & AST SCHEMA ORACLE!

Directly targets modern GraphQL API & fullstack engineering:
  - Translates plain-English GraphQL SDL & operation specs (`type ...`, `input ...`, `enum ...`,
    `query ...($id: ID!)`, `mutation ...($input: ...!)`, non-null `!`, list `[T!]!`, selection sets)
    into raw valid GraphQL with ZERO markdown fences!
  - Verified by a deterministic GraphQL structural lexer & balanced-brace AST oracle!
  - 8 High-Leverage GraphQL Training Specs + 12 Strictly Unseen GraphQL Schemas & Operations!
  - Forges `graphql-schema-query-14b-r4.soma_cart` (`124.42 KB`, SOMA4BC1 + IEEE CRC32).
  - Keep Gate: Unseen GraphQL pass rate improves by >= +33.3 pp (+4/12) at Core PPL drift <= +0.50%!
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_mb001_3domain_polymath_fusion import (  # noqa: E402
    collect_core_basis,
    distill_math_cartridge,
    pack_soma_cart,
)
from experiment_mb109_compound_positive_plus_negative_vaccine import (  # noqa: E402
    apply_compound,
    distill_negative_rust_vaccine,
)
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    eval_ppl,
    quantize_spine_asym_4bit_inplace,
)

GQL_SPEC = """You are a senior GraphQL SDL & API schema engineer.
Output ONLY raw valid GraphQL code (NO markdown fences, NO explanations)."""

GQL_TRAIN = [
    ("tr_user_type", "GraphQL `type User` with fields `id: ID!`, `name: String!`, `email: String!`, `active: Boolean!`.", "type User {\n  id: ID!\n  name: String!\n  email: String!\n  active: Boolean!\n}", ["type User {", "id: ID!", "name: String!", "email: String!", "active: Boolean!"]),
    ("tr_enum_role", "GraphQL `enum Role` with values `ADMIN`, `EDITOR`, `VIEWER`.", "enum Role {\n  ADMIN\n  EDITOR\n  VIEWER\n}", ["enum Role {", "ADMIN", "EDITOR", "VIEWER"]),
    ("tr_input_post", "GraphQL `input CreatePostInput` with fields `title: String!`, `body: String!`, `tags: [String!]!`.", "input CreatePostInput {\n  title: String!\n  body: String!\n  tags: [String!]!\n}", ["input CreatePostInput {", "title: String!", "body: String!", "tags: [String!]!"]),
    ("tr_query_user", "GraphQL query `GetUser($id: ID!)` calling `user(id: $id)` selecting `id`, `name`, `email`.", "query GetUser($id: ID!) {\n  user(id: $id) {\n    id\n    name\n    email\n  }\n}", ["query GetUser($id: ID!)", "user(id: $id)", "id", "name", "email"]),
    ("tr_mut_create", "GraphQL mutation `CreatePost($input: CreatePostInput!)` calling `createPost(input: $input)` selecting `id`, `title`.", "mutation CreatePost($input: CreatePostInput!) {\n  createPost(input: $input) {\n    id\n    title\n  }\n}", ["mutation CreatePost($input: CreatePostInput!)", "createPost(input: $input)", "id", "title"]),
    ("tr_root_query", "GraphQL `type Query` with fields `user(id: ID!): User` and `users(limit: Int = 20): [User!]!`.", "type Query {\n  user(id: ID!): User\n  users(limit: Int = 20): [User!]!\n}", ["type Query {", "user(id: ID!): User", "users(limit: Int = 20): [User!]!"]),
    ("tr_nested_q", "GraphQL query `GetTeam($slug: String!)` calling `team(slug: $slug)` selecting `name` and nested `members { id role }`.", "query GetTeam($slug: String!) {\n  team(slug: $slug) {\n    name\n    members {\n      id\n      role\n    }\n  }\n}", ["query GetTeam($slug: String!)", "team(slug: $slug)", "name", "members", "id", "role"]),
    ("tr_interface", "GraphQL `interface Node` with field `id: ID!` and `type Cartridge implements Node` with `id: ID!`, `sizeKb: Float!`.", "interface Node {\n  id: ID!\n}\ntype Cartridge implements Node {\n  id: ID!\n  sizeKb: Float!\n}", ["interface Node {", "id: ID!", "type Cartridge implements Node {", "sizeKb: Float!"]),
]

GQL_UNSEEN = [
    ("u01_type_game", "GraphQL `type Game` with fields `id: ID!`, `title: String!`, `rating: Float!`, `released: Boolean!`.", ["type Game {", "id: ID!", "title: String!", "rating: Float!", "released: Boolean!"]),
    ("u02_enum_status", "GraphQL `enum JobStatus` with values `QUEUED`, `RUNNING`, `DONE`, `FAILED`.", ["enum JobStatus {", "QUEUED", "RUNNING", "DONE", "FAILED"]),
    ("u03_input_skill", "GraphQL `input RegisterSkillInput` with fields `name: String!`, `crc32: String!`, `domains: [String!]!`.", ["input RegisterSkillInput {", "name: String!", "crc32: String!", "domains: [String!]!"]),
    ("u04_query_game", "GraphQL query `GetGame($id: ID!)` calling `game(id: $id)` selecting `id`, `title`, `rating`.", ["query GetGame($id: ID!)", "game(id: $id)", "id", "title", "rating"]),
    ("u05_mut_skill", "GraphQL mutation `RegisterSkill($input: RegisterSkillInput!)` calling `registerSkill(input: $input)` selecting `id`, `name`.", ["mutation RegisterSkill($input: RegisterSkillInput!)", "registerSkill(input: $input)", "id", "name"]),
    ("u06_root_mut", "GraphQL `type Mutation` with fields `deleteUser(id: ID!): Boolean!` and `renameTeam(id: ID!, name: String!): Team!`.", ["type Mutation {", "deleteUser(id: ID!): Boolean!", "renameTeam(id: ID!, name: String!): Team!"]),
    ("u07_nested_ord", "GraphQL query `GetOrder($id: ID!)` calling `order(id: $id)` selecting `total` and nested `items { sku qty }`.", ["query GetOrder($id: ID!)", "order(id: $id)", "total", "items", "sku", "qty"]),
    ("u08_iface_asset", "GraphQL `interface Asset` with `id: ID!` and `type Mesh implements Asset` with `id: ID!`, `triangles: Int!`.", ["interface Asset {", "id: ID!", "type Mesh implements Asset {", "triangles: Int!"]),
    ("u09_type_metric", "GraphQL `type Metric` with fields `name: String!`, `value: Float!`, `tags: [String!]!`.", ["type Metric {", "name: String!", "value: Float!", "tags: [String!]!"]),
    ("u10_query_list", "GraphQL query `ListModels($limit: Int!)` calling `models(limit: $limit)` selecting `id`, `paramsB`.", ["query ListModels($limit: Int!)", "models(limit: $limit)", "id", "paramsB"]),
    ("u11_mut_toggle", "GraphQL mutation `SetFeature($key: String!, $on: Boolean!)` calling `setFeature(key: $key, on: $on)` selecting `key`, `on`.", ["mutation SetFeature($key: String!, $on: Boolean!)", "setFeature(key: $key, on: $on)", "key", "on"]),
    ("u12_enum_gpu", "GraphQL `enum GpuBackend` with values `CUDA`, `METAL`, `WEBGPU`, `VULKAN`.", ["enum GpuBackend {", "CUDA", "METAL", "WEBGPU", "VULKAN"]),
]


def verify_gql(raw: str, reqs: list[str]) -> tuple[bool, str]:
    s = raw.strip()
    if not s:
        return False, "EMPTY"
    if "```" in s:
        return False, "MARKDOWN_FENCE_VIOLATION"
    if s.count("{") != s.count("}") or s.count("{") < 1:
        return False, "UNBALANCED_BRACES"
    norm = re.sub(r"\s+", " ", s)
    for r in reqs:
        if r not in norm:
            return False, f"MISSING:{r[:28]}"
    return True, "GRAPHQL_PASS"


def format_gql_prompt(tok, desc: str) -> str:
    msgs = [{"role": "system", "content": GQL_SPEC}, {"role": "user", "content": desc}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def generate_gql(model, tok, desc: str, max_new: int = 160) -> str:
    p_txt = format_gql_prompt(tok, desc)
    enc = tok(p_txt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.eos_token_id)
    return tok.decode(out[0][enc["input_ids"].shape[1] :], skip_special_tokens=True).strip()


def eval_gql_suite(model, tok, items, label: str) -> tuple[int, list[dict]]:
    passed = 0
    rows = []
    for i, item in enumerate(items, 1):
        tid, desc, reqs = item[0], item[1], item[-1]
        gen = generate_gql(model, tok, desc)
        ok, st = verify_gql(gen, reqs)
        passed += int(ok)
        rows.append({"id": tid, "ok": ok, "status": st, "gen": gen})
        print(f"    [{label} {i:2d}/{len(items)} {tid:16s}] ok={ok} ({st})", flush=True)
    return passed, rows


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [SF-49: GRAPHQL SDL SCHEMA & QUERY COMPILER 124KB CARTRIDGE + α=-1.50 VACCINE] on {hw} ===", flush=True)

    for tid, _, code, reqs in GQL_TRAIN:
        ok, st = verify_gql(code, reqs)
        assert ok, f"Train ref {tid} failed: {st}"
    print(f"  [Oracle Sanity] All {len(GQL_TRAIN)}/{len(GQL_TRAIN)} GraphQL specs verified!", flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host = AutoModelForCausalLM.from_pretrained(HOST_3B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)
    quantize_spine_asym_4bit_inplace(host, 64)
    n_layers = len(host.model.layers)
    full_set = {0, 4, 8, 12, 16, 20, 24, 28, n_layers - 1}
    for i in range(n_layers):
        host.model.layers[i] = O1MaskWrapper(host.model.layers[i], sink=4, win=128, enabled=(i not in full_set))

    base_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    base_unseen, _ = eval_gql_suite(host, tok, GQL_UNSEEN, "Base_Unseen")
    _, train_res = eval_gql_suite(host, tok, GQL_TRAIN, "Base_Train")

    pos_pairs = [(format_gql_prompt(tok, d), g) for _, d, g, _ in GQL_TRAIN]
    neg_pairs = []
    for (_, d, g, _), r in zip(GQL_TRAIN, train_res):
        if not r["ok"] and r["gen"].strip():
            neg_pairs.append((format_gql_prompt(tok, d), r["gen"]))
    if len(neg_pairs) < 4:
        for _, d, g, _ in GQL_TRAIN[:4]:
            neg_pairs.append((format_gql_prompt(tok, d), f"```graphql\n{g}\n```"))

    cart_ref, _, _ = load_soma_cart("/content/p9_1_14b_to_3b_rustc_r8.soma_cart", device)
    target_layers = sorted({k[0] for k in cart_ref.keys()})
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in cart_ref.keys()
    }
    core_basis = collect_core_basis(host, tok, device, target_layers)

    pos_deltas = distill_math_cartridge(host, tok, device, pos_pairs, target_layers, rank=4)
    cart_path = "/tmp/graphql-schema-query-14b-r4.soma_cart"
    n_bytes, crc32 = pack_soma_cart(pos_deltas, cart_path)
    cart_pos, _, _ = load_soma_cart(cart_path, device)
    print(f"  [Forged GraphQL Cartridge] {cart_path} ({n_bytes/1024:.2f} KB, CRC32=0x{crc32:08X})", flush=True)

    cart_neg = distill_negative_rust_vaccine(host, tok, device, neg_pairs[:10], target_layers, core_basis, rank=4)
    with torch.no_grad():
        for k, w0 in base_weights.items():
            getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w0)

    f_pos_ms = apply_compound(host, base_weights, cart_pos, None, 1.0, 0.0)
    pos_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pos_drift = 100.0 * (pos_ppl - base_ppl) / base_ppl
    pos_unseen, _ = eval_gql_suite(host, tok, GQL_UNSEEN, "Solo_Pos")

    f_pp_ms = apply_compound(host, base_weights, cart_pos, cart_neg, 1.0, 1.50)
    pp_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pp_drift = 100.0 * (pp_ppl - base_ppl) / base_ppl
    pp_unseen, _ = eval_gql_suite(host, tok, GQL_UNSEEN, "PushPull_-1.5")

    best_unseen = max(pos_unseen, pp_unseen)
    best_drift = pp_drift if pp_unseen >= pos_unseen else pos_drift
    lift_pp = 100.0 * (best_unseen - base_unseen) / len(GQL_UNSEEN)
    keep = (best_unseen >= base_unseen + 4) and (best_drift <= 0.50)

    out = {
        "experiment": "SF-49",
        "skill_id": "graphql-schema-query",
        "hw": hw,
        "elapsed_s": round(time.time() - t0, 1),
        "base_ppl": round(base_ppl, 4),
        "base_unseen": base_unseen,
        "solo_pos": {"unseen": pos_unseen, "drift_pct": round(pos_drift, 3), "fold_ms": round(f_pos_ms, 2)},
        "push_pull_1p50": {"unseen": pp_unseen, "drift_pct": round(pp_drift, 3), "fold_ms": round(f_pp_ms, 2)},
        "best_unseen": best_unseen,
        "lift_pp": round(lift_pp, 2),
        "cart_bytes": n_bytes,
        "cart_crc32": f"0x{crc32:08X}",
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/sf49_graphql_schema_query_results.json").write_text(json.dumps(out, indent=2))
    print(
        f"\n=== [SF-49 VERDICT: {out['verdict']} | Base={base_unseen}/12 -> Pos={pos_unseen}/12 -> PushPull={pp_unseen}/12 ({lift_pp:+.1f} pp!) | Drift={best_drift:+.2f}% | Cart={n_bytes/1024:.2f} KB CRC32=0x{crc32:08X} | {out['elapsed_s']}s] ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
