#!/usr/bin/env python3
"""MB178_r002. Frozen BF16 routing only. No carts, AWQ, generation or PPL.

Use the first four training prompts per domain as in the Wave23 code.
Read literal prompt fields without importing the compiler training scripts.
"""
import argparse
import ast
import json
import re
from pathlib import Path

HOST = "Qwen/Qwen2.5-Coder-3B-Instruct"
DOMAINS = {
    "geo": ("experiment_sf61_zero_prior_soma_geo_3d_dsl_compiler.py", "GEO", "GEODSL_SPEC"),
    "game": ("experiment_sf65_zero_prior_soma_game_ecs_dsl.py", "GAME", "GAMEDSL_SPEC"),
    "ir": ("experiment_sf60_zero_prior_soma_ir_bytecode_compiler.py", "SOMAIR", "SOMAIR_SPEC"),
    "dsp": ("experiment_sf63_zero_prior_soma_dsp_audio_patch_dsl.py", "DSP", "DSPDSL_SPEC"),
}
TAG = re.compile(r"\bsoma_(geo|game|ir|dsp)\b", re.I)
SEED = 178178


def load_data():
    specs, train, test = [], [], []
    for domain, (filename, prefix, spec) in DOMAINS.items():
        module = ast.parse(Path(__file__).with_name(filename).read_text())
        values = {node.targets[0].id: node.value for node in module.body
                  if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)}
        specs.append(ast.literal_eval(values[spec]))
        for dest, suffix in ((train, "_TRAIN"), (test, "_UNSEEN")):
            # Only read user text. GEO gold expressions include math.pi.
            tasks = [ast.literal_eval(row.elts[1]) for row in values[prefix + suffix].elts]
            if (dest is test and len(tasks) != 12) or (dest is train and len(tasks) < 4):
                raise ValueError(f"Unexpected split size for {domain}{suffix}")
            dest.append(tasks)
    for masked in (False, True):
        def normalize(text):
            return " ".join((TAG.sub("soma_dsl", text) if masked else text).casefold().split())
        seen = {normalize(text) for group in train for text in group}
        held = {normalize(text) for group in test for text in group}
        if len(held) != 48 or seen & held:
            raise ValueError(f"Duplicate or overlapping held-out prompts, masked={masked}")
    return specs, [group[:4] for group in train], test


def evaluate(specs, train, test):
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(HOST)
    tok.padding_side = "right"
    model = AutoModel.from_pretrained(HOST, torch_dtype=torch.bfloat16).cuda().eval()
    model.requires_grad_(False)
    gen = torch.Generator(device="cuda").manual_seed(SEED)
    proj, _ = torch.linalg.qr(torch.randn(model.config.hidden_size, 16, generator=gen, device="cuda"))

    @torch.inference_mode()
    def packets(texts):
        parts = []
        for start in range(0, len(texts), 8):
            batch = tok(texts[start:start + 8], padding=True, return_tensors="pt").to("cuda")
            h = model(**batch, use_cache=False, output_hidden_states=True).hidden_states[4].float()
            mask = batch.attention_mask.unsqueeze(-1)
            pooled = (h * mask).sum(1) / mask.sum(1)
            payload = (127 * F.normalize(pooled @ proj)).round().clamp(-127, 127).to(torch.int8)
            assert payload.nbytes == len(payload) * 16
            parts.append(F.normalize(payload.float()))
        return torch.cat(parts)

    def chat(text, system=None):
        messages = [] if system is None else [{"role": "system", "content": system}]
        messages.append({"role": "user", "content": text})
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    results = {}
    for arm in ("task_only", "masked_task", "oracle_spec"):
        def prompts(groups):
            if arm == "oracle_spec":
                return [chat(text, spec) for spec, group in zip(specs, groups) for text in group]
            return [chat(TAG.sub("soma_dsl", text) if arm == "masked_task" else text)
                    for group in groups for text in group]

        centroids = F.normalize(packets(prompts(train)).reshape(4, 4, 16).mean(1))
        pred = (packets(prompts(test)) @ centroids.T).argmax(1)
        confusion = F.one_hot(pred, 4).view(4, 12, 4).sum(1)
        results[arm] = dict(hits=int(confusion.diagonal().sum()), confusion_true_by_pred=confusion.tolist())
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    specs, train, test = load_data()
    lexical = sum(TAG.findall(text.lower()) == [domain]
                  for domain, group in zip(DOMAINS, test) for text in group)
    report = dict(experiment="MB178_r002", scope="routing only", domains=list(DOMAINS),
                  calibration=sum(map(len, train)), held_out=sum(map(len, test)),
                  raw_and_masked_disjoint=True, lexical_tag_hits=lexical)
    if args.self_test:
        report.update(verdict="SPLIT_CHECK_PASS")
    else:
        scores = evaluate(specs, train, test)
        report.update(host=HOST, encoder="frozen BF16 layer 4", seed=SEED, packet_bytes=16,
                      scores=scores, task_only_gate_46_of_48=scores["task_only"]["hits"] >= 46,
                      masked_gate_46_of_48=scores["masked_task"]["hits"] >= 46)
    output = json.dumps(report, indent=2)
    print(output)
    if args.output:
        args.output.write_text(output + "\n")


if __name__ == "__main__":
    main()
