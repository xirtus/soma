#!/usr/bin/env python3
"""MB177_r006. Factor exact station recognition from semantic channel retrieval.

A shared schema has 64 channels per station. No query contains a sensor ID.
Every measurement has its own random value. Unknown and conflicting stations
must abstain. No translation dictionary or query templates enter the index.
"""
import random
import re
import sys

import torch
import torch.nn.functional as F

import experiment_mb177_r005_composite_keys as prior

METRICS = "temperature|humidity|pressure|wind speed|rainfall|carbon dioxide|illuminance|noise".split("|")
PLACES = "roof|basement|lobby|warehouse|garden|kitchen|laboratory|parking lot".split("|")
TASKS = {
    "en": ("How much {} was recorded near the {} at {}?",
           "heat|moisture in the air|barometric reading|airflow speed|precipitation|CO2|light intensity|sound level",
           "rooftop|cellar|entrance hall|storeroom|outdoor garden|cooking area|lab|car park"),
    "es": ("Dame el valor de {} en el área de {} de {}.",
           "temperatura|humedad|presión|velocidad del viento|lluvia|dióxido de carbono|iluminación|ruido",
           "azotea|sótano|vestíbulo|almacén|jardín|cocina|laboratorio|aparcamiento"),
    "fr": ("Quelle est la mesure de {} dans la zone {} à {} ?",
           "température|humidité|pression|vitesse du vent|précipitations|dioxyde de carbone|éclairement|bruit",
           "toit|sous-sol|hall|entrepôt|jardin|cuisine|laboratoire|parking"),
    "de": ("Wie lautet der Messwert für {} im Bereich {} bei {}?",
           "Temperatur|Luftfeuchtigkeit|Luftdruck|Windgeschwindigkeit|Niederschlag|Kohlendioxid|Beleuchtungsstärke|Lärm",
           "Dach|Keller|Eingangshalle|Lager|Garten|Küche|Labor|Parkplatz"),
    "ja": ("{}の測定値を教えてください。場所は{}、観測所は{}です。",
           "気温|湿度|気圧|風速|降水量|二酸化炭素|照度|騒音",
           "屋上|地下室|玄関ホール|倉庫|庭園|厨房|実験室|駐車場"),
    "zh": ("请查询{}，位置是{}，站点为{}。",
           "温度|湿度|气压|风速|降雨量|二氧化碳|光照强度|噪声",
           "屋顶|地下室|大厅|仓库|花园|厨房|实验室|停车场"),
}
CHANNELS = [f"{m} at the {p}" for m in METRICS for p in PLACES]


def fixture(seed):
    rng = random.Random(seed)
    stations = [f"ST-{i:05}" for i in rng.sample(range(99999), 256)]
    # Each language probes all 64 channels, at distinct stations per channel.
    tasks = []
    for ch in range(64):
        for s, (lang, (prompt, metrics, places)) in zip(rng.sample(range(256), 6), TASKS.items()):
            text = prompt.format(metrics.split("|")[ch // 8], places.split("|")[ch % 8], stations[s])
            tasks.append((text, s * 64 + ch, lang, "positive"))
    rng.shuffle(tasks)
    assert len(set(row for _, row, _, _ in tasks)) == 384
    for text, row, lang, _ in tasks[:48]:
        station = stations[row // 64]
        tasks.append((text.replace(station, "ST-99999"), -1, lang, "unknown"))
        tasks.append((text.replace(station, station + " / " + stations[(row // 64 + 1) % 256]),
                      -1, lang, "ambiguous"))
    rng.shuffle(tasks)
    gen = torch.Generator().manual_seed(seed ^ 0x691)
    values = torch.randint(10**8, (16384,), generator=gen, dtype=torch.int32)
    return stations, values, tasks


def station(text, lookup):
    matches = prior.STATION.findall(text)
    return lookup.get(matches[0], -1) if len(matches) == 1 else -1


def words(text):
    return set(re.findall(r"\w+", text.lower())) - {"the", "at", "a", "in", "of"}


def metrics(ids, tasks, values):
    pos = [(i, r, lang) for i, (_, r, lang, _) in zip(ids, tasks) if r >= 0]
    return dict(correct_rows=sum(i == r for i, r, _ in pos),
                exact_values=sum(i >= 0 and values[i] == values[r] for i, r, _ in pos),
                channel_hits=sum(i >= 0 and i % 64 == r % 64 for i, r, _ in pos),
                by_language={l: sum(i == r and lang == l for i, r, lang in pos) for l in TASKS},
                correct_rejections=sum(i == r == -1 for i, (_, r, _, _) in zip(ids, tasks)))


@torch.inference_mode()
def run(seed, test=False):
    stations, table, tasks = fixture(seed)
    lookup = {name: i for i, name in enumerate(stations)}
    texts = [t[0] for t in tasks]
    ids = [station(t, lookup) for t in texts]
    stripped = [prior.STATION.sub("", t) for t in texts]
    assert all(s == e[1] // 64 for s, e in zip(ids, tasks))
    assert not set(stripped).intersection(CHANNELS)
    tokens = list(map(words, CHANNELS))

    def lexical(batch):
        out = []
        for t in batch:
            s = station(t, lookup)
            bag = words(prior.STATION.sub("", t))
            match = max(range(64), key=lambda c: len(tokens[c] & bag))
            out.append(s * 64 + match if s >= 0 else -1)
        return out

    if test:
        torch.set_num_threads(2)
        # Synthetic CPU branch verifies the complete station/channel composition.
        channels = F.normalize(torch.randn(64, 128, generator=torch.Generator().manual_seed(seed)))
        q = channels[[e[1] % 64 for e in tasks]]
        bank = channels.repeat(256, 1)
        raw = q
    else:
        encode = prior.encoder()
        channels = encode(CHANNELS)
        q = encode(stripped)
        bank = encode([s + " | " + desc for s in stations for desc in CHANNELS])
        raw = encode(texts)
    host_values = table.tolist()
    table = table.to(bank.device)
    slots = torch.tensor(ids, device=bank.device)
    signs = torch.randint(2, (bank.size(1),), generator=torch.Generator().manual_seed(seed ^ 177003))
    signs = (signs * 2 - 1).to(device=bank.device, dtype=torch.int8)
    packed, scales = prior.codec.compress(bank, signs)
    compact, compact_scales = prior.codec.compress(channels, signs)
    build_peak = None if test else torch.cuda.max_memory_allocated()

    def read(name, x, s):
        if name.startswith("full"):
            scores = prior.packed_scores(x, packed, signs) if name.endswith("int4") else x @ bank.T
            return scores.argmax(1)
        scores = prior.packed_scores(x, compact, signs) if name.endswith("int4") else x @ channels.T
        return torch.where(s < 0, -1, s * 64 + scores.argmax(1))

    def fetch(idx):
        return torch.where(idx < 0, -1, table[idx.clamp_min(0)])

    def end_to_end(name, batch):
        if name.startswith("full"):
            return fetch(read(name, encode(batch), None)).tolist()
        s = torch.tensor([station(t, lookup) for t in batch], device="cuda")
        emb = encode([prior.STATION.sub("", t) for t in batch])
        return fetch(read(name, emb, s)).tolist()

    timings = {}
    predictions = {"lexical": lexical(texts)}
    for name in ("full_dense", "full_int4", "slot_dense", "slot_int4"):
        vectors = raw if name.startswith("full") else q
        predictions[name] = read(name, vectors, slots).tolist()
        if not test:
            timings[name] = {}
            for size in (1, 13, 64):
                timings[name][size] = dict(
                    search=prior.timing(lambda: fetch(read(name, vectors[:size], slots[:size])), True),
                    e2e=prior.timing(lambda: end_to_end(name, texts[:size]), True))
    if not test:
        timings["lexical"] = {size: prior.timing(
            lambda: [host_values[i] if i >= 0 else -1 for i in lexical(texts[:size])], False)
            for size in (1, 13, 64)}
    results = {n: metrics(p, tasks, host_values) for n, p in predictions.items()}
    paired = {}
    for ref, alt in (("full_dense", "full_int4"), ("slot_dense", "slot_int4"), ("full_int4", "slot_int4")):
        pairs = [(i, j, e[1]) for i, j, e in zip(predictions[ref], predictions[alt], tasks) if e[1] >= 0]
        paired[ref + "_to_" + alt] = dict(same_rows=sum(i == j for i, j, _ in pairs),
            gained=sum(i != r == j for i, j, r in pairs), lost=sum(i == r != j for i, j, r in pairs))
    if test:
        assert predictions["slot_dense"] == predictions["slot_int4"] == [e[1] for e in tasks]
    lookup_bytes = sys.getsizeof(lookup) + sum(sys.getsizeof(k) + sys.getsizeof(i) for k, i in lookup.items())
    common = lookup_bytes + table.nbytes
    memory = dict(full_dense=bank.nbytes + table.nbytes,
                  full_int4=packed.nbytes + scales.nbytes + signs.nbytes + table.nbytes,
                  slot_dense=channels.nbytes + common,
                  slot_int4=compact.nbytes + compact_scales.nbytes + signs.nbytes + common,
                  station_dict_python_estimate=lookup_bytes, joint_build_peak=build_peak)
    candidate = results["slot_int4"]
    passed = (candidate["correct_rows"] >= 0.9 * 384 and candidate["correct_rejections"] == 96
              and memory["slot_int4"] < 20_000_000)
    return dict(experiment="MB177_r006", seed=seed, rows=16384, positives=384, unknown=48, ambiguous=48,
                host="synthetic CPU" if test else prior.base.HOST, results=results, paired=paired,
                bytes=memory, timings=timings, lexical_tie_break="first channel",
                timing_scope="warm synchronized wall batches, search includes table, e2e text to host value",
                verdict="CPU_MECHANICS_PASS" if test else ("PASS_SLOT" if passed else "FAIL_SLOT"))


if __name__ == "__main__":
    prior.cli(run)
