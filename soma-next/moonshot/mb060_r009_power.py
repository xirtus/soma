"""Offline conditional power for a *future*, independent high-only MB060 panel.

Run from soma-next/moonshot with Python + NumPy. Reads the pinned pilot only.
The pilot was selected on outcomes. All estimates assume its effects and
variances persist. They cannot establish true effects or evidence of stability.
"""
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import NormalDist

import numpy as np

ARCHIVE = Path(__file__).with_name("colab_20261214") / "026-mb060-r009-curve"
DIGEST = "8ea881891edc383f280e7aec0a953b253700314cef8a01258a3774ed6221ecda"
DOMAINS = ("rust", "python", "prose", "sql")
M = 16
SEED = 6010
DRAWS = 100000


def pilot():
    raw = (ARCHIVE / "result.json").read_bytes()
    receipt = json.loads((ARCHIVE / "receipt.json").read_bytes())
    if not (receipt["job"] == ARCHIVE.name and receipt["complete"] and receipt["code"] == 0
            and sha256(raw).hexdigest() == receipt["output_hashes"]["result.json"] == DIGEST):
        raise ValueError("pilot provenance")
    return json.loads(raw)


def contrasts(data):
    """Column influences for a balanced design with n independent texts/domain.

    For pooled loss, delta = sum_d mean(t * x) / sum_d mean(t).
    Its domain d contribution is centered t*(x-delta)/sum_d mean(t).
    The same document row enters both fits and all methods. Never count the
    fits, repeated methods, text chunks or token predictions as replicates.
    """
    arms = data["arms"]
    keys = [f"{d}/{i:02d}" for d in DOMAINS for i in range(M)]
    def rows(name, field):
        return np.array([arms[name]["losses"][k][field] for k in keys], dtype=float).reshape(4, M)
    counts = rows("bf16", "tokens")
    means = counts.mean(1)
    labels, columns = {}, []
    leave_one_out = {}

    def add(name, observed, limit, v):
        # Subtract each domain's empirical mean separately, preserving design.
        centered = v - v.mean(1, keepdims=True)
        columns.append(centered.ravel())
        labels[name] = dict(observed=float(observed), limit=float(limit), slack=float(limit-observed))

    for fit in "AB":
        f, g = [fit+"_high_"+method for method in ("feedback", "gain")]
        if not all(np.array_equal(counts, rows(name, "tokens")) for name in (f, g)):
            raise ValueError("unpaired lengths")
        diff = rows(f, "nll") - rows(g, "nll")
        gap = rows(f, "nll") - rows("bf16", "nll")
        recorded = data["summary"]["results"]["high"]["fits"][fit]
        pooled = np.average(diff, weights=counts)
        if not math.isclose(pooled, recorded["delta"]["all"], abs_tol=1e-12):
            raise ValueError("pool")
        add(fit+"/all", pooled, -.005, counts*(diff-pooled)/means.sum())
        loo = []
        for j,d in enumerate(DOMAINS):
            select = (np.arange(4) == j)[:, None]
            delta = np.average(diff[j], weights=counts[j])
            log_ratio = gap[j].mean()
            if not (math.isclose(delta, recorded["delta"][d], abs_tol=1e-12) and
                    math.isclose(math.exp(log_ratio), recorded["macro_ratio"][d], abs_tol=1e-12)):
                raise ValueError("domain")
            add(fit+"/delta/"+d, delta, .02, select*counts*(diff-delta)/means[j])
            add(fit+"/log_ratio/"+d, log_ratio, math.log(1.30), select*gap)
            # Remove a text but keep its domain at one fourth of documents.
            numer = (counts*diff).mean(1)
            for i in range(M):
                alt_num = numer.sum() + (numer[j]-counts[j,i]*diff[j,i])/(M-1)
                alt_den = means.sum() + (means[j]-counts[j,i])/(M-1)
                loo.append(float(alt_num/alt_den))
        leave_one_out[fit] = dict(min=min(loo), max=max(loo), fail=sum(v>-.005 for v in loo), total=len(loo))
    matrix = np.stack(columns, axis=1)
    return labels, matrix.T @ matrix / (M-1), leave_one_out


def analyze(data):
    labels, cov, loo = contrasts(data)
    normal = NormalDist()
    z = normal.inv_cdf(.95) + normal.inv_cdf(.80)
    for entry, sd in zip(labels.values(), np.sqrt(np.diag(cov)), strict=True):
        entry.update(pilot_se=float(sd)/math.sqrt(M),
                     single_guard_n_per_domain=math.ceil((z*float(sd)/entry["slack"])**2))
    names = list(labels)
    slack = np.array([item["slack"] for item in labels.values()])
    if np.any(slack <= 0):
        raise ValueError("nonpositive pilot slack, increasing n cannot secure 80% power")
    # Gaussian multiplier limit of stratified paired document bootstrap.
    # All 18 upper confidence bounds use the same additive margin in nats,
    # as in r009. Fixed high rate, no reuse of r009's three-rate critical value.
    rng = np.random.default_rng(SEED)
    def draw():
        return rng.multivariate_normal(np.zeros(len(labels)), cov, size=DRAWS, method="eigh")
    critical = float(np.quantile((-draw()).max(axis=1), .95, method="higher"))
    errors = draw()
    # Each simulated study passes iff all j satisfy
    # (error_j + critical)/sqrt(n) <= slack_j.
    root = (errors + critical) / slack
    binding = np.argmax(root, axis=1)
    required = np.maximum(0, root.max(axis=1))**2
    design = {str(power):math.ceil(np.quantile(required,power,method="higher")) for power in (.80,.90)}
    chance = {n:float(np.mean(required<=n)) for n in (64,256,1024,6000,10000,50000,100000)}
    return dict(source_sha256=DIGEST, draws=DRAWS, seed=SEED, guards=labels, leave_one_out=loo,
                simultaneous=dict(critical_nats_times_sqrt_n=critical,
                    required_per_domain=design, documents_at_80_percent=4*design["0.8"],
                    power_by_n_per_domain=chance, most_binding=names[np.bincount(binding).argmax()]),
                limits="Conditional large-sample planning only. 16 pilot texts per domain, chosen rate, "
                       "no independent estimate of longer-text effects. SSE point checks remain mandatory "
                       "and are excluded from projected power, making this optimistic for the full gate. "
                       "No claims about population generalization or actual achieved power.")


if __name__ == "__main__":
    print(json.dumps(analyze(pilot()), indent=2, allow_nan=False))
