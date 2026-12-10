"""Equal-protocol calibration of every confidence score, plus selective-risk metrics.
Each raw score is Platt-scaled on the calibration split (the gate already is) and evaluated on the test split:
AUROC, ECE (15 bins), Brier, NLL and AURC (area under the risk-coverage curve; lower is better).
Writes results/analysis/fair_calibration.{md,json}; risk-coverage curves are saved for the figure.
usage: PYTHONPATH=src python scripts/fair_calibration.py"""
import json
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from cascade_sql import metrics as M
from cascade_sql.evaluate import load, matrix
from cascade_sql.features import ALL_FEATURES
from cascade_sql.gate import Gate

R, LOC = "results", "qwen-coder-1.5b-mlx"
JUDGES = {"LLM judge, 1.5B self": "qwen-coder-1.5b-mlx", "LLM judge, 3B": "qwen-coder-3b-mlx"}


def aurc(s, y, draws=200):
    """Expected AURC and risk-coverage curve under random tie-breaking (scores with few distinct values tie often)."""
    rng = np.random.default_rng(0)
    errs = []
    for _ in range(draws):
        o = np.lexsort((rng.random(len(s)), -s))
        errs.append(np.cumsum(1 - y[o]) / np.arange(1, len(y) + 1))
    err = np.mean(errs, 0)
    return float(err.mean()), err


def nll(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def logit(v):
    v = np.clip(v, 1e-6, 1 - 1e-6)
    return np.log(v / (1 - v))


def split(name):
    recs = list(load(R, LOC, name, 0).values())
    X, y, _, keep = matrix(recs, ALL_FEATURES, "orig")
    return X, y, [r["qid"] for r, k in zip(recs, keep) if k]


Xc, yc, qc = split("calib")
Xt, yt, qt = split("test_b")
gate = Gate.load(f"{R}/gates/{LOC}.seed0/gate.pkl")
raw = {"Hybrid gate (ours)": (None, gate.predict(Xt))}
fi = ALL_FEATURES.index
for name, f in (("SAC-Prod", "l_sac_prod"), ("Sequence log-prob", "f5_logprob"), ("Sub-clause frequency", "f4_scf_mean"),
                ("Executable share", None), ("Execution consistency", "f1_top_share")):
    if f is None:
        continue
    raw[name] = (np.nan_to_num(Xc[:, fi(f)], nan=-50.0), np.nan_to_num(Xt[:, fi(f)], nan=-50.0))
for name, j in JUDGES.items():
    paths = [f"{R}/judge/{LOC}__{j}.{s}.seed0.jsonl" for s in ("calib", "test_b")]
    if not all(os.path.exists(p) for p in paths):
        continue
    sc = [{d["qid"]: d["p_yes"] for d in map(json.loads, open(p))} for p in paths]
    if not all(q in sc[0] for q in qc):
        continue
    raw[name] = (logit(np.array([sc[0][q] for q in qc])), logit(np.array([sc[1][q] for q in qt])))
    raw[name + " (raw)"] = (None, np.array([sc[1][q] for q in qt]))
for name, j in JUDGES.items():  # test-only fallback: raw judge scores without calibration-split scores
    pt = f"{R}/judge/{LOC}__{j}.test_b.seed0.jsonl"
    if name + " (raw)" not in raw and os.path.exists(pt):
        s1 = {d["qid"]: d["p_yes"] for d in map(json.loads, open(pt))}
        raw[name + " (raw)"] = (None, np.array([s1[q] for q in qt]))

rows, curves = {}, {}
for name, (c, t) in raw.items():
    if c is not None:  # Platt scaling on the calibration split
        lr = LogisticRegression(C=1e6, max_iter=1000).fit(c.reshape(-1, 1), yc)
        p = lr.predict_proba(t.reshape(-1, 1))[:, 1]
    else:
        p = t
    a, curve = aurc(p, yt)
    rows[name] = {"auroc": 100 * roc_auc_score(yt, p), "ece": 100 * M.ece(p, yt), "brier": 100 * np.mean((p - yt) ** 2),
                  "nll": nll(p, yt), "aurc": a, "calibrated": c is not None or name.startswith("Hybrid")}
    curves[name] = curve[::1].tolist()
oracle = aurc(yt.astype(float), yt)[0]
json.dump({"rows": rows, "curves": curves, "oracle_aurc": oracle, "base_risk": float(1 - yt.mean())},
          open(f"{R}/analysis/fair_calibration.json", "w"))
with open(f"{R}/analysis/fair_calibration.md", "w") as f:
    f.write(f"# Equal-protocol calibration (1.5B, test_b seed 0, original labels, n={len(yt)})\n\n"
            "Platt scaling on the calibration split for every score; '(raw)' rows are uncalibrated.\n\n"
            "| score | AUROC | ECE | Brier | NLL | AURC |\n|---|---|---|---|---|---|\n")
    for k, v in rows.items():
        f.write(f"| {k} | {v['auroc']:.1f} | {v['ece']:.1f} | {v['brier']:.1f} | {v['nll']:.3f} | {v['aurc']:.3f} |\n")
    f.write(f"\nOracle AURC {oracle:.3f}; risk at full coverage {1 - yt.mean():.3f}.\n")
print(open(f"{R}/analysis/fair_calibration.md").read())
