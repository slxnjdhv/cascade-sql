"""Sensitivity of labels and gate AUROC to the comparison rule: BIRD set equality vs. multiset (+ order when the
reference is ordered). usage: PYTHONPATH=src python scripts/strict_sensitivity.py > results/analysis/strict_sensitivity.md"""
import json

import numpy as np
from sklearn.metrics import roc_auc_score

from cascade_sql import labels as LB
from cascade_sql.evaluate import load, matrix
from cascade_sql.features import ALL_FEATURES
from cascade_sql.gate import Gate

R = "results"
items = {d["qid"]: d for d in map(json.loads, open("data/manifests/test_b.jsonl"))}
print("# Comparison-rule sensitivity (test_b, seed 0, original reference SQL)\n")
print("| model | n | acc set (BIRD) | acc strict | flips set→strict | gate AUROC set | gate AUROC strict |")
print("|---|---|---|---|---|---|---|")
for m in ("qwen-coder-0.5b-mlx", "qwen-coder-1.5b-mlx", "granite-2b-mlx", "qwen-coder-3b-mlx"):
    te = list(load(R, m, "test_b", 0).values())
    X, y, _, keep = matrix(te, ALL_FEATURES, "orig")
    recs = [r for r, k in zip(te, keep) if k]
    ys = np.array([LB.correct(items[r["qid"]]["db_path"], r["chosen_sql"], items[r["qid"]]["gold"]["orig"], "strict") or 0
                   for r in recs])
    try:
        p = Gate.load(f"{R}/gates/{m}.seed0/gate.pkl").predict(X)
        au = f"{100*roc_auc_score(y, p):.1f} | {100*roc_auc_score(ys, p):.1f}"
    except FileNotFoundError:
        au = "-- | --"
    print(f"| {m} | {len(y)} | {100*y.mean():.1f} | {100*ys.mean():.1f} | {int((y != ys).sum())} ({int(((y==1)&(ys==0)).sum())} lost) | {au} |", flush=True)
