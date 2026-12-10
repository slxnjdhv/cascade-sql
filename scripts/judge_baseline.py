"""LLM-as-judge / P(True) baseline vs. the gate (1.5B -> 3B, test_b, seed 0, original labels).
usage: PYTHONPATH=src python scripts/judge_baseline.py > results/analysis/judge_baseline.md"""
import json

import numpy as np
from sklearn.metrics import roc_auc_score

from cascade_sql import metrics as M
from cascade_sql import policy as P
from cascade_sql.evaluate import load, matrix
from cascade_sql.features import ALL_FEATURES
from cascade_sql.gate import Gate

R, LOC, LRG, RATES = "results", "qwen-coder-1.5b-mlx", "qwen-coder-3b-mlx", tuple(np.linspace(0, 1, 21))
L = {r["qid"]: r for r in load(R, LRG, "test_b", 0).values()}
gate = Gate.load(f"{R}/gates/{LOC}.seed0/gate.pkl")
te = list(load(R, LOC, "test_b", 0).values())
X, y, _, keep = matrix(te, ALL_FEATURES, "orig")
recs = [r for r, k in zip(te, keep) if k]
qids = [r["qid"] for r in recs]
gc = np.array([L[q]["labels"]["orig"] or 0 for q in qids])
p = gate.predict(X)
area = lambda s, lc, g: P.curve_area(P.escalation_curve(s, lc, g, RATES))
print(f"# LLM-judge (P(True)) baseline, {LOC} -> {LRG}, test_b seed 0, n={len(y)}\n")
print("| scorer | AUROC [95% CI] | ECE | area | gate−scorer AUROC [95% CI] | gate−scorer area [95% CI] | judge s/q |")
print("|---|---|---|---|---|---|---|")
print(f"| gate | {100*roc_auc_score(y,p):.1f} | {100*M.ece(p,y):.1f} | {area(p,y,gc):.3f} | | | |")
for j in (LOC, LRG):
    J = {d["qid"]: d for d in map(json.loads, open(f"{R}/judge/{LOC}__{j}.test_b.seed0.jsonl"))}
    s = np.array([J[q]["p_yes"] for q in qids]); sec = np.mean([J[q]["seconds"] for q in qids])
    au = M.bootstrap_ci(lambda i: roc_auc_score(y[i], s[i]), len(y), n_boot=2000)
    da = M.bootstrap_ci(lambda i: roc_auc_score(y[i], p[i]) - roc_auc_score(y[i], s[i]), len(y), n_boot=2000)
    dr = M.bootstrap_ci(lambda i: area(p[i], y[i], gc[i]) - area(s[i], y[i], gc[i]), len(y), n_boot=2000)
    print(f"| judge {j} | {100*au[0]:.1f} [{100*au[1]:.1f}, {100*au[2]:.1f}] | {100*M.ece(s,y):.1f} | {area(s,y,gc):.3f} | "
          f"{100*da[0]:+.1f} [{100*da[1]:+.1f}, {100*da[2]:+.1f}] | {dr[0]:+.4f} [{dr[1]:+.4f}, {dr[2]:+.4f}] | {sec:.1f} |")
    print(f"<!-- mean yes/no mass {np.mean([J[q]['mass'] for q in qids]):.3f} -->")
