"""3B self-consistency baseline and cost-matched comparison (review item 5).

The 3B model generates a greedy query plus 4 samples (T=0.7, same prompt and selection rule as the small
model), on test_b and calib. We report its accuracy, how well execution consistency and a calibrated gate
(trained on calib only, Platt-scaled on out-of-fold calib scores) detect its errors, and compare cost and
accuracy with the 1.5B->3B cascade. Latency = mean per-question wall-clock time recorded during generation.
usage: PYTHONPATH=src python scripts/sc3b_baseline.py > results/analysis/sc3b_baseline.md
"""
import json

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from cascade_sql import metrics as M
from cascade_sql import policy as P
from cascade_sql.evaluate import load, matrix
from cascade_sql.features import ALL_FEATURES
from cascade_sql.gate import Gate, _logit
from sklearn.linear_model import LogisticRegression

R, SC, LG, SM = "results", "qwen-coder-3b-sc-mlx", "qwen-coder-3b-mlx", "qwen-coder-1.5b-mlx"
RATES = tuple(np.linspace(0, 1, 21))
out = {}

te = [r for r in load(R, SC, "test_b", 0).values()]
ca = [r for r in load(R, SC, "calib", 0).values()]
Xt, yt, _, kt = matrix(te, ALL_FEATURES, "orig")
Xc, yc, _, _ = matrix(ca, ALL_FEATURES, "orig")
tet = [r for r, k in zip(te, kt) if k]
qids = [r["qid"] for r in tet]

g3 = load(R, LG, "test_b", 0)
sm = load(R, SM, "test_b", 0)
y3 = np.array([g3[q]["labels"]["orig"] or 0 for q in qids])            # 3B greedy (B3)
y15 = np.array([sm[q]["labels"]["orig"] or 0 for q in qids])            # 1.5B self-consistency (B2)
lat_sc = np.array([r["latency_s"] for r in tet]); lat3 = np.array([g3[q]["latency_s"] for q in qids])
lat15 = np.array([sm[q]["latency_s"] for q in qids])
out["n"] = len(qids)
out["EX"] = {"3B greedy (B3)": 100 * y3.mean(), "3B self-consistency": 100 * yt.mean(), "1.5B self-consistency (B2)": 100 * y15.mean()}
d = M.bootstrap_ci(lambda i: yt[i].mean() - y3[i].mean(), len(yt), n_boot=10000)
out["EX_sc_minus_greedy"] = [100 * v for v in d]
out["latency_mean_s"] = {"3B greedy": lat3.mean(), "3B self-consistency": lat_sc.mean(), "1.5B self-consistency": lat15.mean()}

# error detection on the 3B self-consistency answers
f1 = Xt[:, ALL_FEATURES.index("f1_top_share")]
oof = np.zeros(len(yc))
for tr, va in StratifiedKFold(5, shuffle=True, random_state=0).split(Xc, yc):
    oof[va] = Gate(ALL_FEATURES).fit(Xc[tr], yc[tr]).raw(Xc[va])
gate = Gate(ALL_FEATURES).fit(Xc, yc)
gate.platt = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(oof).reshape(-1, 1), yc)
p = gate.predict(Xt)
def auc_ci(s):
    v = M.bootstrap_ci(lambda i: roc_auc_score(yt[i], s[i]) if len(set(yt[i])) > 1 else np.nan, len(yt), n_boot=2000)
    return [100 * x for x in v]
out["AUROC"] = {"execution consistency": auc_ci(f1), "gate (trained on calib)": auc_ci(p)}
b = np.linspace(0, 1, 11); idx = np.clip(np.digitize(p, b) - 1, 0, 9)
out["ECE_gate"] = 100 * sum(abs(p[idx == k].mean() - yt[idx == k].mean()) * (idx == k).mean() for k in range(10) if (idx == k).any())

# answer/abstain on 3B-SC vs. best reported policies: RS_lambda with threshold chosen on calib (out-of-fold)
pc = gate.platt.predict_proba(_logit(oof).reshape(-1, 1))[:, 1]
rs = {}
for lam in (1, 5, 10):
    best = max(np.unique(np.r_[0, pc]), key=lambda t: ((pc >= t) & (yc == 1)).sum() - lam * ((pc >= t) & (yc == 0)).sum())
    a = p >= best
    rs[lam] = dict(tau=float(best), answered=float(a.mean()), rs=float(((a & (yt == 1)).sum() - lam * (a & (yt == 0)).sum()) / len(yt)))
out["answer_abstain_3B_SC"] = rs

# cost-matched comparison: cascade 1.5B -> 3B greedy using the paper's gate, escalating a share r
sg = Gate.load(f"{R}/gates/{SM}.seed0/gate.pkl")
Xs, ys, _, ks = matrix([sm[q] for q in qids], ALL_FEATURES, "orig")
ps = sg.predict(Xs)
casc = []
for r in (0.1, 0.2, 0.3, 0.5, 0.7, 1.0):
    k = int(round(r * len(ps))); esc = np.zeros(len(ps), bool); esc[np.argsort(ps)[:k]] = True
    acc = np.where(esc, y3, ys).mean(); lat = (lat15 + esc * lat3).mean()
    casc.append(dict(rate=r, EX=100 * acc, latency=lat))
out["cascade_1.5B_to_3B"] = casc
json.dump(out, open(f"{R}/analysis/sc3b_baseline.json", "w"), indent=1, default=float)

print("# 3B self-consistency baseline (BIRD Mini-Dev test, original labels)\n")
print(f"n = {out['n']}\n\n| system | EX % | mean latency (s) |\n|---|---|---|")
print(f"| 1.5B self-consistency (B2) | {out['EX']['1.5B self-consistency (B2)']:.1f} | {lat15.mean():.1f} |")
print(f"| 3B greedy + repair (B3) | {out['EX']['3B greedy (B3)']:.1f} | {lat3.mean():.1f} |")
print(f"| 3B self-consistency (greedy + 4 samples) | {out['EX']['3B self-consistency']:.1f} | {lat_sc.mean():.1f} |")
for c in casc:
    print(f"| cascade 1.5B→3B, gate, {int(100*c['rate'])}% escalated | {c['EX']:.1f} | {c['latency']:.1f} |")
e = out["EX_sc_minus_greedy"]
print(f"\n3B self-consistency − 3B greedy: {e[0]:+.1f} [{e[1]:+.1f}, {e[2]:+.1f}] points\n")
print("| signal on 3B-SC answers | AUROC [95% CI] |\n|---|---|")
for k, v in out["AUROC"].items():
    print(f"| {k} | {v[0]:.1f} [{v[1]:.1f}, {v[2]:.1f}] |")
print(f"\nGate ECE (10 bins): {out['ECE_gate']:.1f}\n")
print("| λ | τ (calib) | answered | RS_λ |\n|---|---|---|---|")
for lam, v in rs.items():
    print(f"| {lam} | {v['tau']:.2f} | {100*v['answered']:.1f}% | {v['rs']:+.3f} |")
