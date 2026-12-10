"""Accuracy, coverage, escalation, measured latency, reliability and escalation-cost-adjusted utility for every
system on one device (1.5B -> 3B, test_b seed 0, original labels).
U_kappa = RS_1 - kappa * (share of questions on which the larger model is called), for kappa = 0.1 and 0.3; this
charges every large-model call, whether it comes from escalation or from running the larger model directly.
Latencies are logged per-question wall-clock means unless marked 'est' (cost-model estimate).
usage: PYTHONPATH=src python scripts/pareto_utility.py  -> results/analysis/pareto_utility.{md,json}"""
import importlib.util
import json
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from cascade_sql import policy as P
from cascade_sql.evaluate import load, matrix
from cascade_sql.features import ALL_FEATURES
from cascade_sql.gate import Gate

spec = importlib.util.spec_from_file_location("tw", os.path.join(os.path.dirname(__file__), "three_way.py"))
tw = importlib.util.module_from_spec(spec); spec.loader.exec_module(tw)
R, SM, LG, KAPPA = "results", "qwen-coder-1.5b-mlx", "qwen-coder-3b-mlx", 0.1
mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
Lca = {r["qid"]: r for r in load(R, LG, "calib", 0).values()}
Lte = {r["qid"]: r for r in load(R, LG, "test_b", 0).values()}
SC = {r["qid"]: r for r in load(R, "qwen-coder-3b-sc-mlx", "test_b", 0).values()}
gate = Gate.load(f"{R}/gates/{SM}.seed0/gate.pkl")
ca = list(load(R, SM, "calib", 0).values()); te = list(load(R, SM, "test_b", 0).values())
Xc, yc, _, kc = matrix(ca, ALL_FEATURES, "orig"); ca = [r for r, k in zip(ca, kc) if k]
Xt, yt, _, kt = matrix(te, ALL_FEATURES, "orig"); te = [r for r, k in zip(te, kt) if k]
p1c, p1t = gate.predict(Xc), gate.predict(Xt)
yLc = np.array([Lca[r["qid"]]["labels"]["orig"] or 0 for r in ca])
yLt = np.array([Lte[r["qid"]]["labels"]["orig"] or 0 for r in te])
ySC = np.array([SC[r["qid"]]["labels"]["orig"] or 0 for r in te])
ls = np.array([r["latency_s"] for r in te]); lL = np.array([Lte[r["qid"]]["latency_s"] for r in te])
lSC = np.array([SC[r["qid"]]["latency_s"] for r in te])
n = len(yt)
rows = []


def add(name, correct, wrong, esc, lat, kind="measured", large=None):
    c, w, e = correct.mean(), wrong.mean(), esc.mean()
    rs1 = c - w
    lc = e if large is None else large
    rows.append({"system": name, "ex": 100 * c, "coverage": 100 * (c + w), "sel_acc": 100 * c / max(c + w, 1e-9),
                 "escalation": 100 * e, "large_calls": 100 * lc, "latency": float(lat), "lat_kind": kind, "rs1": rs1,
                 "u": rs1 - 0.1 * lc, "u3": rs1 - 0.3 * lc})


z = np.zeros(n, bool); one = np.ones(n, bool)
add("B2: 1.5B self-consistency", yt == 1, yt == 0, z, ls.mean())
add("B3: 3B greedy", yLt == 1, yLt == 0, z, lL.mean(), large=1.0)
add("B11: 3B self-consistency", ySC == 1, ySC == 0, z, lSC.mean(), large=1.0)
for rate in (0.1, 0.2, 0.3, 0.5, 0.7):
    d = P.budget_decisions(p1t, rate) == P.ESCALATE
    fin = np.where(d, yLt, yt)
    add(f"Cascade, gate, {int(rate*100)}% escalated", fin == 1, fin == 0, d, (ls + d * lL).mean())
# answer/abstain (small model only), lambda = 1
tau = P.choose_answer_abstain(p1c, yc, 1)["tau"]; a = p1t >= tau
add("1.5B answer/abstain (λ=1)", a & (yt == 1), a & (yt == 0), z, ls.mean())
# two-stage, lambda = 1
Zc = tw.stage2_features(ca, Lca, p1c); p2c = np.zeros(len(yLc))
for i, j in StratifiedKFold(5, shuffle=True, random_state=0).split(Zc, yLc):
    p2c[j] = mk().fit(Zc[i], yLc[i]).predict_proba(Zc[j])[:, 1]
m2 = mk().fit(Zc, yLc)
g1 = np.unique(np.concatenate([[np.inf], np.quantile(p1c, np.linspace(0, 1, 51))]))
g2 = np.unique(np.concatenate([[-np.inf, np.inf], np.quantile(p2c, np.linspace(0, 1, 51))]))
t1, t2 = max(((x, y) for x in g1 for y in g2), key=lambda t: tw.utility(p1c, p2c, yc, yLc, t[0], t[1], 1, KAPPA)["utility"])
p2t = m2.predict_proba(tw.stage2_features(te, Lte, p1t))[:, 1]
ans = p1t >= t1; show = (~ans) & (p2t >= t2)
add("Two-stage cascade (λ=1)", (ans & (yt == 1)) | (show & (yLt == 1)), (ans & (yt == 0)) | (show & (yLt == 0)), ~ans,
    (ls + (~ans) * lL).mean())
# B8: 3B + own gate, lambda = 1
spec2 = importlib.util.spec_from_file_location("pr", os.path.join(os.path.dirname(__file__), "paired_reliability.py"))


def z3(recs, L):
    out = []
    for r in recs:
        c = L[r["qid"]]["candidates"][L[r["qid"]]["chosen_index"]]; lp = c.get("logprob")
        out.append([float(c["exec_ok"]), float(bool(c.get("empty"))), float(bool(c.get("repaired"))), lp if lp is not None else -5.0])
    return np.array(out)


Z3c = z3(ca, Lca); oof = np.zeros(len(yLc))
for i, j in StratifiedKFold(5, shuffle=True, random_state=0).split(Z3c, yLc):
    oof[j] = mk().fit(Z3c[i], yLc[i]).predict_proba(Z3c[j])[:, 1]
a3 = mk().fit(Z3c, yLc).predict_proba(z3(te, Lte))[:, 1] >= P.choose_answer_abstain(oof, yLc, 1)["tau"]
add("B8: 3B + own gate (λ=1)", a3 & (yLt == 1), a3 & (yLt == 0), z, lL.mean(), large=1.0)
# B11 gated (from sc3b_baseline.json: answered share and RS_1 at lambda = 1)
s = json.load(open(f"{R}/analysis/sc3b_baseline.json"))["answer_abstain_3B_SC"]["1"]
c = (s["answered"] + s["rs"]) / 2; w = s["answered"] - c
rows.append({"system": "B11 + gate (λ=1)", "ex": 100 * c, "coverage": 100 * s["answered"], "sel_acc": 100 * c / s["answered"],
             "escalation": 0.0, "large_calls": 100.0, "latency": float(lSC.mean()), "lat_kind": "measured", "rs1": s["rs"],
             "u": s["rs"] - 0.1, "u3": s["rs"] - 0.3})
# estimated points from the adaptive-sampling replay
ad = json.load(open(f"{R}/analysis/adaptive_sampling.json"))
g = ad[f"{SM}.greedy"]; e1 = ad[f"{SM}.exec1"]
rows.append({"system": "B1: 1.5B greedy", "ex": 100 * g["ex"], "coverage": 100.0, "sel_acc": 100 * g["ex"], "escalation": 0.0,
             "large_calls": 0.0, "latency": g["lat"], "lat_kind": "est", "rs1": 2 * g["ex"] - 1, "u": 2 * g["ex"] - 1, "u3": 2 * g["ex"] - 1})
rows.append({"system": "Cascade, exec1 stopping, 30% escalated", "ex": 100 * e1["ex30"], "coverage": 100.0, "sel_acc": 100 * e1["ex30"],
             "escalation": 30.0, "large_calls": 30.0, "latency": e1["lat30"], "lat_kind": "est", "rs1": 2 * e1["ex30"] - 1,
             "u": 2 * e1["ex30"] - 1 - 0.1 * 0.3, "u3": 2 * e1["ex30"] - 1 - 0.3 * 0.3})
json.dump(rows, open(f"{R}/analysis/pareto_utility.json", "w"), indent=1)
with open(f"{R}/analysis/pareto_utility.md", "w") as f:
    f.write(f"# Systems on one device (1.5B→3B, test_b seed 0, orig labels, n={n}); U_k = RS1 − k·(large-model calls)\n\n"
            "| system | EX % | coverage % | selective acc % | escalated % | 3B calls % | mean latency (s) | RS1 | U_0.1 | U_0.3 |\n|---|---|---|---|---|---|---|---|---|---|\n")
    for r in rows:
        f.write(f"| {r['system']} | {r['ex']:.1f} | {r['coverage']:.1f} | {r['sel_acc']:.1f} | {r['escalation']:.0f} | "
                f"{r['large_calls']:.0f} | {r['latency']:.1f}{'*' if r['lat_kind']=='est' else ''} | {r['rs1']:+.3f} | {r['u']:+.3f} | {r['u3']:+.3f} |\n")
    f.write("\n* estimated from the fitted cost model; all other latencies are logged wall-clock means.\n")
print(open(f"{R}/analysis/pareto_utility.md").read())
