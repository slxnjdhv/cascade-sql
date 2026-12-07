"""Utility-aware (expected-gain) escalation, requested in review.

The small-model gate gives p_s = P(small answer correct | x). A low p_s does not imply that escalation helps,
so we also estimate, BEFORE running the large model, q_L = P(large answer correct | x) from the same
small-side features plus p_s. With utility +1 (correct), -lam (wrong), 0 (abstain), -kappa per escalation:

  U(answer)   = p_s (1 + lam) - lam
  U(abstain)  = 0
  U(escalate) = E[ max(p_2 (1 + lam) - lam, 0) | x ] - kappa
where p_2 is the post-escalation gate. Because the system may still abstain after seeing the large answer,
escalation carries option value: max(E[.], 0) would underestimate it (Jensen). We therefore estimate the
expected post-escalation value directly, by regressing its realised value on the calibration split
(out-of-fold p_2) on the pre-escalation features (ridge regression, out-of-fold on calib).

The policy takes the action with the largest expected utility; no threshold is tuned. After escalation,
the large answer is shown iff the post-escalation gate p_2 (three_way.stage2_features) satisfies
p_2 (1 + lam) - lam > 0. q_L and p_2 are logistic regressions fitted on the calibration split (the large
model was run only on calib and test); q_L is Platt-free because logistic regression on held-out-like
features is already close to calibrated, which we check (ECE reported).

Also: escalation ranked by expected gain g = q_L - p_s (accuracy objective) vs. ranked by p_s alone.

usage: PYTHONPATH=src python scripts/utility_escalation.py > results/analysis/utility_escalation.md
"""
import importlib.util
import json
import os

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from cascade_sql import metrics as M
from cascade_sql import policy as P
from cascade_sql.evaluate import load, matrix
from cascade_sql.features import ALL_FEATURES
from cascade_sql.gate import Gate

spec = importlib.util.spec_from_file_location("tw", os.path.join(os.path.dirname(__file__), "three_way.py"))
tw = importlib.util.module_from_spec(spec); spec.loader.exec_module(tw)

R, LG, KAPPA, NB = "results", "qwen-coder-3b-mlx", 0.1, 2000
RATES = tuple(np.linspace(0, 1, 21))
mk = lambda: make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(),
                           LogisticRegression(C=1.0, max_iter=3000))
Lca = {r["qid"]: r for r in load(R, LG, "calib", 0).values()}
Lte = {r["qid"]: r for r in load(R, LG, "test_b", 0).values()}


def kept(recs, label="orig"):
    X, y, _, k = matrix(recs, ALL_FEATURES, label)
    return X, y, [r for r, kk in zip(recs, k) if kk]


def area(s, lc, gc):
    return P.curve_area(P.escalation_curve(s, lc, gc, RATES))


def run(local, seed):
    gate = Gate.load(f"{R}/gates/{local}.seed{seed}/gate.pkl")
    Xc, yc, rc = kept(list(load(R, local, "calib", seed).values()))
    Xt, yt, rt = kept(list(load(R, local, "test_b", seed).values()))
    pc, pt = gate.predict(Xc), gate.predict(Xt)
    yLc = np.array([Lca[r["qid"]]["labels"]["orig"] or 0 for r in rc])
    yLt = np.array([Lte[r["qid"]]["labels"]["orig"] or 0 for r in rt])
    # pre-escalation predictor of large-model correctness
    Zc, Zt = np.column_stack([Xc, pc]), np.column_stack([Xt, pt])
    qLc = np.zeros(len(yLc))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(Zc, yLc):
        qLc[b] = mk().fit(Zc[a], yLc[a]).predict_proba(Zc[b])[:, 1]
    qLt = mk().fit(Zc, yLc).predict_proba(Zt)[:, 1]
    # post-escalation gate (as in three_way.py)
    S2c, S2t = tw.stage2_features(rc, Lca, pc), tw.stage2_features(rt, Lte, pt)
    p2c = np.zeros(len(yLc))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(S2c, yLc):
        p2c[b] = tw.model().fit(S2c[a], yLc[a]).predict_proba(S2c[b])[:, 1]
    p2t = tw.model().fit(S2c, yLc).predict_proba(S2t)[:, 1]
    rg = lambda: make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(), Ridge(alpha=1.0))
    out = {"local": local, "seed": seed}
    qL_auc = M.bootstrap_ci(lambda i: roc_auc_score(yLt[i], qLt[i]), len(yLt), n_boot=NB)
    qq = M.signal_quality(qLt, yLt)
    out["qL"] = {"auroc": qL_auc, "ece": qq["ece"], "brier": qq["brier"]}
    print(f"\n## {local}, seed {seed} (test n={len(yt)})\n")
    print(f"- pre-escalation predictor of 3B correctness q_L: AUROC {100*qL_auc[0]:.1f} [{100*qL_auc[1]:.1f}, {100*qL_auc[2]:.1f}], "
          f"ECE {100*qq['ece']:.1f}, Brier {100*qq['brier']:.1f}")
    # (a) budgeted escalation ranked by expected gain
    gain = qLt - pt
    a_g, a_p = area(-gain, yt, yLt), area(pt, yt, yLt)   # escalate lowest score first: -gain
    d = M.bootstrap_ci(lambda i: area(-gain[i], yt[i], yLt[i]) - area(pt[i], yt[i], yLt[i]), len(yt), n_boot=NB)
    print(f"- escalation area: ranked by expected gain {a_g:.3f} vs. by gate p_s {a_p:.3f}; "
          f"difference {d[0]:+.4f} [{d[1]:+.4f}, {d[2]:+.4f}]")
    for r_ in (0.1, 0.2, 0.3):
        ex_g = P.escalation_curve(-gain, yt, yLt, (r_,))[0]["ex"]; ex_p = P.escalation_curve(pt, yt, yLt, (r_,))[0]["ex"]
        print(f"  - at {int(r_*100)}% escalation: EX {100*ex_g:.1f} (gain) vs {100*ex_p:.1f} (gate)")
    out["area"] = {"gain": a_g, "gate": a_p, "diff": d}
    # (b) expected-utility policy, no tuned thresholds
    print("\n| λ | policy | correct | escalate | abstain | wrong | RS1 | RS5 | RS10 |\n|---|---|---|---|---|---|---|---|---|")
    for lam in (1, 5, 10):
        Ua = pt * (1 + lam) - lam
        vc = np.maximum(p2c * (1 + lam) - lam, 0)           # realised post-escalation value on calib (out-of-fold)
        Ue = np.clip(rg().fit(Zc, vc).predict(Zt), 0, None) - KAPPA
        act = np.where((Ua >= Ue) & (Ua >= 0), 0, np.where(Ue > 0, 1, 2))   # 0 answer, 1 escalate, 2 abstain
        show = (act == 1) & (p2t * (1 + lam) - lam > 0)
        corr = ((act == 0) & (yt == 1)) | (show & (yLt == 1))
        wrong = ((act == 0) & (yt == 0)) | (show & (yLt == 0))
        rs = {l: (corr.sum() - l * wrong.sum()) / len(yt) for l in (1, 5, 10)}
        print(f"| {lam} | expected utility | {100*corr.mean():.1f} | {100*(act==1).mean():.1f} | {100*(1-corr.mean()-wrong.mean()):.1f} | "
              f"{100*wrong.mean():.1f} | {rs[1]:+.3f} | {rs[5]:+.3f} | {rs[10]:+.3f} |")
        out[f"eu_l{lam}"] = {"correct": float(corr.mean()), "escalate": float((act == 1).mean()),
                             "wrong": float(wrong.mean()), **{f"rs{l}": float(v) for l, v in rs.items()}}
        if lam == 1:
            sc = corr.astype(float) - wrong.astype(float)
            out["eu_l1_scores"] = sc.tolist()
    return out


res = [run("qwen-coder-1.5b-mlx", 0), run("qwen-coder-1.5b-mlx", 1), run("qwen-coder-0.5b-mlx", 0)]
json.dump(res, open(f"{R}/analysis/utility_escalation.json", "w"), indent=1, default=float)
