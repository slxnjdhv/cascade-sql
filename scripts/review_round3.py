"""Analyses requested in the third review round (all from saved outputs; no new generation).

1. Simplified gate on execution + consistency features only.
2. Calibration: uncalibrated logistic gate vs Platt vs isotonic (fitted on calib); ECE (15 bins), Brier,
   negative log-likelihood, calibration slope/intercept, area under the risk-coverage curve (AURC).
3. Independent certification protocol: the calibration split is divided at random into C1 (Platt fit)
   and C2 (certification) 200 times; Clopper-Pearson (selective risk = error rate among answered) and
   conformal risk control (marginal risk = share of all questions answered wrongly) are both evaluated
   on the test split under BOTH risk definitions.
4. Database-clustered bootstrap (resampling databases, then questions) for the main comparisons, and
   Holm correction over the family of escalation-area comparisons gate vs. each baseline.
usage: PYTHONPATH=src python scripts/review_round3.py > results/analysis/review_round3.md
"""
import importlib.util
import json
import os

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from cascade_sql import metrics as M
from cascade_sql import policy as P
from cascade_sql.evaluate import load, matrix
from cascade_sql.features import ALL_FEATURES, FEATURE_GROUPS
from cascade_sql.gate import Gate, _logit, cp_upper, risk_threshold

R, LG = "results", "qwen-coder-3b-mlx"
RATES = tuple(np.linspace(0, 1, 21))
rng0 = np.random.default_rng(0)
spec = importlib.util.spec_from_file_location("xb", os.path.join(os.path.dirname(__file__), "extra_baselines.py"))
xb_src = open(spec.origin).read().split("\nout = {}\n")[0]
XB = {}; exec(compile(xb_src, "xb", "exec"), XB)


def kept(recs, feats=ALL_FEATURES):
    X, y, _, k = matrix(recs, feats, "orig")
    return X, y, [r for r, kk in zip(recs, k) if kk]


def area(s, lc, gc):
    return P.curve_area(P.escalation_curve(s, lc, gc, RATES))


def nll(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def slope_intercept(p, y):
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(p).reshape(-1, 1), y)
    return float(lr.coef_[0][0]), float(lr.intercept_[0])


def aurc(p, y):
    o = np.argsort(-p)
    err = (y[o] == 0).astype(float)
    return float((np.cumsum(err) / np.arange(1, len(y) + 1)).mean())


def boot_p(stat, n, groups=None, nb=2000, seed=0):
    """Two-sided bootstrap p-value and CI; groups -> cluster bootstrap over groups."""
    rng = np.random.default_rng(seed)
    v0 = stat(np.arange(n))
    vals = []
    if groups is None:
        for _ in range(nb):
            vals.append(stat(rng.integers(0, n, n)))
    else:
        ug = np.unique(groups); idx_by = {g: np.where(groups == g)[0] for g in ug}
        for _ in range(nb):
            gs = rng.choice(ug, len(ug), replace=True)
            vals.append(stat(np.concatenate([idx_by[g] for g in gs])))
    vals = np.array(vals)
    p = 2 * min((vals <= 0).mean(), (vals >= 0).mean())
    return float(v0), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)), float(min(1.0, p))


out = {}
print("# Third review round: additional analyses (original labels)\n")

# ---------------------------------------------------------------- 1 + 2
for local, seed in (("qwen-coder-1.5b-mlx", 0), ("qwen-coder-1.5b-mlx", 1), ("qwen-coder-0.5b-mlx", 0)):
    tr = list(load(R, local, "g_train", seed).values()); ca = list(load(R, local, "calib", seed).values())
    te = list(load(R, local, "test_b", seed).values())
    L = {r["qid"]: r for r in load(R, LG, "test_b", 0).values()}
    Xtr, ytr, _ = kept(tr); Xca, yca, _ = kept(ca); Xte, yte, rte = kept(te)
    gc = np.array([L[r["qid"]]["labels"]["orig"] or 0 for r in rte])
    full = Gate.load(f"{R}/gates/{local}.seed{seed}/gate.pkl"); pf = full.predict(Xte)
    fe = FEATURE_GROUPS["execution"] + FEATURE_GROUPS["consistency"]
    ix = [ALL_FEATURES.index(f) for f in fe]
    simp = Gate(features=fe).fit(Xtr[:, ix], ytr).calibrate(Xca[:, ix], yca); ps = simp.predict(Xte[:, ix])
    d = boot_p(lambda i: area(ps[i], yte[i], gc[i]) - area(pf[i], yte[i], gc[i]), len(yte))
    q = M.signal_quality(ps, yte)
    print(f"\n## {local} seed {seed}\n")
    print(f"**Simplified gate (execution + consistency, {len(fe)} features):** AUROC {100*roc_auc_score(yte, ps):.1f} "
          f"(full {100*roc_auc_score(yte, pf):.1f}), ECE {100*q['ece']:.1f}, Brier {100*q['brier']:.1f}; "
          f"escalation area {area(ps, yte, gc):.3f} vs full {area(pf, yte, gc):.3f}, difference {d[0]:+.4f} [{d[1]:+.4f}, {d[2]:+.4f}]\n")
    out[f"simple.{local}.{seed}"] = {"auroc": roc_auc_score(yte, ps), "ece": q["ece"], "brier": q["brier"], "d_area": d}
    # calibration variants of the full gate
    raw_ca, raw_te = full.raw(Xca), full.raw(Xte)
    iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4).fit(raw_ca, yca)
    variants = {"uncalibrated": raw_te, "Platt (paper)": pf, "isotonic": iso.predict(raw_te)}
    print("| gate calibration | AUROC | ECE | Brier | NLL | slope | intercept | AURC |\n|---|---|---|---|---|---|---|---|")
    for nm, p in variants.items():
        q = M.signal_quality(p, yte); s_, i_ = slope_intercept(p, yte)
        print(f"| {nm} | {100*roc_auc_score(yte, p):.1f} | {100*q['ece']:.1f} | {100*q['brier']:.1f} | {nll(p, yte):.3f} | "
              f"{s_:.2f} | {i_:+.2f} | {aurc(p, yte):.3f} |")
        out[f"calib.{local}.{seed}.{nm}"] = {"ece": q["ece"], "brier": q["brier"], "nll": nll(p, yte), "slope": s_, "intercept": i_, "aurc": aurc(p, yte)}
    # AURC of the main baselines (risk-coverage view)
    sc = {"Execution consistency": Xte[:, ALL_FEATURES.index("f1_top_share")],
          "SAC-Prod": np.nan_to_num(Xte[:, ALL_FEATURES.index("l_sac_prod")], nan=0.0),
          "Semantic entropy (discrete)": -np.array([XB["sem_entropy"](r, False) for r in rte])}
    print("\nAURC (lower is better): " + "; ".join(f"{k} {aurc(v + 1e-9 * rng0.random(len(v)), yte):.3f}" for k, v in sc.items())
          + f"; gate {aurc(pf, yte):.3f}; oracle {aurc(yte.astype(float), yte):.3f}")
    # calibration by difficulty
    diff = np.array([r.get("difficulty") or "" for r in rte])
    if (diff != "").any():
        print("\nECE of the gate by difficulty: " + "; ".join(
            f"{d_} {100*M.signal_quality(pf[diff == d_], yte[diff == d_])['ece']:.1f} (n={int((diff == d_).sum())})"
            for d_ in ("simple", "moderate", "challenging") if (diff == d_).sum() > 0))

# ---------------------------------------------------------------- 3
print("\n## Independent certification protocol (1.5B seed 0; 200 random C1/C2 splits of the calibration split)\n")
local = "qwen-coder-1.5b-mlx"
tr = list(load(R, local, "g_train", 0).values()); ca = list(load(R, local, "calib", 0).values()); te = list(load(R, local, "test_b", 0).values())
Xtr, ytr, _ = kept(tr); Xca, yca, _ = kept(ca); Xte, yte, _ = kept(te)
base = Gate(features=ALL_FEATURES).fit(Xtr, ytr)
rows = {("CP", 0.3): [], ("CP", 0.4): [], ("CRC", 0.05): [], ("CRC", 0.10): [], ("CRC", 0.15): []}
rng = np.random.default_rng(1)
for _ in range(200):
    perm = rng.permutation(len(yca)); h = len(yca) // 2; c1, c2 = perm[:h], perm[h:]
    g = Gate(features=ALL_FEATURES, model=base.model).calibrate(Xca[c1], yca[c1])
    p2, pt = g.predict(Xca[c2]), g.predict(Xte)
    for (meth, a) in rows:
        tau = risk_threshold(p2, yca[c2], a)["tau"] if meth == "CP" else XB["crc_threshold"](p2, yca[c2], a)
        ans = pt >= tau
        cov = ans.mean(); sel = (yte[ans] == 0).mean() if ans.any() else np.nan; marg = (ans & (yte == 0)).mean()
        rows[(meth, a)].append((np.isfinite(tau), cov, sel, marg))
print("| method | target α | risk definition controlled | certified (share of splits) | test coverage | test selective risk | test marginal wrong rate | selective risk > α | marginal rate > α |")
print("|---|---|---|---|---|---|---|---|---|")
for (meth, a), v in rows.items():
    v = np.array(v, float); cert = v[:, 0].astype(bool)
    sel = v[cert, 2]; marg = v[cert, 3]
    print(f"| {'Clopper–Pearson' if meth == 'CP' else 'CRC'} | {a:.2f} | {'selective (among answered)' if meth == 'CP' else 'marginal (all questions)'} | "
          f"{cert.mean():.2f} | {np.nanmean(v[cert, 1]) if cert.any() else 0:.3f} | {np.nanmean(sel) if cert.any() else float('nan'):.3f} | "
          f"{np.nanmean(marg) if cert.any() else float('nan'):.3f} | {np.nanmean(sel > a) if cert.any() else float('nan'):.2f} | {np.nanmean(marg > a) if cert.any() else float('nan'):.2f} |")
    out[f"cert.{meth}.{a}"] = {"cert": float(cert.mean()), "sel": float(np.nanmean(sel)) if cert.any() else None, "marg": float(np.nanmean(marg)) if cert.any() else None}

# ---------------------------------------------------------------- 4
print("\n## Database-clustered bootstrap and Holm correction (1.5B seed 0, test)\n")
gate = Gate.load(f"{R}/gates/{local}.seed0/gate.pkl")
L = {r["qid"]: r for r in load(R, LG, "test_b", 0).values()}
Xte, yte, rte = kept(te); gc = np.array([L[r["qid"]]["labels"]["orig"] or 0 for r in rte]); pf = gate.predict(Xte)
dbs = np.array([r["db_id"] for r in rte])
import pickle
router = pickle.load(open(f"{R}/gates/{local}.seed0/router.pkl", "rb"))
Xp, _, texts, _ = matrix(te, FEATURE_GROUPS["prior"], "orig"); pr = router.predict(texts, Xp)
fr = XB["fit_frugal"](tr, ca)
base_scores = {
    "router (B5)": pr, "random (B4)": None,
    "execution consistency": Xte[:, ALL_FEATURES.index("f1_top_share")],
    "semantic entropy, discrete": -np.array([XB["sem_entropy"](r, False) for r in rte]),
    "semantic entropy, executing only": -np.array([XB["sem_entropy"](r, False, True) for r in rte]),
    "semantic entropy, weighted": -np.array([XB["sem_entropy"](r, True) for r in rte]),
    "executable share": Xte[:, ALL_FEATURES.index("f6_exec_ok")],
    "learned scorer (B10)": fr(rte),
    "SAC-Prod": np.nan_to_num(Xte[:, ALL_FEATURES.index("l_sac_prod")], nan=0.0),
}
fam = []
print("| comparison (gate − baseline, escalation area) | question bootstrap [95% CI] | database-clustered [95% CI] | p (clustered) | Holm-adjusted p |")
print("|---|---|---|---|---|")
for nm, s in base_scores.items():
    if s is None:
        f = lambda i: area(pf[i], yte[i], gc[i]) - ((yte[i] + gc[i]) / 2).mean()
    else:
        f = lambda i, s=s: area(pf[i], yte[i], gc[i]) - area(s[i], yte[i], gc[i])
    q_ = boot_p(f, len(yte)); c_ = boot_p(f, len(yte), groups=dbs)
    fam.append([nm, q_, c_])
ps = np.array([c[2][3] for c in fam]); order = np.argsort(ps); m = len(ps); holm = np.empty(m); run = 0
for rank, i in enumerate(order):
    run = max(run, (m - rank) * ps[i]); holm[i] = min(1.0, run)
for (nm, q_, c_), h in zip(fam, holm):
    print(f"| {nm} | {q_[0]:+.4f} [{q_[1]:+.4f}, {q_[2]:+.4f}] | [{c_[1]:+.4f}, {c_[2]:+.4f}] | {c_[3]:.3f} | {h:.3f} |")
    out[f"holm.{nm}"] = {"d": q_[0], "ci_q": q_[1:3], "ci_db": c_[1:3], "p_db": c_[3], "p_holm": float(h)}
sac = np.nan_to_num(Xte[:, ALL_FEATURES.index("l_sac_prod")], nan=0.0)
for nm, s in (("SAC-Prod", sac), ("execution consistency", Xte[:, ALL_FEATURES.index("f1_top_share")])):
    c_ = boot_p(lambda i: roc_auc_score(yte[i], pf[i]) - roc_auc_score(yte[i], s[i]), len(yte), groups=dbs)
    print(f"\nAUROC gate − {nm}, database-clustered: {100*c_[0]:+.1f} [{100*c_[1]:+.1f}, {100*c_[2]:+.1f}], p={c_[3]:.3f}")
    out[f"auc_db.{nm}"] = c_
json.dump(out, open(f"{R}/analysis/review_round3.json", "w"), indent=1, default=float)
