"""Additional baselines requested in editorial feedback (computed from saved outputs; no new generation).

Scores (higher = more confident that the returned query is correct):
* semantic entropy, discrete (Farquhar et al., Nature 2024): entropy of the empirical distribution of
  the five candidates over execution-result clusters (each failed candidate is its own cluster);
* semantic entropy, probability-weighted (Kuhn et al., ICLR 2023): cluster probabilities are the
  normalised sequence probabilities exp(n_tokens * mean_logprob) summed within each cluster;
* learned post-generation scorer in the style of FrugalGPT (Chen et al. 2023): a logistic regression on
  TF-IDF features of the question and the returned SQL, fitted on g_train and Platt-calibrated on calib.

Escalation ties (scores with few distinct values) are broken by a fixed random draw (policy.budget_decisions, seed 0).
Also conformal risk control (Angelopoulos et al., ICLR 2024) for the answer/abstain policy, controlling the
share of all questions that are answered wrongly.

usage: PYTHONPATH=src python scripts/extra_baselines.py > results/analysis/extra_baselines.md
"""
import json
import math
from collections import defaultdict

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline

from cascade_sql import metrics as M
from cascade_sql import policy as P
from cascade_sql.evaluate import load, matrix
from cascade_sql.features import ALL_FEATURES
from cascade_sql.gate import Gate, _logit

R = "results"
SM, SM05, LG = "qwen-coder-1.5b-mlx", "qwen-coder-0.5b-mlx", "qwen-coder-3b-mlx"
RATES = tuple(np.linspace(0, 1, 21))
NB = 2000


def entropy(ps):
    ps = np.asarray([p for p in ps if p > 0], float)
    ps = ps / ps.sum()
    return float(-(ps * np.log(ps)).sum())


def sem_entropy(rec, weighted, executing_only=False):
    """Entropy over execution-result clusters of the five candidates.
    weighted: cluster mass = sum of length-normalised sequence probabilities exp(mean token log-prob),
    following Kuhn et al. (unnormalised sequence probabilities would let the shortest candidate dominate).
    executing_only: ignore candidates that fail to execute; if none executes, return the maximum, log(5).
    Otherwise each failed candidate forms its own cluster."""
    clusters = defaultdict(float)
    for i, c in enumerate(rec["candidates"]):
        ok = c.get("exec_ok") and c.get("result_hash") is not None
        if executing_only and not ok:
            continue
        lp = c.get("logprob")
        w = math.exp(lp if lp is not None else -5.0) if weighted else 1.0
        clusters[c["result_hash"] if ok else f"fail{i}"] += w
    if not clusters:
        return math.log(len(rec["candidates"]))
    return entropy(list(clusters.values()))


def text(rec):
    return rec["question"] + " [EVIDENCE] " + (rec.get("evidence") or "") + " [SQL] " + (rec.get("chosen_sql") or "")


def kept(recs, label="orig"):
    _, y, _, k = matrix(recs, ALL_FEATURES, label)
    return [r for r, kk in zip(recs, k) if kk], y


def fit_frugal(tr, ca):
    rtr, ytr = kept(tr)
    rca, yca = kept(ca)
    clf = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=20000, sublinear_tf=True),
                        LogisticRegression(C=1.0, max_iter=2000))
    clf.fit([text(r) for r in rtr], ytr)
    platt = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(clf.predict_proba([text(r) for r in rca])[:, 1]).reshape(-1, 1), yca)
    return lambda recs: platt.predict_proba(_logit(clf.predict_proba([text(r) for r in recs])[:, 1]).reshape(-1, 1))[:, 1]


def area(s, lc, gc):
    return P.curve_area(P.escalation_curve(s, lc, gc, RATES))


def scores_for(recs, gate, frugal):
    X, y, _, k = matrix(recs, ALL_FEATURES, "orig")
    rk = [r for r, kk in zip(recs, k) if kk]
    return rk, y, {
        "Hybrid gate (ours)": gate.predict(X),
        "Execution consistency": X[:, ALL_FEATURES.index("f1_top_share")],
        "Semantic entropy (discrete)": -np.array([sem_entropy(r, False) for r in rk]),
        "Semantic entropy (discrete, executing only)": -np.array([sem_entropy(r, False, True) for r in rk]),
        "Semantic entropy (prob.-weighted)": -np.array([sem_entropy(r, True) for r in rk]),
        "Executable share": X[:, ALL_FEATURES.index("f6_exec_ok")],
        "Learned text scorer (FrugalGPT-style)": frugal(rk),
        "SAC-Prod": np.nan_to_num(X[:, ALL_FEATURES.index("l_sac_prod")], nan=0.0),
    }


def crc_threshold(p, y, alpha, grid=np.linspace(1, 0, 201)):
    """Conformal risk control for L(tau) = 1[p >= tau and wrong] (non-decreasing as tau falls):
    loosest tau with (sum L + 1) / (n + 1) <= alpha."""
    n, best = len(p), float("inf")
    for tau in grid:
        if (((p >= tau) & (y == 0)).sum() + 1) / (n + 1) <= alpha:
            best = tau
        else:
            break
    return best


out = {}
print("# Additional baselines (1.5B -> 3B unless noted; original labels)\n")
for seed, local in ((0, SM), (1, SM), (0, SM05)):
    gate = Gate.load(f"{R}/gates/{local}.seed{seed}/gate.pkl")
    tr = list(load(R, local, "g_train", seed).values())
    ca = list(load(R, local, "calib", seed).values())
    te = list(load(R, local, "test_b", seed).values())
    frugal = fit_frugal(tr, ca)
    L = {r["qid"]: r for r in load(R, LG, "test_b", 0).values()}
    rk, y, S = scores_for(te, gate, frugal)
    gc = np.array([L[r["qid"]]["labels"]["orig"] or 0 for r in rk])
    g = S["Hybrid gate (ours)"]
    print(f"\n## {local}, seed {seed}, BIRD Mini-Dev test (n={len(y)})\n")
    print("| signal | AUROC [95% CI] | AUPRC(wrong) | ECE | Brier | area | area − gate [95% CI] |\n|---|---|---|---|---|---|---|")
    for name, s in S.items():
        auc = M.bootstrap_ci(lambda i: roc_auc_score(y[i], s[i]), len(y), n_boot=NB)
        ar = area(s, y, gc)
        if name == "Hybrid gate (ours)":
            d = ("–", "", "")
            dtxt = "–"
        else:
            d = M.bootstrap_ci(lambda i: area(s[i], y[i], gc[i]) - area(g[i], y[i], gc[i]), len(y), n_boot=NB)
            dtxt = f"{d[0]:+.4f} [{d[1]:+.4f}, {d[2]:+.4f}]"
        q = M.signal_quality(s, y)
        is_prob = name.startswith(("Hybrid", "Learned", "Execution consistency"))
        f = lambda v: f"{100 * v:.1f}" if (is_prob and v == v) else "-"
        print(f"| {name} | {100 * auc[0]:.1f} [{100 * auc[1]:.1f}, {100 * auc[2]:.1f}] | {100 * q['auprc_wrong']:.1f} | "
              f"{f(q['ece'])} | {f(q['brier'])} | {ar:.3f} | {dtxt} |")
        out[f"{local}.s{seed}.{name}"] = {"auroc": auc, "area": ar, "d_area": None if name.startswith("Hybrid") else d}

    if local == SM and seed == 0:
        # conformal risk control vs Clopper-Pearson certificate on the same gate
        Xc, yc, _, _ = matrix(ca, ALL_FEATURES, "orig")
        pc = gate.predict(Xc)
        print("\n### Conformal risk control of the wrong-answer rate (answer/abstain, gate score)\n")
        print("| target α (share of all questions answered wrongly) | τ | calib coverage | test coverage | test wrong rate |")
        print("|---|---|---|---|---|")
        for a in (0.05, 0.10, 0.15):
            tau = crc_threshold(pc, yc, a)
            ans = g >= tau
            print(f"| {a:.2f} | {tau:.3f} | {(pc >= tau).mean():.3f} | {ans.mean():.3f} | {((ans) & (y == 0)).mean():.3f} |")
            out[f"crc.{a}"] = {"tau": tau, "test_cov": float(ans.mean()), "test_wrong": float((ans & (y == 0)).mean())}
        # exchangeable control: random halves of the test split
        rng = np.random.default_rng(0)
        print("\nExchangeable control (500 random halves of the test split, calibrate on one half):\n")
        for a in (0.05, 0.10, 0.15):
            viol, covs, wr = [], [], []
            for _ in range(500):
                idx = rng.permutation(len(y)); h = len(y) // 2
                c_, t_ = idx[:h], idx[h:]
                tau = crc_threshold(g[c_], y[c_], a)
                ans = g[t_] >= tau
                w = (ans & (y[t_] == 0)).mean()
                viol.append(w > a); covs.append(ans.mean()); wr.append(w)
            print(f"- α={a:.2f}: mean held-out wrong rate {np.mean(wr):.3f} (CRC bounds this mean), "
                  f"share of splits above α {np.mean(viol):.3f}, mean coverage {np.mean(covs):.3f}")
            out[f"crc_x.{a}"] = {"mean_wrong": float(np.mean(wr)), "viol": float(np.mean(viol)), "cov": float(np.mean(covs))}

# Spider transfer (BIRD-trained gate and scorer)
gate = Gate.load(f"{R}/gates/{SM}.seed0/gate.pkl")
frugal = fit_frugal(list(load(R, SM, "g_train", 0).values()), list(load(R, SM, "calib", 0).values()))
sp = list(load(R, SM, "spider_dev", 0).values())
rk, y, S = scores_for(sp, gate, frugal)
print(f"\n## Spider dev transfer (n={len(y)}): AUROC\n")
print("| signal | AUROC [95% CI] |\n|---|---|")
for name, s in S.items():
    auc = M.bootstrap_ci(lambda i: roc_auc_score(y[i], s[i]), len(y), n_boot=NB)
    print(f"| {name} | {100 * auc[0]:.1f} [{100 * auc[1]:.1f}, {100 * auc[2]:.1f}] |")
    out[f"spider.{name}"] = {"auroc": auc}

json.dump(out, open(f"{R}/analysis/extra_baselines.json", "w"), indent=1, default=float)
