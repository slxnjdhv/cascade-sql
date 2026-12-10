"""Database-disjoint evaluation of calibration, abstention and escalation: for each BIRD database, the gate is
trained on the gate-training split and Platt-calibrated on the calibration split WITHOUT that database, the
answer/abstain threshold (lambda = 1) and the CRC threshold are chosen on the calibration split without it, and
all are applied to that database's test questions. Pooled over databases (1.5B -> 3B, seed 0, original labels).
usage: PYTHONPATH=src python scripts/lodo_policies.py > results/analysis/lodo_policies.md"""
import numpy as np
from sklearn.metrics import roc_auc_score

from cascade_sql import metrics as M
from cascade_sql import policy as P
from cascade_sql.evaluate import load, matrix
from cascade_sql.features import ALL_FEATURES
from cascade_sql.gate import Gate

R, SM, LG, RATES = "results", "qwen-coder-1.5b-mlx", "qwen-coder-3b-mlx", tuple(np.linspace(0, 1, 21))
L = {r["qid"]: r for r in load(R, LG, "test_b", 0).values()}


def part(split):
    recs = list(load(R, SM, split, 0).values())
    X, y, _, k = matrix(recs, ALL_FEATURES, "orig")
    return X, y, np.array([r["db_id"] for r, kk in zip(recs, k) if kk]), [r["qid"] for r, kk in zip(recs, k) if kk]


def crc_tau(p, y, alpha):  # largest coverage whose conformal bound on the marginal wrong-answer rate is <= alpha
    n = len(p)
    for t in np.sort(np.unique(p)):
        if (((p >= t) & (y == 0)).sum() + 1) / (n + 1) <= alpha:
            return t
    return np.inf


Xg, yg, dg, _ = part("g_train"); Xc, yc, dc, _ = part("calib"); Xt, yt, dt, qt = part("test_b")
gc = np.array([L[q]["labels"]["orig"] or 0 for q in qt])
full = Gate.load(f"{R}/gates/{SM}.seed0/gate.pkl")
pin = full.predict(Xt)
tau_in = P.choose_answer_abstain(full.predict(Xc), yc, 1)["tau"]
crc_in = {a: crc_tau(full.predict(Xc), yc, a) for a in (0.05, 0.10, 0.15)}
pout = np.zeros(len(yt)); ans_out = np.zeros(len(yt), bool); crc_out = {a: np.zeros(len(yt), bool) for a in crc_in}
for db in np.unique(dt):
    g = Gate(features=ALL_FEATURES).fit(Xg[dg != db], yg[dg != db]).calibrate(Xc[dc != db], yc[dc != db])
    pc = g.predict(Xc[dc != db]); m = dt == db
    pout[m] = g.predict(Xt[m])
    ans_out[m] = pout[m] >= P.choose_answer_abstain(pc, yc[dc != db], 1)["tau"]
    for a in crc_in:
        crc_out[a][m] = pout[m] >= crc_tau(pc, yc[dc != db], a)


def rs(a):
    return float((a & (yt == 1)).mean() - (a & (yt == 0)).mean())


area = lambda p: P.curve_area(P.escalation_curve(p, yt, gc, RATES))
ans_in = pin >= tau_in
print(f"# Leave-one-database-out policies (1.5B→3B, test_b seed 0, orig labels, n={len(yt)}, {len(np.unique(dt))} databases)\n")
print("| quantity | in-database (main) | database-disjoint |\n|---|---|---|")
print(f"| gate AUROC | {100*roc_auc_score(yt, pin):.1f} | {100*roc_auc_score(yt, pout):.1f} |")
print(f"| gate ECE (15 bins) | {100*M.ece(pin, yt):.1f} | {100*M.ece(pout, yt):.1f} |")
print(f"| answer/abstain (λ=1): answered % | {100*ans_in.mean():.1f} | {100*ans_out.mean():.1f} |")
print(f"| answer/abstain (λ=1): RS1 | {rs(ans_in):+.3f} | {rs(ans_out):+.3f} |")
print(f"| escalation-curve area | {area(pin):.3f} | {area(pout):.3f} |")
d = M.bootstrap_ci(lambda i: P.curve_area(P.escalation_curve(pout[i], yt[i], gc[i], RATES)) -
                   P.curve_area(P.escalation_curve(pin[i], yt[i], gc[i], RATES)), len(yt), n_boot=1000)
print(f"| area difference (disjoint − in-database) | | {d[0]:+.4f} [{d[1]:+.4f}, {d[2]:+.4f}] |")
for a in crc_in:
    ai = pin >= crc_in[a]
    print(f"| CRC α={a:.2f}: test wrong-answer rate (coverage) | {((ai)&(yt==0)).mean():.3f} ({100*ai.mean():.0f}%) | "
          f"{((crc_out[a])&(yt==0)).mean():.3f} ({100*crc_out[a].mean():.0f}%) |")
