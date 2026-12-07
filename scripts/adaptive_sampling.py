"""Adaptive candidate sampling with early stopping, replayed from saved candidates (review request).

Candidates are generated in a fixed order: greedy (with its repair), then samples 1..4. A stopping rule
decides after each candidate whether to stop. The answer is chosen exactly as in the paper (greedy if it
is in a largest result cluster, otherwise the largest cluster's member with the highest mean log-prob),
but only among the candidates generated so far. Confidence for escalation = share of generated
candidates in the chosen cluster, tie-broken by how few candidates were needed.

Latency is ESTIMATED with a per-model linear model fitted on the saved runs:
latency ≈ a + b * generated tokens + c * prompt tokens (prompt processing is paid once per question).
Rules:
  full5      all five candidates (the paper's setting)
  greedy     greedy query only (B1)
  stop2      stop after 2 candidates if both execute and agree, else continue to 5
  maj2       stop as soon as any execution result has 2 votes, else 5
  maj3       stop as soon as any execution result has 3 votes, else 5
  exec1      stop after the greedy query if it executes and returns rows, else continue to 5
usage: PYTHONPATH=src python scripts/adaptive_sampling.py > results/analysis/adaptive_sampling.md
"""
import json
from collections import Counter

import numpy as np
from sklearn.metrics import roc_auc_score

from cascade_sql import metrics as M
from cascade_sql import policy as P
from cascade_sql.evaluate import load

R, LG = "results", "qwen-coder-3b-mlx"
RATES = tuple(np.linspace(0, 1, 21))


def fit_cost(model):
    rs = list(load(R, model, "test_b", 0).values())
    lat = np.array([r["latency_s"] for r in rs])
    A = np.column_stack([np.ones(len(rs)), [r["output_tokens"] for r in rs], [r["prompt_tokens"] for r in rs]])
    return np.linalg.lstsq(A, lat, rcond=None)[0]


def cand_tokens(c):
    n = c.get("n_tokens") or 0
    pre = c.get("pre_repair")
    if c.get("repaired") and pre and pre.get("token_data"):
        n += len(pre["token_data"])
    return n


def choose(cands, idx):
    """Paper's selection rule restricted to candidates idx (first is greedy)."""
    cl = Counter(cands[i]["result_hash"] for i in idx if cands[i]["exec_ok"] and cands[i]["result_hash"] is not None)
    if not cl:
        return idx[0], 0.0
    top = max(cl.values())
    g = cands[idx[0]]
    if g["exec_ok"] and cl.get(g["result_hash"]) == top:
        return idx[0], top / len(idx)
    best = [i for i in idx if cands[i]["exec_ok"] and cl.get(cands[i]["result_hash"]) == top]
    i = max(best, key=lambda j: cands[j]["logprob"] if cands[j]["logprob"] is not None else -9)
    return i, top / len(idx)


def stop_rule(name, cands, k):
    """True if generation stops after the first k candidates."""
    if name == "full5":
        return k == 5
    if name == "greedy":
        return k == 1
    hs = [cands[i]["result_hash"] for i in range(k) if cands[i]["exec_ok"] and cands[i]["result_hash"] is not None]
    if name == "stop2":
        return k == 5 or (k == 2 and len(hs) == 2 and hs[0] == hs[1])
    if name == "exec1":   # stop after the greedy query if it executes and returns rows
        g = cands[0]
        return k == 5 or (k == 1 and g["exec_ok"] and not g.get("empty"))
    need = {"maj2": 2, "maj3": 3}[name]
    return k == 5 or (bool(hs) and max(Counter(hs).values()) >= need)


def replay(model, rule, a, b, c):
    out = []
    for r in load(R, model, "test_b", 0).values():
        lab = (r.get("labels") or {}).get("orig")
        cl = (r.get("candidate_labels") or {}).get("orig")
        if lab is None or cl is None:
            continue
        cands = r["candidates"]
        k = 1
        while not stop_rule(rule, cands, k):
            k += 1
        idx = list(range(k))
        i, share = choose(cands, idx)
        toks = sum(cand_tokens(cands[j]) for j in idx)
        lat = a + b * toks + c * r["prompt_tokens"]
        out.append({"qid": r["qid"], "y": int(cl[i]), "conf": share + 0.01 * (5 - k), "k": k, "lat": max(lat, 0.0)})
    return out


L = {r["qid"]: r for r in load(R, LG, "test_b", 0).values()}
a3, b3, c3 = fit_cost(LG)
lat3 = np.array([max(a3 + b3 * r["output_tokens"] + c3 * r["prompt_tokens"], 0) for r in L.values()]).mean()
print(f"# Adaptive candidate sampling (replay from saved candidates, BIRD Mini-Dev test, original labels)\n")
print(f"3B greedy alone: EX {100 * np.mean([r['labels']['orig'] or 0 for r in L.values() if r['labels'].get('orig') is not None]):.1f}, "
      f"estimated latency {lat3:.1f} s (measured mean 6.5 s)\n")
res = {}
for model in ("qwen-coder-1.5b-mlx", "qwen-coder-0.5b-mlx"):
    a, b, c = fit_cost(model)
    print(f"\n## {model} (latency model: {a:.2f} + {b:.4f}·tokens + {c:.5f}·prompt tokens)\n")
    print("| rule | mean candidates | EX small | est. latency small (s) | conf. AUROC | EX cascade@30% | est. latency cascade@30% (s) |")
    print("|---|---|---|---|---|---|---|")
    for rule in ("greedy", "exec1", "stop2", "maj2", "maj3", "full5"):
        o = replay(model, rule, a, b, c)
        y = np.array([x["y"] for x in o]); conf = np.array([x["conf"] for x in o])
        gc = np.array([L[x["qid"]]["labels"]["orig"] or 0 for x in o])
        latL = np.array([max(a3 + b3 * L[x["qid"]]["output_tokens"] + c3 * L[x["qid"]]["prompt_tokens"], 0) for x in o])
        lat = np.array([x["lat"] for x in o])
        d = P.budget_decisions(conf, 0.3)
        ex30 = np.where(d == P.ESCALATE, gc, y).mean()
        lat30 = (lat + (d == P.ESCALATE) * latL).mean()
        auc = roc_auc_score(y, conf) if 0 < y.mean() < 1 else float("nan")
        print(f"| {rule} | {np.mean([x['k'] for x in o]):.2f} | {100 * y.mean():.1f} | {lat.mean():.1f} | {100 * auc:.1f} | {100 * ex30:.1f} | {lat30:.1f} |")
        res[f"{model}.{rule}"] = {"k": float(np.mean([x['k'] for x in o])), "ex": float(y.mean()), "lat": float(lat.mean()),
                                  "auroc": auc, "ex30": float(ex30), "lat30": float(lat30)}
json.dump({"lat3_est": float(lat3), **res}, open(f"{R}/analysis/adaptive_sampling.json", "w"), indent=1, default=float)
