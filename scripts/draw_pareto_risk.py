"""Fig. 3 (risk-coverage curves start at 10 answered questions): (a) accuracy vs. mean latency per question on one device, with the Pareto frontier;
(b) risk-coverage curves of the 1.5B confidence scores. usage: python scripts/draw_pareto_risk.py ../paper/Fig3"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

out = sys.argv[1] if len(sys.argv) > 1 else "Fig3"
rows = json.load(open("results/analysis/pareto_utility.json"))
fc = json.load(open("results/analysis/fair_calibration.json"))
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.0))

full = [r for r in rows if r["coverage"] > 99.9]
casc = [r for r in full if r["system"].startswith("Cascade, gate")]
a.plot([r["latency"] for r in casc], [r["ex"] for r in casc], "-o", color="#3b6ea5", ms=3.5, lw=1,
       label="1.5B→3B cascade (gate), 10–70% escalated")
for r in casc:
    a.annotate(r["system"].split(", ")[-1].split("%")[0] + "%", (r["latency"], r["ex"]), xytext=(3, -7),
               textcoords="offset points", fontsize=6, color="#3b6ea5")
mark = {"B1: 1.5B greedy": ("s", "#999999"), "B2: 1.5B self-consistency": ("s", "#555555"),
        "B3: 3B greedy": ("D", "#c0504d"), "B11: 3B self-consistency": ("D", "#8b1a1a"),
        "Cascade, exec1 stopping, 30% escalated": ("^", "#6a9a3a")}
for r in full:
    if r["system"] in mark:
        m, c = mark[r["system"]]
        est = r["lat_kind"] == "est"
        a.scatter(r["latency"], r["ex"], marker=m, s=22, facecolors="none" if est else c, edgecolors=c,
                  label=r["system"].replace("Cascade, ", "cascade, ") + (" (est.)" if est else ""), zorder=3)
pts = sorted((r["latency"], r["ex"]) for r in full)
front, best = [], -1
for x, y in pts:
    if y > best:
        front.append((x, y)); best = y
a.step([p[0] for p in front], [p[1] for p in front], where="post", color="k", lw=0.6, ls=":", label="Pareto frontier")
a.set_xlabel("Mean latency per question (s)"); a.set_ylabel("Execution accuracy, all questions answered (%)")
a.set_title("(a) Accuracy vs. latency on one device", fontsize=8)
a.set_ylim(20, 50); a.legend(fontsize=5.6, loc="upper left", frameon=False); a.grid(alpha=0.25, lw=0.4)

style = {"Hybrid gate (ours)": ("#3b6ea5", "-"), "Execution consistency": ("#e69f00", "--"),
         "SAC-Prod": ("#999999", ":"), "LLM judge, 3B (raw)": ("#8b1a1a", "-."), "LLM judge, 1.5B self (raw)": ("#c77cb5", "-.")}
for k, (c, ls) in style.items():
    if k in fc["curves"]:
        e = np.array(fc["curves"][k]); cov = np.arange(1, len(e) + 1) / len(e); e, cov = e[9:], cov[9:]
        b.plot(cov, e, color=c, ls=ls, lw=1.1, label=f"{k.replace(' (raw)', '')} (AURC {fc['rows'][k]['aurc']:.3f})")
b.axhline(fc["base_risk"], color="k", lw=0.5, ls=":")
b.set_xlabel("Coverage (share of questions answered)"); b.set_ylabel("Selective risk (share of answers wrong)")
b.set_title("(b) Risk–coverage, 1.5B returned query", fontsize=8)
b.set_xlim(0, 1); b.set_ylim(0, 0.8); b.legend(fontsize=6, loc="lower right", frameon=False); b.grid(alpha=0.25, lw=0.4)
fig.tight_layout()
fig.savefig(out + ".pdf"); fig.savefig(out + ".png", dpi=200)
