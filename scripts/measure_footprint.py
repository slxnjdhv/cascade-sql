"""Model load time, peak unified (Metal) memory and steady-state latency on the laptop (reviewer request).
Loads the model in a fresh process, answers N test questions with the paper's settings, and reports
load time, peak memory after load and after generation, and per-question latency.
usage: PYTHONPATH=src python scripts/measure_footprint.py MODEL_NAME [N]"""
import json, os, sys, tempfile, time
import mlx.core as mx
from cascade_sql import generate
from cascade_sql.io import read_jsonl, read_yaml
from cascade_sql.llm import make_backend

peak = lambda: (mx.get_peak_memory() if hasattr(mx, "get_peak_memory") else mx.metal.get_peak_memory()) / 2**30
name, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 6
cfg = read_yaml("configs/models.yaml"); mcfg = cfg["models"][name]
gcfg = {**cfg.get("generation", {}), **(mcfg.get("generation") or {})}
t0 = time.time(); backend = make_backend({**mcfg, "name": name}); backend.name = name; load_s = time.time() - t0
p_load = peak()
items = read_jsonl("data/manifests/test_b.jsonl")[100:100 + n]
out = os.path.join(tempfile.mkdtemp(), "fp.jsonl")
t1 = time.time(); generate.run(items, backend, gcfg, out, seed=0); gen_s = time.time() - t1
lat = [r["latency_s"] for r in read_jsonl(out)]
print(json.dumps({"model": name, "hf_id": mcfg["model"], "load_s": round(load_s, 1), "peak_gib_after_load": round(p_load, 2),
                  "peak_gib_after_generation": round(peak(), 2), "n_questions": n,
                  "latency_s_per_question": [round(x, 1) for x in lat], "mean_latency_s_excl_first": round(sum(lat[1:]) / max(1, len(lat) - 1), 1)}))
