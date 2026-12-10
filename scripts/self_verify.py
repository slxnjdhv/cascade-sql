"""LLM-as-judge / self-verification baseline (P(True), Kadavath et al. 2022).

For each test question, a judge model sees the schema (same format as generation), the question,
the evidence, the small model's returned query and the first rows of its execution result, and is
asked whether the query answers the question correctly. The score is P(Yes) / (P(Yes) + P(No)) from
the judge's next-token distribution. Judges: the small model itself (self-verification) and the 3B
model (a larger judge).

usage: PYTHONPATH=src python scripts/self_verify.py --judge qwen-coder-1.5b-mlx [--local qwen-coder-1.5b-mlx]
output: results/judge/<local>__<judge>.test_b.seed0.jsonl  ({qid, p_yes, seconds})
"""
import argparse
import json
import os
import time

from cascade_sql import execute as ex
from cascade_sql.evaluate import load
from cascade_sql.io import read_jsonl, read_yaml
from cascade_sql.prompts import schema_with_rows

INSTR = ("You are a careful SQLite expert. Decide whether the SQL query below correctly answers the "
         "question, using the schema, the evidence and the query's execution result. "
         "Answer with a single word: Yes or No.")


def fmt_result(r) -> str:
    if not r.ok:
        return f"ERROR: {r.error}"
    rows = r.rows[:5]
    s = f"{len(r.rows)}{'+' if r.truncated else ''} row(s)"
    return s + ("" if not rows else ":\n" + "\n".join(str(tuple(x)) for x in rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", required=True)
    ap.add_argument("--local", default="qwen-coder-1.5b-mlx")
    ap.add_argument("--split", default="test_b")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    import mlx.core as mx
    from mlx_lm import load as mlx_load
    from mlx_lm.models.cache import make_prompt_cache

    cfg = read_yaml("configs/models.yaml")["models"][a.judge]
    model, tok = mlx_load(cfg["model"])
    mx.set_cache_limit(256 * 1024 * 1024)

    def ids(words):
        out = set()
        for w in words:
            t = tok.encode(w, add_special_tokens=False)
            if t:
                out.add(t[0])
        return sorted(out)
    yes, no = ids(["Yes", "yes", "YES", " Yes"]), ids(["No", "no", "NO", " No"])

    items = {it["qid"]: it for it in read_jsonl(f"data/manifests/{a.split}.jsonl")}
    recs = load("results", a.local, a.split, a.seed)
    os.makedirs("results/judge", exist_ok=True)
    out = f"results/judge/{a.local}__{a.judge}.{a.split}.seed{a.seed}.jsonl"
    done = set()
    if os.path.exists(out):
        done = {json.loads(l)["qid"] for l in open(out)}
    f = open(out, "a")
    for k, (qid, r) in enumerate(recs.items()):
        if qid in done:
            continue
        it = items[qid]
        sql = r.get("chosen_sql") or ""
        res = ex.execute(it["db_path"], sql, 30.0) if sql else ex.ExecResult(ok=False, error="no query")
        user = (f"{INSTR}\n\nSchema:\n{schema_with_rows(it['db_path'])}\n\nQuestion: {it['question']}\n"
                + (f"Evidence: {it['evidence']}\n" if it.get("evidence") else "")
                + f"\nSQL query:\n{sql}\n\nExecution result: {fmt_result(res)}\n\n"
                "Does the SQL query correctly answer the question? Answer Yes or No.")
        prompt = tok.apply_chat_template([{"role": "user", "content": user}], add_generation_prompt=True,
                                         tokenize=False)
        toks = tok.encode(prompt, add_special_tokens=False)
        t0 = time.monotonic()
        cache = make_prompt_cache(model)
        logits = None
        for i in range(0, len(toks), 512):
            logits = model(mx.array(toks[i:i + 512])[None], cache=cache)
            mx.eval(logits)
        lp = logits[0, -1].astype(mx.float32)
        p = mx.softmax(lp, axis=-1)
        py, pn = float(p[mx.array(yes)].sum().item()), float(p[mx.array(no)].sum().item())
        del cache, logits
        mx.clear_cache()
        rec = {"qid": qid, "p_yes": py / (py + pn) if py + pn > 0 else 0.5, "mass": py + pn,
               "seconds": round(time.monotonic() - t0, 2)}
        f.write(json.dumps(rec) + "\n")
        f.flush()
        if k % 50 == 0:
            print(k, rec, flush=True)
    f.close()


if __name__ == "__main__":
    main()
