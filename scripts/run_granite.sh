#!/usr/bin/env bash
# Granite (second model family) runs, retried after the Metal out-of-memory failure of 2026-12-09.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=src HF_HUB_OFFLINE=1
PY=.venv/bin/python; LOG=results/revision.log
say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
for sp in test_b calib g_train; do
  for try in 1 2 3 4; do   # generation is resumable: a crash only loses the current question
    say "generate granite-2b-mlx $sp seed0 (try $try)"
    if $PY -m cascade_sql generate --model granite-2b-mlx --manifest data/manifests/$sp.jsonl --seed 0 >> "$LOG" 2>&1; then break; fi
    say "  !! generate failed"
  done
  $PY -m cascade_sql annotate --manifest data/manifests/$sp.jsonl --records results/granite-2b-mlx/$sp.seed0.jsonl >> "$LOG" 2>&1 || say "  !! annotate failed"
done
$PY -m cascade_sql fit-gate --local granite-2b-mlx --seed 0 >> "$LOG" 2>&1 || say "  !! fit-gate granite failed"
$PY -m cascade_sql evaluate --local granite-2b-mlx --large qwen-coder-3b-mlx --splits test_b --seed 0 >> "$LOG" 2>&1 || say "  !! evaluate granite failed"
say "===== GRANITE RUN DONE ====="
