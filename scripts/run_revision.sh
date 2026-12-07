#!/usr/bin/env bash
# Revision runs requested by reviewers (2026-12-07). One model at a time (8 GB laptop); resumable.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=src HF_HUB_OFFLINE=1
PY=.venv/bin/python; LOG=results/revision.log
say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
gen() { # model split seed
  say "generate $1 $2 seed$3"
  $PY -m cascade_sql generate --model $1 --manifest data/manifests/$2.jsonl --seed $3 >> "$LOG" 2>&1 || say "  !! generate failed"
  $PY -m cascade_sql annotate --manifest data/manifests/$2.jsonl --records results/$1/$2.seed$3.jsonl >> "$LOG" 2>&1 || say "  !! annotate failed"
}
say "===== REVISION RUN ====="
# 1) 3B with the same sampling budget as the small model (fair, cost-matched baseline)
for sp in test_b calib; do gen qwen-coder-3b-sc-mlx $sp 0; done
# 2) third sampling seed for the 1.5B model
for sp in test_b calib g_train; do gen qwen-coder-1.5b-mlx $sp 2; done
for sp in test_b calib; do for ext in jsonl ann.jsonl; do
  [ -e results/qwen-coder-3b-mlx/$sp.seed2.$ext ] || ln -s $sp.seed0.$ext results/qwen-coder-3b-mlx/$sp.seed2.$ext; done; done
$PY scripts/exclude_unscorable.py >> "$LOG" 2>&1
$PY -m cascade_sql fit-gate --local qwen-coder-1.5b-mlx --seed 2 >> "$LOG" 2>&1 || say "  !! fit-gate seed2 failed"
$PY -m cascade_sql evaluate --local qwen-coder-1.5b-mlx --large qwen-coder-3b-mlx --splits test_b --seed 2 >> "$LOG" 2>&1 || say "  !! evaluate seed2 failed"
# 3) independent model family as the small model
for sp in test_b calib g_train; do gen granite-2b-mlx $sp 0; done
$PY scripts/exclude_unscorable.py >> "$LOG" 2>&1
$PY -m cascade_sql fit-gate --local granite-2b-mlx --seed 0 >> "$LOG" 2>&1 || say "  !! fit-gate granite failed"
$PY -m cascade_sql evaluate --local granite-2b-mlx --large qwen-coder-3b-mlx --splits test_b --seed 0 >> "$LOG" 2>&1 || say "  !! evaluate granite failed"
say "===== REVISION RUN DONE ====="
