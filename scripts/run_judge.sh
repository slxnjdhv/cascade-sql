#!/bin/bash
# wait for other memory-heavy jobs (Ollama) to finish, then run the LLM-judge baselines
cd "$(dirname "$0")/.."
source .venv/bin/activate; export PYTHONPATH=src
log=results/revision.log; SPLIT=${SPLIT:-test_b}
echo "[$(date '+%F %T')] judge: waiting for llm_revision.py / llama-server to exit" >> $log
while pgrep -f "llm_revision.py" >/dev/null || pgrep -f "llama-server" >/dev/null; do sleep 60; done
for j in qwen-coder-1.5b-mlx qwen-coder-3b-mlx; do
  for t in 1 2 3; do
    echo "[$(date '+%F %T')] judge $j $SPLIT (try $t)" >> $log
    python scripts/self_verify.py --judge $j --split $SPLIT && break
    sleep 30
  done
done
echo "[$(date '+%F %T')] ===== JUDGE RUN DONE ($SPLIT) =====" >> $log
