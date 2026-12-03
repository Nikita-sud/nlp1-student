#!/bin/bash
# Full P3 pipeline, one step at a time (MPS: watermark 0.5 so that a runaway allocation errors instead of freezing
# the machine). Log: results/p3_group42/log_all.txt
cd "$(dirname "$0")"
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4
PY=../.venv/bin/python
LOG=results/p3_group42/log_all.txt
mkdir -p results/p3_group42
for step in "run_p3.py A1 A2 A3 A4 A5" "run_p3.py B1" "run_p3.py B2" "run_p3.py B3" "run_p3.py C" "run_p3.py H" \
            "robust.py data" "robust.py p2" "robust.py llm"; do
  echo "=== $(date '+%H:%M') START $step" >> $LOG
  $PY -u $step >> $LOG 2>&1 || { echo "=== $(date '+%H:%M') FAILED $step" >> $LOG; exit 1; }
  echo "=== $(date '+%H:%M') DONE $step" >> $LOG
done
echo "=== $(date '+%H:%M') ALL DONE" >> $LOG
