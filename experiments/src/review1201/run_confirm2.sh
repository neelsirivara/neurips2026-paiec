#!/bin/sh
# CONFIRM2 driver: one shard per machine-lock acquisition (each well under 30 minutes), single-threaded.
# Run from experiments/src/review1201:  sh run_confirm2.sh
cd "$(dirname "$0")" || exit 1
PY=/c/Users/neels/AppData/Local/Python/pythoncore-3.14-64/python.exe
LOCK=../../../../_ops/with_build_lock.sh
LOG=../../results/review1201/confirm2.log
for s in SKIP-A SKIP-INV; do
  sh "$LOCK" "$PY" -I confirm2.py "$s" >> "$LOG" 2>&1 || { echo "shard $s failed (exit $?)" >> "$LOG"; exit 1; }
done
"$PY" -I confirm2_report.py >> "$LOG" 2>&1
echo "CONFIRM2 finished $(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$LOG"
