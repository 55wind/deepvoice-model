#!/usr/bin/env bash
set -u
cd "D:/ORCA/Deepvoice_Model"
export HF_HOME="E:\dacon236749_data\hf-cache"
PY=.venv/Scripts/python.exe
for s in val train; do
  echo "[$(date +%H:%M:%S)] === mert $s ==="
  $PY -u scripts/cache_mert_pool.py --split $s 2>&1 | grep -av "Warning\|warn" | tail -6
done
echo "[$(date +%H:%M:%S)] 전부 완료"
