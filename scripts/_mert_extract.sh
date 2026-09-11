#!/usr/bin/env bash
set -u
cd "D:/ORCA/Deepvoice_Model"
PY=.venv/Scripts/python.exe
for s in val4 train4; do
  echo "[$(date +%H:%M:%S)] === $s MERT 추출 ==="
  $PY -u scripts/cache_mert.py --split "$s"
  echo "[$(date +%H:%M:%S)] $s rc=$?"
done
echo "[$(date +%H:%M:%S)] 전부 완료"
