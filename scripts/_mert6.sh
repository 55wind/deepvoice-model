#!/usr/bin/env bash
set -u
cd "D:/ORCA/Deepvoice_Model"
PY=.venv/Scripts/python.exe
# val6 생성이 끝날 때까지 기다린다
for i in $(seq 1 120); do
  [ -f data/external/generated/val6_labels.csv ] && break
  sleep 20
done
for s in val6 train6; do
  echo "[$(date +%H:%M:%S)] === $s MERT 추출 ==="
  $PY -u scripts/cache_mert.py --split "$s"
  echo "[$(date +%H:%M:%S)] $s rc=$?"
done
echo "[$(date +%H:%M:%S)] 전부 완료"
