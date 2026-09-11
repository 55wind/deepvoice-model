#!/usr/bin/env bash
set -u
cd "D:/ORCA/Deepvoice_Model"
PY=.venv/Scripts/python.exe
for s in val5 train5; do
  echo "[$(date +%H:%M:%S)] === $s MERT-330M 추출 ==="
  $PY -u scripts/cache_mert.py --split "$s" --model 330m
  echo "[$(date +%H:%M:%S)] $s rc=$?"
done
echo "[$(date +%H:%M:%S)] 전부 완료"
