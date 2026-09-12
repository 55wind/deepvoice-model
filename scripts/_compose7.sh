#!/usr/bin/env bash
set -u
cd "D:/ORCA/Deepvoice_Model"
PY=.venv/Scripts/python.exe
echo "[$(date +%H:%M:%S)] === train7 (홀드아웃 강제) ==="
$PY -u scripts/compose_dataset.py --pool data/external/interim/pool_train.csv \
    --split train7 --n 7000 --seed 77 2>&1 | tail -12
echo "[$(date +%H:%M:%S)] === val7 (학습에 없는 생성기만) ==="
$PY -u scripts/compose_dataset.py --pool data/external/interim/pool_val.csv \
    --split val7 --n 1500 --seed 707 2>&1 | tail -12
echo "[$(date +%H:%M:%S)] 전부 완료"
