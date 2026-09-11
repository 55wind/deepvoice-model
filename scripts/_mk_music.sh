#!/usr/bin/env bash
# 음악 축 전용 학습/검증셋. Suno=학습 / Udio=검증 으로 생성기를 완전히 가른다.
set -u
cd "D:/ORCA/Deepvoice_Model"
PY=.venv/Scripts/python.exe
$PY -u scripts/compose_dataset.py --n 5000 --split train4 --seed 401 \
  --fake-datasets "asv2021df-train,gen-acestep-music,sonics-suno" 2>&1 | tail -2
$PY -u scripts/compose_dataset.py --n 1200 --split val4 --seed 402 \
  --fake-datasets "asv2021df-val,gen-acestep-music-val,sonics-udio" 2>&1 | tail -2
