#!/usr/bin/env bash
# 음악 축 전용 데이터. 기본 배분은 FV 가 6% 라 SONICS 5,000곡 중 372개만
# 쓰인다 — 그래서 X안이 사실상 ACE-Step 탐지기가 됐다. AI 노래를 30% 로 올리고
# 실제 노래(RV)도 20% 로 짝을 맞춘다("노래=가짜" 지름길 차단).
set -u
cd "D:/ORCA/Deepvoice_Model"
PY=.venv/Scripts/python.exe
W="FV=0.30,RV=0.20,FM=0.15,RM=0.20,RS+FM=0.10,FS+FM=0.05"
$PY -u scripts/compose_dataset.py --n 6000 --split train6 --seed 601 \
  --recipe-weights "$W" \
  --fake-datasets "sonics-suno,gen-acestep-music,asv2021df-train" 2>&1 | tail -2
$PY -u scripts/compose_dataset.py --n 1500 --split val6 --seed 602 \
  --recipe-weights "$W" \
  --fake-datasets "sonics-udio,gen-acestep-music,asv2021df-val" 2>&1 | tail -2
