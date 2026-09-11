#!/usr/bin/env bash
# 보컬 비율을 맞춘 학습셋을 만든다. CPU 작업이라 GPU 잠금이 필요없다.
#
# 왜 이렇게 구성하나
#   재합성 가짜(6,465개)를 전부 뺀다 — 진짜와 같은 곡의 쌍이라 보코더 판별만
#   가르치고, v3 에서 리더보드 전이가 0 이었다.
#
#   AI Hub K-pop 루프(4,376개)도 뺀다. 6초짜리 악기 스템이라 평가셋의 '음악'과
#   성격이 다르고, 무엇보다 **진짜 쪽이 전부 반주가 되어** 가짜 쪽만 노래로
#   채워진다. 그러면 "보컬 있으면 가짜" 라는 지름길이 생긴다.
#
#   진짜 음악  MUSAN  RM 반주 + RV 노래      →  보컬 34%
#   가짜 음악  ACE-Step 반주 + SONICS 노래   →  보컬 47%
#
#   SONICS 5,000곡을 다 쓰지 않고 226곡만 쓴다. 곡 수보다 **비율**이 중요하다.
#   FMA(진짜 노래 5,211곡)가 도착하면 양쪽을 함께 늘린다.
set -u
cd "$(dirname "$0")/.." || exit 1
PY=./.venv/Scripts/python.exe

REAL="asvspoof-real,musan-rm,musan-rv"
FAKE_TR="asv15-train,gen-acestep-music,sonics-fv-bal"
FAKE_VA="asv4-hold,gen-acestep-vocal,sonics-fv-val"

say() { echo "[$(date '+%H:%M:%S')] $*"; }

say "학습셋 5,000개"
PYTHONUTF8=1 $PY scripts/compose_dataset.py --n 5000 --split train --seed 111 \
  --real-datasets "$REAL" --fake-datasets "$FAKE_TR" 2>&1 | tail -16

say "검증셋 800개 — 가짜는 전부 학습에 없는 것으로"
PYTHONUTF8=1 $PY scripts/compose_dataset.py --n 800 --split val --seed 112 \
  --real-datasets "$REAL" --fake-datasets "$FAKE_VA" 2>&1 | tail -16

say "완료"
