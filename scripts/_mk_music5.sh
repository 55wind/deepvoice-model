#!/usr/bin/env bash
# 음악 축 증폭용. AI 음악을 전량 학습에 넣는다 (Suno + Udio + ACE-Step).
# 로컬 홀드아웃이 사라지므로 val5 는 참고용이고, 실제 검증은 리더보드가 한다.
set -u
cd "D:/ORCA/Deepvoice_Model"
PY=.venv/Scripts/python.exe
$PY -u scripts/compose_dataset.py --n 7000 --split train5 --seed 501 \
  --fake-datasets "asv2021df-train,gen-acestep-music,sonics-suno,sonics-udio,gen-acestep-vocal" 2>&1 | tail -2
$PY -u scripts/compose_dataset.py --n 1200 --split val5 --seed 502 \
  --fake-datasets "asv2021df-val,gen-acestep-music,sonics-udio" 2>&1 | tail -2
