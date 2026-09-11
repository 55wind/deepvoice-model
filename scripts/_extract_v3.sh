#!/usr/bin/env bash
# val3 → train3 순서로 특징을 뽑는다. 검증셋을 먼저 끝내야 학습을 일찍 시작한다.
# 각 단계는 retry_train.py 가 감싸므로 CUDA 크래시에도 샤드 단위로 이어간다.
set -u
cd "D:/ORCA/Deepvoice_Model"
PY=.venv/Scripts/python.exe

for split in val3 train3; do
  echo "[$(date +%H:%M:%S)] === $split 추출 시작 ==="
  $PY -u scripts/retry_train.py --script scripts/cache_feats_gen.py \
    --max-try 20 --cooldown 60 --split "$split" --stem full
  rc=$?
  echo "[$(date +%H:%M:%S)] $split 종료 rc=$rc"
  if [ "$rc" -ne 0 ]; then
    echo "실패 — 다음 단계로 넘어가지 않는다"
    exit 1
  fi
done
echo "[$(date +%H:%M:%S)] 전부 완료"
