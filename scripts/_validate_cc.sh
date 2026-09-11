#!/usr/bin/env bash
set -u
cd "D:/ORCA/Deepvoice_Model"
PY=.venv/Scripts/python.exe
D=data/external/raw/dacon-open/data
# GPU 로 돈다. CPU 로 돌리면 DF-Arena 1B fp32 를 RAM 에 올려 10GB 를 넘게 먹고,
# 다른 프로젝트 학습과 겹치면 시스템 메모리가 터진다(2026-09-11 실측).
for p in submit_CC_sonics probeB2 submit_BB_musicens; do
  echo "[$(date +%H:%M:%S)] === $p 검증 ==="
  $PY -u scripts/validate_submit.py "data/external/packages/$p.zip" --data "$D" 2>&1 \
    | grep -a -E '^\[|ok  |fail|전부 통과|중단|Error|오류|Traceback'
  echo "[$(date +%H:%M:%S)] $p 끝"
  rm -rf data/external/tmp/dacon236749_* 2>/dev/null
done
echo "[$(date +%H:%M:%S)] 전부 완료"
