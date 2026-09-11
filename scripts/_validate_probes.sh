#!/usr/bin/env bash
# 프로브 2·3 을 차례로 검증한다. 프로브 1 은 이미 통과했다.
set -u
cd "D:/ORCA/Deepvoice_Model"
PY=.venv/Scripts/python.exe
D=data/external/raw/dacon-open/data
for p in probe2_voicepresent probe3_duration; do
  echo "[$(date +%H:%M:%S)] === $p 검증 ==="
  $PY -u scripts/validate_submit.py "data/external/packages/$p.zip" --data "$D" 2>&1 \
    | grep -E '^\[|ok |fail|전부 통과|중단|Error|오류'
  echo "[$(date +%H:%M:%S)] $p rc=$?"
done
echo "[$(date +%H:%M:%S)] 전부 완료"
