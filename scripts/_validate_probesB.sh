#!/usr/bin/env bash
set -u
cd "D:/ORCA/Deepvoice_Model"
PY=.venv/Scripts/python.exe
D=data/external/raw/dacon-open/data
for p in probeB1 probeB2 probeB3; do
  echo "[$(date +%H:%M:%S)] === $p 검증 ==="
  $PY -u scripts/validate_submit.py "data/external/packages/$p.zip" --data "$D" 2>&1 \
    | grep -a -E '^\[|ok |fail|전부 통과|중단|Error|오류'
  echo "[$(date +%H:%M:%S)] $p 끝"
done
echo "[$(date +%H:%M:%S)] 전부 완료"
