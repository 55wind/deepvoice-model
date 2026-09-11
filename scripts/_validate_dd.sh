#!/usr/bin/env bash
set -u
cd "D:/ORCA/Deepvoice_Model"
PY=.venv/Scripts/python.exe
D=data/external/raw/dacon-open/data
for p in submit_DD_musicduo; do
  echo "[$(date +%H:%M:%S)] === $p 검증 ==="
  $PY -u scripts/validate_submit.py "data/external/packages/$p.zip" --data "$D" 2>&1 \
    | grep -a -E '^\[|ok  |fail|전부 통과|중단|Error|오류|Traceback'
  echo "[$(date +%H:%M:%S)] $p 끝"
  rm -rf data/external/tmp/dacon236749_* 2>/dev/null
done
