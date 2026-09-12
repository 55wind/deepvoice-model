#!/usr/bin/env bash
set -u
cd "D:/ORCA/Deepvoice_Model"
PY=.venv/Scripts/python.exe
for n in fmc-audioldm2 fmc-musicgen fmc-musicldm fmc-mustango fmc-stableaudio; do
  echo "[$(date +%H:%M:%S)] === $n ==="
  $PY -u scripts/normalize_audio.py --name "$n" --workers 5 2>&1 | tail -6
done
echo "[$(date +%H:%M:%S)] 전부 완료"
