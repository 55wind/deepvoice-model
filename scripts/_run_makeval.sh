#!/usr/bin/env bash
# 두 변형본을 차례로 만든다. 순수 CPU 라 GPU 잠금이 필요없다.
cd /d/ORCA/Deepvoice_Model || exit 1
PY=./.venv/Scripts/python.exe
{
  echo "[$(date '+%H:%M:%S')] === mix (컨테이너만) ==="
  PYTHONUTF8=1 $PY scripts/make_eval_like_val.py --variant mix
  echo "[$(date '+%H:%M:%S')] === eval (+ 전화채널 15%) ==="
  PYTHONUTF8=1 $PY scripts/make_eval_like_val.py --variant eval
  echo "[$(date '+%H:%M:%S')] 완료"
} > logs_makeval.log 2> logs_makeval.err
