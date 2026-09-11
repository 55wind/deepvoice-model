#!/usr/bin/env bash
# L 패키지를 CPU 로 검증한다. Market 스윕이 GPU 를 쓰는 중이라 비켜선다.
cd /d/ORCA/Deepvoice_Model || exit 1
exec ./.venv/Scripts/python.exe scripts/validate_submit.py \
  E:/dacon236749_data/packages/submit_L_voiceonly.zip \
  --data E:/dacon236749_data/raw/dacon-open/data \
  --device cpu \
  > logs_validate_L.log 2> logs_validate_L.err
