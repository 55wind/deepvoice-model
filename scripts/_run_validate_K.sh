#!/usr/bin/env bash
# K 패키지 규격·실행 검증.
#
# script.py 의 --device 기본값이 cuda 인데 validate_submit.py 는 인자 없이
# 실행한다. BlackBox 가 GPU 를 거의 다 쓰고 있을 때(여유 176MiB) 그대로 돌리면
# 남의 작업을 방해한다. CUDA 를 아예 숨겨 cpu 경로로 떨어뜨린다
# (script.py 는 torch.cuda.is_available() 이 False 면 cpu 로 내려간다).
cd /d/ORCA/Deepvoice_Model || exit 1
export CUDA_VISIBLE_DEVICES=""
exec ./.venv/Scripts/python.exe scripts/validate_submit.py \
  E:/dacon236749_data/packages/submit_K_ourmusic_v2.zip \
  --data E:/dacon236749_data/raw/dacon-open/data \
  > logs_validate_K.log 2> logs_validate_K.err
