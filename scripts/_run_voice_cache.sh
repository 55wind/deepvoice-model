#!/usr/bin/env bash
# 보컬 스템 특징 추출. HTDemucs 분리가 붙어 무겁다(val 45분 + train 5시간).
# 음성 축(가중 0.2)은 아직 제로샷이라 여기가 남은 미개척지다.
cd /d/ORCA/Deepvoice_Model || exit 1
PY=./.venv/Scripts/python.exe
$PY scripts/run_cache.py --threads 4 --max-try 30 --cooldown 45 --minutes 600 \
    --script scripts/cache_feats_gen.py --log logs_voice_val.log \
    --split val --stem voice --shard-size 250 || exit 1
$PY scripts/run_cache.py --threads 4 --max-try 30 --cooldown 45 --minutes 600 \
    --script scripts/cache_feats_gen.py --log logs_voice_train.log \
    --split train --stem voice --shard-size 250
