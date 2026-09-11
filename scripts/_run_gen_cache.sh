#!/usr/bin/env bash
# val 을 먼저 뽑고(작아서 빨리 결과가 나온다) 이어서 train 을 뽑는다.
cd /d/ORCA/Deepvoice_Model || exit 1
PY=./.venv/Scripts/python.exe
$PY scripts/run_cache.py --threads 4 --max-try 20 --cooldown 45 --minutes 300 \
    --script scripts/cache_feats_gen.py --log logs_cache_val.log --split val || exit 1
$PY scripts/run_cache.py --threads 4 --max-try 20 --cooldown 45 --minutes 300 \
    --script scripts/cache_feats_gen.py --log logs_cache_train.log --split train
