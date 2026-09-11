#!/usr/bin/env bash
# ACE-Step 회수분으로 **음악 축을 처음으로 정직하게 검증**한다.
#
#   지금까지 음악 검증셋의 가짜는 전부 재합성(vocos/EnCodec/Griffin-Lim)이었고
#   같은 계열이 학습에도 들어 있었다. music EER 0.139 는 그래서 믿을 수 없다.
#   검증 가짜를 ACE-Step(진짜 생성, 학습에 없음)으로 갈면 실제 수준이 나온다.
#
# GPU 는 블랙박스가 9.6GB 를 쥐고 있어 449MB 밖에 안 남는다 → CPU 로 돈다.
# 음악 점수는 log-mel CNN 이 내므로 wav2vec2 없이도 이 질문에 답할 수 있다.
set -u
cd "$(dirname "$0")/.." || exit 1
PY=./.venv/Scripts/python.exe
LOG=/tmp/pipeline_ace_cpu.log
: > "$LOG"
say() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG"; }

say "1) 학습셋 구성 — 음악 가짜 = 재합성 4종 (5,000개)"
PYTHONUTF8=1 $PY scripts/compose_dataset.py --n 5000 --split train --seed 111 \
  --fake-datasets "asv15-train,gen-vocos-kpop,gen-encodec48_3k-kpop,gen-encodec24-kpop,gen-griffinlim-kpop" \
  > /tmp/c_train.log 2>&1
tail -14 /tmp/c_train.log | tee -a "$LOG"

say "2) 검증셋 구성 — 음악 가짜 = ACE-Step(미지 생성기, 800개)"
PYTHONUTF8=1 $PY scripts/compose_dataset.py --n 800 --split val --seed 112 \
  --fake-datasets "asv4-hold,gen-acestep-music" > /tmp/c_val.log 2>&1
tail -14 /tmp/c_val.log | tee -a "$LOG"

say "3) 학습 (CPU) — 재합성으로 배우고 진짜 생성 음악으로 시험한다"
PYTHONUTF8=1 OMP_NUM_THREADS=14 $PY -u scripts/train_head.py \
  --epochs 30 --batch 64 --device cpu --segs 4 \
  --tag acestep_val > /tmp/t_acestep.log 2>&1

grep -E "^ep" /tmp/t_acestep.log | grep '\*' | tail -5 | tee -a "$LOG"
grep 최고 /tmp/t_acestep.log | tee -a "$LOG"
say "완료. 상세: /tmp/t_acestep.log"
