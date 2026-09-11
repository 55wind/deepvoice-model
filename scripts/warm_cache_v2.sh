#!/usr/bin/env bash
# 특징 캐시만 CPU 로 미리 만든다. GPU 잠금이 필요없다.
#
# 왜 나누나
#   log-mel 추출은 librosa 라 순수 CPU 인데 25분쯤 걸리고, 학습 자체는 GPU 로
#   6분이다. 한 스크립트로 묶어 돌리면 GPU 잠금을 못 잡는 동안 추출도 시작을
#   못 한다 — 실제로 그렇게 놀렸다. 추출을 먼저 끝내 두면 GPU 가 열리는 순간
#   6분 만에 끝난다.
#
#   캐시는 파일 개수로 검증한다(train 20,000 → 24,000 불일치). 옛 5,000개짜리
#   캐시를 조용히 재사용할 위험은 없다.
#
# --epochs 1 은 CPU 학습 한 판을 덤으로 돌리는 비용이지만, 추출만 하는 경로를
# 새로 내는 것보다 싸다. 결과 모델(head_mel_warmcache.pt)은 버린다.
set -u
cd "$(dirname "$0")/.." || exit 1
PY=./.venv/Scripts/python.exe

say() { echo "[$(date '+%H:%M:%S')] $*"; }

say "특징 추출 시작 (CPU) — train 24,000 / val 3,600 구간"
PYTHONUTF8=1 $PY -u scripts/train_head.py --epochs 1 --batch 64 --device cpu \
  --segs 4 --tag warmcache

say "캐시 상태"
ls -la data/external/features/*_mel80_s4.npy 2>/dev/null
say "완료"
