#!/usr/bin/env bash
# 라벨 정의를 고친 뒤의 학습셋. CPU 작업이라 GPU 잠금이 필요없다.
#
# 규정 (COMPETITION.md)
#   FAKE(1) = AI로 생성된 성분.  REAL(0) = 실제 원천.
#   실제 원천에 품질 개선·잡음 제거·음량 조정 등 **성분을 새로 생성하지 않는
#   후처리만 적용된 경우는 REAL**.
#
# 그래서 이렇게 바뀐다
#   FAKE  생성물만 — ASVspoof TTS/VC · SONICS AI노래 · ACE-Step AI반주
#   REAL  실제 원천 + **후처리된 실제 원천**
#         MUSAN · FMA · ASVspoof bonafide · proc-resynth-{rm,rs}
#
#   proc-resynth-* 가 핵심이다. 재합성물을 FAKE 에서 빼는 것만으로는 부족하고,
#   REAL 로 넣어야 "보코더·코덱 아티팩트가 있어도 진짜" 를 능동적으로 배운다.
#   FAKE 로 가르쳤을 때 음악 EER 이 0.566 / 0.609 로 무작위(0.5)보다 나빴다 —
#   모르는 게 아니라 체계적으로 거꾸로 맞히고 있었다.
#
# 검증셋의 가짜는 학습에 없는 것으로만 채운다 (생성기 홀드아웃).
set -u
cd "$(dirname "$0")/.." || exit 1
PY=./.venv/Scripts/python.exe

REAL="asvspoof-real,musan-rs,musan-rm,musan-rv,fma-rm,fma-rv,proc-resynth-rm,proc-resynth-rs"
FAKE_TR="asv15-train,gen-acestep-music,sonics-fv-tr"
FAKE_VA="asv4-hold,gen-acestep-vocal,sonics-fv-va"

say() { echo "[$(date '+%H:%M:%S')] $*"; }

say "학습셋 6,000개"
PYTHONUTF8=1 $PY scripts/compose_dataset.py --n 6000 --split train --seed 211 \
  --real-datasets "$REAL" --fake-datasets "$FAKE_TR" 2>&1 | tail -16

say "검증셋 900개 — 가짜는 전부 미지 생성기"
PYTHONUTF8=1 $PY scripts/compose_dataset.py --n 900 --split val --seed 212 \
  --real-datasets "$REAL" --fake-datasets "$FAKE_VA" 2>&1 | tail -16

say "완료"
