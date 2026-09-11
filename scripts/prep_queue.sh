#!/usr/bin/env bash
# MUSAN 과 SONICS 를 차례로 정규화한다. 둘 다 CPU 작업이라 GPU 잠금이 필요없다.
#
#   musan   → RS(음성) / RM(진짜 반주) / RV(진짜 노래)
#             RV 는 ANNOTATIONS 의 보컬 유무로 갈라낸다. 지금까지 0개였던 조각이다.
#   sonics  → FV(가짜 노래). 실제 Suno 출력.
#
# 둘이 짝이다. 가짜 노래만 넣으면 "노래하면 가짜" 지름길이 생긴다.
set -u
cd "$(dirname "$0")/.." || exit 1
PY=./.venv/Scripts/python.exe

say() { echo "[$(date '+%H:%M:%S')] $*"; }

say "=== MUSAN 정규화 ==="
PYTHONUTF8=1 $PY scripts/prepare_musan.py --workers 6
say "MUSAN 종료코드 $?"

say "=== SONICS 정규화 ==="
PYTHONUTF8=1 $PY scripts/prepare_sonics.py --workers 6
say "SONICS 종료코드 $?"

say "=== 풀 매니페스트 갱신 ==="
PYTHONUTF8=1 $PY scripts/normalize_audio.py --aggregate
say "완료"
