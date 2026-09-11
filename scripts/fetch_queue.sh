#!/usr/bin/env bash
# 데이터셋을 순서대로 받는다. 회선이 245KB/s 라 동시에 받아도 총 시간이 같고,
# 순차로 두면 먼저 끝난 것부터 정규화를 시작할 수 있다.
#
#   musan   진짜 음악 42시간 + 음성 + 소음. CC BY 4.0.
#           **파일별 보컬 유무 주석**이 있어 RV(진짜 노래)를 골라낼 수 있다.
#   sonics  실제 Suno 생성곡 part_01 (약 4,900곡, 330시간). CC-BY-NC-4.0 → tier B.
#           2026-08-29 주최측 답변으로 NC 사용이 허용됐다.
#
# 두 개가 짝이다. 가짜 노래만 넣으면 "노래하면 가짜" 지름길이 생긴다.
#
# 세션 정리에 딸려 죽지 않도록 Start-Process 로 분리해 띄울 것:
#   Start-Process pwsh -ArgumentList "-c","bash scripts/fetch_queue.sh" -WindowStyle Hidden
set -u
cd "$(dirname "$0")/.." || exit 1
PY=./.venv/Scripts/python.exe

say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }

for name in musan sonics; do
  say "=== $name 시작 ==="
  # fetch_data.py 는 Content-Length 와 대조해 이어받기를 반복한다.
  PYTHONUTF8=1 $PY scripts/fetch_data.py --name "$name" --tier AB \
    >> "logs_fetch_$name.log" 2>> "logs_fetch_$name.err"
  rc=$?
  if [ $rc -eq 0 ]; then
    say "=== $name 완료 ==="
  else
    say "=== $name 실패 (종료코드 $rc) — 다음으로 넘어간다 ==="
    tail -5 "logs_fetch_$name.err" 2>/dev/null
  fi
done

say "전체 완료"
