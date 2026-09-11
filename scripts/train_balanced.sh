#!/usr/bin/env bash
# 보컬 비율을 맞춘 학습셋으로 음악 판별기를 다시 학습한다.
#
# D:\ORCA 세 프로젝트가 RTX 3080 한 장을 공유한다. 겹치면 기계가 죽는다
# (2026-08-30 두 번). GPU 명령 앞에 공용 잠금을 잡는다.
set -u
cd "$(dirname "$0")/.." || exit 1
PY=./.venv/Scripts/python.exe
LOCK="D:/ORCA/Market_Model/scripts/gpu_lock.py"
OWNER="Deepvoice/train"

say() { echo "[$(date '+%H:%M:%S')] $*"; }

# nvidia-smi 는 카드가 버스에서 떨어져도 **종료코드 0** 으로 "No devices were found"
# 를 출력한다(실측). 여유 VRAM 이 실제로 숫자인지 직접 본다.
free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' \r')
case "$free" in
  ''|*[!0-9]*) say "GPU 를 찾을 수 없다 (응답: '${free:-없음}'). 재부팅이 필요하다."; exit 1 ;;
esac
say "GPU 여유 ${free} MiB"

# Git Bash 의 $$ 는 MSYS 내부 PID 라 윈도우가 모르는 번호다. ps 의 WINPID 를 쓴다.
WINPID=$(ps -p $$ 2>/dev/null | awk 'NR==2{print $4}')
case "$WINPID" in ''|*[!0-9]*) WINPID=$$ ;; esac

if [ -f "$LOCK" ]; then
  $PY "$LOCK" acquire --owner "$OWNER" --vram 4000 --minutes 40 --pid "$WINPID" --wait 90 || {
    say "GPU 잠금을 잡지 못했다."; exit 1; }
  trap '$PY "$LOCK" release --owner "$OWNER" >/dev/null 2>&1' EXIT
  say "GPU 잠금 획득"
fi

say "학습 시작"
PYTHONUTF8=1 $PY -u scripts/train_head.py --epochs 30 --batch 64 --device cuda \
  --segs 4 --tag balanced

say "최고 성적"
grep -E "^ep" logs_train_balanced.log 2>/dev/null | grep '\*' | tail -3
say "완료"
