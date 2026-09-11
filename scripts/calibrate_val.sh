#!/usr/bin/env bash
# 검증셋 세 버전에 DF-Arena 를 돌려 **로컬이 실제를 맞히는지** 본다.
#
#   val        무손실 FLAC 900개 (지금까지 쓰던 것)
#   val_mix    + 컨테이너 혼합 (MP3 388 / WAV 253 / FLAC 259)
#   val_eval   + 전화채널 152개
#
# 맞춰야 할 실제 값 (리더보드 역산, 2026-08-31)
#
#       음성 EER 0.218   음악 EER 0.411   파일 EER 0.320
#
# 지금 로컬은 음성 0.098 / 음악 0.570 / 파일 0.290 이다. 음성은 낙관적이고 음악은
# 비관적이라 **부호가 반대**다. 단순 보정으로 못 메우고, 재는 대상을 맞춰야 한다.
#
# 어느 버전이 수렴하면 그때부터 로컬에서 실험할 수 있다 — 하루 3회 제약이 풀린다.
# 세 버전을 따로 재는 이유는 컨테이너와 전화채널 중 **무엇이 격차를 만드는지**
# 나누어 보기 위해서다.
set -u
cd "$(dirname "$0")/.." || exit 1
PY=./.venv/Scripts/python.exe
LOCK="D:/ORCA/Market_Model/scripts/gpu_lock.py"
OWNER="Deepvoice/calib"

say() { echo "[$(date '+%H:%M:%S')] $*"; }

# nvidia-smi 는 카드가 버스에서 떨어져도 종료코드 0 으로 "No devices were found"
# 를 낸다(실측). 여유 VRAM 이 실제 숫자인지 직접 본다.
free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -dc '0-9')
case "$free" in
  ''|*[!0-9]*) say "GPU 를 찾을 수 없다 (응답: '${free:-없음}')"; exit 1 ;;
esac
say "GPU 여유 ${free} MiB"

# Git Bash 의 $$ 는 MSYS 내부 PID 라 윈도우가 모르는 번호다. ps 의 WINPID 를 쓴다.
WINPID=$(ps -p $$ 2>/dev/null | awk 'NR==2{print $4}')
case "$WINPID" in ''|*[!0-9]*) WINPID=$$ ;; esac

# Market 스윕이 6,200MiB 를 04:37 까지 잡고 있다. 길게 기다린다.
$PY "$LOCK" acquire --owner "$OWNER" --vram 5000 --minutes 240 --pid "$WINPID" --wait 420 || {
  say "GPU 잠금을 잡지 못했다."; exit 1; }
trap '$PY "$LOCK" release --owner "$OWNER" >/dev/null 2>&1' EXIT
say "GPU 잠금 획득"

# split 을 따로 로그에 남긴다. 예전에는 `| tail -25` 로 파이프했는데, 그러면
# $? 가 **tail 의 종료코드**라 파이썬이 죽어도 0 으로 찍혔다(2026-09-01 실측:
# val 이 CUDA 에러로 죽었는데 "종료코드 0" 으로 기록되고 다음 split 으로 넘어갔다).
# 파이프를 걷어내고 파일로 받는다.
# 이 카드는 DF-Arena 를 30분 연속 돌리면 "CUDA error: unknown error" 로 튄다
# (2026-09-01 두 번 재현, 단독 실행). 컨텍스트가 죽으므로 프로세스를 새로 띄워야
# 한다. eval_baseline.py 가 25개마다 중간저장을 하니, 죽으면 그 지점부터 잇는다.
# 그래서 실패해도 같은 split 을 다시 부른다 — 매번 앞으로 나아간다.
MAX_TRY=8
fail=0
for split in val val_mix val_eval; do
  say "=== $split ==="
  ok=0
  for try in $(seq 1 $MAX_TRY); do
    PYTHONUTF8=1 $PY -u scripts/eval_baseline.py --split "$split"       > "logs_calib_$split.log" 2>&1
    rc=$?
    if [ "$rc" -eq 0 ]; then
      ok=1
      say "$split 완료 (시도 $try 회)"
      grep -E "EER|ADS|최고" "logs_calib_$split.log" | tail -14
      break
    fi
    prog=$(grep -oE "분리\+판별 [0-9]+/[0-9]+" "logs_calib_$split.log" | tail -1)
    say "$split 시도 $try 실패 (rc=$rc) — 진행 ${prog:-없음}. 다시 띄운다"
  done
  [ "$ok" -eq 0 ] && { fail=1; say "$split 는 $MAX_TRY 회 모두 실패했다"
                       tail -12 "logs_calib_$split.log"; }
done
say "완료 (실패 있음=$fail)"
