#!/usr/bin/env bash
# 제출 zip 을 GPU 잠금을 잡고 검증한다.
#
# validate_submit.py 는 script.py 를 인자 없이 subprocess 로 돌리는데 그 기본값이
# --device cuda 다. CPU 로 밀어내려고 CUDA_VISIBLE_DEVICES="" 를 주면 PANNs 가
# map_location=cuda 로 로드하다 죽는다(실측 11:55) — 패키지 결함이 아니라
# 인위적 실패다. 그러니 **GPU 를 정식으로 잡고** 검증해야 의미가 있다.
#
#   NAME=submit_K_ourmusic_v2 bash scripts/validate_gpu.sh
set -u
cd "$(dirname "$0")/.." || exit 1
PY=./.venv/Scripts/python.exe
PKG=E:/dacon236749_data/packages
LOCK="D:/ORCA/Market_Model/scripts/gpu_lock.py"
OWNER="Deepvoice/validate"
NAME="${NAME:?NAME 을 지정할 것}"

say() { echo "[$(date '+%H:%M:%S')] $*"; }

# nvidia-smi 는 카드가 버스에서 떨어져도 종료코드 0 으로 "No devices were found"
# 를 낸다. 여유 VRAM 이 실제 숫자인지 직접 본다.
free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -dc '0-9')
case "$free" in
  ''|*[!0-9]*) say "GPU 를 찾을 수 없다 (응답: '${free:-없음}')"; exit 1 ;;
esac
say "GPU 여유 ${free} MiB"

# Git Bash 의 $$ 는 MSYS 내부 PID 라 윈도우가 모르는 번호다. ps 의 WINPID 를 쓴다.
WINPID=$(ps -p $$ 2>/dev/null | awk 'NR==2{print $4}')
case "$WINPID" in ''|*[!0-9]*) WINPID=$$ ;; esac

# NAME 은 $PKG 안의 이름이거나 전체 경로다. 방금 만든 zip 이 저장소 옆에 있는
# 경우가 있어 둘 다 받는다.
case "$NAME" in
  */*|*.zip) ZIP="$NAME" ;;
  *)         ZIP="$PKG/$NAME.zip" ;;
esac
[ -f "$ZIP" ] || { say "zip 이 없다: $ZIP"; exit 1; }

# validate_submit.py 는 tempfile.mkdtemp() 로 4.7GB 를 풀어낸다. 윈도우 기본값이
# C: 임시폴더라 **C: 에 쓰지 않는다**는 제약에 걸린다. E: 로 돌린다.
export TMPDIR="E:/dacon236749_data/tmp"
export TEMP="$TMPDIR" TMP="$TMPDIR"
mkdir -p "$TMPDIR" || exit 1

$PY "$LOCK" acquire --owner "$OWNER" --vram 6500 --minutes 30 --pid "$WINPID" --wait 180 || {
  say "GPU 잠금을 잡지 못했다."; exit 1; }
trap '$PY "$LOCK" release --owner "$OWNER" >/dev/null 2>&1' EXIT
say "GPU 잠금 획득 — $ZIP 검증 (임시폴더 $TMPDIR)"

PYTHONUTF8=1 $PY scripts/validate_submit.py "$ZIP" \
  --data E:/dacon236749_data/raw/dacon-open/data
rc=$?
say "검증 종료코드 $rc"
exit $rc
