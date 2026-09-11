#!/usr/bin/env bash
# GPU 창이 열리면 이걸 돌린다. 두 제출 패키지를 실제 대회 테스트 파일로 실행하고
# GPU 를 블랙박스에 즉시 돌려준다.
#
# 왜 zip 에서 script.py 를 꺼내 쓰나
#   작업 디렉토리의 script.py 는 빌드 이후 바뀌었을 수 있다. **실제로 제출할
#   파일**을 검증해야 의미가 있다.
#
# 왜 검증하나
#   평가 서버에서 script.py 가 실행 오류를 내면 일일 제출 횟수(3회)가 깎인다.
#   A·B 안은 v7 에 없던 분기(USE_OUR_MUSIC, VOICE_AGG)를 타므로 한 번도 실행된
#   적이 없는 경로다.
set -u
cd "$(dirname "$0")/.." || exit 1
PY=./.venv/Scripts/python.exe
PKG=E:/dacon236749_data/packages
WORK=submit_hybrid
DONE_FLAG="D:/ORCA/BlackBox_Model/logs/DEEPVOICE_DONE"

say() { echo "[$(date '+%H:%M:%S')] $*"; }

# 테스트 입력 준비 (재부팅으로 지워졌을 수 있다)
mkdir -p "$WORK/data/test" "$WORK/output"
cp -f E:/dacon236749_data/raw/dacon-open/data/test/*.wav "$WORK/data/test/" 2>/dev/null
cp -f E:/dacon236749_data/raw/dacon-open/data/sample_submission.csv "$WORK/data/" 2>/dev/null

# D:\ORCA 세 프로젝트가 3080 한 장을 공유한다. 겹치면 기계가 죽는다
# (2026-08-30 강제 종료). GPU 명령 앞에 공용 잠금을 잡는다.
LOCK="D:/ORCA/Market_Model/scripts/gpu_lock.py"
OWNER="Deepvoice/smoke"

# GPU 가 살아 있는지 먼저 본다. nvidia-smi 는 카드가 PCIe 에서 떨어져도
# **종료코드 0** 으로 "No devices were found" 를 출력한다(2026-08-30 실측).
# 종료코드만 보면 정상으로 읽히고, gpu_lock 도 이 경우 실측 검사를 건너뛰고
# 통과시킨다. 그래서 여유 VRAM 값이 실제로 숫자로 나오는지 직접 확인한다.
free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -dc '0-9')
case "$free" in
  ''|*[!0-9]*) echo "GPU 를 찾을 수 없다 (nvidia-smi 응답: '${free:-없음}'). 재부팅이 필요하다."; exit 1 ;;
esac
echo "GPU 여유 ${free} MiB"

# Git Bash 의 $$ 는 **MSYS 내부 PID** 라 윈도우가 모르는 번호다(실측: $$=1835 이지만
# 실제 WINPID 는 15820). 잠금이 그 번호로 생사를 확인하면 "죽은 것"으로 읽혀 남이
# 뺏어가고, 두 작업이 동시에 GPU 에 올라간다. ps 의 WINPID 열을 써야 한다.
WINPID=$(ps -p $$ 2>/dev/null | awk 'NR==2{print $4}')
case "$WINPID" in ''|*[!0-9]*) WINPID=$$ ;; esac

if [ -f "$LOCK" ]; then
  $PY "$LOCK" acquire --owner "$OWNER" --vram 6500 --minutes 40 --pid "$WINPID" --wait 120 || {
    echo "GPU 잠금을 잡지 못했다. 다른 프로젝트가 쓰는 중이다."; exit 1; }
  trap '$PY "$LOCK" release --owner "$OWNER" >/dev/null 2>&1' EXIT
fi

fail=0
for name in ${NAMES:-submit_A_voicemean submit_B_ourmusic}; do
  say "=== $name ==="
  rm -f "$WORK/output/submission.csv"
  PYTHONUTF8=1 $PY -c "
import zipfile,sys
z=zipfile.ZipFile(r'$PKG/$name.zip')
open(r'$WORK/script.py','wb').write(z.read('script.py'))
cfg=[l for l in z.read('script.py').decode('utf-8').splitlines()
     if l.startswith(('VOICE_AGG','USE_OUR_MUSIC','MUSIC_SOURCE','MUSIC_CONST','VOICE_CONST','FILE_SOURCE','PRESENCE_TH','FULL_AGG'))]
print('  설정:', ' | '.join(c.split('#')[0].strip() for c in cfg))
" || { say "  script.py 추출 실패"; fail=1; continue; }

  ( cd "$WORK" && PYTHONUTF8=1 ../$PY -u script.py --device cuda ) \
    > "logs_smoke_$name.log" 2> "logs_smoke_$name.err"
  rc=$?

  if [ $rc -ne 0 ]; then
    say "  실행 실패 (종료코드 $rc)"
    tail -20 "logs_smoke_$name.err" | tr '\r' '\n' | tail -8
    fail=1
    continue
  fi

  csv="$WORK/output/submission.csv"
  if [ ! -s "$csv" ]; then
    say "  submission.csv 가 생기지 않았다"; fail=1; continue
  fi
  rows=$(($(wc -l < "$csv") - 1))
  hdr=$(head -1 "$csv")
  say "  OK  $rows행  소요 $(grep -oE '^\[ *[0-9.]+s' "logs_smoke_$name.log" | tail -1 | tr -d '[ ')"
  echo "     $hdr"
  tail -n +2 "$csv" | head -1 | sed 's/^/     /'
  # 확률이 0~1 범위인지
  PYTHONUTF8=1 $PY -c "
import csv,sys
rows=list(csv.DictReader(open(r'$csv',encoding='utf-8')))
cols=[c for c in rows[0] if c!='ID']
bad=[(r['ID'],c) for r in rows for c in cols if not (0.0<=float(r[c])<=1.0)]
print('     확률 범위:', '이상 없음' if not bad else f'벗어남 {bad[:3]}')
sys.exit(1 if bad else 0)
" || fail=1
done

if [ $fail -eq 0 ]; then
  say "두 패키지 모두 통과"
else
  say "실패한 패키지가 있다 — 제출 전에 고칠 것"
fi

# 성공/실패와 무관하게 GPU 는 약속대로 즉시 돌려준다
: > "$DONE_FLAG"
say "GPU 반납: $DONE_FLAG 생성"
exit $fail
