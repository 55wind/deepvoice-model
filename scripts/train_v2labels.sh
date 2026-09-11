#!/usr/bin/env bash
# 라벨 정의를 고친 학습셋(train 6,000 / val 900)으로 다시 학습한다.
#
# 이전 세 판이 실패한 이유는 데이터가 아니라 라벨이었다. 재합성물을 FAKE 로
# 가르쳤는데 규정상 그건 REAL 이다(성분을 새로 생성하지 않는 후처리).
# 그래서 음악 EER 이 0.566 / 0.609 로 무작위보다 나빴다 — 체계적 역전이다.
# 이번엔 proc-resynth-{rm,rs} 를 REAL 로 넣어 "코덱 아티팩트가 있어도 진짜"를
# 능동적으로 가르친다.
#
# 증강은 이번 판에 켜지 않는다. 라벨 수정의 효과만 따로 보려는 것이고,
# 증강을 켜면 특징 추출이 두 배로 늘어 30분이 더 든다.
#
# D:\ORCA 세 프로젝트가 RTX 3080 한 장을 공유한다. 겹치면 기계가 죽는다.
set -u
cd "$(dirname "$0")/.." || exit 1
PY=./.venv/Scripts/python.exe
LOCK="D:/ORCA/Market_Model/scripts/gpu_lock.py"
OWNER="Deepvoice/train"

say() { echo "[$(date '+%H:%M:%S')] $*"; }

# nvidia-smi 는 카드가 버스에서 떨어져도 **종료코드 0** 으로 "No devices were found"
# 를 출력한다(실측). 여유 VRAM 이 실제로 숫자인지 직접 본다.
free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -dc '0-9')
case "$free" in
  ''|*[!0-9]*) say "GPU 를 찾을 수 없다 (응답: '${free:-없음}'). 재부팅이 필요하다."; exit 1 ;;
esac
say "GPU 여유 ${free} MiB"

# Git Bash 의 $$ 는 MSYS 내부 PID 라 윈도우가 모르는 번호다. ps 의 WINPID 를 쓴다.
WINPID=$(ps -p $$ 2>/dev/null | awk 'NR==2{print $4}')
case "$WINPID" in ''|*[!0-9]*) WINPID=$$ ;; esac

# Market 스윕이 6,200MiB 를 18:45 까지 잡고 있다. 남은 몫 안에서만 예약한다.
# 특징 추출(librosa, CPU)이 25분쯤 걸린 뒤 학습이 6분이라 만료를 넉넉히 잡는다.
if [ -f "$LOCK" ]; then
  $PY "$LOCK" acquire --owner "$OWNER" --vram 3000 --minutes 75 --pid "$WINPID" --wait 120 || {
    say "GPU 잠금을 잡지 못했다."; exit 1; }
  trap '$PY "$LOCK" release --owner "$OWNER" >/dev/null 2>&1' EXIT
  say "GPU 잠금 획득"
fi

say "학습 시작 — 캐시가 20,000/24,000 으로 어긋나 재추출부터 한다"
PYTHONUTF8=1 $PY -u scripts/train_head.py --epochs 30 --batch 64 --device cuda \
  --segs 4 --tag v2labels

say "최고 성적"
grep -E "^ep" logs_train_v2labels.log 2>/dev/null | grep '\*' | tail -3
say "완료"
