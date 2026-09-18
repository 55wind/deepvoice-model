#!/bin/sh
# 음악 헤드 v6 — 겹침 증강 + 코덱 증강. 끊겨도 이어서 간다.
#
# 왜 (2026-09-17)
#   이 기계는 오늘만 Kernel-Power 41 이 4번 났다(그중 3번이 한 시간 안에).
#   그래서 "한 번에 끝내는" 실행을 전제하지 않는다. 캐싱은 50개마다 저장하고
#   이미 한 항목은 건너뛰므로, 죽으면 다시 부르기만 하면 된다.
#
#   sh scripts/run_v6.sh            # 전부
#   sh scripts/run_v6.sh cache      # 캐싱만
set -e
cd "$(dirname "$0")/.."
PY=./.venv/Scripts/python.exe
F=data/external/feats

cache() {
  tag=$1; items=$2
  for try in 1 2 3 4 5 6 7 8; do
    echo "[cache $tag] 시도 $try  $(date +%H:%M)"
    if $PY -u scripts/cache_music_items.py --items "$items" --tag "$tag"; then
      echo "[cache $tag] 완료"; return 0
    fi
    echo "[cache $tag] 중단됨 — 30초 뒤 이어서 간다"; sleep 30
  done
  echo "[cache $tag] 8회 실패"; return 1
}

if [ "$1" = "" ] || [ "$1" = "cache" ]; then
  cache v6_mix   $F/items_v6_mix.json      # 겹침 2,700 — r2 의 0.4300 을 정조준
  cache v6_codec $F/items_v6_codec.json    # 코덱 3,806 — 진짜 오탐 완화
fi
[ "$1" = "cache" ] && exit 0

echo "[train] $(date +%H:%M)"
$PY -u scripts/train_music_v4.py --add-train mitem_v6_mix,mitem_v6_codec --out models/music_v6.pt
echo "[done] $(date +%H:%M)  models/music_v6.pt"
