#!/bin/sh
# MERT 13개 층 캐싱 — 300개 단위, 블랙박스가 GPU 를 쓰면 그 사이에서 멈춘다.
#
# 왜 (2026-09-18)
#   층 탐침(r2 교차검증): 마지막 층 0.2550 -> 전 층 이어붙임 0.1800.
#   전체 10,755개 약 5.1 시간. v2 세트를 먼저 캐싱해서 2시간 뒤 같은 데이터로
#   "마지막 층 vs 전 층" 을 비교하고, 좋을 때만 나머지를 쓴다.
#   GPU 는 블랙박스와 공유다. 블랙박스 python 이 돌면 청크 사이에서 기다린다.
#
#   sh scripts/run_layers.sh stage1   # v2 세트 + 검증 (약 2.2h)
#   sh scripts/run_layers.sh stage2   # 나머지 학습 세트 (약 2.9h)
cd "$(dirname "$0")/.."
PY=./.venv/Scripts/python.exe
F=data/external/feats

bb_busy() {
  # 2026-09-19: 프로세스 이름이 아니라 GPU 를 실제로 쓰는지로 판단한다. 블랙박스의 CPU 작업
  # (s3_decode_frames 등)까지 막을 이유는 없다. 내 캐싱은 청크 사이에 꺼져 있으므로 이 값은
  # 남(블랙박스+바탕화면)이 쓰는 양이다. 블랙박스 GPU 작업은 4.5~7.6 GB, 바탕화면은 1.3~2 GB.
  mem=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
  [ "${mem:-99999}" -gt 4000 ]
}

cache() {
  tag=$1; items=$2; fails=0
  while :; do
    while bb_busy; do echo "$(date +%H:%M) [$tag] 블랙박스 GPU 사용 중 — 대기"; sleep 60; done
    out=$($PY -u scripts/cache_music_items.py --items "$items" --tag "$tag" --layers --max-items 300 2>&1 | grep -vE "UserWarning|return torch|nnAudio")
    echo "$out" | tail -2
    echo "$out" | grep -q "^complete" && { echo "$(date +%H:%M) [$tag] 완료"; return 0; }
    echo "$out" | grep -qE "Traceback|CUDA 오류" && { fails=$((fails+1)); echo "[$tag] 오류 $fails"; [ $fails -ge 6 ] && return 1; sleep 30; }
  done
}

case "$1" in
  stage1)
    cache L_v2_train     $F/items_L_song_music_v2_train.json
    cache L_v2fma        $F/items_L_song_music_v2fma_train.json
    cache L_v2musan      $F/items_L_song_music_v2musan_train.json
    cache L_v2_val       $F/items_L_song_music_v2_val.json
    cache L_bgm          $F/items_v4_val_bgm.json ;;
  stage2)
    cache L_v5_ai        $F/items_v5_train_ai.json
    cache L_suno         $F/items_v4_train_suno.json
    cache L_mix          $F/items_v4_train_mix.json ;;
esac
echo "$(date +%H:%M) $1 끝"
