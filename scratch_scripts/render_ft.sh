#!/bin/sh
# 미세조정용 스템 렌더링. 블랙박스가 GPU 를 쓰면 청크 사이에서 대기, 도중에 올라오면 중단 후 재대기.
cd "$(dirname "$0")/.."
PY=./.venv/Scripts/python.exe
F=data/external/feats
mem() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d '\r '; }
kill_mine() { powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -like '*render_music_stems*' } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force }"; }
render() {
  tag=$1; items=$2
  while :; do
    while [ "$(mem)" -gt 4000 ]; do echo "$(date +%H:%M) GPU $(mem)MiB 대기"; sleep 60; done
    $PY -u scripts/render_music_stems.py --items "$items" --tag "$tag" --max-items 400 > logs_ft_chunk.log 2>&1 &
    pid=$!
    while kill -0 $pid 2>/dev/null; do sleep 10; [ "$(mem)" -gt 8000 ] && { echo "$(date +%H:%M) 겹침 중단"; kill_mine; sleep 5; break; }; done
    tail -1 logs_ft_chunk.log
    grep -q "남은 0" logs_ft_chunk.log && { echo "$(date +%H:%M) [$tag] 완료"; return 0; }
  done
}
render v2_train  $F/items_L_song_music_v2_train.json
render v2fma     $F/items_L_song_music_v2fma_train.json
render v2musan   $F/items_L_song_music_v2musan_train.json
render v5_ai     $F/items_v5_train_ai.json
render suno      $F/items_v4_train_suno.json
render mix       $F/items_v4_train_mix.json
render v2_val    $F/items_L_song_music_v2_val.json
render bgm       $F/items_v4_val_bgm.json
echo "$(date +%H:%M) 렌더링 전부 끝"
