#!/bin/sh
# ab_extra 층 캐싱(감시기 포함) -> L4 concat 학습 -> 관문 채점.
# 감시기: 내 캐싱이 도는 동안 GPU 메모리가 8GB 를 넘으면(블랙박스가 올라왔다) 즉시 끈다.
cd "$(dirname "$0")/.."
PY=./.venv/Scripts/python.exe
mem() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d '\r '; }
kill_mine() { powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -like '*cache_music_items*L_ab_extra*' } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force }"; }
while :; do
  while [ "$(mem)" -gt 4000 ]; do echo "$(date +%H:%M) GPU $(mem)MiB 사용 중 — 대기"; sleep 60; done
  $PY -u scripts/cache_music_items.py --items data/external/feats/items_L_ab_extra.json --tag L_ab_extra --layers --max-items 100 > logs_L4_chunk.log 2>&1 &
  pid=$!
  while kill -0 $pid 2>/dev/null; do
    sleep 10
    if [ "$(mem)" -gt 8000 ]; then echo "$(date +%H:%M) GPU $(mem)MiB — 겹침, 내 캐싱 중단"; kill_mine; sleep 5; break; fi
  done
  grep -q "^complete" logs_L4_chunk.log && break
  $PY -c "import numpy as np; x=np.load('data/external/feats/mlay_L_ab_extra/done.npy'); print('$(date +%H:%M)', int(x.sum()), '/', x.size)"
  $PY -c "import numpy as np,sys; x=np.load('data/external/feats/mlay_L_ab_extra/done.npy'); sys.exit(0 if x.all() else 1)" && break
done
echo "$(date +%H:%M) 캐싱 완료 -> 학습"
$PY -u scripts/train_music_layers.py --pool concat --stage 4 --out music_L4_concat.pt 2>&1 | grep -vE "UserWarning|return torch|nnAudio" | grep -E "학습 |선택 epoch|v2val EER|bgm   EER|저장"
$PY scripts/gate_music_heads.py music_mert_v5_backup music_S_best music_L4_concat 2>&1 | grep -vE "UserWarning|return torch"
echo "$(date +%H:%M) 끝"
