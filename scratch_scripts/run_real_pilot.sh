cd "$(dirname "$0")/.."
PY=./.venv/Scripts/python.exe
bb_gpu() { powershell -NoProfile -Command "\$g=@(nvidia-smi --query-compute-apps=pid --format=csv,noheader); \$b=@(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -like '*BlackBox_Model*' } | ForEach-Object { \$_.ProcessId.ToString() }); @(\$b | Where-Object { \$g -contains \$_ }).Count" | tr -d '\r '; }
while :; do
  while [ "$(bb_gpu)" != "0" ]; do echo "$(date +%H:%M) 블랙박스 GPU 대기"; sleep 60; done
  $PY -u scripts/cache_music_items.py --items data/external/feats/items_real_pilot.json --tag L_real_pilot --layers --max-items 500 >> logs_cache_realpilot.log 2>&1
  grep -q "^complete" logs_cache_realpilot.log && break
done
echo "$(date +%H:%M) 캐싱 끝 — 학습"
for sd in 0 1 2; do
  $PY -u scripts/train_music_layers.py --pool concat --stage 2 --extra-train mlay_L_real_pilot --seed $sd --out music_real_s$sd.pt > logs_tm_real_$sd.log 2>&1
  echo "real s$sd: $(grep -a 'v2val EER' logs_tm_real_$sd.log | tail -1)"
done
echo "=== 관문 ==="
$PY scripts/gate_music_heads.py music_S_best music_s1_withFMC music_s2_withFMC music_real_s0 music_real_s1 music_real_s2 2>&1 | grep -av UserWarning
echo "$(date +%H:%M) 끝"
