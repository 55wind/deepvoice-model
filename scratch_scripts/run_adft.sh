#!/bin/sh
# AntiDeepfake 미세조정: 에폭마다 학습 → v1·r2 채점. 블랙박스가 GPU 에 오르면 끄고 기다렸다가 그 에폭부터 다시.
cd "$(dirname "$0")/.."
PY=./.venv/Scripts/python.exe
bb_gpu() { powershell -NoProfile -Command "\$g=@(nvidia-smi --query-compute-apps=pid --format=csv,noheader); \$b=@(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -like '*BlackBox_Model*' } | ForEach-Object { \$_.ProcessId.ToString() }); @(\$b | Where-Object { \$g -contains \$_ }).Count" | tr -d '\r '; }
kill_mine() { powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -like '*finetune_antidf*' } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force }"; }
for ep in 1 2 3; do
  while :; do
    while [ "$(bb_gpu)" != "0" ]; do echo "$(date +%H:%M) 블랙박스 GPU 대기"; sleep 60; done
    echo "$(date +%H:%M) epoch $ep 학습"
    $PY -u scripts/finetune_antidf.py --epochs $ep --batch 8 --workers 10 >> logs_adft.log 2>&1 &
    pid=$!
    while kill -0 $pid 2>/dev/null; do
      sleep 30
      if [ "$(bb_gpu)" != "0" ]; then echo "$(date +%H:%M) 블랙박스가 GPU 에 올라옴 — 중단"; kill_mine; sleep 10; break; fi
    done
    grep -q "epoch $ep 저장" logs_adft.log && break
  done
  echo "$(date +%H:%M) epoch $ep 채점"
  $PY -u scripts/eval_adft.py ad_ft 2>&1 | grep -avE "UserWarning|nnAudio|Warning|로드|Checkpoint|GPU number" >> logs_adft_eval.log
done
echo "$(date +%H:%M) 끝"
