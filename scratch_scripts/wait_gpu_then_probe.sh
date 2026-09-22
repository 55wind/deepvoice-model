#!/bin/sh
# 블랙박스가 GPU 를 놓을 때까지 기다렸다가 층 탐침을 돌린다.
cd "$(dirname "$0")/.."
while :; do
  bb=$(powershell -NoProfile -Command "@(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -like '*BlackBox*' -or \$_.CommandLine -like '*soup_eval*' -or \$_.CommandLine -like '*train_s2*' }).Count" | tr -d '\r')
  mem=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d '\r ')
  if [ "$bb" = "0" ] && [ "${mem:-99999}" -lt 3000 ]; then break; fi
  echo "$(date +%H:%M) 대기 (블랙박스 $bb, GPU ${mem}MiB)"; sleep 60
done
echo "$(date +%H:%M) GPU 비었음 — 탐침 시작"
./.venv/Scripts/python.exe -u scripts/probe_mert_layers.py extract && ./.venv/Scripts/python.exe -u scripts/probe_mert_layers.py eval
echo "$(date +%H:%M) 끝"
