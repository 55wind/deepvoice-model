#!/bin/bash
# BlackBox python 이 없고 GPU 메모리가 2.5GB 미만인 상태가 1분 연속이면 시작한다.
ok=0
while [ $ok -lt 3 ]; do
  n=$(powershell -NoProfile -Command "(Get-CimInstance Win32_Process | Where-Object { \$_.CommandLine -match 'BlackBox_Model' -and \$_.Name -match 'python' }).Count")
  m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr -d ' \r')
  if [ "${n:-1}" -eq 0 ] 2>/dev/null && [ -n "$m" ] && [ "$m" -lt 2500 ]; then ok=$((ok+1)); else ok=0; fi
  echo "$(date +%H:%M:%S) blackbox=$n gpu=${m}MiB ok=$ok"
  sleep 20
done
echo "GPU 비었음 $(date +%H:%M:%S) — 시작"
.venv/Scripts/python.exe -u scripts/cache_voice_pool.py --split val --tag koreal --batch 2 --no-tuned --datasets zeroth-korean,aihub-korean-speech > logs_koreal_val.log 2>&1
echo "캐시 종료 코드 $?"
