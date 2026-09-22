#!/bin/sh
# MERT 미세조정. 감시기 = **블랙박스 PID 가 GPU 연산 목록에 있는가**.
#   이름만 보면 블랙박스 CPU 작업(recv_server 등)에도 멈추고,
#   메모리 총량만 보면 9GB 쓰는 내 학습을 남의 작업으로 오인해 스스로 죽인다(2026-09-22 실측).
cd "$(dirname "$0")/.."
PY=./.venv/Scripts/python.exe
bb_gpu() {
  powershell -NoProfile -Command "\$g=@(nvidia-smi --query-compute-apps=pid --format=csv,noheader); \$b=@(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -like '*BlackBox_Model*' } | ForEach-Object { \$_.ProcessId.ToString() }); @(\$b | Where-Object { \$g -contains \$_ }).Count" | tr -d '\r '
}
kill_mine() { powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -like '*finetune_mert*' } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force }"; }
for try in 1 2 3 4 5 6 7 8; do
  while [ "$(bb_gpu)" != "0" ]; do echo "$(date +%H:%M) 블랙박스가 GPU 사용 중 — 대기"; sleep 60; done
  echo "$(date +%H:%M) 미세조정 시도 $try"
  $PY -u scripts/finetune_mert.py --epochs 8 --batch 4 >> logs_finetune.log 2>&1 &
  pid=$!
  while kill -0 $pid 2>/dev/null; do
    sleep 20
    if [ "$(bb_gpu)" != "0" ]; then echo "$(date +%H:%M) 블랙박스가 GPU 에 올라옴 — 중단"; kill_mine; sleep 10; break; fi
  done
  grep -q "최고 검증 EER" logs_finetune.log && { echo "$(date +%H:%M) 완료"; break; }
done
