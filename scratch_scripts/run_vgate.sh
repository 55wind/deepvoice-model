cd "$(dirname "$0")/.."
PY=./.venv/Scripts/python.exe
bb_gpu() { powershell -NoProfile -Command "\$g=@(nvidia-smi --query-compute-apps=pid --format=csv,noheader); \$b=@(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -like '*BlackBox_Model*' } | ForEach-Object { \$_.ProcessId.ToString() }); @(\$b | Where-Object { \$g -contains \$_ }).Count" | tr -d '\r '; }
while [ "$(bb_gpu)" != "0" ]; do echo "$(date +%H:%M) 블랙박스 GPU 대기"; sleep 60; done
$PY -u scripts/cache_replica_stems.py --tag v1 2>&1 | grep -avE "UserWarning|return torch|nnAudio" | tail -3
$PY -u scripts/voice_layers_r2.py v1 2>&1 | grep -avE "UserWarning|return torch|nnAudio" | tail -3
echo "v1 관문 준비 끝 $(date +%H:%M)"
