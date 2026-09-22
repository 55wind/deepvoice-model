cd "$(dirname "$0")/.."
PY=./.venv/Scripts/python.exe
until grep -qa "^완료" logs_voice_aug.log; do sleep 30; done
echo "$(date +%H:%M) 증강 완료 — 특징 캐싱 시작"
bb_gpu() { powershell -NoProfile -Command "\$g=@(nvidia-smi --query-compute-apps=pid --format=csv,noheader); \$b=@(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -like '*BlackBox_Model*' } | ForEach-Object { \$_.ProcessId.ToString() }); @(\$b | Where-Object { \$g -contains \$_ }).Count" | tr -d '\r '; }
while [ "$(bb_gpu)" != "0" ]; do echo "$(date +%H:%M) 블랙박스 GPU 대기"; sleep 60; done
$PY -u scripts/cache_voice_pool.py --manifest data/external/interim/voice_aug_manifest.json \
   --tag vaug --split train --no-tuned --batch 4 2>&1 | grep -avE "UserWarning|return torch|nnAudio" | tail -6
echo "$(date +%H:%M) 캐싱 끝"
