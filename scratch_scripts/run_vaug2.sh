cd "$(dirname "$0")/.."
PY=./.venv/Scripts/python.exe
until grep -qa "^완료" logs_voice_aug2.log; do sleep 30; done
echo "$(date +%H:%M) 증강2 완료 — 캐싱 시작"
bb_gpu() { powershell -NoProfile -Command "\$g=@(nvidia-smi --query-compute-apps=pid --format=csv,noheader); \$b=@(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -like '*BlackBox_Model*' } | ForEach-Object { \$_.ProcessId.ToString() }); @(\$b | Where-Object { \$g -contains \$_ }).Count" | tr -d '\r '; }
while [ "$(bb_gpu)" != "0" ]; do echo "$(date +%H:%M) 블랙박스 GPU 대기"; sleep 60; done
# 진행률을 그대로 남긴다(tail 로 받으면 끝날 때까지 안 보인다)
$PY -u scripts/cache_voice_pool.py --manifest data/external/interim/voice_aug2_manifest.json \
   --tag vaug2 --split train --no-tuned --batch 4 > logs_cache_vaug2.log 2>&1
echo "$(date +%H:%M) 캐싱 끝"
