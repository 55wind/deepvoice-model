cd "$(dirname "$0")/.."
export HF_TOKEN=$(powershell -NoProfile -Command "[Environment]::GetEnvironmentVariable('HF_TOKEN','User')" | tr -d '\r')
for try in 1 2 3; do
  ./.venv/Scripts/python.exe -u scripts/fetch_mlaad.py --pairs data/external/raw/mlaad/plan_pairs.json --per-model 100 >> logs_fetch_ml.log 2>&1
  grep -q "받을 것 0개" logs_fetch_ml.log && break
done
echo "$(date +%H:%M) 받기 끝" >> logs_fetch_ml.log
