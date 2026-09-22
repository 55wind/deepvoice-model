cd "$(dirname "$0")/.."
for i in 1 2 3 4 5; do
  while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d '\r ')" -gt 4000 ]; do echo "$(date +%H:%M) GPU 사용 중 대기"; sleep 60; done
  out=$(./.venv/Scripts/python.exe -u scripts/cache_music_items.py --items data/external/feats/items_L_ab_extra.json --tag L_ab_extra --layers --max-items 300 2>&1 | grep -vE "UserWarning|return torch|nnAudio")
  echo "$out" | tail -1
  echo "$out" | grep -q "^complete" && break
done
echo "ab_extra 끝 $(date +%H:%M)"
