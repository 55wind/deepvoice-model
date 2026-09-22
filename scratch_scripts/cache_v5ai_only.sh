cd "$(dirname "$0")/.."
for i in 1 2 3 4 5 6; do
  out=$(./.venv/Scripts/python.exe -u scripts/cache_music_items.py --items data/external/feats/items_v5_train_ai.json --tag L_v5_ai --layers --max-items 300 2>&1 | grep -vE "UserWarning|return torch|nnAudio")
  echo "$out" | tail -1
  echo "$out" | grep -q "^complete" && break
done
echo "v5_ai 끝 $(date +%H:%M)"
