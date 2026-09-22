#!/bin/bash
cd /d/ORCA/Deepvoice_Model/data/external/raw/artifactbench
base=https://huggingface.co/datasets/intrect/artifactbench/resolve/main/ai_tracks
for f in shard_012 shard_013 shard_014 shard_015 shard_038 shard_039; do
  for try in 1 2 3 4 5; do
    exp=$(curl -sIL -m 60 "$base/$f.parquet" | grep -i "^content-length" | tail -1 | tr -d '\r' | awk '{print $2}')
    got=$(stat -c %s "$f.parquet" 2>/dev/null || echo 0)
    if [ -n "$exp" ] && [ "$got" = "$exp" ]; then echo "$f 완료 $((got/1048576))MB"; break; fi
    curl -sL -m 1800 -C - -o "$f.parquet" "$base/$f.parquet"
  done
done
python -c "
import glob, pyarrow.parquet as pq
bad=[p for p in sorted(glob.glob('shard_*.parquet')) if not (lambda q: (lambda: False)())(p)]
bad=[]
for p in sorted(glob.glob('shard_*.parquet')):
    try: pq.read_metadata(p)
    except Exception: bad.append(p)
print('깨진 샤드:', bad or '없음')
"
