#!/bin/bash
cd /d/ORCA/Deepvoice_Model/data/external/raw/artifactbench
base=https://huggingface.co/datasets/intrect/artifactbench/resolve/main
curl -sL -m 120 -o artifactbench_v1_manifest.json "$base/artifactbench_v1_manifest.json"
curl -sL -m 120 -o real_tracks.csv "$base/real_tracks.csv"
for i in $(seq -w 0 44); do
  f=shard_0$i.parquet
  [ -s "$f" ] && continue
  echo "$f"
done | xargs -P 6 -I{} sh -c 'curl -sL -m 600 -o {} "https://huggingface.co/datasets/intrect/artifactbench/resolve/main/ai_tracks/{}" && echo "받음 {} $(stat -c %s {})"'
echo "합계 $(du -sh . | cut -f1)"
