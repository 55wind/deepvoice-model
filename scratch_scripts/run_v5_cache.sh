#!/bin/bash
cd /d/ORCA/Deepvoice_Model
for name in v5_val_ai v5_train_ai; do
  while true; do
    n=$(powershell -NoProfile -Command '@(Get-CimInstance Win32_Process | Where-Object { $_.Name -eq "python.exe" -and $_.CommandLine -match "BlackBox_Model" }).Count' | tr -d ' \r')
    if [ "$n" != "0" ]; then sleep 30; continue; fi
    out=$(.venv/Scripts/python.exe -u scripts/cache_music_items.py --items "data/external/feats/items_$name.json" --tag "$name" --max-items 400 2>&1 | tail -1)
    code=$?
    echo "$(date +%H:%M) [$name] $out"
    if [ $code -ne 0 ]; then echo "중단"; exit 1; fi
    case "$out" in complete*) break;; chunk*) ;; *) echo "예상 못한 출력 — 중단"; exit 1;; esac
  done
done
echo "$(date +%H:%M) 캐시 완료"
