#!/bin/bash
cd /d/ORCA/Deepvoice_Model
until grep -q "깨진 샤드: 없음" logs_fetch_ab_resume.log 2>/dev/null; do
  if grep -q "깨진 샤드: \[" logs_fetch_ab_resume.log 2>/dev/null; then echo "샤드 복구 실패 — 중단"; exit 1; fi
  sleep 30
done
echo "$(date +%H:%M) 샤드 정상 — 추출 시작"
.venv/Scripts/python.exe -u scripts/extract_artifactbench.py --workers 6 2>&1 | tail -30
echo "$(date +%H:%M) 목록 생성"
.venv/Scripts/python.exe -u scripts/build_music_v5_items.py
for name in v5_val_ai v5_train_ai; do
  while true; do
    while [ "$(powershell -NoProfile -Command '@(Get-CimInstance Win32_Process | Where-Object { $_.Name -eq "python.exe" -and $_.CommandLine -match "BlackBox_Model" }).Count')" != "0" ]; do sleep 30; done
    out=$(.venv/Scripts/python.exe -u scripts/cache_music_items.py --items "data/external/feats/items_$name.json" --tag "$name" --max-items 400 2>&1 | tail -1)
    code=$?
    echo "$(date +%H:%M) [$name] $out"
    [ $code -ne 0 ] && { echo "중단: $name"; exit 1; }
    case "$out" in complete*) break;; esac
  done
done
echo "$(date +%H:%M) 캐시 완료"
