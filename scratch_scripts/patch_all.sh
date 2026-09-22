#!/usr/bin/env bash
set -e
cd D:/ORCA/Deepvoice_Model
P=.venv/Scripts/python.exe
for i in 1 2 3; do
  case $i in 1) src=probe1_musicpresent;; 2) src=probe2_voicepresent;; 3) src=probe3_duration;; esac
  echo "[$(date +%H:%M:%S)] probeB$i <- $src"
  $P scripts/patch_zip_script.py "data/external/packages/$src.zip" "data/external/packages/probeB$i.zip" "scratch_scripts/script_p$i.py"
done
echo "[$(date +%H:%M:%S)] 전부 완료"
