#!/usr/bin/env bash
set -u
cd "D:/ORCA/Deepvoice_Model"
PY=.venv/Scripts/python.exe
for n in mlaad-ko-chatterbox-multilingual mlaad-ko-fish-s2-pro mlaad-ko-higgs-audio-v2 \
         mlaad-ko-minimax-speech-02-turbo mlaad-ko-moss-tts-1-7b mlaad-ko-moss-tts-8b \
         mlaad-ko-omnivoice mlaad-ko-qwen3-tts-12hz-0-6b-base \
         mlaad-ko-qwen3-tts-12hz-1-7b-base mlaad-ko-voxcpm2 \
         mlaad-ko-bark mlaad-ko-xtts-v2; do
  echo "[$(date +%H:%M:%S)] === $n ==="
  $PY -u scripts/normalize_audio.py --name "$n" --workers 4 2>&1 | tail -4
done
echo "[$(date +%H:%M:%S)] 전부 완료"
