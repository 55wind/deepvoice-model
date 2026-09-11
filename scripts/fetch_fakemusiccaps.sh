#!/usr/bin/env bash
# FakeMusicCaps (Zenodo 15063698, CC-BY-NC-4.0)
#
# 왜 (2026-09-11)
#   리더보드 실측으로 우리 검증 풀이 평가셋을 재현 못 한다는 것을 증명했다.
#   출처군 비율을 어떻게 섞어도 MERT 음악 EER 이 최대 0.3071 인데 실측은 0.3796 이다.
#   즉 **우리 풀에 없는 종류**가 평가셋에 있다.
#
#   우리가 만든 가짜 음악은 전부 노래 생성기(ACE-Step / Suno / Udio)였다.
#   텍스트→음악(반주·BGM·효과음) 계열은 하나도 없다. FakeMusicCaps 가 그 계열이다:
#   MusicGen · AudioLDM2 · MusicLDM · AudioGen · Mustango · Stable Audio Open,
#   MusicCaps 캡션 기반 27,605개.
set -eu
cd "D:/ORCA/Deepvoice_Model"
DEST="data/external/raw/fakemusiccaps"
mkdir -p "$DEST"
URL="https://zenodo.org/records/15063698/files/FakeMusicCaps.zip?download=1"
echo "[$(date +%H:%M:%S)] 내려받는다 → $DEST/FakeMusicCaps.zip (12GB, 이어받기)"
curl -L -C - --retry 5 --retry-delay 10 --no-progress-meter \
     -o "$DEST/FakeMusicCaps.zip" "$URL"
echo "[$(date +%H:%M:%S)] 완료 $(du -h "$DEST/FakeMusicCaps.zip" | cut -f1)"
