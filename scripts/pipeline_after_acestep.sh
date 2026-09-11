#!/usr/bin/env bash
# ACE-Step 생성이 끝나면 이어서 도는 파이프라인.
#
#   1. 생성 완료 대기
#   2. 매니페스트 작성 + 풀 갱신
#   3. **진짜 생성 음악을 미지 생성기로 두고** 검증셋 재구성
#      → music EER 0.139 가 진짜인지 처음으로 검증된다
#      (지금까지 음악 검증은 학습과 같은 재합성 계열이었다)
#   4. 학습 → 결과 요약
#
# GPU 는 한 번에 하나만 쓴다. ACE-Step 이 끝난 뒤에 학습이 시작된다.
set -u
cd "$(dirname "$0")/.." || exit 1
PY=./.venv/Scripts/python.exe
LOG=/tmp/pipeline_ace.log
: > "$LOG"
say() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG"; }

say "1) ACE-Step 생성 완료 대기"
prev=-1; stall=0
while true; do
  n=$(ls data/external/interim/gen-acestep-music 2>/dev/null | wc -l)
  running=$(tasklist //FI "IMAGENAME eq python.exe" 2>/dev/null | grep -c "python.exe")
  [ "$n" -ge 240 ] && { say "   생성 $n 곡 — 완료"; break; }
  if [ "$n" = "$prev" ]; then stall=$((stall+1)); else stall=0; fi
  # 20분(60*20s) 동안 늘지 않고 프로세스도 없으면 중단된 것으로 본다
  if [ "$stall" -ge 60 ] && [ "$running" -le 1 ]; then
    say "   생성이 $n 곡에서 멈췄다. 있는 것으로 진행한다"; break
  fi
  prev=$n; sleep 20
done

N=$(ls data/external/interim/gen-acestep-music 2>/dev/null | wc -l)
if [ "$N" -lt 30 ]; then say "생성물이 $N 곡뿐이라 중단"; exit 1; fi

say "2) 매니페스트 작성 (생성 $N 곡)"
PYTHONUTF8=1 $PY - >> "$LOG" 2>&1 <<'PYEOF'
import csv, soundfile as sf
from pathlib import Path
I = Path("data/external/interim"); name = "gen-acestep-music"
F = ["path","dataset","role","license","tier","duration_s","orig_sr","orig_channels","orig_format"]
rows = []
for p in sorted((I/name).glob("*.flac")):
    try: i = sf.info(str(p))
    except Exception: continue
    rows.append({"path": f"{name}/{p.name}", "dataset": name, "role": "FM",
                 "license": "Apache-2.0 (ACE-Step v1 3.5B)", "tier": "A",
                 "duration_s": round(i.frames/i.samplerate, 3), "orig_sr": 16000,
                 "orig_channels": 1, "orig_format": "FLAC"})
with (I/f"{name}.csv").open("w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=F); w.writeheader(); w.writerows(rows)
print(f"   {name}: {len(rows)}개 (role=FM, 진짜 생성 음악)")
PYEOF
$PY scripts/normalize_audio.py --aggregate >> "$LOG" 2>&1
tail -6 "$LOG"

say "3) 검증셋 재구성 — 음악 가짜를 ACE-Step(미지 생성기)로"
$PY scripts/compose_dataset.py --n 5000 --split train --seed 111 \
  --fake-datasets "asv15-train,gen-vocos-kpop,gen-encodec48_3k-kpop,gen-encodec24-kpop,gen-griffinlim-kpop" \
  2>&1 | grep -E "사용 가능|생성 →" | tee -a "$LOG"
$PY scripts/compose_dataset.py --n 800 --split val --seed 112 \
  --fake-datasets "asv4-hold,gen-acestep-music" \
  2>&1 | grep -E "사용 가능|생성 →" | tee -a "$LOG"

say "4) 학습 (재합성 학습 → 진짜 생성 음악 검증)"
PYTHONUTF8=1 $PY -u scripts/train_head.py --epochs 30 --batch 64 --device cuda --segs 4 \
  --tag acestep_val > /tmp/t_acestep.log 2>&1
grep -E "^ep" /tmp/t_acestep.log | grep '\*' | tail -4 | tee -a "$LOG"
grep 최고 /tmp/t_acestep.log | tee -a "$LOG"

say "완료. 상세: /tmp/t_acestep.log"
