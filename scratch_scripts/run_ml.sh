#!/bin/sh
# 가짜 쪽 다국어 확장 전 과정. 로그는 전부 그대로 남긴다.
cd "$(dirname "$0")/.."
PY=./.venv/Scripts/python.exe
F=data/external/feats; I=data/external/interim
bb_gpu() { powershell -NoProfile -Command "\$g=@(nvidia-smi --query-compute-apps=pid --format=csv,noheader); \$b=@(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -like '*BlackBox_Model*' } | ForEach-Object { \$_.ProcessId.ToString() }); @(\$b | Where-Object { \$g -contains \$_ }).Count" | tr -d '\r '; }
wait_gpu() { while [ "$(bb_gpu)" != "0" ]; do echo "$(date +%H:%M) 블랙박스 GPU 대기"; sleep 60; done; }
until grep -q "받기 끝" logs_fetch_ml.log; do sleep 60; done
echo "$(date +%H:%M) [1] 매니페스트"
$PY - <<'PY'
import json
from pathlib import Path
root = Path('data/external/raw/mlaad/fake')
pairs = json.loads(Path('data/external/raw/mlaad/plan_pairs.json').read_text(encoding='utf-8'))
rows = []
for lang, m in pairs:
    for w in sorted((root / lang / m).glob('*.wav')):
        rows.append({'path': w.resolve().as_posix(), 'dataset': f'mlaad-ml-{lang}-{m}', 'role': 'FS'})
Path('data/external/interim/voice_ml_manifest.json').write_text(json.dumps(rows, ensure_ascii=False), encoding='utf-8')
print('다국어 가짜', len(rows), '· 생성기', len({r['dataset'] for r in rows}))
PY
echo "$(date +%H:%M) [2] 원본 특징 캐싱"; wait_gpu
$PY -u scripts/cache_voice_pool.py --manifest $I/voice_ml_manifest.json --tag vml --split train --no-tuned --batch 4 > logs_cache_vml.log 2>&1
echo "$(date +%H:%M) [3] 증강 (가짜 다국어 · 진짜 한국어 전부)"
$PY -u scripts/make_voice_aug.py --per 1 --fake-manifest $I/voice_ml_manifest.json --real-n 20908 --real-per 1 --seed 11 --out-tag 3 > logs_voice_aug3.log 2>&1
echo "$(date +%H:%M) [4] 증강 특징 캐싱"; wait_gpu
$PY -u scripts/cache_voice_pool.py --manifest $I/voice_aug3_manifest.json --tag vmlaug --split train --no-tuned --batch 4 > logs_cache_vmlaug.log 2>&1
echo "$(date +%H:%M) [5] 학습 6씨드"
for sd in 912 1 2 3 4 5; do
  $PY -u scripts/train_voice_pool.py --tags voice,koreal,vaug,vaug2,vml,vmlaug --feat both --epochs 30 --save-last --seed $sd --out voice_ml_s$sd.pt > logs_tv_ml_$sd.log 2>&1
done
echo "$(date +%H:%M) [6] 관문"
$PY scripts/gate_voice_ens.py X=voice_bal_s912,voice_bal_s1,voice_bal_s2,voice_bal_s3,voice_bal_s4,voice_bal_s5 ML=voice_ml_s912,voice_ml_s1,voice_ml_s2,voice_ml_s3,voice_ml_s4,voice_ml_s5 2>&1 | grep -av UserWarning
echo "$(date +%H:%M) 끝"
