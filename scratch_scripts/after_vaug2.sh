cd "$(dirname "$0")/.."
PY=./.venv/Scripts/python.exe
until grep -q "캐싱 끝" logs_vaug2.log; do sleep 30; done
echo "$(date +%H:%M) 학습 시작 (voice,koreal,vaug,vaug2 · 30에폭 · 마지막 저장)"
for sd in 912 1 2; do
  $PY -u scripts/train_voice_pool.py --tags voice,koreal,vaug,vaug2 --feat both --epochs 30 --save-last --seed $sd --out voice_bal_s$sd.pt > logs_tv_bal_$sd.log 2>&1
  echo "bal s$sd: $(grep -a '최고' logs_tv_bal_$sd.log | tail -1)"
done
echo "=== v1 관문 ==="
$PY scripts/gate_voice.py v1 voice_ctrl_s912 voice_aug_s912 voice_bal_s912 voice_bal_s1 voice_bal_s2 2>&1 | grep -av UserWarning
echo "=== r2 (파일 축) ==="
$PY scripts/gate_voice_layers.py r2 voice_aug_s912 voice_bal_s912 voice_bal_s1 voice_bal_s2 2>&1 | grep -av UserWarning
echo "$(date +%H:%M) 끝"
