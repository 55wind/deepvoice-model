set -u
cd "D:/ORCA/Deepvoice_Model"
PY=.venv/Scripts/python.exe
log(){ echo "[$(date +%H:%M:%S)] $*"; }

# 1) 학습이 끝날 때까지 기다린다 (resume 파일이 지워지면 완주)
log "학습 완료 대기"
for i in $(seq 1 240); do
  [ -f models/head_best.resume.pt ] || break
  sleep 30
done
if [ -f models/head_best.resume.pt ]; then
  log "학습이 아직 안 끝났다 — 현재 최고 체크포인트로 진행"
fi

# 2) 체크포인트 확인
$PY -c "
import torch,sys
ck=torch.load('models/head_best.pt',map_location='cpu',weights_only=False)
print(f\"선택: epoch {ck['epoch']}  검증 EER {ck['eer']:.4f}\")
assert all(torch.isfinite(v).all() for v in ck['state'].values() if v.is_floating_point())
" || { log "체크포인트 이상 — 중단"; exit 1; }

# 3) 헤드 교체 (기존 것은 보존)
[ -f models/head_tuned_prev.pt ] || cp submit_hybrid/model/head_tuned.pt models/head_tuned_prev.pt
cp models/head_best.pt submit_hybrid/model/head_tuned.pt
log "헤드 교체 완료"

# 4) 빌드
log "zip 빌드"
$PY -u scripts/build_submit.py --src submit_hybrid \
  -o data/external/packages/submit_U_newdata.zip 2>&1 | tail -3

# 5) 검증
log "규격·실행 검증"
$PY -u scripts/validate_submit.py data/external/packages/submit_U_newdata.zip \
  --data data/external/raw/dacon-open/data 2>&1 | tail -12
log "끝"
