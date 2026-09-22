cd "$(dirname "$0")/.."
cp models/voice_L_mean.pt submit_hybrid/model/voice_pool.pt
./.venv/Scripts/python.exe -u scripts/build_submit.py --src submit_hybrid -o data/external/packages/U_voice_mean.zip 2>&1 | tail -3
cp models/voice_pool_ko.pt submit_hybrid/model/voice_pool.pt        # 제출 상태(S)로 복원
./.venv/Scripts/python.exe -u scripts/validate_submit.py data/external/packages/U_voice_mean.zip --data submit_hybrid/data --device cpu 2>&1 | grep -vE "UserWarning|return torch|nnAudio" | grep -E "음성 헤드|MERT|종료 코드|FAIL|통과|제출하지"
echo "U 끝 $(date +%H:%M)"
