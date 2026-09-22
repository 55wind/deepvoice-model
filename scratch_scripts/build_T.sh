cd "$(dirname "$0")/.."
cp models/music_L4_concat.pt submit_hybrid/model/music_mert.pt
./.venv/Scripts/python.exe -u scripts/build_submit.py --src submit_hybrid -o data/external/packages/T_mert_concat_ab4.zip 2>&1 | tail -3
cp models/music_S_best.pt submit_hybrid/model/music_mert.pt
./.venv/Scripts/python.exe -u scripts/validate_submit.py data/external/packages/T_mert_concat_ab4.zip --data submit_hybrid/data --device cpu 2>&1 | grep -vE "UserWarning|return torch|nnAudio" | grep -E "MERT|종료 코드|FAIL|통과|제출하지"
echo "T 끝 $(date +%H:%M)"
