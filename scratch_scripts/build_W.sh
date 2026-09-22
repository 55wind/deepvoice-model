cd "$(dirname "$0")/.."
cp models/voice_ko_song.pt submit_hybrid/model/voice_pool.pt
./.venv/Scripts/python.exe -u scripts/build_submit.py --src submit_hybrid -o data/external/packages/W_voice_song.zip 2>&1 | tail -3
cp models/voice_pool_ko.pt submit_hybrid/model/voice_pool.pt
./.venv/Scripts/python.exe -u scripts/validate_submit.py data/external/packages/W_voice_song.zip --data submit_hybrid/data --device cpu > logs_validate_W.log 2>&1
./.venv/Scripts/python.exe -c "
import sys,re; sys.stdout.reconfigure(encoding='utf-8',errors='replace')
t=open('logs_validate_W.log','rb').read().decode('cp949','replace')
print('\n'.join(l.strip()[:120] for l in t.splitlines() if re.search(r'헤드 로드|ok |FAIL|통과|제출하지',l)))"
echo "W 끝 $(date +%H:%M)"
