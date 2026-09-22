cd "$(dirname "$0")/.."
./.venv/Scripts/python.exe -u scripts/build_submit.py --src submit_hybrid -o data/external/packages/V_music_6seed.zip 2>&1 | tail -3
./.venv/Scripts/python.exe -u scripts/validate_submit.py data/external/packages/V_music_6seed.zip --data submit_hybrid/data --device cpu > logs_validate_V.log 2>&1
./.venv/Scripts/python.exe -c "
import sys,re; sys.stdout.reconfigure(encoding='utf-8',errors='replace')
t=open('logs_validate_V.log','rb').read().decode('cp949','replace')
print('\n'.join(l.strip()[:120] for l in t.splitlines() if re.search(r'\[\s*\d+\.\d+s\]|ok |FAIL|통과|제출하지',l)))"
echo "V 끝 $(date +%H:%M)"
