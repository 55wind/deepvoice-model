#!/usr/bin/env bash
# KsponSpeech(AI Hub dataSetSn=123) 에서 **필요한 조각만** 받는다.
#
# 왜 전체(72GB)를 안 받나
#   목적은 "언어 축이 로컬-실제 격차의 원인인가" 를 확인하는 것이다. 그러려면
#   한국어 검증셋 하나면 된다. 학습용 대량 물량은 원인이 확인된 뒤에 받는다.
#
#   KsponSpeech_eval.zip     536 MB  filekey 50216   독립된 평가 스플릿
#   KsponSpeech_scripts.zip   24 MB  filekey 50217   전사(= TTS 재합성의 재료)
#
# 전사가 있어야 real/fake **쌍**을 만들 수 있다. 같은 문장을 한국어 TTS 로 새로
# 합성하면 그것이 FAKE 다(성분을 새로 생성했다). 원본 파형을 보코더에 통과시킨
# 재합성은 후처리라 REAL 이다 — 이 구분을 놓쳐서 음악 축이 무작위보다 나빴다.
#
#   AIHUB_API_KEY 환경변수 필요. 키는 저장소에 쓰지 않는다.
set -u
cd "$(dirname "$0")/.." || exit 1

SHELL_BIN="$PWD/tools/aihubshell"
DEST="E:/dacon236749_data/aihub/aihub-korean-speech"
FILEKEYS="${1:-50216,50217}"

say() { echo "[$(date '+%H:%M:%S')] $*"; }

[ -x "$SHELL_BIN" ] || { say "aihubshell 이 없다: $SHELL_BIN"; exit 1; }
[ -n "${AIHUB_API_KEY:-}" ] || { say "AIHUB_API_KEY 환경변수가 없다"; exit 1; }

mkdir -p "$DEST" || exit 1
cd "$DEST" || exit 1

# 아카이빙 파일 병합·압축해제까지 aihubshell 이 알아서 한다. 받는 용량의
# 2~3배 여유가 필요하다(AI Hub 안내).
free=$(df -k . | awk 'NR==2{print int($4/1048576)}')
say "받는 곳 $DEST  (여유 ${free} GB)"
say "filekey $FILEKEYS 내려받는다"

# 키는 인자로 넘어가므로 명령어를 그대로 찍지 않는다.
# aihubshell 은 승인이 안 났을 때도 **종료코드 0** 을 낸다(2026-09-01 실측:
# "Download failed with HTTP status 502" 를 찍고 0 으로 끝났다). 종료코드를
# 믿지 말고 출력을 봐야 한다.
out=$(bash "$SHELL_BIN" -mode d -datasetkey 123       -filekey "$FILEKEYS" -aihubapikey "$AIHUB_API_KEY" 2>&1)
rc=$?
echo "$out"

if echo "$out" | grep -q "Download failed"; then
  say "다운로드 거부됨 — 종료코드는 $rc 였지만 실패다"
  say "상세페이지에서 [다운로드] 신청 후 **승인**이 나야 한다:"
  say "  https://aihub.or.kr/aihubdata/data/view.do?currMenu=115&topMenu=100&aihubDataSe=data&dataSetSn=123"
  exit 1
fi
say "종료코드 $rc"
ls -la "$DEST" | head -20
exit $rc
