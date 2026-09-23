# Deepvoice_Model

DACON 236749 딥보이스 탐지 모델 대회.

**새 세션은 [docs/NEXT_SESSION.md](docs/NEXT_SESSION.md) → [docs/HANDOFF.md](docs/HANDOFF.md) 17장부터 읽어라.** 제출 25회의 전체 기록,
리더보드 역산 실측치, 근본 원인 진단, 다음에 할 일이 전부 거기 있다.

규정·평가식·제출 규격은 [COMPETITION.md](COMPETITION.md)가 단일 기준 문서다.

## 지켜야 할 제약

- 제출은 **1일 3회**. `script.py` 실행 중 오류는 횟수를 깎는다. 올리기 전에
  `python scripts/validate_submit.py`를 반드시 통과시킬 것.
- 평가 서버는 **인터넷이 차단**된다. 런타임에 모델·데이터를 받는 코드는 실패한다.
- 평가 서버 기본 제공 패키지는 `submit/requirements.txt`에 다시 넣지 않는다. 버전이
  어긋나면 설치 오류가 난다.
- 평가 데이터로 추가 학습·튜닝·Pseudo-Labeling 금지. 파일 단위 독립 예측이며,
  다른 파일의 통계로 보정하면 실격이다.
- 새로 쓰는 사전학습 모델·외부 데이터는 그때그때 `docs/sources.md`에 기록한다.
  2차 평가에서 출처를 요구한다.
- `submit/script.py`는 self-contained여야 한다. `src/`를 import하지 않는다.
  `src/deepvoice/audio.py`의 디코딩 로직과 중복이 있으니 한쪽을 고치면 다른 쪽도 고칠 것.

## Serena (MCP)

- `.mcp.json`의 `serena` 서버가 심볼 단위 탐색·편집(find_symbol, find_referencing_symbols 등)을 준다.
- uv와 Serena 설치본은 `D:/ORCA/tools/uv`, 설정·메모리는 `D:/ORCA/tools/serena_home`에 있다.
  uv 기본값을 그대로 쓰면 C:(AppData, `~/.local/bin`)에 깔린다. 재설치할 때는 `.mcp.json`의
  `UV_*` 환경변수를 똑같이 걸 것.

## Skill routing

When the user's request matches an available skill, invoke it via the Skill tool. When in doubt, invoke the skill.

Key routing rules:
- Product ideas/brainstorming → invoke /office-hours
- Strategy/scope → invoke /plan-ceo-review
- Architecture → invoke /plan-eng-review
- Design system/plan review → invoke /design-consultation or /plan-design-review
- Full review pipeline → invoke /autoplan
- Bugs/errors → invoke /investigate
- QA/testing site behavior → invoke /qa or /qa-only
- Code review/diff check → invoke /review
- Visual polish → invoke /design-review
- Ship/deploy/PR → invoke /ship or /land-and-deploy
- Save progress → invoke /context-save
- Resume context → invoke /context-restore
- Author a backlog-ready spec/issue → invoke /spec
