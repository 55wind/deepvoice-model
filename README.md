# Deepvoice_Model

DACON 236749 — **딥보이스 범죄 대응을 위한 AI 탐지 모델 경진대회**

오디오에 포함된 음성·음악의 **존재 여부**와 각 성분의 **AI 생성 여부(FAKE)** 를 탐지한다.
규정·평가식·제출 규격 전문은 [COMPETITION.md](COMPETITION.md)에 정리해 두었다.

| | |
|---|---|
| 기간 | 2026.08.26 ~ 2026.09.30 10:00 |
| 제출 | 코드 제출(`submit.zip`), 1일 3회 |
| 지표 | `Score = 0.9*ADS + 0.1*CPS` |
| 평가 환경 | Ubuntu 22.04 / Python 3.11.15 / CUDA 12.8 / L4 22.4GiB / 6 vCPU / 28GB RAM |
| 제약 | 추론 60분(1,200파일), 설치 10분, zip 10GB, **인터넷 차단** |

## 구조

```
COMPETITION.md          대회 규정·평가식·제출 규격 (단일 기준 문서)
configs/baseline.yaml   학습 설정
data/                   gitignore. 배치 규칙은 data/README.md
docs/sources.md         사용한 모델·데이터 출처 기록 (2차 평가 필수)
src/deepvoice/
  metrics.py            대회 공식 산식 (EER / ADS / CPS / Score)
  audio.py              디코딩·리샘플·세그먼트
scripts/
  build_submit.py       submit/ → 규격 검증 + submit.zip
  validate_submit.py    평가 서버 레이아웃 재현 후 실제 실행 검증
  score_local.py        로컬 검증셋 점수
submit/                 제출 패키지 원본
  script.py             평가 서버가 실행하는 self-contained 추론 코드
  model/                가중치
  requirements.txt      추가 패키지만 (서버 기본 제공 패키지는 넣지 말 것)
tests/                  metrics 검증
```

## 셋업

로컬은 Python 3.11(평가 서버와 동일)로 맞춘다. GPU는 RTX 3080 10GB.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.7.1 torchaudio==2.7.1
pip install -r requirements-dev.txt
```

대회 데이터:

```powershell
# data/open.zip (약 4.25GB) 다운로드 후
python scripts/extract_open.py
```

## 제출 루프

```powershell
python scripts/build_submit.py --allow-empty-model   # 규격 검증 + zip
python scripts/validate_submit.py                    # 서버와 같은 레이아웃으로 실행
```

`validate_submit.py`가 통과해야 올린다. **제출 오류는 하루 3회 중 1회를 깎는다.**
(zip 구조 불일치로 인한 설치 오류는 차감되지 않는다.)

## 지금 지켜야 할 것

- 평가 데이터로 추가 학습·튜닝·Pseudo-Labeling 금지.
- 파일 단위 독립 예측. 세그먼트 분할·종합은 허용, 다른 파일 통계로 보정은 금지.
- 쓰는 모델·데이터는 그때그때 `docs/sources.md`에 기록. 2차 평가에서 출처를 요구한다.
- 학습 데이터는 제공되지 않는다. 직접 구성해야 하고, 그 구성 자체가 2차 평가 항목이다.
