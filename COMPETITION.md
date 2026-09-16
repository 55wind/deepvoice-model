# 딥보이스 범죄 대응을 위한 AI 탐지 모델 경진대회 (DACON 236749)

출처: https://dacon.io/competitions/official/236749/overview/description
정리 기준일: 2026-08-26

## 요약

| 항목 | 값 |
|---|---|
| 주제 | 오디오 내 음성·음악의 존재 여부 + AI 생성(FAKE) 여부 탐지 |
| 형식 | 코드 제출 대회 (`submit.zip` 업로드) |
| 기간 | 2026.08.26 ~ 2026.09.30 10:00 |
| 상금 | 4,200만 원 (최종 7팀) |
| 주최/주관/운영 | 행정안전부·한국지능정보사회진흥원 / 국립과학수사연구원 / 데이콘 |
| 팀 | 최대 5명, 팀 병합 마감 09.23 |
| 제출 | 1일 3회 |
| 언어 | Python |

## 일정

| 날짜 | 내용 |
|---|---|
| 08.18 | 참가 신청 시작 |
| 08.26 | 대회 시작 |
| 09.23 | 팀 병합 마감 |
| 09.29 | 리더보드 제출 마감 |
| 09.30 | 대회 종료 |
| 10.05 | 2차 평가 자료 제출 마감 |
| 10.15 | 2차 평가 및 검증 마감 |
| 10.16 | 최종 결과 발표 |
| 11.27 | 오프라인 시상식(예정) |

## 평가 방식 (2단계)

1. **1차**: Private 리더보드(= 대회 종료 시점 Public) 상위 15팀 선발.
2. **2차**: 진출팀이 '모델 개발 보고서'와 '학습데이터 구성 보고서'(둘 다 HWP) + Private Score 재현 가능한 학습 코드를 제출. 종합 평가로 최종 7팀.
   - 모델 성능 30점 환산식: `30 * (팀 Public / 진출팀 중 최고 Public)^N`, N은 1~5 비공개.

## 예측 항목 (파일당 5개 확률, 0~1)

| 컬럼 | 의미 |
|---|---|
| `FILE_FAKE_PROB` | 파일 전체가 FAKE일 확률 |
| `VOICE_FAKE_PROB` | 음성 성분이 FAKE일 확률 |
| `MUSIC_FAKE_PROB` | 음악 성분이 FAKE일 확률 |
| `VOICE_PRESENT_PROB` | 음성이 존재할 확률 |
| `MUSIC_PRESENT_PROB` | 음악이 존재할 확률 |

제출 CSV는 `ID` + 위 5개 = 6컬럼, UTF-8, 1,200행.

> 컬럼 **순서**는 공식 `sample_submission.csv`가 기준이다. `submit/script.py`는
> `data/sample_submission.csv`가 있으면 그 헤더 순서를 그대로 따르고, 없을 때만
> 위 순서를 쓴다. open.zip 내려받은 뒤 반드시 실제 헤더로 검증할 것.

## 라벨 정의

- FAKE(1) = AI로 생성된 음성 또는 음악 성분. REAL(0) = 실제 원천.
- 음성/음악 중 **하나라도 FAKE면 파일 전체가 FAKE**.
- 실제 원천 오디오에 품질 개선·잡음 제거·음량 조정 등 성분을 새로 생성하지 않는
  후처리만 적용된 경우는 REAL.
- 보컬은 **음성** 성분. 따라서 보컬+반주 노래 = 혼합(voice+music) 오디오.

오디오 유형: 음성 단독 / 음악 단독(보컬 없는 반주·악기음) / 혼합.

### 운영진 확정 답변 (talkboard 417702, 2026-09-16 17:58)

주최측이 직접 답한 것이라 아래 네 줄은 **추정이 아니라 규정이다.**

1. **음성 존재 0 · 음악 존재 0 인 파일은 `FILE_FAKE=0`**. AI로 만든 앰비언트·효과음이어도
   0 이다. 성분이 없으면 파일은 진짜다. (그 외 평가셋 세부 구성은 비공개)
2. **일부 구간만 생성돼도 그 성분은 FAKE.** 최소 생성 길이 기준은 공개하지 않는다.
   → 창 단위 점수를 **평균내면 희석된다.** 한 창만 가짜인 파일도 정답은 1 이다.
3. **여러 화자·악기 중 하나만 AI여도 그 성분은 FAKE.** 2번과 같은 구조.
4. **리더보드 프로빙은 "권장하지 않습니다".** 적용 형태·정도에 따라 사례가 달라
   일률적으로 판단하기 어렵지만, **추후 검증에서 비정상적인 학습·튜닝으로 판단되면
   불이익이 있을 수 있다**고 명시했다.

4번에서 따라오는 우리 규칙:
- 출력 열을 상수·구조값으로 덮는 **프로브 제출을 더 하지 않는다.**
- 제출 모델 안에 LB 역산으로 얻은 숫자를 **상수·임계값·라우팅·학습가중 어디에도 넣지 않는다.**
- 로컬 복제본은 **역산 비율을 쓰지 않는다.** EER 은 계급 비율과 무관하므로 균형 구성
  (축별 50:50)으로도 모델 비교력은 동일하다. 역산이 애초에 필요 없었다.

## 평가 지표

```
Score = 0.9 * ADS + 0.1 * CPS

ADS = 0.5*(1 - File EER) + 0.2*(1 - Voice EER) + 0.3*(1 - Music EER)
CPS = 0.5*ROC_AUC(Voice Presence) + 0.5*ROC_AUC(Music Presence)
```

EER 계산 (대회 공개 코드 그대로):

```python
fpr, tpr, _ = roc_curve(y_true, y_score, pos_label=1, drop_intermediate=False)
fnr = 1 - tpr
idx = np.argmin(np.abs(fpr - fnr))
EER = (fpr[idx] + fnr[idx]) / 2
```

- FAKE가 양성 클래스(1).
- **Voice EER은 음성이 존재하는 샘플에서만**, **Music EER은 음악이 존재하는 샘플에서만** 계산.
- Public = 테스트 전체 100%, Private = 종료 시점 Public (셰이크업 없음).

`src/deepvoice/metrics.py`에 그대로 구현되어 있다.

## 평가 데이터

- 총 1,200개 오디오, 파일당 4초 ~ 1분, 전부 16 kHz로 표준화.
- 확장자는 MP3 / WAV / FLAC 등 혼합 → 디코더가 전부 처리해야 함.
- 일부 샘플에 **전화채널** 오디오 포함 (협대역, 코덱 열화).
- **학습 데이터는 제공되지 않는다.** 참가자가 직접 구성해야 함.

배포 파일 `open.zip`:

```
open.zip
├─ baseline_submit.zip     # 참고용 베이스라인 제출 파일
└─ data/
   ├─ test/TEST_0000.wav ~ TEST_0002.wav   # 형식 확인용 더미 3개
   └─ sample_submission.csv                 # 3행 x 6컬럼
```

## 제출 규격

```
submit.zip
├── model/            # 가중치 (예: model.pt)
├── script.py         # 평가 서버가 자동 실행
└── requirements.txt  # pip install -r 가능해야 함
```

평가 서버가 자동으로 추가하는 항목:

```
├── data/                    # 실제 평가 데이터 (읽기 전용)
└── output/submission.csv    # 여기에 결과를 써야 함
```

> 규칙 탭에는 "script.py 내에서 `open/` 디렉토리의 데이터를 로드"라는 문구가 있으나
> 데이터 탭·평가 탭 구조도는 `data/`로 명시한다. 문서 불일치이므로 `script.py`는
> `data/test`, `open/data/test`, `./test` 순으로 탐색하도록 방어적으로 구현했다.

제한:

| 항목 | 제한 |
|---|---|
| zip 용량 | 10GB (압축 해제 후 32GB) |
| 패키지 설치 | 10분 |
| 추론 실행 | 60분 (1,200개) → 파일당 약 3초 예산 |
| 인터넷 | 설치 시점 외 차단. 모델·데이터 사전 다운로드 금지 |

평가 서버:

| 항목 | 값 |
|---|---|
| OS | Ubuntu 22.04.5 LTS |
| GPU | NVIDIA L4, VRAM 22.4 GiB |
| CPU / RAM | 6 vCPU / 28 GB |
| Python | 3.11.15 |
| CUDA | 12.8 |

기본 설치 패키지 (requirements.txt에 **다시 넣지 말 것**, 버전 충돌 시 설치 오류):

```
torch==2.7.1+cu128        torchaudio==2.7.1+cu128
pandas==2.0.3             numpy==1.26.4
scipy==1.15.3             scikit-learn==1.8.0
joblib==1.5.3             threadpoolctl==3.6.0
transformers==4.57.6      accelerate==1.9.0
huggingface-hub==0.34.4   safetensors==0.6.2
sentencepiece==0.1.99     regex==2023.12.25
einops==0.8.1             librosa==0.10.2.post1
soundfile==0.12.1         soxr==0.5.0.post1
demucs==4.0.1             panns-inference==0.1.1
torchlibrosa==0.1.0       julius==0.2.7
tqdm==4.66.4              loguru==0.7.2
pyyaml==6.0.1             rich==13.7.1
matplotlib==3.10.8        diffq==0.2.4
```

시스템 패키지: git, build-essential, python3.11(-dev/-venv), pip, **ffmpeg**,
libsndfile1(-dev), libffi-dev, libblas3, liblapack3, libomp-dev, libatlas-base-dev,
gfortran, cmake, pkg-config, ninja-build, tzdata, unzip, p7zip-full, libgl1, libglib2.0-0.

> demucs / panns-inference가 기본 제공된다는 점은 힌트다. 음원 분리(보컬/반주)와
> 오디오 태깅을 성분 단위 예측에 쓰라는 의도로 읽힌다.

오류 구분:
- **설치 오류** (zip 구조 불일치, 패키지 설치 실패) → 일일 제출 횟수 **미차감**
- **제출 오류** (script.py 실행 중 발생하는 모든 오류) → 일일 제출 횟수 **차감**

## 대회 규칙 핵심

- 법적 제한 없는 모든 방법론 허용: 사전학습 모델, API, 외부 데이터 수집·생성 전부 가능.
- 사용한 모든 요소의 **출처를 2차 평가 자료에 명시**해야 함 → 지금부터 `docs/sources.md`에 계속 기록할 것.
- 비공개 평가 데이터로 추가 학습 / 모델 튜닝 / Pseudo-Labeling **금지**.
- 평가 데이터는 **파일 단위 독립 예측**.
  - 허용: 한 파일을 세그먼트로 쪼개 추론 후 종합.
  - 금지: 다른 파일의 정보·예측값·통계를 이용한 보정 (배치 정규화된 후처리, 전체 분포 기반 캘리브레이션 등).
- 참가 자격: 대한민국 국민 누구나.
