# 공식 베이스라인 분석

`open.zip` 안의 `baseline_submit.zip` (4.2GB) 을 뜯어 본 결과.
주최측이 생각하는 기준 해법이라 우리 설계의 출발점이자 비교 대상이다.

분석일: 2026-08-26.

---

## 1. 구성

```
submit.zip
├── model/
│   ├── df_arena_1b/    4,379 MB   Speech-Arena-2025/DF_Arena_1B_V_1
│   ├── htdemucs/          80 MB   htdemucs (955717e8-8726e21a)
│   └── panns/            312 MB   PANNs Cnn14 (mAP=0.431)
├── script.py            430 lines
└── requirements.txt     matplotlib==3.9.2  ← 이거 한 줄이 전부
```

`requirements.txt` 가 한 줄이라는 게 중요하다. **평가 서버 기본 패키지만으로 충분하다**는
뜻이고, 우리도 추가 설치를 최소화하는 게 안전하다 (설치 오류 = 제출 실패).

## 2. 파이프라인

```
오디오
 ├─→ PANNs Cnn14 (32kHz 리샘플)  ─→ voice_present, music_present
 │      세그먼트별 태깅 후 라벨 그룹 최대값
 │
 └─→ HTDemucs 분리
        ├─ vocals        ─→ DF-Arena 1B ─→ voice_fake  (세그먼트 최대값)
        └─ 나머지 합     ─→ DF-Arena 1B ─→ music_fake  (세그먼트 최대값)

FILE_FAKE = max(voice_present × voice_fake,  music_present × music_fake)
```

- 세그먼트 길이 `SEGMENT_SAMPLES = 64,600` (16kHz 기준 4.04초). AASIST/RawNet 계열 관례다.
- 성분별 fake 확률은 **세그먼트 최대값**으로 집계한다.
- 무음(RMS < 1e-5) 성분은 fake 확률 0으로 처리한다.
- `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` 로 오프라인을 강제한다.
- 지원 확장자: `aac flac m4a mp3 ogg opus wav wma` — 우리 가정보다 넓다.
- 데이터 경로는 `data/test`, `data/sample_submission.csv`. 규칙 탭의 `open/` 표기는 오기다.

## 3. 제출 규격 확인 (실물 대조 완료)

`sample_submission.csv` 실제 내용:

```
ID,FILE_FAKE_PROB,VOICE_FAKE_PROB,MUSIC_FAKE_PROB,VOICE_PRESENT_PROB,MUSIC_PRESENT_PROB
TEST_0000,0.5,0.5,0.5,0.5,0.5
```

- 컬럼 순서는 문서에서 읽은 것과 **동일**하다. 우리 `submit/script.py` 가정이 맞았다.
- 파일에 **BOM 이 붙어 있다.** 읽을 때 `utf-8-sig` 를 써야 한다 (베이스라인도 그렇게 한다).
- 더미 오디오는 16kHz mono PCM_16 WAV, 3.40초.

## 4. 라이선스 — 여기가 문제다

| 구성요소 | 라이선스 |
|---|---|
| **DF-Arena 1B** | **비상업(Non-Commercial)** |
| ↳ 베이스: facebook/wav2vec2-xls-r-1b | Apache-2.0 |
| HTDemucs | MIT (demucs) |
| PANNs Cnn14 | Apache-2.0 |

DF-Arena `LICENSE.txt` Section 2 원문:

> Permission is hereby granted to use, copy, modify, and distribute the original
> contributions, in source or binary form, for **research and non-commercial purposes only** (…)
> 2. Any derivative work must clearly indicate the modifications made and
>    **retain the non-commercial restriction**.
> 3. No part of this software may be sold, licensed, or used in a commercial
>    product or service without prior written permission.

**파생물에 비상업 제한이 전이된다.** 이걸 파인튜닝한 모델은 계속 NC 로 남는다.

### 대회 규정과의 충돌

`docs/data_strategy.md` §4 에서 NC 데이터를 배제한 근거가 그대로 적용된다.

- 동의사항 A: 수상작 저작권이 2차적저작물작성권까지 **주최 측에 독점 귀속**
- 동의사항 B-10(b): 그 라이선스를 부여할 **"제한 없는 권리"** 표명 의무
- 동의사항 B-16: 제출물의 **독점적 소유자** 보증 + 제3자 IP 침해 시 **면책·배상**

DF-Arena 를 파인튜닝한 모델로 수상하면, NC 가 전이된 저작물의 저작권을 정부기관에
독점 귀속시키면서 "제한 없는 권리"를 표명하게 된다. 문언대로면 성립하지 않는다.

**그런데 이 모델을 배포한 주체가 주최측(데이콘 공식 베이스라인)이다.**

두 가지 중 하나다.
1. 주최측은 NC 자산 사용을 문제 삼지 않는다 → §4 의 NC 배제 판정이 과하게 보수적이다
   (SONICS, MLAAD 도 다시 열린다)
2. 문언대로 NC 가 문제다 → **공식 베이스라인 위에 쌓은 해법은 수상할 수 없다**

어느 쪽이든 참가자에게 중요하고, 답은 주최측만 줄 수 있다.

### 우리 대응

**DF-Arena 1B 를 쓰지 않고 그 베이스인 `facebook/wav2vec2-xls-r-1b`(Apache-2.0)에서
직접 파인튜닝한다.** 이유:

- 라이선스 문제가 통째로 사라진다. 백본은 동일하다 (wav2vec2, hidden 1280, 48층).
- 어차피 자체 데이터로 파인튜닝할 거라 DF-Arena 의 안티스푸핑 헤드는 상당 부분 대체된다.
- 한국어·전화채널·AI 음악은 DF-Arena 의 학습 분포에 없다. 우리 데이터로 새로 맞추는 게 낫다.

HTDemucs(MIT), PANNs(Apache-2.0)는 그대로 써도 된다.

### 주최측 문의 (근거가 구체적이라 답을 받기 쉽다)

> [DACON 답변 요청] 공식 베이스라인에 포함된 DF-Arena 1B 는 LICENSE.txt 상
> 비상업 라이선스이며 파생물에도 비상업 제한이 전이됩니다. 동의사항의
> "수상 산출물 저작권 독점 귀속" 및 "제한 없는 권리 표명" 조항과 어떻게
> 정합되는지, 비상업 라이선스 자산(모델·데이터셋)의 사용이 허용되는지
> 확인 부탁드립니다.

이 답변 하나로 DF-Arena 사용 가능 여부와 NC 데이터셋(SONICS, MLAAD) 사용 가능 여부가
동시에 정리된다.

## 5. 약점 — 우리가 이길 지점

### (1) 음악 축이 가장 약하다 — 총점의 27%

DF-Arena 1B 는 **음성** 안티스푸핑 모델이다(`speech`, `antispoofing` 태그, 학습 데이터도 음성).
이걸 HTDemucs 로 분리한 **반주 트랙**에 그대로 적용한다. 완전한 도메인 밖 사용이다.

`docs/data_strategy.md` §1 에서 Music EER 이 총점 27% 로 Voice EER(18%)보다 무겁다고
계산했는데, 베이스라인이 정확히 그 축에서 가장 부실하다. AI 생성 음악 데이터로 음악
전용 헤드를 학습시키는 것이 최대 레버다.

### (2) 세그먼트 집계가 `max` 다

`predict_fake` 는 세그먼트 확률의 최대값을 쓴다. 1분짜리 파일은 세그먼트가 15개인데,
하나만 튀어도 파일 전체가 FAKE 로 간다. 길이에 따라 위양성률이 올라가는 구조다.
로짓 평균, 상위 k 평균, 어텐션 풀링 등 학습된 집계가 더 낫다.

### (3) 전화채널에서 HTDemucs 가 무너진다

HTDemucs 는 44.1kHz 음악 분리용이다. 16kHz 협대역 전화 음성을 넣으면
"vocals 외 나머지"가 의미 없는 잔여 신호가 되고, 그걸 음악 성분이라며 DF-Arena 에 넣는다.
평가셋에 전화채널이 섞여 있다고 명시되어 있으므로 실제로 발생하는 상황이다.

우리는 AI Hub 상담 음성(KtelSpeech, 101GB 실제 전화음성)을 확보했다. 여기서 학습하면
이 구간을 그대로 가져올 수 있다.

### (4) 존재 여부와 진위가 분리되어 있다

PANNs 와 DF-Arena 가 서로 정보를 주고받지 않는다. `FILE_FAKE` 도 곱하기·최대값의
고정 규칙이다. 다섯 출력을 한 모델의 멀티헤드로 묶고 결합까지 학습시키면
File EER(총점 45%)에서 이득이 난다.

### (5) 런타임이 빠듯하다

1,200파일 60분 = 파일당 3초. 그 안에 PANNs(전 파일) + HTDemucs 분리 + DF-Arena 1B ×2성분
×세그먼트를 돌린다. L4 22.4GB 기준으로 여유가 크지 않다. 우리 모델도 이 예산 안에
들어가야 하며, `scripts/validate_submit.py` 가 1,200개 환산 시간을 보고한다.

## 6. 정리

베이스라인은 **zero-shot** 이다 (script.py 의 argparse 설명에 "zero-shot audio deepfake
baseline" 이라고 쓰여 있다). 대회 데이터로 학습한 것이 아니다.

따라서 이기는 방법은 명확하다.

1. `wav2vec2-xls-r-1b`(Apache-2.0)에서 시작해 **우리 데이터로 파인튜닝**
2. **음악 성분 전용 학습** — 총점 27%, 베이스라인이 가장 약한 곳
3. **전화채널 학습** — AI Hub KtelSpeech 확보 완료
4. **5개 출력 멀티헤드 + 학습된 결합** — File EER 45%
5. 세그먼트 집계를 max 대신 학습된 풀링으로
