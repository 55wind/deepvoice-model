# 출처 기록

대회 규칙 2-2)에 따라 **사용한 모든 요소의 출처를 2차 평가 자료에 명시**해야 한다.
나중에 몰아서 쓰면 반드시 빠진다. 쓰는 즉시 여기에 한 줄 추가할 것.

주최측이 2026-09-04 에 외부 자원 범위를 확인해 주었다.

> 누구나 접근 가능한 공개 자원이며 최소 비영리 목적으로의 사용이 허용된 경우
> 사전학습 모델, API, 외부 데이터 수집·생성 등 모든 방법론을 활용할 수 있습니다.

따라서 **비상업(NC) 라이선스도 사용 가능**하다. 아래 표의 `CC-BY-NC-4.0`,
DF-Arena 의 비상업 조항이 여기에 해당한다.

AI Hub 데이터는 전부 사용 가능하되 **국외 반출 금지** 조건이 붙는다.
해외 클라우드 GPU 를 쓸 수 없고 학습은 로컬에서만 한다.

**확인** 열의 뜻 — `파일`: 저장소에 동봉된 LICENSE/README 로 확인. `공개`: 배포처
공개 정보. `미확인`: 아직 근거 문서를 확보하지 못했다. 2차 평가 전에 비워둘 수 없다.

## 사전학습 모델

| 모델 | 출처 / URL | 라이선스 | 확인 | 용도 | 추가일 |
|---|---|---|---|---|---|
| DF-Arena 1B | `Speech-Arena-2025/DF_Arena_1B_V_1` (대회 공식 베이스라인 `open.zip` 동봉) | 자체 라이선스. §1 MIT 파생부, §2 연구·비상업 한정 (파생물도 NC 유지) | 파일 | 세 축(FILE/VOICE/MUSIC) 전부의 판정 모델 | 2026-08-26 |
| wav2vec2-XLS-R-1B | `facebook/wav2vec2-xls-r-1b` (DF-Arena 내부에 동봉) | Apache-2.0 | 공개 | DF-Arena 의 SSL 프론트엔드(동결). 특징 캐시도 여기서 나온다 | 2026-08-26 |
| HTDemucs | `facebook/demucs` (adefossez/demucs, htdemucs) | MIT | 공개 | 보컬/반주 스템 분리. VOICE·MUSIC 축 입력 | 2026-08-27 |
| PANNs Cnn14 (mAP=0.431) | qiuqiangkong/audioset_tagging_cnn, AudioSet 태깅 | Apache-2.0 | 공개 | 음성·음악 **존재** 판정(CPS 두 열) | 2026-08-27 |
| AASIST | clovaai/aasist, 체크포인트는 `SpeechAntiSpoofingBenchmarks/AASIST` | MIT (Copyright NAVER Corp.) | 파일 | **탐색만 하고 채택하지 않음.** 단독 0.3922, 모든 융합이 더 나빴다 | 2026-09-02 |
| AI Music Detection (AST) | `ai_music_detection_large_60s` / `_10s` (AST 기반) | **미확인** | 미확인 | **탐색만 하고 채택하지 않음.** Q안에서 제출해 졌다(0.7116→0.7093) | 2026-09-02 |
| ACE-Step v1 3.5B | ACE-Step 음악 생성 모델 | Apache-2.0 | 파일 | 가짜 음악 **생성**(학습 데이터 제작용). 제출물에는 포함되지 않는다 | 2026-08-30 |
| MusicGen medium | `facebook/musicgen-medium` | CC-BY-NC-4.0 | 공개 | 가짜 음악 **생성**. ACE-Step 과 다른 생성기라 음악 축의 **미지 생성기 검증**에 쓴다. 제출물에는 포함되지 않는다 | 2026-09-08 |
| MERT-v1-95M | `m-a-p/MERT-v1-95M`, arXiv 2306.00107 (Li et al., *MERT: Acoustic Music Understanding Model with Large-Scale Self-supervised Training*) | CC-BY-NC-4.0 | 공개 | **음악 전용 SSL**. 음악 축(ADS 30%)이 EER 0.3996 으로 무작위에 가까운 원인이 음성 모델을 음악에 쓴 것이라 보고 도입. DF-Arena 가 음성에서 하는 역할을 음악에서 한다 | 2026-09-10 |
| SONICS SpecTTTra-α-120s | `awsaf49/sonics-spectttra-alpha-120s`, arXiv 2408.14080 / ICLR 2025 (Rahman et al., *SONICS: Synthetic Or Not — Identifying Counterfeit Songs*). 코드는 github.com/awsaf49/sonics 를 `submit_hybrid/model/sonics_pkg/` 에 벤더링(LICENSE 동봉) | **MIT** | 파일 | **AI 노래 탐지 전용**. 16kHz·최대 120초 입력이라 평가셋 규격과 그대로 맞는다. 음악 축에 처음으로 음악 생성 탐지 목적 모델을 쓴다 | 2026-09-11 |

제출 패키지(`submit_hybrid/model/`)에 실제로 동봉되는 것은 DF-Arena 1B(+XLS-R),
HTDemucs, PANNs, MERT, SONICS 다섯이다. AASIST 와 AI 음악 탐지기는 실험 후 뺐고, ACE-Step 은
데이터 제작 도구라 제출물에 들어가지 않는다.

## 외부 데이터셋

| 데이터셋 | 출처 / URL | 라이선스 | 확인 | 용도 | 추가일 |
|---|---|---|---|---|---|
| DACON 공식 open | 대회 제공 `open.zip` | 대회 규정 | 파일 | 베이스라인·검증셋 구성 | 2026-08-26 |
| ASVspoof 2019 LA | ASVspoof 2019 Logical Access | ODC-BY (비상업 연구 허용) | 공개 | 가짜 음성(FV). train=A01~A06 / val=A07~A19 로 **생성기 홀드아웃** | 2026-08-28 |
| MUSAN | OpenSLR SLR17, Snyder et al. | CC-BY-4.0 | 파일 | 진짜 음성(RS)·진짜 음악(RM)·잡음 | 2026-08-30 |
| FMA small + metadata | github.com/mdeff/fma, Defferrard et al. | 메타데이터 CC-BY-4.0 / 트랙별 CC 개별 | 파일 | 진짜 음악(RM) | 2026-08-30 |
| SONICS | `awsaf49/sonics`, arXiv 2408.14080 | CC-BY-NC-4.0 | 파일 | 가짜 음악(FM) | 2026-08-30 |
| Zeroth-Korean | OpenSLR SLR40 | CC-BY-4.0 | 공개 | 진짜 한국어 음성(RS). 언어 도메인 프로브 | 2026-08-31 |
| MLAAD (표본) | MLAAD 다국어 안티스푸핑 | CC-BY-NC-4.0 | 공개 | **탐색만.** 프로브용 표본 | 2026-09-02 |
| ASVspoof 2021 DF | `SpeechAntiSpoofingBenchmarks/ASVspoof2021_DF` (HF) | ODC-BY (비상업 연구 허용) | 공개 | 가짜 음성(FS). 생성기 100종 이상 + 코덱 변형. **자체 생성 데이터의 지문 문제를 피하려고 도입** | 2026-09-09 |
| AI Hub 상담 음성 | AI Hub dataSetSn=100 | AIHub-NIA, **국외 반출 금지** | 파일 | 진짜 한국어 전화 음성(RS) | 2026-08-26 |
| AI Hub 한국 대중음악 루프 | AI Hub dataSetSn=71767 | AIHub-NIA, **국외 반출 금지** | 파일 | 진짜 음악(RM) | 2026-08-26 |
| AI Hub 국악 악보·음원 | AI Hub dataSetSn=71470 | AIHub-NIA, **국외 반출 금지** | 파일 | 진짜 음악(RM) | 2026-08-26 |
| AI Hub 한국어 음성 (KsponSpeech) | AI Hub 한국어 음성 | AIHub-NIA, **국외 반출 금지** | 파일 | 언어 도메인 프로브(한국어 vs 영어) | 2026-09-03 |
| KtelSpeech | AI Hub 전화 음성 | AIHub-NIA, **국외 반출 금지** | 파일 | 전화 채널 도메인 프로브 | 2026-09-03 |
| MLAAD v5 한국어 12종 | `mueller91/MLAAD` | CC-BY-NC-4.0 | 공개 | **가짜 한국어 음성(FS) 12,000개.** TTS 8종 학습 / 4종 검증으로 생성기 홀드아웃 | 2026-09-12 |
| FakeMusicCaps | FakeMusicCaps (생성기 5종) | CC-BY-NC-4.0 | 공개 | 가짜 음악(FM) 27,605개. 4종 학습 / 2종(mustango·stableaudio) 검증 | 2026-09-12 |
| CtrSVDD | Zenodo 12703261, SVDD Challenge 2024, arXiv 2406.02438 | CC-BY-NC-ND-4.0 | 파일 | 가짜·진짜 **가창**(FV/RV). 공격 A01~A08 학습 / A09~A14 검증 — 주최측이 설계한 생성기 홀드아웃. 같은 가수·같은 코퍼스 안에서 갈려 코퍼스 지름길이 없다 | 2026-09-13 |
| Suno Audio Dataset | `humair025/suno-audio` (HF) | MIT | 공개 | **가짜 음악(FM/FV).** Suno 생성곡 49,698 개 중 10배치(고유 약 6,500곡). 연주곡 · 한국어 노래 · 일반 노래로 분류해 가운데 30초 저장(`scripts/extract_suno_humair.py`). 곡 자체는 Suno 생성물 | 2026-09-15 |
| KsponSpeech | AI Hub 한국어 음성(dataSetSn=123) | AIHub-NIA, **국외 반출 금지** | 파일 | 진짜 한국어 스튜디오 음성(RS). 헤더 없는 PCM 을 FLAC 으로(`scripts/extract_kspon.py`). 대역 지름길 해소용 | 2026-09-13 |
| Zeroth-Korean | OpenSLR SLR40 | CC-BY-4.0 | 공개 | 진짜 한국어 스튜디오 음성(RS). 대역 지름길 해소용 | 2026-09-13 |

## 자체 생성 데이터

| 생성 방법 | 원본 소스 | 생성량 | 라이선스 확인 | 추가일 |
|---|---|---|---|---|
| ACE-Step v1 3.5B (음악 생성) | 텍스트 프롬프트 | 약 500 트랙 | 모델 Apache-2.0, 출력물 자체 사용 | 2026-08-30 |
| 보코더 재합성 (resynthesis) | MUSAN / AI Hub 음성 | `scripts/generate_vocoded.py` | 원본 라이선스 승계 | 2026-08-29 |
| ElevenLabs TTS | 자체 문장 | 소량(프로브용) | API 이용약관. **탐색만** — EER 0.0100 으로 이미 잘 잡힌다 | 2026-09-02 |
| 부분 합성(splice) | 위 진짜/가짜 조합 | `partial_train` / `partial_val` | 원본 라이선스 승계 | 2026-09-02 |
| 후처리 변형 | FMA / MUSAN | `scripts/generate_postproc.py` | 원본 라이선스 승계. **탐색만, 기각** | 2026-09-01 |

## 코드 / 라이브러리

평가 서버 기본 제공 패키지는 COMPETITION.md 에 정리되어 있다. 그 밖에 참고한
구현·논문·레포지토리를 기록한다.

| 항목 | 출처 | 라이선스 | 어디에 썼는지 | 추가일 |
|---|---|---|---|---|
| RawBoost | Tak et al., ICASSP 2022, arXiv 2111.04433 | 논문 (구현은 자체 작성) | `scripts/rawboost.py` — 원시 파형 증강. 외부 데이터 불필요 | 2026-09-06 |
| AASIST | arXiv 2110.01200, clovaai/aasist | MIT | 탐색용 프로브 `scripts/probe_aasist.py` | 2026-09-02 |
| SONICS | arXiv 2408.14080 | 논문 | 가짜 음악 출처 | 2026-08-30 |
| SZU-AFS 시스템 기술서 | arXiv 2408.09933 | 논문 | 방향 설정 근거(SSL 파인튜닝 + 증강 + GAM) | 2026-09-05 |

## ND(CC-BY-NC-ND) 재판정 — 2026-09-13

`docs/data_strategy.md` §4 는 BY-NC-ND 를 "명백히 부적합" 으로 판정했다. 근거는
"리샘플·믹스·세그먼트가 전부 파생물" 이었다. 데이터 재구축 후 전제가 바뀌었다.

| 조건 | 옛 상태 | 지금 |
|---|---|---|
| 우리가 섞는가 | 합성셋을 직접 믹스했다 | **섞지 않는다.** 외부 원본만 쓴다 |
| 2차 평가에 넘길 파일 | 믹스 결과물(= 파생물) | **원본 flac 그대로** |
| 로컬 16kHz 캐시 | 배포 대상에 포함 | 로컬 전용, 넘기지 않는다 |

BY-NC-ND 는 **변형물의 배포**만 금지하고 원본 그대로의 재배포는 허용한다
(NC·BY 조건 하에). NC 자체는 주최측 2026-08-29 서면 답변으로 허용됐다
(`docs/license_inquiry.md`). 따라서 CtrSVDD 를 **원본 그대로 학습 입력으로만**
쓰고, 2차 평가에는 원본과 추출 목록(`scripts/extract_ctrsvdd.py`)을 넘긴다.

남는 위험: 주최측이 "학습 데이터 파일 일체" 를 **우리가 전처리한 형태**로
요구할 경우 ND 와 충돌한다. 그때는 원본 + 전처리 코드를 제출하는 것으로
갈음할 수 있는지 확인이 필요하다. 아래 '남은 확인 사항' 에 넣었다.

## 남은 확인 사항

- **CtrSVDD(ND)**: 2차 평가의 "학습 데이터 파일 일체" 를 원본 + 전처리 코드로
  갈음할 수 있는지 토크 게시판에서 확인할 것. 불가하면 CtrSVDD 를 빼고
  노래 축을 SONICS 만으로 되돌린다.

- **AI Music Detection (AST)** 의 라이선스가 미확인이다. 채택하지 않았으므로
  제출물에는 영향이 없지만, 2차 평가 자료에 실험 이력을 쓸 경우 근거가 필요하다.
- ASVspoof 2019 LA 의 정확한 라이선스 문구를 배포처에서 받아 `파일` 로 승격할 것.
- FMA 는 트랙별 라이선스가 다르다. 실제로 쓴 트랙의 목록과 각 라이선스를
  뽑아둬야 한다(`data/external/raw/fma-metadata` 에 원자료가 있다).

## 우리가 섞은 학습 데이터 — 말소리 겹침 (2026-09-15, 사용자 승인)

음악 헤드 v4 는 AI 음악과 진짜 음악 **양쪽에 같은 분포로** 한국어 진짜 말소리를 겹친
학습 항목을 쓴다(말소리 -23 dBFS 위에 음악 0/-5/-10/-15/-20 dB, 가운데 12초).
토크 417333 운영진 답변("가공 데이터는 원본 데이터와 재현 가능한 코드·설정값·seed 제출")에
따라 **원본 파일 + `scripts/build_music_v4_items.py`(seed 2026915) + 목록 JSON
(`data/external/feats/items_v4_*.json`, 원본 경로·음량 명시) + `scripts/cache_music_items.py`**
를 2차 평가 자료로 제출한다. 섞인 오디오 자체는 저장하지 않는다(임베딩만 캐시).

## 원본 아카이브 삭제 (2026-09-23)

디스크가 차서 아래를 지웠다. **학습·검증에는 영향이 없다** — 전부 추출본이나 특징 캐시가 따로 있다.

| 지운 것 | 크기 | 근거 |
|---|---|---|
| `raw/artifactbench` | 15 GB | parquet 원본. 추출본 `raw/ab/ab-*` 로 학습한다 |
| `raw/ctrsvdd` | 19 GB | 가창. 한국어 전용 규칙으로 학습 제외. 특징 캐시 `feats/song_*` 는 남겼다 |
| `raw/asvspoof2019-hf`, `-la` | 13 GB | 한국어 전용 규칙으로 기각된 데이터 |
| `raw/fakemusiccaps` | 6.7 GB | 7z 압축본. 추출본 `raw/fmc-*` 가 있고 기여도는 중립~마이너스로 측정됨 |
| **`aihub/` 원본 전체** | **193 GB** | 상담음성·K-pop 루프·국악·KsponSpeech 의 **다운로드 원본**. 풀 26,276 항목이 전부 `interim/` 의 16kHz 정규화본으로 해결되는 것을 **전수 확인**한 뒤 삭제. 전처리를 바꿔 다시 뽑아야 하면 AI Hub 에서 재다운로드가 필요하다 |

`interim/` 의 정규화본과 `feats/` 의 캐시는 그대로다. AI Hub 데이터는 여전히 **국외 반출 금지**다.
