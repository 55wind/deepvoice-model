# 다음 세션 인수인계 (2026-09-19 14:00)

새 세션은 **이 문서 → `docs/HANDOFF.md` 17~22장 → `COMPETITION.md`** 순서로 읽는다.
상세 근거·수치는 전부 HANDOFF 에 있다. 여기는 요약과 할 일만.

## 1. 현재 위치

| 제출 | LB | 비고 |
|---|---|---|
| **S_mert_concat_full.zip** | **0.7507110688** | **최고 기록.** `submit_hybrid/` 가 이 상태 (music_mert.pt md5 a0c0e0f0f340) |
| O_music_v5_noan.zip | 0.7437682116 | 이전 최고 |
| R / Q | 0.7400 / 0.7379 | 층 헤드인데 학습 데이터가 모자랐던 것 |

- 대회: DACON 236749. 제출 마감 **2026-09-29**, 하루 3회. Score = 0.9·ADS + 0.1·CPS.
- 10등 컷 ≈ 0.851. 남은 격차 약 0.10.
- 제출 파일은 `data/external/packages/`(E: 로 가는 정션). 사용자가 직접 올린다.

## 2. 마지막 시도 — T (기각)

`T_mert_concat_ab4.zip` = S 와 같은 구조(MERT 13층 concat 음악 헤드) + 학습에
**ArtifactBench 홀드아웃 4종**(chirp v3.5 · Udio 최신 · Stable Audio v2 · Riffusion) 추가.
패키지는 CPU 검증까지 통과했었다. `submit_hybrid/model/music_mert.pt` 는 S 로 복원돼 있다.

관문 비교 (`python scripts/gate_music_heads.py music_mert_v5_backup music_S_best music_L4_concat`):

| | **YuE 미지 EER** | YuE 적발 | r2 음악 | r4 MP3 | r3 진짜 오탐 |
|---|---|---|---|---|---|
| O | 0.1222 | 84.3% | 0.3050 | 0.2200 | 12.0% |
| S (최고) | 0.0594 | 94.1% | 0.3025 | 0.1800 | 8.0% |
| **T (L4)** | **0.0561** | **98.0%** | **0.2675** | **0.1375** | 12.0% ▲ |

**결과: T 는 LB 에서 S 보다 낮았다(사용자 보고, 정확한 점수는 대화에서 확인). 기각.**
YuE 미지 기준은 이겼지만 진짜 오탐이 8→12% 로 늘었다 — 평가셋 진짜 음악 525개에서 잃은 게 더 컸다.
**관문 규칙 갱신: 미지 생성기 EER 과 진짜 오탐(r3) 둘 다 S 보다 나빠지지 않아야 제출.**
홀드아웃 4종을 학습에 넣는 방향은 보류. `submit_hybrid` 는 S 그대로.

## 3. 이번 세션에서 확정한 것 (중요도 순)

1. **음악 헤드는 MERT 13개 층 이어붙임(concat)이 마지막 층보다 낫다** — LB 로 확인(S +0.0069).
   단 **학습 데이터를 빼면 진다**(Q −0.0059, R −0.0037). 데이터는 늘리기만 할 것.
2. **학습된 헤드를 비교할 때 믿을 로컬 지표 = 처음 보는 생성기 EER**. LB 4점 순서를 거의 맞혔다.
   지금은 YuE 51곡(`r3/unseen_gen.json`)이 그 기준. r2 는 집계·결합식(학습 없는 변경)에만 믿을 것.
3. 운영진 답변(talkboard 417702): **리더보드 프로빙 권장 안 함 → 불이익 가능**. 프로브 제출 금지.
   부분 생성·다중 원천 중 일부만 AI 여도 FAKE. 성분 없는 파일은 FILE_FAKE=0.
4. 기각된 것: 음성 집계 교체, 파일 결합식 변경, ArtifactNet, 말소리 겹침 증강(v6),
   음악 창 집계. 근거는 HANDOFF 17~18장.

## 3-B. 진행 중 — 음성 층 헤드 (2026-09-20 01:05 시작, 자동)

`scratch_scripts/run_voice_layers.sh` 가 백그라운드로 돈다(로그 `logs_run_voiceL.log`).
블랙박스가 GPU 를 놓으면 시작하고, 겹치면(8GB 초과) 스스로 끄고 다시 기다린다.
1. `cache_voice_adlayers.py` — voice/koreal 캐시와 **같은 행**에 AntiDeepfake 전 층(emb_adL.npy) 추가
2. `voice_layers_r2.py` — r2 음성 입력의 창별 DF + AntiDeepfake 층 특징
3. `train_voice_layers.py` — last(대조) / mean / wsum / concat 학습 → `models/voice_L_*.pt`
4. `gate_voice_layers.py` — r2 음성·부분생성·전화채널·파일 EER, 음성 오탐. **첫 줄 회귀값이
   작아야(≈0) 판정이 유효** — 현재 헤드를 같은 특징으로 다시 채점해 기존 창 점수와 대조한다.

판정 기준: 검증 EER 은 0.0007 로 포화라 못 쓴다. r2 **파일 EER** 과 **음성 오탐**이 둘 다
현재 제출 헤드보다 나빠지지 않아야 한다. 통과하면 `submit_hybrid/script.py` 의 `VoicePoolHead`
에 `ad_pool` 지원을 넣어야 한다(아직 안 했다 — 음악의 `pool` 지원과 같은 방식).

## 3-C. 음성 층 헤드 결과와 U 후보 (2026-09-22)

파이프라인은 09-20 19:55 에 완주했다. 회귀 검증은 통과로 본다(창 4,194개 중 18개만 0.01 초과).

| 헤드 | r2 음성 | 부분생성 | 전화채널 | r2 파일 | 음성 오탐 |
|---|---|---|---|---|---|
| 현재 제출(S 의 음성) | 0.1350 | 0.2121 | **0.1400** | **0.1941** | 6.8% |
| last (대조군) | 0.1600 | 0.2146 | 0.1802 | 0.2117 | 4.2% |
| **mean = U** | **0.1275** | 0.2159 | 0.1534 | 0.1941 | 5.5% |
| wsum | 0.1450 | 0.2551 | 0.1668 | 0.1983 | 6.8% |
| concat | 0.1600 | 0.2159 | 0.1999 | 0.2041 | 13.5% |

**대조군이 깨졌다.** `last` 는 현재 제출 헤드와 같은 정보를 쓰는데 더 나쁘다 — 차이가 층이 아니라
학습·선택에서 온다. 원인은 검증 EER 포화(0.0000~0.0007)로 에폭 선택이 무작위인 것.

`U_voice_mean.zip` — S 의 음악 헤드 + `voice_L_mean`. CPU 검증 통과
(`ad_pool=mean` 로드 확인, 음악 `pool=concat`). **음성 축을 LB 에 올리는 첫 시도**다.
근거는 약하다(음성·오탐은 낫고 전화채널·부분생성은 나쁨, 파일 EER 동률).
지면 음성 축은 측정 수단부터 고쳐야 한다 — 학습에 안 쓴 한국어 TTS 4종에 분리·겹침·전화채널을
입힌 시험셋(음악의 r3 에 해당).

## 3-D. FakeMusicCaps 현황

omo 가 09-20 에 전체 6.7GB 를 받아 `raw/fmc-*` 5종 × **5,521개**로 추출해 뒀다(총 27,605).
그런데 **학습에는 600개만** 들어간다(musicldm·musicgen·audioldm2 각 200).
mustango·stableaudio 는 검증용(안 본 생성기)이라 건드리지 말 것.
남은 가짜를 그냥 늘리는 건 위험하다 — T 가 가짜 800개를 더 넣었다가 진짜 오탐 8→12% 로 졌다.
늘리려면 진짜 쪽 균형을 같이 맞춰야 한다.

## 3-E. 디스크

E: 가 100% 차서 빌드가 실패한 적이 있다(2026-09-22). 기각된 패키지(O·Q·R·T·voiceL 후보)를
지워 33GB 를 확보했다. **남은 패키지는 S 와 U 뿐이다.** zip 은 전부 재생성 가능하니
공간이 모자라면 최신 것만 남기고 지운다.

## 3-F. LB 실측 정리 (2026-09-22) — 축별 레버리지가 다르다

| 제출 | 바꾼 것 | LB | S 대비 |
|---|---|---|---|
| **S** | 기준 (13층 concat 음악 헤드) | **0.7507110688** | — |
| V | 음악 헤드 6씨드 평균 | 0.7464039259 | −0.0043 |
| T | 음악 + 홀드아웃 4종 | S 미만(사용자 보고) | − |
| U | **음성 헤드 ad_pool=mean** | 0.7391467831 | **−0.0116** |

**음악 헤드를 바꾸면 ±0.005(노이즈 대역), 음성 헤드를 바꾸면 0.0116 움직였다.**
평가셋 가짜 파일 500개 중 450개가 가짜 음성이라, 음성은 자기 가중(0.2)에 더해
파일 축(0.5)을 좌우한다. **음성이 더 큰 지렛대다** — U 는 방향이 틀렸을 뿐이다.

한 파일이 뒤집힐 때 점수 변화: 음악 0.0015, 파일 0.0009. 최근 음악 변형들의 차이는
파일 네댓 개였다. **±0.005 변화에는 제출을 쓰지 않는다.**

## 3-G. 순서 (2026-09-22 결정)

1. **음악 미세조정** — 관문(YuE 미지 + 진짜 오탐 + r2 + r4)이 작동하는 유일한 축.
   `render_music_stems.py` → `finetune_mert.py`. 스템 렌더링 진행 중.
2. **음성 관문 구축** — 학습에 안 쓴 한국어 TTS 4종에 분리·겹침·전화채널을 입힌 시험셋
   (음악의 r3 에 해당). 음성 검증 EER 이 0.0007 로 포화라 지금은 판정이 불가능하다.
   U 가 그래서 나갔다.
3. **음성 미세조정** — 2번이 선 다음에만. 레버리지가 큰 만큼 눈 감고 쏘면 손해도 크다.

## 4. 다음에 할 일 (추천 순)

1. **음성 헤드에 같은 방식 적용.** `VoicePoolHead` 는 DF-Arena(이미 전 층 주의 결합) +
   AntiDeepfake `last_hidden_state`(**마지막 층만**)를 쓴다. AntiDeepfake 층들을 쓰도록 바꾸면
   음악과 같은 효과가 날 수 있다. 음성은 파일 축(가중 0.5)을 좌우한다.
   캐시 스크립트 `scripts/cache_voice_pool.py`, 학습 `scripts/train_voice_pool.py`.
   **음성 학습 데이터는 한국어만** (사용자 지시, 절대 넓히지 말 것).
2. 음악 데이터 추가: 코덱 증강 3,806개(`items_v6_codec.json`, 오디오 렌더 완료) 를
   `--layers` 로 캐싱해 concat 에 추가. r4 에서 MP3 영향이 작아 기대는 작다.

## 5. 꼭 지킬 것 (어기면 사고)

- **GPU 는 BlackBox_Model 과 공유.** 시작 전 `nvidia-smi` 로 확인. 겹치면 멈춘다.
  - 이 기계는 전원이 불안정하다(09-17 하루 4번 강제 종료). **전체 모델을 한 번에 올리지 말 것** —
    9.8GB/165W 로 꺼졌다. 단계로 쪼갠 스크립트(`cache_replica_stems` → `score_replica_voice/music`)를 쓴다.
  - 재부팅 후 전력 상한이 풀린다. `nvidia-smi --query-gpu=power.limit --format=csv` 가 250(또는 220)W
    인지 확인, 아니면 사용자에게 `nvidia-smi -pl 250` 요청.
  - 긴 GPU 작업은 감시기 달린 실행기로: `scratch_scripts/run_L4.sh` 패턴(청크 100, GPU 8GB 넘으면 즉시 중단).
- 부하 작업(GPU·대량 CPU) 전에는 사용자에게 묻는다. 30분 넘으면 실측 소요를 보고.
- 제출 전 `python scripts/validate_submit.py <zip> --data submit_hybrid/data --device cpu` 필수.
  **`.venv/Scripts/python.exe` 로 돌릴 것** — 시스템 파이썬엔 librosa 가 없다.
- 한 놉씩 바꾼 A/B 제출 금지. 파일명 30자 이하, **한글 파일명 금지**.
- C: 에 쓰지 말 것. AI Hub 데이터는 **국외 반출 금지**(RunPod 등 해외 클라우드 불가).
- 새 모델·데이터는 `docs/sources.md` 에 기록.
- 다른 파일 통계를 쓰는 보정(랭크 정규화 등)은 실격.

## 6. 함정 (이번에 밟은 것)

- `train_music_v4.py --out` / `train_music_layers.py --out` 은 **파일명만**(경로 주면 models/models/).
- `cache_music_items.py --tag X` 는 `mitem_X` 로 저장(`--layers` 면 `mlay_X`). 태그에 접두사 넣지 말 것.
- `train_music_v4.py` 는 없는 캐시 폴더를 **조용히 건너뛴다**. `train_music_layers.py` 는 멈춘다.
- 빌드 로그가 뜨기 전에 검증을 돌리면 BadZipFile. 빌드 완료(`최상위:` 줄) 확인 후 검증.
- Windows 에서 `pkill -f` 는 Git sh 를 못 죽인다. PowerShell `Stop-Process` 로.

## 7. 주요 파일

| 용도 | 경로 |
|---|---|
| 제출 스크립트 | `submit_hybrid/script.py` (층 헤드 지원: 체크포인트에 `pool` 키) |
| 음악 층 헤드 학습 | `scripts/train_music_layers.py --pool concat --stage {2,4}` |
| 층 캐싱 | `scripts/cache_music_items.py --layers` / `scripts/run_layers.sh` |
| 관문 채점 | `scripts/gate_music_heads.py <models 안 이름들>` |
| 복제본 | `data/external/interim/replica/r2`(1,200 균형) · `r3`(노래 450) · `r4`(코덱 900) |
| 모델 | `models/music_S_best.pt`(=S) · `music_L4_concat.pt`(=T) · `music_mert_v5_backup.pt`(=O) |
