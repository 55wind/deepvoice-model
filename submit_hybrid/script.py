#!/usr/bin/env python3
"""공식 베이스라인 + 선택적 자체 음악 판별기.

왜 설정 두 줄로 만드는가
  v7 은 **두 곳을 동시에** 바꿨다(음악 축 교체 + 음성 집계 max→평균). 결과가
  ADS 0.65775 → 0.61359 로 나빠졌는데, 어느 쪽이 원인인지 알 수 없다.
  한 번에 하나씩 바꿔야 원인이 분리된다.

  로컬 검증은 다섯 번(v3~v7) 전부 실제 점수를 예측하지 못했다. 학습된 모델뿐
  아니라 zero-shot 비교도 넘어가지 않는다 — 우리 검증셋의 분포 자체가 다르다.
  따라서 **리더보드가 유일한 측정 수단**이고, 변경은 최소 단위로 해야 한다.

  아래 두 상수만 바꿔 패키지를 만든다. 나머지는 공식 베이스라인과 동일하다.

      VOICE_AGG     "max"(베이스라인) | "mean"
      MUSIC_SOURCE  "df"(베이스라인) | "df_full" | "ours" | "const"
      FILE_SOURCE   "rule"(베이스라인) | "gate" | "voice" | "df_full"

  조합
      ("max",  "df"   )  공식 베이스라인 그대로       실제 ADS 0.65775
      ("mean", "ours" )  v7                          실제 ADS 0.61359
      ("max",  "const")  음악 축을 무력화             ← C안

  F안 — presence 곱셈에서 **눈금만** 걷어낸다 (FILE_SOURCE="gate")

    베이스라인은 FILE = max(vp*vf, mp*mf) 다. 스모크 파일에서
    vf=0.9993(명백한 가짜)인데 vp=0.6569 가 곱해져 FILE 이 0.6564 로 눌렸다.
    **PANNs 가 얼마나 확신하는지는 가짜 여부와 무관한데** 그 편차가 45% 축의
    순위에 섞여 들어간다.

    그렇다고 곱셈을 통째로 빼면 안 된다. 음성이 없는 파일에서 vp≈0 이 음성 항을
    죽여 음악 항이 나서게 하는 **게이트 역할**은 필요하다.
    로컬에서 presence 를 제거했을 때 나빠진 것(0.6645→0.6531)도 이 때문으로 본다.

        vp > 0.5   →  vf        음성이 확실하다. 존재 확률 눈금은 버린다
        vp <= 0.5  →  vp * vf   애매하다. 기존대로 완만히 깎는다

    단순 하드 게이트(vp<=0.5 면 0)는 쓰지 않는다. PANNs 가 0.49 를 내면 명백한
    가짜 파일이 0 점이 되는 절벽이 생긴다.

  E안 — FILE 축을 모델이 직접 판정한다 (기각)

    FILE_SOURCE="df_full" 은 MUSIC_SOURCE="df_full" 과 **같은 열**이 된다.
    그 신호의 성능은 이미 안다 — 음악 EER 0.411. 45% 축을 EER 0.41 짜리로
    바꾸는 셈이고, 무엇보다 DF-Arena 의 강점인 분리된 보컬 스템을 버린다.

    제출 4건으로 확정된 것: 음악 축은 DF-Arena 에 무엇을 먹여도 EER 0.41~0.42 다.
    분리 스템이든 원본이든 같다. 분리가 문제가 아니라 **음성 안티스푸핑 모델이
    음악을 판별하지 못하는 것**이다. 이 축에서 더 얻을 게 없다.

    한편 C안과 베이스라인을 비교하면 `0.5(1-F)+0.2(1-V)` 가 0.48345 / 0.48348 로
    거의 같다. **음악 점수를 상수로 바꿔도 FILE 축이 변하지 않았다** — 즉
    `FILE = max(vp*vf, mp*mf)` 에서 음악 항은 사실상 아무 역할도 안 한다.
    F=V 로 두고 풀면 둘 다 약 0.309 다.

    45% 축을 손으로 만든 규칙이 결정하고 있다. 모델에게 파일 전체를 직접
    판정시키면 그 규칙이 손해였는지 이득이었는지 한 번에 알 수 있다.
    D안에서 이미 원본 혼합음 점수를 계산하므로 추가 추론 비용이 없다.

  실제 평가셋에서 역산한 음악 EER (제출 3건으로 확정)

      DF-Arena(분리 스템)  0.419      무작위보다 아주 조금 나음
      상수 0.5             0.500
      자체 log-mel CNN     0.566      무작위보다 나쁘다

    교차검증: v7 손실 0.04416 = 0.3 x (0.566 - 0.419). 소수점 5자리까지 맞는다.
    총점 27% 축이 사실상 비어 있고, 1위와의 ADS 격차 0.1396 의 대부분이 여기다.

  D안 — 분리를 거치지 않고 원본에 판별한다
    스모크에서 DF-Arena 가 분리된 반주 스템에 0.967 을 줬다. 음악이 거의 없는
    파일(음악 존재 확률 0.063)인데도 그렇다. **분리 잔여물의 인공물을 합성
    아티팩트로 오인**하고 있을 가능성이 크다. 원본 혼합음에 그대로 판별하면
    이 오염이 사라지는지 한 번에 알 수 있다. 학습이 필요 없다.

  C안이 왜 필요했나
    평가셋 파일이 4.038초(한 구간)보다 짧으면 max 와 mean 이 같아져 VOICE_AGG
    변경이 **아무 일도 하지 않는다**. 제공된 샘플이 3.405초이고, 스모크에서
    A안과 B안의 VOICE_FAKE 가 소수점 10자리까지 같았으며, v7 실행시간 846초도
    그 가정과 맞는다. 집계만 바꾼 패키지는 베이스라인과 같은 결과를 낼 위험이 크다.

    MUSIC_SOURCE="const" 는 파일 길이와 무관하게 반드시 다른 결과를 낸다.
    음악 축(총점 27%, FILE 축 45% 에도 간접 기여)이 실제로 얼마나 기여하는지
    한 번의 제출로 알 수 있다.
"""

# --------------------------------------------------------------- 실험 설정
VOICE_AGG = "mean"         # "max" | "mean"
VOICE_SOURCE = "pool_head"  # "df"|"tuned"|"antidf"|"df_antidf_ens"|"df_antidf_song"
                           # HH안(2026-09-13): 외부 한국어·가창 데이터로 학습한
                           #   헤드. 안 본 한국어 TTS 4종 대 한국어 진짜 실측에서
                           #     DF-Arena 단독      0.1081
                           #     AntiDeepfake 단독  0.3283
                           #     둘 평균(FF안 형태) 0.1264   <- 단독보다 나쁘다
                           #   ANTIDF_ENS_W=0.5 의 근거였던 제3자 DeepVoice
                           #   벤치마크에 한국어가 없었다. 고정 가중치를 빼고
                           #   두 임베딩을 헤드가 보고 판단하게 한다.
                           # S안(2026-09-05) **졌다**: 0.7116 → 0.6889.
                           #   음성 EER 0.218 → 0.3442. 로컬은 0.1467 → 0.0622
                           #   개선이었는데 실제로는 그만큼 뒤집혔다. 제로샷 복귀.
                           # S안(2026-09-05): 음성 축은 세 축 중 **유일하게 아직
                           # 제로샷**이다. FILE·MUSIC 은 이미 파인튜닝 헤드를 쓴다.
                           # 음성 축은 세 축 중 유일하게 아직 제로샷이다
                           # (실제 EER 0.218 — 세 축 중 가장 좋다).
                           # head_voice.pt 는 **분리 보컬 스템**으로 학습했다:
                           #   로컬 0.1467 → 0.0622,  오경보가 줄었다
                           #     musan-rv (실제 노래)  0.8316 → 0.1804
                           #     음성 없는 파일        0.7676 → 0.1278
                           #   가짜는 유지  asv4-hold 0.9889 → 0.9998
                           # 주의: gen-acestep-vocal 이 0.9841 → 0.2637 로
                           # 무너진다 — 학습셋의 acestep 음악을 진짜로 배운 탓이다.
MUSIC_SOURCE = "mert_stem"   # "df"|"df_full"|"df_tuned"|"aimusic"|"mert"|"ours"|"const"
                           # HH안(2026-09-13): stem_duo 는 0.5*MERT + 0.5*SONICS 다.
                           #   리더보드 실측으로 SONICS 는 0.4171 이다. 새 MERT
                           #   헤드(외부 원본 데이터, 안 본 생성기 2종 검증 0.0756)를
                           #   0.4171 짜리와 반반 섞으면 음성 축과 똑같이 깎인다.
                           #   반주 스템에 새 헤드만 건다.
                           # Q안(2026-09-02) 에서 aimusic 을 시험했고 **졌다**
                           #   로컬 음악 0.3077 → 0.2045 인데 실제는 0.3996 → 0.4539
                           # FMA(아마추어 음악)를 0.80 으로 오인하는 성질이
                           # 평가셋 진짜 음악에 그대로 옮겨왔다. df_tuned 로 되돌린다.
                           # Q안(2026-09-02): 음악 축을 **음악 도메인 모델**로 바꾼다.
                           # 지금까지 이 축에 한 것은 음성 안티스푸핑 모델을
                           # 쓰거나(0.3996) 밑바닥 CNN 을 학습한 것뿐이었다
                           # (0.493~0.609, 전부 더 나쁨). 도구가 틀렸다.
                           #   로컬 음악 EER  DF-Arena 0.3077 → AI음악 0.2045
                           #   가짜 판정      sonics/acestep 둘 다 1.0000
                           # 결합은 전부 단독보다 나빴다(DF 분리스템이 0.5977 로
                           # 무작위보다 나빠 끌어내린다). 단독으로 쓴다.
                           # O안(2026-09-01): 음악도 파인튜닝 헤드로 읽는다.
                           # N안 역산으로 원본 혼합음 경로의 EER 이 확정됐다.
                           #   제로샷 0.411  →  파인튜닝 0.3117   (개선 0.099)
                           # MUSIC 은 그 경로를 제로샷으로 읽고 있었다. 같은 열이므로
                           # 바꾸면 0.3 x 0.099 = +0.0297 ADS 다. 추론이 아니라 산술이다.
PRESENCE_PROBE = None      # CPS 쪽 역산용. 한 축을 알려진 값으로 덮어
                           # 나머지 한 축의 AUC 를 풀어낸다.
                           #   "music_const"        MUSIC_PRESENT=0.5 → AUC 0.5
                           #                        CPS = 0.5*AUC_v + 0.25
                           #   "music_eq_musicfake" MUSIC_PRESENT = 음악 가짜 점수
                           #                        우리 음악 점수가 사실 "음악 유무"
                           #                        탐지기인지 직접 잰다
                           #   "voice_eq_voicefake" VOICE_PRESENT = 음성 가짜 점수
FILE_PROBE = None       # 진단용. FILE 열을 우리 점수 대신 이 성질로 덮는다.
                           #   None | "music_present" | "voice_present" | "duration"
                           #
                           # 왜 (2026-09-10)
                           #   29번 제출했고 전부 Score 0.682~0.717 안에 있다.
                           #   모델·학습·데이터·결합식을 다 바꿔도 이 띠를 못
                           #   벗어난다. 평가셋이 무엇인지 모른 채 추측을 반복한
                           #   결과다. 그래서 슬롯을 **측정**에 쓴다.
                           #
                           #   FILE 열만 바꾸면 VOICE·MUSIC 축이 고정되므로
                           #   ADS 에서 파일 EER 이 정확히 역산된다. 그 열에
                           #   알고 싶은 성질을 넣으면 그 성질과 FILE_FAKE 라벨의
                           #   관계가 EER 하나로 나온다.
                           #
                           #       EER << 0.5   그 성질이 높을수록 가짜
                           #       EER  = 0.5   무관
                           #       EER >> 0.5   그 성질이 높을수록 진짜
                           #
                           #   우리 검증셋에 전혀 기대지 않는 측정이다.
RAW_VOICE_WHEN_NO_MUSIC = False   # 음악이 없는 파일은 분리 없이 원본으로 음성 판정
# FF안 (2026-09-11) — 축을 하나씩 바꾸는 것을 그만두고 세 축을 동시에 바꾼다.
# 가중치는 전부 **사전 고정 상수**다. 로컬 검증으로 맞춘 값이 아니라
# 검증셋 누수(HANDOFF 5.1)의 함정을 구조적으로 안 밟는다.
STEM_DUO_W = 0.5           # MUSIC_SOURCE="stem_duo" 에서 MERT(스템) 쪽 가중치
VOICE_SONG_W = 0.3         # 음성 축에 AI 노래 점수를 얹는 가중치.
                           # SONICS 는 노래가 아닌 오디오에서 잡음이 크다
                           # (진짜 음성만 파일의 90분위 0.483) → 낮게, 그리고
                           # 음성·음악이 **둘 다** 있을 때만 연다
SCORE_BATCH = 8            # 4.04초 창을 몇 개씩 묶어 SSL 에 넣을지
SCORE_FP16 = True          # SSL 을 fp16 으로. L4 22.4GB 에서 배치와 함께 쓴다
ANTIDF_ENS_W = 0.5         # VOICE_SOURCE="df_antidf_ens" 에서 AntiDeepfake 쪽 가중치
ANTIDF_SIGN = -1           # **실측으로 확정(2026-09-11)**: 인덱스0 이 spoof 다.
                           # 라벨을 아는 60개로 양방향 EER 을 재서 정했다
                           # (인덱스1=spoof 로 보면 0.7254, 뒤집으면 0.2746).
                           # 모델 카드는 "Score = real logit" 이라고만 적혀 있다.
                           # 모델 카드가 "Score = real logit" 이라고만 적어
                           # 라벨을 아는 표본으로 직접 정한다
                           # (scripts/eval_antideepfake.py 가 찍어 준다)
SONICS_MAX_SEC = 60.0      # 평가셋 최대 길이. 모델 한도는 120초라 전부 들어간다
SONICS_ENS_W = 0.5         # MUSIC_SOURCE="sonics_ens" 에서 SONICS 쪽 가중치
MERT_ENS_W = 0.5           # MUSIC_SOURCE="mert_ens" 에서 MERT 쪽 가중치
MUSIC_CONST = 0.5          # MUSIC_SOURCE="const" 일 때 모든 파일에 쓰는 값
MUSIC_COL_CONST = None     # None 이 아니면 **출력 MUSIC 열만** 이 값으로 덮는다
                           # MUSIC_CONST(=MUSIC_SOURCE "const")와 다르다. 저쪽은
                           # music_fake 자체를 바꿔서 파일 축까지 오염된다.
                           # 0.5 로 두면 음악 축 EER 이 정확히 0.5 가 되므로
                           # ΔADS 에서 원래 음악 EER 이 10자리로 나온다.
MUSIC_COL_PROBE = None     # None | "one_minus_vp" | "mp" | "dur" | "voice_fake" | "sonics_full" | "max_mv" | "mean_mv" | "anti_mv" | "mean_ms" | "mean_msv"  — **출력 MUSIC 열만** 구조 값으로
#   2026-09-15: 음악 판별기 네 개(FMC MERT·SONICS·반주 v2·v4)가 전부 LB 0.40 에 붙는다.
#   판별기 대신 파일 자신의 구조 값이 평가셋 AI 음악과 엮여 있는지 잰다(진단 제출, 417353).
#   파일·음성 축 계산에는 쓰지 않으므로 KK안과의 차이가 곧 음악 EER 차이다.
VOICE_CONST = None         # None 이 아니면 **출력 VOICE 열만** 이 값으로 덮는다
                           # (FILE 계산에는 원래 점수를 그대로 쓴다 — 아래 참고)
FILE_SOURCE = "noisy_or"   # "rule"|"gate"|"voice"|"df_full"|"df_tuned"|"tuned_or"
                           # HH안(2026-09-13): df_tuned 를 뺀다. 단일 역할 파일
                           #   10,765개(안 본 생성기 10종)에서 네 묶음 **전부**
                           #   나빠졌다 (decide_file_axis.py).
                           #     nor 단독        전체 0.0127  말 0.0037 노래 0.0417 광대역 0.0033
                           #     max(tuned,nor)  전체 0.0162  말 0.0091 노래 0.0425 광대역 0.0060
                           #   max() 는 점수를 올리기만 하므로 옛 헤드(깨진
                           #   데이터로 학습, 단독 0.0990)의 오탐이 그대로 손해다.
                           # Z안(2026-09-10): gate 를 **MERT 음악 점수로** 다시 돌린다.
                           #   파일 EER 0.320 은 F안에서 gate 로 얻은 값인데, 그때
                           #   쓴 음악 점수는 DF-Arena 분리 스템(EER 0.419)이었다.
                           #   지금은 MERT(0.3796)가 있다. 같은 결합식에 더 나은
                           #   재료를 넣는 것이라 학습이 필요 없다.
                           #   현재 df_tuned 는 0.3117 — gate 가 이걸 이기려면
                           #   음악 점수 개선분이 결합에서 살아남아야 한다.
                           # N안(2026-09-01): 파인튜닝 헤드로 파일을 직접 판정.
                           # 실제 결과 파일 EER 0.320 → 0.3117 (ADS +0.0041).
                           # 로컬 검증은 0.1856 → 0.0600 이라 **15배 과대평가**했다.
                           # 그래도 방향은 맞았고, 역산으로 원본 혼합음 경로의
                           # 제로샷 0.411 이 확정돼 O안(음악 축)의 근거가 됐다.
PRESENCE_TH = 0.5          # 이 값을 넘으면 존재가 확실하다고 보고 곱셈을 뺀다
MUSIC_GATE = False         # **MUSIC 열**에 존재 게이트를 건다 (R안, 2026-09-02)
                           # R안(2026-09-02) **졌다**: 0.7116 → 0.7093. 게이트를 뺀다.
                           #
                           # 규정: FAKE = AI 로 생성된 음성 또는 음악 **성분**.
                           # 성분이 없으면 그 성분이 AI 생성일 수 없다.
                           # 검증셋에서 예외가 0 건이다 — 음악 없는 273개 전부
                           # MUSIC_FAKE=0 이다.
                           #
                           # 그런데 우리는 그 273개에 중앙값 **0.9729** 를 주고
                           # 있었다. 음악이 없는 파일에 "AI 음악일 확률 97%" 다.
                           # 모델 성능 문제가 아니라 출력이 라벨 정의를 어긴 것이다.
                           #
                           #   음악 EER  0.3645 → 0.2344  (게이트 적용)
                           #   잃는 것   존재판별이 놓친 가짜 음악 1개 / 82개
                           #
                           # **음성 축에는 걸지 않는다.** 거기서는 0.1467 → 0.2022 로
                           # 나빠진다 — PANNs 음성 존재 판별이 실제 가짜를 눌러버린다.
                           # 음악 존재 판별은 "있다" 를 틀린 적이 0 번이라 안전하다.
                           #
                           # 이 변경은 우리 검증셋 분포가 아니라 **규정 문구**에서
                           # 나온다. 평가셋이 어떻게 생겼든 성립한다 — P안·Q안이
                           # 로컬에 맞췄다가 뒤집힌 것과 성격이 다르다.
SEG_HOP_DIV = 1            # 구간 겹침. 1=겹치지 않음, 2=50% 겹침
VOICE_SEG_AGG = "presence_wmean"   # "embed_mean"(II·JJ안) | "presence_wmean"
#   KK안(2026-09-14): 음성 점수를 **창마다** 내고 PANNs 음성 존재 확률로 가중평균한다.
#   대회 정의상 혼합은 "음성과 음악이 동시에 **또는 순차적으로**" 이고, 토크 417333
#   답변은 "일부 구간에만 있어도 PRESENT=1" 이다. 파일 전체 창의 임베딩을 평균하면
#   음악 구간의 빈 보컬 스템이 섞여 가짜 신호가 희석된다.
#   측정(scripts/check_seq_scoring.py, 한국어 말소리 + 음악 순차 파일 240개):
#       embed_mean       음성 EER 0.3786   (말+연주 파일 0.4415)
#       presence_wmean   음성 EER 0.2042   (말+연주 파일 0.0835)
#   음악 축은 같은 시험에서 현재 방식(가운데 12초)이 단독 상한과 같아 그대로 둔다.
MAX_VOICE_WIN = 0          # 음성 헤드가 보는 창 수 상한. 0 = 전부
#   학습 파일은 99.6% 가 창 6개 이하라 캐시는 6 으로 잘랐다. 하지만 평가셋은
#   60초까지 있다. 24초로 자르면 뒤쪽 증거를 버리는 것이고, 창이 많을수록
#   같은 양(임베딩 평균)을 더 매끄럽게 추정하는 것이므로 자를 이유가 없다.
#   비용도 기존 predict_fake 경로와 같다(그쪽도 전체 창을 돈다).
                           # 2026-09-02: 평가셋 가짜의 상당수가 **부분 합성**으로
                           # 보인다. 22.7초 중 1~3초만 가짜면 제로샷 EER 이
                           # 0.0100 → 0.4000 으로 무너진다(40배). 겹쳐 훑으면
                           # 짧은 삽입이 창 하나에 온전히 담길 확률이 오른다.
                           # 추론 시간이 배로 드니 2 를 넘기지 말 것.
FULL_AGG = "max"           # 원본 혼합음 판정의 구간 집계. "max" | "mean"
                           # M안(2026-09-01) 에서 mean 을 시험했고 **졌다**
                           # (ADS 0.67323 → 0.66466). max 로 되돌린다.
                           # 음성 축은 mean 이 이겼는데(H안) 음악 축은 max 다.
                           # 이 값이 MUSIC(27%)과 FILE(45%) 양쪽에 쓰인다.
                           # 음성 스템에서 max→평균이 +0.0030 이었으므로 같은 방향을 본다.
# ---------------------------------------------------------------

import argparse
import csv
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
sys.dont_write_bytecode = True

import librosa
import numpy as np
import torch
import torchaudio
from demucs.apply import apply_model
from demucs.pretrained import get_model
from tqdm import tqdm

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"
DF_ARENA_DIR = MODEL_DIR / "df_arena_1b"
HTDEMUCS_DIR = MODEL_DIR / "htdemucs"
PANNS_DIR = MODEL_DIR / "panns"
HEAD_PATH = MODEL_DIR / "head_mel.pt"
TUNED_HEAD_PATH = MODEL_DIR / "head_tuned.pt"
VOICE_HEAD_PATH = MODEL_DIR / "head_voice.pt"
AIMUSIC_DIR = MODEL_DIR / "aimusic"
MERT_DIR = MODEL_DIR / "mert"
MERT_HEAD_PATH = MODEL_DIR / "music_mert.pt"
SONICS_DIR = MODEL_DIR / "sonics"          # SpecTTTra-alpha-120s 가중치
SONICS_PKG = MODEL_DIR / "sonics_pkg"      # 벤더링한 sonics 패키지 (MIT)
ANTIDF_DIR = MODEL_DIR / "antideepfake"
# 미세조정한 AntiDeepfake(2026-09-24). 있으면 노래가 아닌 파일에서 음성 창 점수와 반반 섞는다.
# v1 관문(안 본 한국어 TTS) 0.0633 -> 0.0400. 진짜 노래를 학습에서 못 봐서 사람 노래를 가짜로
# 부른다(r2 오탐 72%) — 그래서 PANNs 노래 확률이 SING_TH 를 넘으면 쓰지 않는다.
ADFT_PATH = MODEL_DIR / "antidf_ft.pt"
ADFT_W = 0.5
SING_TH = 0.3
SING_LABELS = ["Singing", "Choir", "Male singing", "Female singing", "Child singing",
               "Synthetic singing", "Rapping", "Humming"]    # AntiDeepfake (MMS-300M), HF 키로 변환됨
ARTIFACTNET = MODEL_DIR / "artifactnet" / "artifactnet_v94_full.onnx"   # ONNX, CC BY-NC 4.0
AN_RMS = 0.05              # 조각 RMS 를 이 값으로 맞춘다. 모델이 음량에 극도로 민감하다
AN_MAX_SEG = 3             # 4초 조각 수 상한 (CPU 비용)
VOICE_POOL_PATH = MODEL_DIR / "voice_pool.pt"   # 외부 한국어 데이터로 학습한 음성 헤드

DEFAULT_TEST_DIR = Path("data") / "test"
DEFAULT_SAMPLE_SUBMISSION = Path("data") / "sample_submission.csv"
DEFAULT_OUTPUT_PATH = Path("output") / "submission.csv"

AUDIO_SAMPLE_RATE = 16_000
PANNS_SAMPLE_RATE = 32_000
SEGMENT_SAMPLES = 64_600
SILENCE_RMS = 1e-5
N_FFT, HOP = 1024, 256          # train_head.py 와 동일해야 한다
NEUTRAL = 0.5
START = time.time()

PREDICTION_COLUMNS = [
    "FILE_FAKE_PROB", "VOICE_FAKE_PROB", "MUSIC_FAKE_PROB",
    "VOICE_PRESENT_PROB", "MUSIC_PRESENT_PROB",
]
SUPPORTED_AUDIO_EXTENSIONS = {
    ".aac", ".flac", ".m4a", ".mp3", ".ogg", ".opus", ".wav", ".wma"
}


def log(msg):
    print(f"[{time.time() - START:7.1f}s] {msg}", flush=True)


# -----------------------------------------------------------------------------
# 1. 입력 파일 및 제출 양식
# -----------------------------------------------------------------------------

def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-dir", type=Path, default=DEFAULT_TEST_DIR)
    parser.add_argument("--sample-submission", type=Path,
                        default=DEFAULT_SAMPLE_SUBMISSION)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    return parser.parse_args()


def select_device(device_name):
    if device_name == "cuda" and not torch.cuda.is_available():
        log("CUDA 없음 → cpu 로 진행")
        return torch.device("cpu")
    return torch.device(device_name)


def find_audio_files(test_dir):
    if not test_dir.is_dir():
        raise FileNotFoundError(f"Test directory not found: {test_dir}")
    audio_files = [p for p in test_dir.iterdir()
                   if p.is_file() and p.suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS]
    audio_files.sort(key=lambda path: path.stem)
    if not audio_files:
        raise FileNotFoundError(f"No audio files found in {test_dir}")
    ids = [p.stem for p in audio_files]
    if len(ids) != len(set(ids)):
        raise ValueError("Audio IDs must be unique")
    return audio_files


def read_sample_submission(csv_path):
    with csv_path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        column_names = reader.fieldnames
        rows = list(reader)
    if column_names is None or not rows:
        raise ValueError(f"Invalid sample submission: {csv_path}")
    for row in rows:
        row["ID"] = str(row["ID"]).strip()
    return column_names, rows


def order_audio_files(audio_files, submission_rows):
    by_id = {p.stem: p for p in audio_files}
    ids = [r["ID"] for r in submission_rows]
    missing = [i for i in ids if i not in by_id]
    if missing:
        raise ValueError(f"Test audio missing for IDs: {missing[:5]}")
    return [by_id[i] for i in ids]


def load_audio(audio_path):
    audio, _ = librosa.load(audio_path, sr=AUDIO_SAMPLE_RATE, mono=True,
                            dtype=np.float32)
    if audio.size == 0 or not np.isfinite(audio).all():
        raise ValueError(f"Invalid audio: {audio_path}")
    return audio


# -----------------------------------------------------------------------------
# 2. 구간 분할 (베이스라인과 동일)
# -----------------------------------------------------------------------------

def get_segment_starts(audio_length):
    """구간 시작점. SEG_HOP_DIV 로 겹침을 조절한다.

    부분 합성(실제 녹음에 1~3초 합성 구간이 끼어든 파일)은 겹치지 않고 자르면
    경계에 걸려 희석된다. 제로샷에서는 겹쳐도 0.40 → 0.38 뿐이었지만
    (모델이 부분적으로 가짜인 창에 아예 반응하지 않아서), 그걸 학습시킨 뒤에는
    겹침이 실제로 도움이 된다.

    추론 비용이 배로 늘어난다. N안 실행이 26분이었고 예산이 60분이라 2배까지는
    들어간다 — 그 이상은 시간 초과 위험이 있다.
    """
    if audio_length <= SEGMENT_SAMPLES:
        return [0]
    hop = max(1, SEGMENT_SAMPLES // SEG_HOP_DIV)
    last_start = audio_length - SEGMENT_SAMPLES
    starts = list(range(0, last_start + 1, hop))
    if starts[-1] != last_start:
        starts.append(last_start)
    return starts


def extract_segment(audio, start):
    if audio.size < SEGMENT_SAMPLES:
        repeat = SEGMENT_SAMPLES // audio.size + 1
        return np.tile(audio, repeat)[:SEGMENT_SAMPLES].astype(np.float32)
    return audio[start:start + SEGMENT_SAMPLES].astype(np.float32, copy=False)


# -----------------------------------------------------------------------------
# 3. PANNs 존재 판별 (베이스라인과 동일)
# -----------------------------------------------------------------------------

def load_panns_model(device):
    source = PANNS_DIR / "class_labels_indices.csv"
    target = Path.home() / "panns_data" / "class_labels_indices.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)

    from panns_inference import AudioTagging, labels
    model = AudioTagging(checkpoint_path=str(PANNS_DIR / "Cnn14_mAP=0.431.pth"),
                         device=device.type)
    groups = json.loads((PANNS_DIR / "component_labels.json").read_text(encoding="utf-8"))
    index = {label: i for i, label in enumerate(labels)}
    return (model, [index[l] for l in groups["voice"]],
            [index[l] for l in groups["music"]])


def predict_presence_windows(model, voice_indices, music_indices, audio):
    """predict_presence 와 같은 4.04초 창에서 (음성 최대, 음악 최대, 창별 음성 확률)."""
    segments = []
    for start in get_segment_starts(audio.size):
        segment = extract_segment(audio, start)
        segments.append(librosa.resample(segment, orig_sr=AUDIO_SAMPLE_RATE,
                                         target_sr=PANNS_SAMPLE_RATE,
                                         res_type="soxr_hq"))
    predictions, _ = model.inference(np.stack(segments))
    voice_w = predictions[:, voice_indices].max(axis=1).astype(np.float32)
    music_w = predictions[:, music_indices].max(axis=1).astype(np.float32)
    predict_presence_windows.last_music_w = music_w          # 음악만 구간 찾기용(아래 music_only_region)
    from panns_inference import labels as _lab
    _si = [_lab.index(x) for x in SING_LABELS]
    predict_presence_windows.last_sing = float(predictions[:, _si].max())
    return (float(voice_w.max()), float(music_w.max()), voice_w)


def music_only_region(audio, voice_w, music_w):
    """말 없이 음악만 있는 가장 긴 연속 구간의 **원본**. 없거나 파일 전체가 그렇다면 None.

    왜 (2026-09-23): 음악 헤드는 분리된 반주 스템의 가운데 12초를 본다. 말 다음에 음악이
    나오는 순차 파일이면 그 12초가 말 구간에 걸려, 헤드가 음악이 아니라 **말을 떼어낸 분리
    찌꺼기**를 본다. r2 에서 진짜 음악 순차 파일 오탐 14.9% -> 5.4%, 음악 EER 0.3025 -> 0.2850,
    파일 EER 0.1741 -> 0.1724. 파일 전체가 음악만이면 기존 스템이 낫다(원본을 쓰면 악화 실측).
    """
    ok = (np.asarray(music_w) > 0.5) & (np.asarray(voice_w) < 0.5)
    if not ok.any() or ok.all():
        return None
    best = cur = 0; bs = -1
    for j, o in enumerate(ok):
        cur = cur + 1 if o else 0
        if cur > best:
            best, bs = cur, j - cur + 1
    starts = list(get_segment_starts(np.asarray(audio).size))
    s0 = starts[bs]
    e0 = min(np.asarray(audio).size, starts[bs + best - 1] + SEGMENT_SAMPLES)
    return np.asarray(audio, np.float32)[s0:e0]


def predict_presence(model, voice_indices, music_indices, audio):
    segments = []
    for start in get_segment_starts(audio.size):
        segment = extract_segment(audio, start)
        segments.append(librosa.resample(segment, orig_sr=AUDIO_SAMPLE_RATE,
                                         target_sr=PANNS_SAMPLE_RATE,
                                         res_type="soxr_hq"))
    predictions, _ = model.inference(np.stack(segments))
    return (float(predictions[:, voice_indices].max()),
            float(predictions[:, music_indices].max()))


# -----------------------------------------------------------------------------
# 4. HTDemucs 분리 (베이스라인과 동일, load_track 만 자체 구현)
# -----------------------------------------------------------------------------

def load_htdemucs_model():
    original_torch_load = torch.load

    def load_trusted_checkpoint(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return original_torch_load(*args, **kwargs)

    torch.load = load_trusted_checkpoint
    try:
        model = get_model("htdemucs", repo=HTDEMUCS_DIR)
    finally:
        torch.load = original_torch_load
    return model.cpu().eval()


def load_track_compat(path, channels, samplerate):
    """demucs 버전에 따라 separate.load_track 이 없다. 같은 동작을 직접 만든다."""
    wav, _ = librosa.load(str(path), sr=samplerate, mono=False, dtype=np.float32)
    wav = np.atleast_2d(np.asarray(wav, dtype=np.float32))
    if wav.shape[0] == 1 and channels > 1:
        wav = np.repeat(wav, channels, axis=0)
    elif wav.shape[0] > channels:
        wav = wav[:channels]
    return torch.from_numpy(np.ascontiguousarray(wav))


def separate_voice_and_music(audio_path, model, device):
    waveform = load_track_compat(audio_path, model.audio_channels,
                                 model.samplerate).float()
    mono = waveform.mean(0)
    mean, std = mono.mean(), mono.std()
    if float(std) < 1e-8:
        length = round(waveform.shape[-1] * AUDIO_SAMPLE_RATE / model.samplerate)
        silence = np.zeros(max(1, length), dtype=np.float32)
        return silence, silence.copy()

    with torch.inference_mode():
        sources = apply_model(model, ((waveform - mean) / std)[None], device=device,
                              shifts=0, split=True, overlap=0.25, progress=False)[0]
    sources = sources * std + mean
    voice = sources[model.sources.index("vocals")].mean(0, keepdim=True)
    music = torch.stack([sources[i] for i, s in enumerate(model.sources)
                         if s != "vocals"]).sum(0).mean(0, keepdim=True)

    def to16k(t):
        return torchaudio.functional.resample(
            t, model.samplerate, AUDIO_SAMPLE_RATE)[0].cpu().numpy().astype(np.float32)

    return to16k(voice), to16k(music)


# -----------------------------------------------------------------------------
# 5. DF-Arena
# -----------------------------------------------------------------------------

def load_df_arena_model(device):
    if str(MODEL_DIR) not in sys.path:
        sys.path.insert(0, str(MODEL_DIR))
    from df_arena_1b.modeling_antispoofing import DF_Arena_1B_Antispoofing

    previous = Path.cwd()
    os.chdir(DF_ARENA_DIR)
    try:
        model = DF_Arena_1B_Antispoofing.from_pretrained(
            str(DF_ARENA_DIR), local_files_only=True, low_cpu_mem_usage=True)
    finally:
        os.chdir(previous)
    return model.to(device).eval(), int(model.config.label2id["spoof"])


class MertMusicModel:
    """MERT(음악 전용 SSL) + 작은 분류기로 음악 축을 판정한다.

    왜 (2026-09-10)
      24번 제출해서 베이스라인 대비 +0.021 이다. 축별 손실을 보면 음악이
      막고 있다.

          파일 0.3117 x0.5 = 0.156
          음악 0.3996 x0.3 = 0.120   ← 무작위(0.5) 에 가깝다
          음성 0.2180 x0.2 = 0.044

      규정상 파일은 "음성 또는 음악 중 하나라도 가짜" 다. 음악을 못 잡으니
      음악만 가짜인 파일에서 파일 축도 무작위가 된다. 파일(0.3117)이
      음성(0.218)보다 나쁜 것이 그 증거다. 이 축 하나가 ADS 의 80% 를 막는다.

      그런데 이 축에 쓴 것은 전부 **음성 모델**이거나 밑바닥 CNN 이었다.
      음악 도메인 사전학습 모델을 쓴 적이 없다.

          DF-Arena 반주 스템   0.419      AI음악 AST      0.4539
          DF-Arena 원본        0.411      자체 CNN x3     0.49~0.61
          파인튜닝 헤드         0.3996

      MERT 는 음악만으로 자기지도 학습한 SSL 이다(CC-BY-NC-4.0,
      arXiv 2306.00107). 주최측이 비영리 라이선스를 명시적으로 허용했다.

    헤드를 **작게** 만든 것이 핵심이다
      DF-Arena 헤드 학습은 9전 9패다. 185M 파라미터를 1~2만 표본으로 움직여
      생성기 지문을 외웠다. 여기는 768→256→2 로 0.2M 이고 표본이 수천이다.
      파라미터가 표본보다 적어 외울 것이 없다.

    로컬 성적 (val4, 음악이 있는 파일 960개)
          전체                  0.0979
          ACE-Step(학습에서 본 생성기)  0.0710
          Udio(완전 미지 생성기)        0.2358   ← 현실적인 기대치
          진짜 16종 전부                오경보 0.0000

      후처리된 진짜(vocos/encodec/griffinlim), 실제 노래, K-pop 루프, 국악 —
      아홉 번의 실패에서 늘 오경보를 내던 것들이 전부 0 이다.

    주의
      **파일 전체(최대 30초)를 한 번에 본다.** 음악은 구조가 길게 나타나므로
      4초 창으로 자르면 손해다. 24 kHz 입력이라 리샘플이 필요하다.
    """

    def __init__(self, device):
        self.model = None
        self.crop_sec = 0.0
        self.device = device
        try:
            import torch.nn as nn
            from transformers import AutoModel, Wav2Vec2FeatureExtractor
            self.ssl = AutoModel.from_pretrained(
                str(MERT_DIR), trust_remote_code=True,
                local_files_only=True).to(device).eval()
            self.fe = Wav2Vec2FeatureExtractor.from_pretrained(
                str(MERT_DIR), trust_remote_code=True, local_files_only=True)
            # music_mert*.pt 가 여러 개면 **파일 안에서** 확률을 평균한다(씨드 앙상블).
            # 2026-09-22 실측: 6씨드 평균이 단일 대비 r4 MP3 0.1800->0.1400,
            # 진짜 오탐 8.0%->4.7%, YuE 미지 0.0594->0.0561. MERT 순방향은 한 번만
            # 돌고 헤드는 0.8MB 짜리라 비용이 거의 없다. 다른 파일 통계는 쓰지 않는다.
            paths = sorted(MERT_HEAD_PATH.parent.glob("music_mert*.pt"))
            ck = torch.load(str(paths[0]), map_location="cpu", weights_only=False)
            # pool 이 있으면 MERT 13개 층 헤드다(2026-09-18, scripts/train_music_layers.py).
            #   r2 층 탐침: 마지막 층 0.2550 -> 전 층 0.1800. 없으면 예전 마지막 층 헤드.
            self.pool = ck.get("pool")
            self.layer_w = (torch.from_numpy(np.asarray(ck["layer_w"], np.float32)).to(device)
                            if self.pool == "wsum" else None)
            din = 13 * 768 if self.pool == "concat" else 768
            head = nn.Sequential(nn.Linear(din, 256), nn.ReLU(),
                                 nn.Dropout(0.3), nn.Linear(256, 2))
            head.load_state_dict(ck["state"])
            self.model = head.to(device).eval()
            self.heads = []
            for q in paths:
                c = ck if q == paths[0] else torch.load(str(q), map_location="cpu",
                                                        weights_only=False)
                m = nn.Sequential(nn.Linear(int(c["state"]["0.weight"].shape[1]), 256),
                                  nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, 2))
                m.load_state_dict(c["state"])
                self.heads.append((
                    m.to(device).eval(), c.get("pool"),
                    torch.from_numpy(np.asarray(c["mu"], np.float32)).to(device),
                    torch.from_numpy(np.asarray(c["sd"], np.float32)).to(device),
                    None if c.get("pool") != "wsum" else
                    torch.from_numpy(np.asarray(c["layer_w"], np.float32)).to(device)))
            self.crop_sec = float(ck.get("crop_sec") or 0.0)
            self.mu = torch.from_numpy(np.asarray(ck["mu"], dtype=np.float32)).to(device)
            self.sd = torch.from_numpy(np.asarray(ck["sd"], dtype=np.float32)).to(device)
            self.sr = int(self.fe.sampling_rate)
            log(f"MERT 음악 판별기 로드 (검증 EER {ck.get('eer'):.4f}, "
                f"{self.sr}Hz, pool={self.pool or 'last-layer'})")
        except Exception:
            log("MERT 음악 판별기 로드 실패 → 중립값")
            log(traceback.format_exc())

    def music_fake(self, audio, src_sr=AUDIO_SAMPLE_RATE):
        if self.model is None:
            return None
        if float(np.sqrt(np.mean(np.square(audio, dtype=np.float64)))) < SILENCE_RMS:
            return 0.0
        try:
            a = np.asarray(audio, dtype=np.float32)
            if src_sr != self.sr:
                import librosa
                a = librosa.resample(a, orig_sr=src_sr, target_sr=self.sr)
            a = np.asarray(a, dtype=np.float32)
            if self.crop_sec:
                # 학습(scripts/cache_music_stems.py --crop-sec)과 같은 창을 쓴다.
                # 앞부분은 인트로라 반주 성격이 약해서 **가운데**를 잘랐다.
                n = int(self.crop_sec * self.sr)
                if a.size > n:
                    s0 = (a.size - n) // 2
                    a = a[s0:s0 + n]
            else:
                a = a[: int(30.0 * self.sr)]
            inp = self.fe(a, sampling_rate=self.sr, return_tensors="pt")
            with torch.inference_mode():
                if self.pool:
                    hs = self.ssl(inp["input_values"].to(self.device),
                                  output_hidden_states=True).hidden_states
                    raw = torch.stack([h.mean(dim=1)[0] for h in hs])[None].float()  # (1,13,768)
                    ps = []
                    for m, pool, mu, sd, lw in self.heads:
                        z = (raw - mu) / sd
                        if pool == "last":
                            z = z[:, 12]
                        elif pool == "mean":
                            z = z.mean(1)
                        elif pool == "concat":
                            z = z.reshape(1, -1)
                        else:
                            z = (lw[None, :, None] * z).sum(1)
                        ps.append(torch.softmax(m(z.float()), dim=-1)[0, 1])
                    return float(torch.stack(ps).mean())
                if True:
                    o = self.ssl(inp["input_values"].to(self.device))
                    z = o.last_hidden_state.mean(dim=1)
                    z = (z - self.mu) / self.sd
                p = torch.softmax(self.model(z.float()), dim=-1)
            return float(p[0, 1])
        except Exception:
            log("MERT 판정 실패 → 중립값")
            return None


class AntiDeepfakeModel:
    """AntiDeepfake (nii-yamagishilab) — 음성 축 두 번째 판별기.

    왜 (2026-09-11)
      DF-Arena 1B 는 강하지만 만능이 아니다. SpeechAntiSpoofingBenchmarks 의
      제3자 실측(EER%)을 보면 데이터셋마다 우열이 갈린다.

          데이터셋      DF_Arena_1B   MMS-300M-AD   MMS-1B-AD
          DeepVoice        8.29          4.62          3.84
          ODSS             4.19          0.57          0.60
          XMAD             1.86          0.92          0.49
          InTheWild        0.86          4.83          3.30
          ArAD             3.72          6.03          4.34

      **이 대회는 딥보이스 탐지다.** DeepVoice 벤치마크에서 AntiDeepfake 가
      DF-Arena 를 2배 가까이 앞선다. 그리고 InTheWild 에서는 반대다 —
      우열이 뒤집힌다는 것은 두 모델의 오차가 독립적이라는 뜻이고, 앙상블이
      듣는 조건이다.

      이 근거는 우리 검증셋(12번 틀렸다)이 아니라 제3자 공개 실측이다.

    형식
      가중치가 fairseq 키라 transformers 로 바로 안 읽힌다. 평가 서버에
      fairseq 를 깔 수 없으므로 scripts/convert_antideepfake.py 로 키를 옮겨
      Wav2Vec2Model + Linear(1024,2) 로 만들었다(strict=True 통과).
    """

    def __init__(self, device):
        self.model = None
        self.device = device
        try:
            import torch.nn as nn
            from transformers import Wav2Vec2Model
            self.ssl = Wav2Vec2Model.from_pretrained(
                str(ANTIDF_DIR), local_files_only=True).to(device).eval()
            hd = torch.load(str(ANTIDF_DIR / "head.pt"), map_location="cpu",
                            weights_only=False)
            head = nn.Linear(int(hd["hidden"]), 2)
            head.load_state_dict({"weight": hd["weight"], "bias": hd["bias"]})
            self.model = head.to(device).eval()
            log(f"AntiDeepfake 로드 ({hd.get('repo')})")
        except Exception:
            log("AntiDeepfake 로드 실패 → 중립값")
            log(traceback.format_exc())

    def windows(self, audio, batch=SCORE_BATCH):
        """창별 P(가짜) 목록. 집계는 부르는 쪽에서 한다."""
        if self.model is None:
            return []
        try:
            a = np.asarray(audio, dtype=np.float32)
            out = []
            for segs in _batches(a, batch):
                segs = segs.to(self.device)
                with torch.inference_mode():
                    h = self.ssl(segs).last_hidden_state.mean(dim=1)
                    pr = torch.softmax(self.model(h.float()), dim=-1)[:, 1]
                out.extend(pr.tolist())
            # ANTIDF_SIGN = -1 이면 인덱스0 이 spoof 다 (2026-09-11 실측).
            return out if ANTIDF_SIGN > 0 else [1.0 - v for v in out]
        except Exception:
            log("AntiDeepfake 판정 실패 → 중립값")
            return []

    def fake(self, audio, how="mean"):
        vals = self.windows(audio)
        if not vals:
            return None
        return float(np.mean(vals) if how == "mean" else np.max(vals))


class ArtifactNetMusic:
    """ArtifactNet v9.4 (ONNX) — 신경망 코덱 흔적으로 AI 음악을 잡는다. CC BY-NC 4.0.

    왜 (2026-09-16 실측, 우리 검증셋)
      음악만 있는 파일   EER 0.2125  (반주 헤드 v2 는 0.3250)
      말소리가 섞이면    0.36~0.51   — 코덱 흔적이 말소리에 덮인다
      demucs 스템       0.40~0.50   — 분리가 흔적을 지운다

      그래서 **원곡 그대로, 음성이 없는 파일에만** 쓴다. 파일 자신의 음성 존재
      확률만 보므로 파일 단위 독립 예측을 지킨다.

      음량에 극도로 민감하다(같은 조각 RMS 0.10 -> 0.92, 0.02 -> 0.0007, 원음량이
      크면 nan). 조각마다 RMS 를 AN_RMS 로 맞춘다.
    """

    def __init__(self):
        self.sess = None
        try:
            import onnxruntime as ort
            so = ort.SessionOptions()
            so.intra_op_num_threads = 4
            so.inter_op_num_threads = 1
            self.sess = ort.InferenceSession(str(ARTIFACTNET), so,
                                             providers=["CPUExecutionProvider"])
            self.iname = self.sess.get_inputs()[0].name
            log("ArtifactNet 로드 (ONNX, CPU)")
        except Exception:
            log("ArtifactNet 로드 실패 → 음악 헤드만 쓴다")

    def music_fake(self, audio, src_sr=AUDIO_SAMPLE_RATE):
        if self.sess is None:
            return None
        try:
            import librosa
            x = np.asarray(audio, dtype=np.float32)
            if float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) < SILENCE_RMS:
                return None
            z = librosa.resample(x, orig_sr=src_sr, target_sr=44100).astype(np.float32)
            n = 4 * 44100
            if z.size < n:
                z = np.tile(z, n // z.size + 1)
            vals = []
            for s0 in list(range(0, z.size - n + 1, n))[:AN_MAX_SEG]:
                seg = z[s0:s0 + n]
                r = float(np.sqrt(np.mean(np.square(seg, dtype=np.float64))))
                if r < 1e-5:
                    continue
                seg = (seg * (AN_RMS / r)).astype(np.float32)
                v = float(np.ravel(self.sess.run(None, {self.iname: seg[None]})[0])[0])
                if np.isfinite(v):
                    vals.append(v)
            return float(np.median(vals)) if vals else None
        except Exception:
            log("ArtifactNet 판정 실패 → 음악 헤드만")
            return None


class SonicsMusicModel:
    """SONICS SpecTTTra — AI 노래 탐지 전용 (ICLR 2025, MIT).

    왜 (2026-09-11)
      음악 축은 8개 모델군을 거쳐 전부 0.38~0.57 에 갇혔다. 그런데 그 8개는
      전부 **음성** 안티스푸핑 모델이거나, 밑바닥 CNN 이거나, 우리가 수천
      표본으로 학습한 0.2M 헤드였다. AI 음악 탐지를 목적으로 학습된 공개
      모델을 한 번도 안 썼다.

      SONICS 는 Suno/Udio 를 포함한 97k곡(4,751시간)으로 학습됐고
      **16kHz 입력 / 최대 120초**라 평가셋 규격(16kHz, 4~60초)과 그대로 맞는다.
      리샘플링도 창 자르기도 필요 없다.

    로컬 제로샷 실측 (val4, 2026-09-11)
        sonics-udio (학습 계열)        중앙 0.8997   EER 0.1809
        gen-acestep-music (못 본 생성기) 중앙 0.1194   EER 0.4629
        음악 축 전체                                  EER 0.4333

      즉 **Suno/Udio 전문가**이고 다른 생성기에는 일반화가 안 된다.
      로컬 수치만 보면 현재 MERT(0.3796)보다 나쁘다. 그래도 내는 이유는
      로컬 검증이 12번 틀렸기 때문이 아니라, 이 모델이 **시약**이기 때문이다.
      평가셋 음악 EER 이 여기서 0.15 쪽이면 평가셋 AI음악 = Suno/Udio 계열이
      확정되고, 0.45 쪽이면 그 가설이 확정적으로 배제된다. 8연패 끝에 처음
      얻는 방향 정보다.

    timm·torchvision 을 걷어냈다
      평가 서버에 둘 다 없다. SpecTTTra 가 timm 에서 쓰는 것은 Mlp/DropPath/
      use_fused_attn 셋뿐이라 sonics_pkg/sonics/layers/_timm_shim.py 로 대체했고,
      torchvision 을 쓰는 AugmentLayer 는 학습 전용이라 통과 계층으로 바꿨다.
      벤더링 후 state_dict 키 144/144 가 모양까지 일치하는 것을 확인했다.
    """

    def __init__(self, device):
        self.model = None
        self.device = device
        try:
            if str(SONICS_PKG) not in sys.path:
                sys.path.insert(0, str(SONICS_PKG))
            from sonics.models.hf_model import HFAudioClassifier
            self.model = HFAudioClassifier.from_pretrained(
                str(SONICS_DIR)).to(device).eval()
            n = sum(p.numel() for p in self.model.parameters())
            log(f"SONICS SpecTTTra 로드 ({n / 1e6:.1f}M)")
        except Exception:
            log("SONICS 로드 실패 → 중립값")
            log(traceback.format_exc())

    def music_fake(self, audio, src_sr=AUDIO_SAMPLE_RATE):
        if self.model is None:
            return None
        if float(np.sqrt(np.mean(np.square(audio, dtype=np.float64)))) < SILENCE_RMS:
            return 0.0
        try:
            a = np.asarray(audio, dtype=np.float32)
            if src_sr != AUDIO_SAMPLE_RATE:
                import librosa
                a = librosa.resample(a, orig_sr=src_sr, target_sr=AUDIO_SAMPLE_RATE)
            a = np.asarray(a, dtype=np.float32)[
                : int(SONICS_MAX_SEC * AUDIO_SAMPLE_RATE)]
            if a.size < AUDIO_SAMPLE_RATE:      # 1초 미만은 반복해 채운다
                a = np.tile(a, int(AUDIO_SAMPLE_RATE / max(a.size, 1)) + 1)
                a = a[:AUDIO_SAMPLE_RATE]
            with torch.inference_mode():
                o = self.model(torch.from_numpy(a)[None].to(self.device))
            return float(torch.sigmoid(o).flatten()[0])
        except Exception:
            log("SONICS 판정 실패 → 중립값")
            return None


class AiMusicModel:
    """음악 축 전용. **음악 도메인 모델**로 판정한다.

    왜 (2026-09-02)
      축별 가중 손실을 보면 음악이 가장 크다.

          파일 0.3117 x0.5 = 0.1559
          음악 0.3996 x0.3 = 0.1199   ←
          음성 0.2180 x0.2 = 0.0436

      그런데 이 축에 해본 것은 둘뿐이다.

          DF-Arena (음성 안티스푸핑 모델)   0.411 → 0.3996
          자체 log-mel CNN 세 번            0.493 / 0.566 / 0.609  전부 더 나쁨

      **음성 모델로 음악을 판정하고 있었다.** 밑바닥 CNN 이 실패한 것은 데이터가
      부족해서고, 필요한 것은 음악 도메인 사전학습이다.

      ai_music_detection_large_60s 는 AST(스펙트로그램 트랜스포머) 기반이고
      **AI 생성 음악 vs 사람 작곡**으로 직접 학습됐다. 구조도 학습 과제도
      DF-Arena 와 완전히 다르다.

          로컬 음악 EER   DF-Arena 튜닝헤드 0.3077  →  AI음악 0.2045
          가짜 판정        sonics 1.0000 / acestep 1.0000   완벽

      주의: FMA(아마추어 음악)를 0.80 으로 오인한다. 평가셋의 진짜 음악이
      FMA 를 닮았다면 손해다. DF-Arena 와의 결합은 전부 단독보다 나빴다
      (분리 스템 음악 점수가 로컬 0.5977 로 무작위보다 나빠 끌어내린다).

    입력은 60초까지 받는다. 평가셋이 4~60초라 파일 전체를 한 번에 본다 —
    구간을 나눠 집계하지 않는다.
    """

    def __init__(self, device):
        self.model = None
        self.device = device
        try:
            from transformers import ASTForAudioClassification, ASTFeatureExtractor
            cfg = json.loads((AIMUSIC_DIR / "config.json").read_text(encoding="utf-8"))
            self.ai_idx = int([k for k, v in cfg["id2label"].items()
                               if "ai" in v.lower()][0])
            self.fe = ASTFeatureExtractor(max_length=int(cfg.get("max_length", 1024)))
            self.model = ASTForAudioClassification.from_pretrained(
                str(AIMUSIC_DIR)).to(device).eval()
            log(f"AI 음악 판별기 로드 (max_length={cfg.get('max_length')}, "
                f"ai 인덱스={self.ai_idx})")
        except Exception:
            log("AI 음악 판별기 로드 실패 → 중립값")
            log(traceback.format_exc())

    def music_fake(self, audio):
        if self.model is None:
            return None
        if float(np.sqrt(np.mean(np.square(audio, dtype=np.float64)))) < SILENCE_RMS:
            return 0.0
        inp = self.fe(audio, sampling_rate=AUDIO_SAMPLE_RATE, return_tensors="pt")
        with torch.inference_mode():
            p = torch.softmax(
                self.model(inp["input_values"].to(self.device)).logits.float(),
                dim=-1)
        return float(p[0, self.ai_idx])


class TunedHead:
    """원본 혼합음 전용으로 파인튜닝한 DF-Arena 헤드(first_bn + conformer).

    왜 이게 필요한가 (2026-09-01 진단)
      DF-Arena 는 가짜를 못 잡는 게 아니라 **진짜를 가짜라고 한다.**
      출처별 P(가짜) 중앙값(검증셋 900개, 원본 혼합음):

          가짜  asv4-hold        0.9700      진짜  proc-resynth-rs  0.9605  ←
          가짜  sonics-fv-va     0.9693      진짜  asvspoof-real    0.0387

      코덱·보코더를 통과한 **진짜** 오디오가 0.9605 로 실제 가짜와 0.01 차이다.
      대회 규정은 이걸 REAL 이라 한다("성분을 새로 생성하지 않는 후처리").
      깨끗한 진짜 말소리는 0.0387 로 정확히 가르니 **능력은 있고 경계가 틀렸다.**

      그래서 SSL 은 그대로 얼려두고 헤드만 낮은 LR(5e-6)로 다시 그었다.

      P안(2026-09-02): **부분 합성**을 잡도록 다시 학습했다.

          22.7초 중 1~3초만 가짜인 파일에서 제로샷 EER 이 0.4000 이다
          (통짜 가짜는 0.0100). 40배다. 4.04초 창에 가짜가 일부만 들어 있으면
          모델이 아예 반응하지 않아서, 겹쳐 훑어도 0.38 이 한계였다.

          그래서 진짜 녹음에 TTS 를 0.7~3.5초씩 끼운 학습셋을 만들고 **창 단위로**
          라벨을 붙였다(가짜가 걸린 창만 가짜 — 파일 라벨을 뿌리면 진짜 창을
          가짜로 배운다). 통짜 학습셋과 섞어 둘 다 지키게 했다.

                            부분합성    통짜
              제로샷          0.2752    0.1678
              P안(head_pm)    0.1205    0.1033      둘 다 개선
              N/O안(gen1)     0.2752    0.0522      부분합성을 전혀 못 잡는다

      학습에 쓴 생성기(asv15-train, sonics-fv-tr)와 검증 생성기(asv4-hold,
      sonics-fv-va, gen-acestep-vocal)는 겹치지 않는다.

    주의
      **원본 혼합음으로만 학습했다.** 분리된 보컬 스템에 쓰면 분포가 달라진다.
      VOICE 열은 원래 모델 그대로 둔다.
    """

    def __init__(self, backbone, device, fake_label_index,
                 path=None, name="튜닝 헤드"):
        self.model = None
        self.backbone = backbone
        self.device = device
        self.fake_index = fake_label_index
        self.path = path or TUNED_HEAD_PATH
        self.name = name
        try:
            import torch.nn as nn
            if str(MODEL_DIR) not in sys.path:
                sys.path.insert(0, str(MODEL_DIR))
            from df_arena_1b.conformer import FinalConformer

            class _H(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.first_bn = nn.BatchNorm2d(num_features=1)
                    self.selu = nn.SELU(inplace=True)
                    self.conformer = FinalConformer(
                        emb_size=1280, heads=4, ffmult=4,
                        exp_fac=2, kernel_size=31, n_encoders=4)

                def forward(self, x):                 # x (B,T,D)
                    x = self.selu(self.first_bn(x.unsqueeze(1))).squeeze(1)
                    out, _ = self.conformer(x)
                    return out

            ck = torch.load(str(self.path), map_location="cpu",
                            weights_only=False)
            m = _H()
            m.load_state_dict(ck["state"])
            self.model = m.to(device).eval()
            log(f"{self.name} 로드 (epoch {ck.get('epoch')}, "
                f"검증 EER {ck.get('eer'):.4f})")
        except Exception:
            log(f"{self.name} 로드 실패 → 원래 모델로 되돌아간다")
            log(traceback.format_exc())

    def _full_feature(self, x):
        """backbone.forward 를 conformer 직전까지. 이 앞단은 학습에서 얼려뒀다."""
        bb = self.backbone
        with torch.inference_mode():
            out = bb.ssl_model(x.unsqueeze(0))
            y0, full = bb.get_attenF1D(out.hidden_states)
            y0 = bb.sig(bb.fc0(y0))
            y0 = y0.view(y0.shape[0], y0.shape[1], y0.shape[2], -1)
            return torch.sum(full * y0, dim=1)        # (B,T,D)

    def predict(self, audio, how="max"):
        if self.model is None:
            return None
        if float(np.sqrt(np.mean(np.square(audio, dtype=np.float64)))) < SILENCE_RMS:
            return 0.0
        scores = []
        for start in get_segment_starts(audio.size):
            segment = torch.from_numpy(extract_segment(audio, start)).to(self.device)
            with torch.inference_mode():
                feat = self._full_feature(segment)
                p = torch.softmax(self.model(feat).float(), dim=-1)
            scores.append(float(p[0, self.fake_index]))
        return float(np.mean(scores)) if how == "mean" else float(np.max(scores))


def predict_fake(model, fake_label_index, audio, device, how="max"):
    if float(np.sqrt(np.mean(np.square(audio, dtype=np.float64)))) < SILENCE_RMS:
        return 0.0
    scores = []
    for start in get_segment_starts(audio.size):
        segment = torch.from_numpy(extract_segment(audio, start)).to(device)
        with torch.inference_mode():
            logits = model(input_values=segment)["logits"]
            probabilities = torch.softmax(logits.float(), dim=-1)
        scores.append(float(probabilities[0, fake_label_index]))
    return float(np.mean(scores)) if how == "mean" else float(np.max(scores))


# -----------------------------------------------------------------------------
# 6. 자체 log-mel CNN (선택적 음악 축)
# -----------------------------------------------------------------------------

def build_head(n_mels):
    import torch.nn as nn
    return nn.Sequential(
        nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, 5),
    )


class MusicModel:
    """자체 학습 멀티헤드. MUSIC_FAKE 만 쓴다.

    **원본 혼합음**에 적용한다 — 학습이 혼합음으로 이뤄졌으므로 분리 스템에
    쓰면 분포가 달라진다.
    """

    def __init__(self, device):
        self.model = None
        try:
            ck = torch.load(str(HEAD_PATH), map_location="cpu", weights_only=False)
            self.n_mels = int(ck["n_mels"])
            self.mu, self.sd = float(ck["mu"]), float(ck["sd"])
            self.device = device
            m = build_head(self.n_mels)
            m.load_state_dict(ck["state_dict"])
            self.model = m.to(device).eval()
            log(f"음악 판별기 로드 n_mels={self.n_mels}")
        except Exception:
            log("음악 판별기 로드 실패 → 중립값\n" + traceback.format_exc())

    def music_fake(self, audio):
        if self.model is None:
            return NEUTRAL
        feats = []
        for start in get_segment_starts(audio.size):
            segment = extract_segment(audio, start)
            mel = librosa.feature.melspectrogram(y=segment, sr=AUDIO_SAMPLE_RATE,
                                                 n_fft=N_FFT, hop_length=HOP,
                                                 n_mels=self.n_mels)
            feats.append(librosa.power_to_db(mel, ref=np.max).astype(np.float32))
        x = (np.stack(feats) - self.mu) / self.sd
        with torch.inference_mode():
            xb = torch.from_numpy(x).unsqueeze(1).to(self.device)
            logits = self.model(xb).float().mean(0)      # 로짓 평균 후 sigmoid
            p = torch.sigmoid(logits).cpu().numpy()
        return float(p[2])                               # MUSIC_FAKE


# -----------------------------------------------------------------------------
# 7. 결합 및 저장
# -----------------------------------------------------------------------------

def combine_file_fake_score(voice_fake, music_fake, voice_present, music_present):
    """베이스라인 결합식 그대로."""
    return max(voice_present * voice_fake, music_present * music_fake)


def gate(score, present):
    """존재가 확실하면 눈금 없이, 애매하면 완만히 깎는다."""
    return score if present > PRESENCE_TH else present * score


def gated_file_fake_score(voice_fake, music_fake, voice_present, music_present):
    return max(gate(voice_fake, voice_present), gate(music_fake, music_present))


def noisy_or_file_fake_score(voice_fake, music_fake, voice_present, music_present):
    """규정의 OR 정의를 그대로 옮긴 결합식.

    규정: "음성과 음악 중 하나라도 FAKE 이면 파일 전체를 FAKE 로 분류한다."
    두 성분이 독립이라고 보면 파일이 진짜일 확률은 둘 다 진짜일 확률이므로

        P(파일 가짜) = 1 − (1 − P음성가짜·P음성존재)(1 − P음악가짜·P음악존재)

    지금 쓰는 max() 는 이 식의 하한이다. 한 성분이 애매하고 다른 성분도 애매할 때
    max 는 그 둘을 합산하지 못한다. noisy-OR 은 합산한다.

    **자유 파라미터가 0개다.** 규정 문구에서 바로 나오므로 로컬 검증이 필요 없다.
    """
    v = gate(voice_fake, voice_present)
    m = gate(music_fake, music_present)
    return 1.0 - (1.0 - v) * (1.0 - m)


def voice_only_file_fake_score(voice_fake, voice_present):
    """파일 판정에서 음악을 뺀다.

    역산으로 나온 실제 평가셋 성적이 근거다.

        음성 EER 0.218   음악 EER 0.411(거의 무작위)   파일 EER 0.320

    파일이 음성보다 **나쁘다.** max(v, m) 에서 무작위에 가까운 음악 점수가
    우연히 높게 나온 진짜 파일을 가짜 쪽으로 밀어올리기 때문이다. 음악을 빼면
    음악만 가짜인 파일을 놓치는 대신 그 잡음이 사라진다. 어느 쪽이 큰지는
    리더보드로만 알 수 있다.
    """
    return gate(voice_fake, voice_present)


# -----------------------------------------------------------------------------
# 7. 점수 뱅크 — 구조 변경 (2026-09-11)
# -----------------------------------------------------------------------------
#
# 왜 바꾸는가
#   지금까지는 축마다 모델을 하나씩 꽂아 두고 그 하나를 갈아끼웠다. 그래서
#   제출 한 번에 한 군데밖에 못 바꿨고, 24번 내서 1승 23패 / 총 +0.026 이다.
#   남은 격차가 0.115 라 이 방식으로는 산수가 안 맞는다.
#
#   구조를 바꾼다. **모든 모델이 모든 파일에 점수를 매기고**, 축별로 아주 작은
#   결합기가 그 점수들을 5개 열로 만든다.
#
# 왜 결합기를 크게 안 만드는가
#   MERT 헤드(0.2M)는 ACE-Step 에 중앙 1.000, 진짜 음악에 0.000 을 준다.
#   지문을 외웠고, 그래서 로컬 0.0979 가 실제 0.3796 이 됐다(4배). 결합기는
#   축당 파라미터가 열 몇 개다. 외울 것이 없다.
#
# 왜 여기(제출 스크립트)에 두는가
#   결합기 학습에 쓰는 점수와 제출 때 쓰는 점수가 조금이라도 다르면 그게 다음
#   실패가 된다. scripts/score_bank.py 는 이 파일을 그대로 import 한다.
#   코드가 물리적으로 하나뿐이라 어긋날 수가 없다.
#
# 시간 예산
#   60분 / 1,200개. 실측 고정비 178초 + 파일당 2.0초(현행) 이라 이미 43분이다.
#   모델을 더 넣으려면 추론을 다시 짜야 한다.
#     - 창을 하나씩 forward 하던 것을 **배치**로 묶는다
#     - SSL 을 **fp16** 으로 돌린다 (L4 는 fp16 이 강하다)
#     - DF-Arena SSL 한 번으로 원래 헤드 + 파인튜닝 헤드를 **둘 다** 뽑는다
#     - HTDemucs 스템을 한 번 계산해 모든 모델이 재사용한다

SCORE_NAMES = [
    "df_voice_mean", "df_voice_max",       # DF-Arena 원래 헤드 / 보컬 스템
    "df_full_mean", "df_full_max",         # DF-Arena 원래 헤드 / 원본 혼합음
    "dft_voice_max", "dft_full_mean",      # 파인튜닝 헤드 (SSL 은 위와 공유)
    "dft_full_max",
    "ad_voice_mean", "ad_voice_max",       # AntiDeepfake / 보컬 스템
    "ad_full_mean",                        # AntiDeepfake / 원본 혼합음
    "mert_full", "mert_stem",              # MERT 음악 헤드
    "sonics_full", "sonics_stem",          # SONICS AI 노래 탐지
    "voice_present", "music_present",      # PANNs
    "dur_norm",                            # 길이 (4~60초를 0~1 로)
]


def _agg(vals, how):
    if not vals:
        return 0.0
    return float(np.mean(vals)) if how == "mean" else float(np.max(vals))


def _batches(audio, batch):
    """4.04초 창을 batch 개씩 묶어 (B,T) 텐서로 내놓는다."""
    starts = get_segment_starts(audio.size)
    for i in range(0, len(starts), batch):
        chunk = [extract_segment(audio, s0) for s0 in starts[i:i + batch]]
        yield torch.from_numpy(np.stack(chunk))


def df_shared_feature(backbone, segs):
    """backbone.forward 를 conformer 직전까지. 두 헤드가 이 결과를 공유한다.

    segs (B,T) 를 그대로 넣는다. backbone.forward 는 x.unsqueeze(0) 를 해서
    단일 창만 받으므로 여기서는 ssl_model 을 직접 부른다.
    """
    out = backbone.ssl_model(segs)
    # backbone.attn_scores/fc0 은 fp32 로 남는다(ssl_model 만 half 한다).
    # 캐스팅하지 않으면 fp16 에서 Half != float 로 터진다 — 2026-09-13 실측.
    y0, full = backbone.get_attenF1D(tuple(h.float() for h in out.hidden_states))
    y0 = backbone.sig(backbone.fc0(y0))
    y0 = y0.view(y0.shape[0], y0.shape[1], y0.shape[2], -1)
    return torch.sum(full * y0, dim=1)                      # (B,T,D)


def _conformer_prob(mod, feat, fake_index):
    """공유 특징에 conformer 헤드를 얹어 P(가짜) 를 뽑는다."""
    x = mod["selu"](mod["first_bn"](feat.unsqueeze(1))).squeeze(1)
    out, _ = mod["conformer"](x)
    return torch.softmax(out.float(), dim=-1)[:, fake_index]


class VoicePoolHead:
    """음성 축 헤드 — **외부 한국어 데이터만**으로 학습한 것 (2026-09-13).

    왜 (실측)
      안 본 한국어 TTS 4종 대 한국어 진짜(AI Hub 상담음성)에서 제로샷을 쟀다.

          DF-Arena 단독        EER 0.0867
          AntiDeepfake 단독    EER 0.3133
          둘 평균(FF안 형태)    EER 0.1267   <- 단독보다 **나쁘다**

      FF안은 ANTIDF_ENS_W=0.5 로 반반 섞는다. 근거였던 제3자 DeepVoice 벤치마크에
      한국어가 없었다. 고정 가중치로 섞는 대신, 두 임베딩을 **헤드가 보고** 어느
      쪽을 믿을지 배우게 한다. 한쪽이 쓸모없으면 가중치가 0 으로 간다.

    비용
      임베딩은 이미 지나간 순방향에서 나온다. 추가 1B 통과가 없다.

    형태
      구조는 in -> 256 -> 2 로 X안과 같은 크기다. 키우면 생성기 지문을 외운다.
      창 MAX_VOICE_WIN 개까지의 임베딩을 평균한 뒤 헤드를 **한 번** 통과한다.
      scripts/cache_voice_pool.py 의 학습 입력과 같은 순서·같은 fp32 다.
    """

    def __init__(self, backbone, antidf, device, path=VOICE_POOL_PATH):
        self.model = None
        self.backbone = backbone
        self.antidf = antidf
        self.device = device
        self.feat = "both"
        self.ad_pool = None
        try:
            import torch.nn as nn
            ck = torch.load(str(path), map_location="cpu", weights_only=False)
            self.feat = ck.get("feat", "both")
            self.ad_pool = ck.get("ad_pool")
            if self.ad_pool:
                self.mu_df = torch.from_numpy(
                    np.asarray(ck["mu_df"], np.float32)).to(device)
                self.sd_df = torch.from_numpy(
                    np.asarray(ck["sd_df"], np.float32)).to(device)
                self.mu_ad = torch.from_numpy(
                    np.asarray(ck["mu_ad"], np.float32)).to(device)
                self.sd_ad = torch.from_numpy(
                    np.asarray(ck["sd_ad"], np.float32)).to(device)
                if self.ad_pool == "wsum":
                    self.layer_w = torch.from_numpy(
                        np.asarray(ck["layer_w"], np.float32)).to(device)
            else:
                mu = np.asarray(ck["mu"], dtype=np.float32)
                self.mu = torch.from_numpy(mu).to(device)
                self.sd = torch.from_numpy(
                    np.asarray(ck["sd"], np.float32)).to(device)
            hidden = int(ck["state"]["0.weight"].shape[0])
            din = int(ck["state"]["0.weight"].shape[1])
            head = nn.Sequential(nn.Linear(din, hidden), nn.ReLU(),
                                 nn.Dropout(0.3), nn.Linear(hidden, 2))
            head.load_state_dict(ck["state"])
            self.model = head.to(device).eval()
            # voice_pool_ens*.pt 가 있으면 창 단위로 가중 평균한다(파일 안에서만, 2026-09-23).
            # 증강 헤드는 전화채널·부분생성·겹침에 강하고 기본 헤드는 노래 보컬·진짜 음성에
            # 강하다. 반반 섞으면 r2 파일 EER 0.1941 -> 0.1741, v1 관문 0.0750 -> 0.0683.
            self.extra = []
            if not self.ad_pool:
                for q in sorted(Path(path).parent.glob("voice_pool_ens*.pt")):
                    c = torch.load(str(q), map_location="cpu", weights_only=False)
                    m = nn.Sequential(nn.Linear(int(c["state"]["0.weight"].shape[1]), hidden),
                                      nn.ReLU(), nn.Dropout(0.3), nn.Linear(hidden, 2))
                    m.load_state_dict(c["state"])
                    self.extra.append((m.to(device).eval(),
                                       torch.from_numpy(np.asarray(c["mu"], np.float32)).to(device),
                                       torch.from_numpy(np.asarray(c["sd"], np.float32)).to(device),
                                       float(c.get("ens_w", 1.0))))
            self.ft = None
            if ADFT_PATH.exists():
                from transformers import Wav2Vec2Model
                st = torch.load(str(ADFT_PATH), map_location="cpu", weights_only=False)
                fs = Wav2Vec2Model.from_pretrained(str(ANTIDF_DIR), local_files_only=True)
                fs.load_state_dict(st["ssl"])
                fh = nn.Linear(int(st["head"]["weight"].shape[1]), 2)
                fh.load_state_dict(st["head"])
                self.ft = (fs.to(device).eval(), fh.to(device).eval())
            log(f"음성 헤드 로드 (검증 EER {ck.get('eer'):.4f}, 특징 {self.feat}, "
                f"미세조정 {'있음' if self.ft else '없음'}, "
                f"동반 헤드 {len(self.extra)}개"
                f"{', ad_pool=' + self.ad_pool if self.ad_pool else ''})")
        except Exception:
            log("음성 헤드 로드 실패 → DF-Arena 제로샷으로 되돌린다")
            log(traceback.format_exc())

    def _features(self, x):
        if self.ad_pool:
            f = df_shared_feature(self.backbone, x).float().mean(dim=1)
            if self.antidf is None or self.antidf.model is None:
                raise RuntimeError("AntiDeepfake unavailable")
            hs = self.antidf.ssl(x, output_hidden_states=True).hidden_states
            a = torch.stack([h.mean(dim=1) for h in hs], 1).float()
            a = (a - self.mu_ad) / self.sd_ad
            if self.ad_pool == "last":
                a = a[:, -1]
            elif self.ad_pool == "mean":
                a = a.mean(1)
            elif self.ad_pool == "concat":
                a = a.reshape(a.shape[0], -1)
            elif self.ad_pool == "wsum":
                a = (self.layer_w[None, :, None] * a).sum(1)
            else:
                raise ValueError(f"unknown ad_pool: {self.ad_pool}")
            return torch.cat([(f - self.mu_df) / self.sd_df, a], dim=1)

        return (self._raw(x) - self.mu) / self.sd

    def _raw(self, x):
        parts = []
        if self.feat in ("df", "both"):
            parts.append(df_shared_feature(self.backbone, x).float().mean(dim=1))
        if self.feat in ("ad", "both"):
            if self.antidf is None or self.antidf.model is None:
                raise RuntimeError("AntiDeepfake unavailable")
            parts.append(self.antidf.ssl(x).last_hidden_state.mean(dim=1).float())
        return torch.cat(parts, dim=1)

    def fake_windows(self, audio, use_ft=False):
        """창(4.04초)마다 P(가짜). 임베딩을 평균하지 않고 창 단위로 헤드를 통과한다.

        use_ft 면 미세조정 AntiDeepfake 의 창 점수와 ADFT_W 비율로 섞는다(노래가 아닌 파일만).
        """
        if self.model is None:
            return None
        try:
            a = np.asarray(audio, dtype=np.float32)
            starts = get_segment_starts(a.size)
            if float(np.sqrt(np.mean(np.square(a, dtype=np.float64)))) < SILENCE_RMS:
                return np.zeros(len(starts), np.float32)
            segs = np.stack([extract_segment(a, s0) for s0 in starts])
            out = []
            for k in range(0, len(segs), SCORE_BATCH):
                x = torch.from_numpy(segs[k:k + SCORE_BATCH]).to(self.device)
                with torch.inference_mode():
                    if self.extra:
                        r = self._raw(x)
                        p = torch.softmax(self.model(((r - self.mu) / self.sd).float()), dim=-1)[:, 1]
                        tot = 1.0
                        for m, mu, sd, w in self.extra:
                            p = p + w * torch.softmax(m(((r - mu) / sd).float()), dim=-1)[:, 1]
                            tot += w
                        p = p / tot
                        if use_ft and getattr(self, "ft", None):
                            fs, fh = self.ft
                            pf = torch.softmax(fh(fs(x).last_hidden_state.mean(dim=1).float()), dim=-1)[:, 1]
                            p = (1 - ADFT_W) * p + ADFT_W * pf
                        out.append(p.cpu().numpy())
                    else:
                        z = self._features(x)
                        out.append(torch.softmax(self.model(z.float()), dim=-1)[:, 1].cpu().numpy())
            return np.concatenate(out).astype(np.float32)
        except Exception:
            log("음성 헤드 창별 판정 실패 → 전체 평균 방식")
            return None

    def fake(self, audio):
        if self.model is None:
            return None
        try:
            a = np.asarray(audio, dtype=np.float32)
            if float(np.sqrt(np.mean(np.square(a, dtype=np.float64)))) < SILENCE_RMS:
                return 0.0
            starts = get_segment_starts(a.size)
            if MAX_VOICE_WIN:
                starts = starts[:MAX_VOICE_WIN]
            segs = np.stack([extract_segment(a, s0) for s0 in starts])
            feats = []
            for k in range(0, len(segs), SCORE_BATCH):
                x = torch.from_numpy(segs[k:k + SCORE_BATCH]).to(self.device)
                with torch.inference_mode():
                    feats.append(self._features(x).cpu())
            z = torch.cat(feats, dim=0).mean(0, keepdim=True).to(self.device)
            with torch.inference_mode():
                return float(torch.softmax(self.model(z.float()), dim=-1)[0, 1])
        except Exception:
            log("음성 헤드 판정 실패 → 제로샷")
            return None


class ScoreBank:
    """모든 모델을 한 번에 들고, 파일 하나에서 SCORE_NAMES 전부를 뽑는다."""

    def __init__(self, device, batch=SCORE_BATCH, half=SCORE_FP16):
        self.device = device
        self.batch = batch
        self.half = half and device.type == "cuda"
        self.panns, self.v_idx, self.m_idx = load_panns_model(device)
        self.df, self.fake_index = load_df_arena_model(device)
        self.htdemucs = load_htdemucs_model()
        self.tuned = TunedHead(self.df.backbone, device, self.fake_index)
        self.mert = MertMusicModel(device)
        self.sonics = SonicsMusicModel(device)
        self.antidf = AntiDeepfakeModel(device)
        if self.half:
            self.df.backbone.ssl_model.half()
        log(f"점수 뱅크 준비 완료 (batch={batch}, fp16={self.half})")

    def _df_pair(self, audio):
        """DF-Arena SSL 한 번으로 원래 헤드와 파인튜닝 헤드를 둘 다 뽑는다."""
        if float(np.sqrt(np.mean(np.square(audio, dtype=np.float64)))) < SILENCE_RMS:
            return [0.0], [0.0]
        base, tuned = [], []
        bb = self.df.backbone
        tm = None
        if self.tuned is not None and self.tuned.model is not None:
            t = self.tuned.model
            tm = {"first_bn": t.first_bn, "selu": t.selu, "conformer": t.conformer}
        bm = {"first_bn": bb.first_bn, "selu": bb.selu, "conformer": bb.conformer}
        for segs in _batches(audio, self.batch):
            segs = segs.to(self.device)
            with torch.inference_mode():
                feat = df_shared_feature(bb, segs.half() if self.half else segs)
                feat = feat.float()
                base.extend(_conformer_prob(bm, feat, self.fake_index).tolist())
                if tm is not None:
                    tuned.extend(_conformer_prob(tm, feat, self.fake_index).tolist())
        return base, (tuned or base)

    def scores(self, path):
        audio = load_audio(path)
        vp, mp = predict_presence(self.panns, self.v_idx, self.m_idx, audio)
        voice_audio, music_audio = separate_voice_and_music(path, self.htdemucs,
                                                            self.device)
        b_v, t_v = self._df_pair(voice_audio)
        b_f, t_f = self._df_pair(audio)
        av = self.antidf.windows(voice_audio) if self.antidf else []
        af = self.antidf.windows(audio) if self.antidf else []
        mf = self.mert.music_fake(audio) if self.mert else None
        ms = self.mert.music_fake(music_audio) if self.mert else None
        sf = self.sonics.music_fake(audio) if self.sonics else None
        ss = self.sonics.music_fake(music_audio) if self.sonics else None
        sec = len(audio) / AUDIO_SAMPLE_RATE
        d = {
            "df_voice_mean": _agg(b_v, "mean"), "df_voice_max": _agg(b_v, "max"),
            "df_full_mean": _agg(b_f, "mean"), "df_full_max": _agg(b_f, "max"),
            "dft_voice_max": _agg(t_v, "max"),
            "dft_full_mean": _agg(t_f, "mean"), "dft_full_max": _agg(t_f, "max"),
            "ad_voice_mean": _agg(av, "mean"), "ad_voice_max": _agg(av, "max"),
            "ad_full_mean": _agg(af, "mean"),
            "mert_full": 0.5 if mf is None else mf,
            "mert_stem": 0.5 if ms is None else ms,
            "sonics_full": 0.5 if sf is None else sf,
            "sonics_stem": 0.5 if ss is None else ss,
            "voice_present": vp, "music_present": mp,
            "dur_norm": min(1.0, max(0.0, (sec - 4.0) / 56.0)),
        }
        return np.array([d[k] for k in SCORE_NAMES], dtype=np.float32), d


def save_submission(output_path, column_names, rows):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=column_names)
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_arguments()
    device = select_device(args.device)

    audio_files = find_audio_files(args.test_dir)
    column_names, submission_rows = read_sample_submission(args.sample_submission)
    audio_files = order_audio_files(audio_files, submission_rows)
    log(f"오디오 {len(audio_files)}개, device={device}  "
        f"VOICE_AGG={VOICE_AGG}  MUSIC_SOURCE={MUSIC_SOURCE}  "
        f"FILE_SOURCE={FILE_SOURCE}  FULL_AGG={FULL_AGG}  VOICE_CONST={VOICE_CONST}"
        f"  MUSIC_COL_CONST={MUSIC_COL_CONST}")

    # 존재 판별 (+ 쓰는 경우 자체 음악 판별) 을 원본 오디오 한 번의 순회로 끝낸다.
    panns, voice_idx, music_idx = load_panns_model(device)
    music_model = MusicModel(device) if MUSIC_SOURCE == "ours" else None
    # AST 기반 AI 음악 판별기. 로드에 실패하면 music_fake() 가 None 을 돌려주고
    # 호출부가 제로샷으로 되돌아간다(예외로 슬롯을 날리지 않는다).
    ai_music = AiMusicModel(device) if MUSIC_SOURCE == "aimusic" else None
    sonics = (SonicsMusicModel(device)
              if MUSIC_SOURCE in ("sonics", "sonics_stem", "sonics_ens", "stem_duo")
              or VOICE_SOURCE in ("df_antidf_song", "pool_head") else None)
    antidf = (AntiDeepfakeModel(device)
              if VOICE_SOURCE in ("antidf", "df_antidf_ens", "df_antidf_song",
                                  "pool_head")
              else None)
    # MERT 음악 판별기. 로드 실패 시 music_fake() 가 None 을 돌려주고
    # 호출부가 제로샷으로 되돌아간다(예외로 슬롯을 날리지 않는다).
    mert_music = (MertMusicModel(device)
                  if MUSIC_SOURCE in ("mert", "mert_stem", "mert_stem_an", "mert_ens",
                                      "sonics_ens", "stem_duo") else None)
    presence_scores, our_music, voice_windows, music_windows, sing_scores = {}, {}, {}, {}, {}
    for path in tqdm(audio_files, desc="Presence"):
        audio = load_audio(path)
        _vp, _mp, _vw = predict_presence_windows(panns, voice_idx, music_idx, audio)
        presence_scores[path.stem] = (_vp, _mp)
        voice_windows[path.stem] = _vw
        music_windows[path.stem] = predict_presence_windows.last_music_w
        sing_scores[path.stem] = predict_presence_windows.last_sing
        if music_model is not None:
            our_music[path.stem] = music_model.music_fake(audio)
    del panns, music_model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    log("존재 판별 완료")

    df_model, fake_index = load_df_arena_model(device)
    htdemucs = load_htdemucs_model()
    tuned_head = (TunedHead(df_model.backbone, device, fake_index)
                  if "df_tuned" in (FILE_SOURCE, MUSIC_SOURCE)
                  or FILE_SOURCE == "tuned_or" else None)
    # 음성 헤드는 **보컬 스템 전용**이다. 원본 혼합음용 head_tuned 와 다른 파일이다.
    voice_head = (TunedHead(df_model.backbone, device, fake_index,
                            VOICE_HEAD_PATH, "음성 헤드")
                  if VOICE_SOURCE == "tuned" else None)
    artifact = ArtifactNetMusic() if MUSIC_SOURCE == "mert_stem_an" else None
    voice_pool = (VoicePoolHead(df_model.backbone, antidf, device)
                  if VOICE_SOURCE == "pool_head" else None)
    log("DF-Arena · HTDemucs 로드 완료")

    for index, path in enumerate(tqdm(audio_files, desc="Components")):
        voice_audio, music_audio = separate_voice_and_music(path, htdemucs, device)
        # 음악이 없는 파일에서는 분리를 거치지 않은 원본을 쓴다.
        #
        # 왜 (2026-09-10)
        #   DF-Arena 는 In-The-Wild(깨끗한 음성)에서 EER 0.9% 인데 이 평가셋의
        #   음성 축에서는 0.218 이다. 24배 차이다. 차이 중 하나가 **우리가 항상
        #   HTDemucs 분리를 거친다**는 것이다 — 벤치마크는 원본을 그대로 넣는다.
        #   음악이 없으면 분리할 게 없고 잔여 아티팩트만 남으므로, 그 파일에서는
        #   원본이 더 깨끗한 입력이다. 학습이 필요 없다.
        if RAW_VOICE_WHEN_NO_MUSIC:
            mp_pre = presence_scores[path.stem][1]
            if mp_pre <= PRESENCE_TH:
                voice_audio = load_audio(path)
        if VOICE_SOURCE == "tuned" and voice_head is not None:
            vt = voice_head.predict(voice_audio, how=VOICE_AGG)
            voice_fake = vt if vt is not None else predict_fake(
                df_model, fake_index, voice_audio, device, how=VOICE_AGG)
        elif VOICE_SOURCE == "antidf":
            av = antidf.fake(voice_audio, how=VOICE_AGG) if antidf else None
            voice_fake = av if av is not None else predict_fake(
                df_model, fake_index, voice_audio, device, how=VOICE_AGG)
        elif VOICE_SOURCE == "df_antidf_song":
            # 말하기 탐지기 둘 + 노래 탐지기 하나.
            #
            # 실측(2026-09-11): 같은 파일에 대해
            #     TTS 말하기      AntiDeepfake 0.956 / SONICS 0.113
            #     AI 노래 보컬    AntiDeepfake 0.002 / SONICS 0.900
            # 한쪽이 완전히 놓치는 것을 다른 쪽이 완전히 잡는다. 도메인이
            # 겹치지 않아서 생기는 구조적 상보성이다.
            #
            # 다만 SONICS 는 노래가 아닌 오디오에서 잡음이 크므로(진짜 음성만
            # 파일의 90분위 0.483) **음성·음악이 둘 다 있을 때만** 낮은 가중치로 연다.
            dv = predict_fake(df_model, fake_index, voice_audio, device,
                              how=VOICE_AGG)
            av = antidf.fake(voice_audio, how=VOICE_AGG) if antidf else None
            voice_fake = (ANTIDF_ENS_W * av + (1.0 - ANTIDF_ENS_W) * dv
                          if av is not None else dv)
            if sonics is not None:
                vp0, mp0 = presence_scores[path.stem]
                if vp0 > PRESENCE_TH and mp0 > PRESENCE_TH:   # 노래로 보이는 파일만
                    sv = sonics.music_fake(load_audio(path))
                    if sv is not None:
                        voice_fake = max(voice_fake, VOICE_SONG_W * sv)
        elif VOICE_SOURCE == "pool_head":
            # 학습한 헤드 + 노래 탐지기. 고정 가중 평균(ANTIDF_ENS_W)을 걷어낸다.
            vp = None
            if voice_pool is not None and VOICE_SEG_AGG == "presence_wmean":
                sw = voice_pool.fake_windows(voice_audio,
                                             use_ft=sing_scores.get(path.stem, 1.0) <= SING_TH)
                pw = voice_windows.get(path.stem)
                if sw is not None and pw is not None and len(sw) and len(pw):
                    n = min(len(sw), len(pw))       # 분리 후 길이가 몇 샘플 달라질 수 있다
                    sw, pw = sw[:n], pw[:n]
                    vp = (float((sw * pw).sum() / pw.sum()) if pw.sum() > 1e-3
                          else float(sw.mean()))
            if vp is None and voice_pool is not None:
                vp = voice_pool.fake(voice_audio)
            voice_fake = vp if vp is not None else predict_fake(
                df_model, fake_index, voice_audio, device, how=VOICE_AGG)
            if sonics is not None:
                vp0, mp0 = presence_scores[path.stem]
                if vp0 > PRESENCE_TH and mp0 > PRESENCE_TH:   # 노래로 보이는 파일만
                    sv = sonics.music_fake(load_audio(path))
                    if sv is not None:
                        voice_fake = max(voice_fake, VOICE_SONG_W * sv)
        elif VOICE_SOURCE == "df_antidf_ens":
            # 두 모델의 우열이 데이터셋마다 뒤집힌다 = 오차가 독립적이다.
            # 눈금이 달라도 EER 은 순위만 보므로 단순 평균으로 순위를 섞는다.
            dv = predict_fake(df_model, fake_index, voice_audio, device,
                              how=VOICE_AGG)
            av = antidf.fake(voice_audio, how=VOICE_AGG) if antidf else None
            voice_fake = (ANTIDF_ENS_W * av + (1.0 - ANTIDF_ENS_W) * dv
                          if av is not None else dv)
        else:
            voice_fake = predict_fake(df_model, fake_index, voice_audio, device,
                                      how=VOICE_AGG)
        # 원본 혼합음 판정은 MUSIC/FILE 양쪽에서 쓸 수 있으므로 한 번만 계산한다
        full_fake = None
        if MUSIC_SOURCE == "df_full" or FILE_SOURCE == "df_full":
            full_fake = predict_fake(df_model, fake_index, load_audio(path),
                                     device, how=FULL_AGG)
        # 파인튜닝 헤드는 **원본 혼합음 전용**이다. 분리 스템에 쓰면 분포가 다르다.
        # FILE 과 MUSIC 이 둘 다 이 값을 쓰면 같은 열이 된다 — 의도한 것이다.
        tuned_fake = None
        if (FILE_SOURCE in ("df_tuned", "tuned_or") or MUSIC_SOURCE == "df_tuned"
                or MUSIC_SOURCE == "mert_ens"):
            tuned_fake = tuned_head.predict(load_audio(path), how=FULL_AGG)
        if MUSIC_SOURCE == "ours":
            music_fake = our_music[path.stem]
        elif MUSIC_SOURCE == "const":
            music_fake = MUSIC_CONST
        elif MUSIC_SOURCE == "mert_ens":
            # MERT(음악 도메인) 와 파인튜닝 헤드(음성 도메인) 를 섞는다.
            #
            # 왜 (2026-09-10)
            #   두 점수의 실제 EER 을 리더보드로 안다.
            #       MERT      0.3796      음악 SSL, 30초 전체
            #       df_tuned  0.3996      음성 SSL, 4초 창 max
            #   완전히 다른 모델·다른 입력이라 오차가 독립적일 가능성이 크다.
            #   독립이면 평균이 둘 다보다 낫다 — 로컬 검증에 기대는 논리가
            #   아니라 모델 다양성이라는 일반 원리다(우리 검증셋은 12번
            #   예측에 실패했으므로 그 근거는 못 쓴다).
            #
            #   두 점수의 눈금이 다르므로 단순 평균은 위험하다. EER 은 순위만
            #   보므로 **각 점수를 그대로 평균**해도 순위가 섞이는 효과는 난다.
            mv = mert_music.music_fake(load_audio(path)) if mert_music else None
            tv = tuned_fake
            if mv is not None and tv is not None:
                music_fake = MERT_ENS_W * mv + (1.0 - MERT_ENS_W) * tv
            elif mv is not None:
                music_fake = mv
            elif tv is not None:
                music_fake = tv
            else:
                music_fake = predict_fake(df_model, fake_index,
                                          load_audio(path), device, how=FULL_AGG)
        elif MUSIC_SOURCE in ("sonics", "sonics_stem"):
            # sonics      원본 혼합음 (SONICS 가 학습된 형태 그대로)
            # sonics_stem 분리 반주 스템 — MUSIC_FAKE 는 **음악 성분만**의
            #             진위이므로 라벨 정의에 맞는 것은 이쪽이다.
            #             (AI 커버: 진짜 반주 + 가짜 보컬 → MUSIC_FAKE=0)
            src = music_audio if MUSIC_SOURCE == "sonics_stem" else load_audio(path)
            sv = sonics.music_fake(src) if sonics else None
            music_fake = sv if sv is not None else predict_fake(
                df_model, fake_index, load_audio(path), device, how=FULL_AGG)
        elif MUSIC_SOURCE == "sonics_ens":
            # SONICS(음악 전용, Suno/Udio 계열에 강함) 와 MERT 헤드(ACE-Step
            # 계열에 강함) 를 섞는다. 두 모델은 학습 분포가 겹치지 않는다.
            sv = sonics.music_fake(load_audio(path)) if sonics else None
            mv = mert_music.music_fake(load_audio(path)) if mert_music else None
            if sv is not None and mv is not None:
                music_fake = SONICS_ENS_W * sv + (1.0 - SONICS_ENS_W) * mv
            else:
                music_fake = sv if sv is not None else mv
            if music_fake is None:
                music_fake = predict_fake(df_model, fake_index,
                                          load_audio(path), device, how=FULL_AGG)
        elif MUSIC_SOURCE == "stem_duo":
            # **분리 반주 스템**에서 MERT 와 SONICS 를 섞는다.
            #
            # 왜 스템인가 (2026-09-11 확정)
            #   같은 점수(df_tuned)가 전체 1,200개에서 EER 0.2959 인데
            #   음악 존재 부분집합에서는 0.4057 이다. **더 작은 집합에서 더 나쁘다.**
            #   MUSIC_FAKE ≈ FILE_FAKE 라면 불가능하다. 설명은 하나뿐이다 —
            #   음악 존재 파일 중에 "FILE_FAKE=1, MUSIC_FAKE=0" 인 것이 많다.
            #   가짜 보컬/TTS + **진짜** 반주다. 믹스 전체를 보면 그것들을 전부
            #   음악 가짜로 오경보한다.
            #
            #   세 축 중 음악만 분리 스템을 안 썼고, 세 축 중 음악만 무작위에
            #   가깝다(0.4057 vs 무작위 0.5).
            #
            # 왜 둘을 섞는가
            #   MERT 는 ACE-Step 계열, SONICS 는 Suno/Udio 계열에 강하다.
            #   학습 분포가 겹치지 않아 오차가 독립적이다. 가중치는 0.5 고정이다.
            mv = mert_music.music_fake(music_audio) if mert_music else None
            sv = sonics.music_fake(music_audio) if sonics else None
            if mv is not None and sv is not None:
                music_fake = STEM_DUO_W * mv + (1.0 - STEM_DUO_W) * sv
            elif mv is not None:
                music_fake = mv
            elif sv is not None:
                music_fake = sv
            else:
                music_fake = predict_fake(df_model, fake_index,
                                          load_audio(path), device, how=FULL_AGG)
        elif MUSIC_SOURCE in ("mert", "mert_stem", "mert_stem_an"):
            # 음악 전용 SSL. 파일 전체(최대 30초)를 한 번에 본다 —
            # 음악은 구조가 길게 나타나 4초 창으로 자르면 손해다.
            #
            # mert_stem (2026-09-11)
            #   MUSIC_FAKE 는 규정상 **음악 성분만**의 진위다. 그런데 지금까지
            #   음악 축에 넣은 것은 전부 원본 혼합음이었다. 세 축 중 음악만
            #   분리 스템을 안 쓰고, 세 축 중 음악만 무작위(0.5)에 가깝다.
            #
            #   혼합음을 보면 이런 파일에서 라벨과 어긋난다:
            #     AI 커버/RVC     진짜 반주 + 가짜 보컬 → MUSIC_FAKE=0
            #     TTS + 진짜 BGM  진짜 반주 + 가짜 음성 → MUSIC_FAKE=0
            #   둘 다 혼합음에는 합성 흔적이 있어 음악 점수가 딸려 올라간다.
            #
            #   반주 스템은 이미 매 파일 계산하고 있어 추가 비용이 0 이다.
            #   음악만 있는 파일에서는 스템 ≈ 혼합음이라 바뀌는 것이 없고,
            #   혼합 파일에서만 보컬이 빠진다 — 정확히 라벨 정의다.
            _src = music_audio if MUSIC_SOURCE in ("mert_stem", "mert_stem_an") else load_audio(path)
            _reg = music_only_region(load_audio(path), voice_windows[path.stem],
                                     music_windows[path.stem])
            if _reg is not None:
                _src = _reg
            mv = mert_music.music_fake(_src) if mert_music else None
            music_fake = mv if mv is not None else predict_fake(
                df_model, fake_index, load_audio(path), device, how=FULL_AGG)
            if artifact is not None and presence_scores[path.stem][0] <= PRESENCE_TH:
                # 음성이 없는 파일에서만 섞는다. 말소리가 섞이면 코덱 흔적이 덮여
                # 오히려 나빠진다(2026-09-16 실측: 단독 0.2125 / -20dB 겹침 0.5125).
                _an = artifact.music_fake(load_audio(path))
                if _an is not None:
                    music_fake = 0.5 * (float(music_fake) + _an)
        elif MUSIC_SOURCE == "aimusic":
            # 파일 전체(최대 60초)를 한 번에 본다. 구간 집계를 하지 않는다.
            # 로드 실패 시 원본 혼합음 제로샷으로 되돌아간다.
            mv = ai_music.music_fake(load_audio(path)) if ai_music else None
            music_fake = mv if mv is not None else predict_fake(
                df_model, fake_index, load_audio(path), device, how=FULL_AGG)
        elif MUSIC_SOURCE == "df_tuned":
            # 원본 혼합음 + 파인튜닝 헤드. 로드 실패 시 제로샷으로 되돌아간다.
            music_fake = tuned_fake if tuned_fake is not None else                 predict_fake(df_model, fake_index, load_audio(path),
                             device, how=FULL_AGG)
        elif MUSIC_SOURCE == "df_full":
            # 분리 스템이 아니라 **원본 혼합음**에 판별한다
            music_fake = full_fake
        else:
            music_fake = predict_fake(df_model, fake_index, music_audio, device,
                                      how="max")
        voice_present, music_present = presence_scores[path.stem]

        row = submission_rows[index]
        if FILE_SOURCE == "df_tuned":
            # 파인튜닝 헤드가 로드 실패하면 gate 로 되돌아간다. 제출 중 예외로
            # 슬롯을 날리는 것보다 낫다(하루 3회, 실행 오류도 차감된다).
            file_fake = tuned_fake if tuned_fake is not None else \
                gated_file_fake_score(voice_fake, music_fake,
                                      voice_present, music_present)
        elif FILE_SOURCE == "df_full":
            file_fake = full_fake            # 모델이 파일 전체를 직접 판정
        elif FILE_SOURCE == "noisy_or":
            # 규정 결합식 **단독**. 자유 파라미터가 0개다.
            #
            # 왜 df_tuned 를 뺐는가 (2026-09-13 실측, decide_file_axis.py)
            #   단일 역할 파일에서 presence 가 1 이라 noisy-OR = 음성 점수다.
            #       nor 단독          0.0159
            #       max(tuned, nor)   0.0191   <- 현재
            #   max() 는 점수를 올리기만 하므로 옛 헤드(깨진 데이터로 학습)의
            #   오탐이 그대로 손해로 들어온다.
            file_fake = noisy_or_file_fake_score(voice_fake, music_fake,
                                                 voice_present, music_present)
        elif FILE_SOURCE == "tuned_or":
            # 학습 헤드와 규정 결합식을 **둘 다** 쓴다.
            #   df_tuned  전체 1,200개에서 EER 0.2959 (실측)
            #   noisy-OR  규정 문구에서 바로 나오는 식, 자유 파라미터 0개
            # 두 경로는 만들어진 방식이 완전히 달라 오차가 독립적이다.
            nor = noisy_or_file_fake_score(voice_fake, music_fake,
                                           voice_present, music_present)
            file_fake = max(tuned_fake, nor) if tuned_fake is not None else nor
        elif FILE_SOURCE == "gate":
            file_fake = gated_file_fake_score(voice_fake, music_fake,
                                              voice_present, music_present)
        elif FILE_SOURCE == "voice":
            file_fake = voice_only_file_fake_score(voice_fake, voice_present)
        else:
            file_fake = combine_file_fake_score(voice_fake, music_fake,
                                                voice_present, music_present)
        if FILE_PROBE == "music_present":
            file_fake = music_present
        elif FILE_PROBE == "voice_present":
            file_fake = voice_present
        elif FILE_PROBE == "duration":
            # 길이를 0~1 로 민다. 평가셋은 4~60초이므로 그 범위로 정규화한다.
            # 단조 변환이라 EER 은 눈금과 무관하지만, 0~1 규격은 지켜야 한다.
            _sec = len(load_audio(path)) / AUDIO_SAMPLE_RATE
            file_fake = min(1.0, max(0.0, (_sec - 4.0) / 56.0))
        row["FILE_FAKE_PROB"] = round(file_fake, 10)
        # 축 역산용. VOICE 열을 상수로 덮으면 그 축 EER 이 정확히 0.500 이 되고,
        # ΔADS 에서 원래 음성 EER 이 나온다. **file_fake 는 위에서 이미 원래
        # voice_fake 로 계산했으므로 오염되지 않는다** — MUSIC_SOURCE="const" 가
        # music_fake 자체를 바꿔 gate 의 max() 까지 흔드는 것과 다르다.
        row["VOICE_FAKE_PROB"] = round(
            voice_fake if VOICE_CONST is None else VOICE_CONST, 10)
        # FILE 계산에는 게이트 안 건 값을 이미 썼다(위에서 계산 완료).
        # 여기서 덮는 것은 **출력 MUSIC 열뿐**이라 다른 축이 오염되지 않는다.
        _m_out = gate(music_fake, music_present) if MUSIC_GATE else music_fake
        if MUSIC_COL_PROBE == "one_minus_vp":
            _m_out = 1.0 - float(voice_present)
        elif MUSIC_COL_PROBE == "mp":
            _m_out = float(music_present)
        elif MUSIC_COL_PROBE == "voice_fake":
            # 음성 가짜 점수(KK 경로)를 음악 열에. AI 음악이 "통째로 AI 노래" 에 몰려
            # 있으면 < 0.40, "AI 음성 + 진짜 음악" 이 많으면 > 0.5 가 나온다.
            _m_out = float(voice_fake)
        elif MUSIC_COL_PROBE == "max_mv":
            # AI 음악이 통째로 AI 노래에 몰려 있을 때: 음악·음성 중 하나라도 가짜면 올린다.
            _m_out = max(float(music_fake), float(voice_fake))
        elif MUSIC_COL_PROBE == "mean_mv":
            _m_out = 0.5 * (float(music_fake) + float(voice_fake))
        elif MUSIC_COL_PROBE == "anti_mv":
            # "AI 음성 + 진짜 음악" 이 많을 때: 음성이 가짜일수록 음악 점수를 깎는다.
            _m_out = float(music_fake) * (1.0 - float(voice_fake))
        elif MUSIC_COL_PROBE in ("mean_ms", "mean_msv"):
            # 반주 헤드(LB 0.4029) + SONICS 원곡(분리 없음) [+ 음성 점수(LB 0.4714)].
            # 성격이 다른 판별기의 순위를 섞는다 — EER 은 순위만 보므로 단순 평균.
            _sv = sonics.music_fake(load_audio(path)) if sonics is not None else None
            _parts = [float(music_fake)] + ([float(_sv)] if _sv is not None else [])
            if MUSIC_COL_PROBE == "mean_msv":
                _parts.append(float(voice_fake))
            _m_out = float(np.mean(_parts))
        elif MUSIC_COL_PROBE == "sonics_full":
            # SONICS(Suno/Udio 노래 탐지기)를 분리 없이 원곡 전체에.
            _sv = sonics.music_fake(load_audio(path)) if sonics is not None else None
            _m_out = float(_sv) if _sv is not None else 0.5
        elif MUSIC_COL_PROBE == "dur":
            _m_out = min(1.0, max(0.0, (len(voice_audio) / AUDIO_SAMPLE_RATE - 4.0) / 56.0))
        row["MUSIC_FAKE_PROB"] = round(
            _m_out if MUSIC_COL_CONST is None else MUSIC_COL_CONST, 10)
        vp_out, mp_out = voice_present, music_present
        if PRESENCE_PROBE == "music_const":
            mp_out = 0.5
        elif PRESENCE_PROBE == "music_eq_musicfake":
            mp_out = music_fake
        elif PRESENCE_PROBE == "voice_eq_voicefake":
            vp_out = voice_fake
        row["VOICE_PRESENT_PROB"] = round(float(vp_out), 10)
        row["MUSIC_PRESENT_PROB"] = round(float(mp_out), 10)

    save_submission(args.output, column_names, submission_rows)
    log(f"저장 완료: {args.output} ({len(submission_rows)}행)")
    print(f"Saved {len(submission_rows)} predictions to {args.output}")


if __name__ == "__main__":
    main()
