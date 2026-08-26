# 제출 기록

## v1 — 2026-08-26 23:45 (PANNs presence only)

`dist/submit.zip` 291.7MB

| 항목 | 내용 |
|---|---|
| 존재 여부 (CPS) | PANNs Cnn14 (Apache-2.0) 실제 예측 |
| 진위 3개 (ADS) | 중립값 0.5 — 학습된 판별기 없음 |
| 비상업 자산 | 없음. DF-Arena 1B 의도적 제외 |

### 측정 (실제 라벨 데이터)

AI Hub 국악 음원 80개(music=1, voice=0) + KtelSpeech 전화음성 53개(voice=1, music=0),
총 133개로 측정.

```
Voice presence AUC : 1.0000
Music presence AUC : 0.9564
CPS                : 0.9782
예상 Score = 0.9 x 0.5(중립 ADS) + 0.1 x 0.9782 = 0.5478
```

**이 CPS 는 낙관적이다.** 순수 음성 대 순수 국악이라 분리가 쉬운 조건이었다.
실제 평가셋은 음성·음악이 섞인 파일이 있어 더 어렵다. 혼합 검증셋을 만들어 다시 재야 한다.

### 검증

```
[1] zip 구조   ok  ['model', 'requirements.txt', 'script.py']
[2] 실행       ok  종료 코드 0
[3] submission ok  컬럼 일치, 3행, 확률 0~1
[4] 시간       ok  고정 7.6s + 파일당 0.327s x 1200 = 6.7분 (예산의 11%, CPU 기준)
```

### 다음에 올릴 것

1. ASVspoof 2019 LA 확보 → 진위 라벨 데이터 확보 (현재 최대 병목)
2. wav2vec2-xls-r-1b(Apache-2.0) 동결 + 특징 캐싱 → 헤드 학습 (3080 10GB 제약)
3. 음악 축 전용 학습 — 총점 27%, 베이스라인이 가장 약한 곳
4. 혼합 검증셋으로 CPS 재측정
