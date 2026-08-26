"""대회 공식 평가 지표 (DACON 236749).

Score = 0.9 * ADS + 0.1 * CPS
ADS   = 0.5*(1 - File EER) + 0.2*(1 - Voice EER) + 0.3*(1 - Music EER)
CPS   = 0.5*AUC(Voice Presence) + 0.5*AUC(Music Presence)

EER 계산은 대회 평가 탭에 공개된 코드를 그대로 옮긴 것이다. 다른 EER 구현
(보간 방식)과 소수점 이하가 달라질 수 있으므로 이 구현을 단일 기준으로 쓴다.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

# 예측 컬럼. sample_submission.csv가 있으면 그 헤더가 우선한다.
PRED_COLUMNS = [
    "FILE_FAKE_PROB",
    "VOICE_FAKE_PROB",
    "MUSIC_FAKE_PROB",
    "VOICE_PRESENT_PROB",
    "MUSIC_PRESENT_PROB",
]
ID_COLUMN = "ID"
SUBMISSION_COLUMNS = [ID_COLUMN] + PRED_COLUMNS


def eer(y_true, y_score) -> float:
    """Equal Error Rate. FAKE(1)가 양성 클래스."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score, dtype=float)
    if y_true.size == 0:
        return float("nan")
    if len(np.unique(y_true)) < 2:
        # 한 클래스만 존재하면 EER이 정의되지 않는다. 검증 폴드 구성 오류 신호.
        return float("nan")
    fpr, tpr, _ = roc_curve(y_true, y_score, pos_label=1, drop_intermediate=False)
    fnr = 1 - tpr
    idx = np.argmin(np.abs(fpr - fnr))
    return float((fpr[idx] + fnr[idx]) / 2)


@dataclass
class ScoreBreakdown:
    score: float
    ads: float
    cps: float
    file_eer: float
    voice_eer: float
    music_eer: float
    voice_presence_auc: float
    music_presence_auc: float

    def as_dict(self) -> dict:
        return asdict(self)

    def __str__(self) -> str:
        return (
            f"Score {self.score:.5f} | ADS {self.ads:.5f} CPS {self.cps:.5f}\n"
            f"  EER   file {self.file_eer:.5f}  voice {self.voice_eer:.5f}  music {self.music_eer:.5f}\n"
            f"  AUC   voice-present {self.voice_presence_auc:.5f}  "
            f"music-present {self.music_presence_auc:.5f}"
        )


def competition_score(
    *,
    file_fake_true,
    file_fake_pred,
    voice_fake_true,
    voice_fake_pred,
    music_fake_true,
    music_fake_pred,
    voice_present_true,
    voice_present_pred,
    music_present_true,
    music_present_pred,
) -> ScoreBreakdown:
    """전체 점수를 계산한다.

    Voice EER은 음성이 존재하는 샘플에서만, Music EER은 음악이 존재하는
    샘플에서만 계산된다. 마스킹은 ``voice_present_true`` / ``music_present_true``
    (정답 존재 여부)로 한다.
    """
    voice_present_true = np.asarray(voice_present_true).astype(bool)
    music_present_true = np.asarray(music_present_true).astype(bool)

    file_eer = eer(file_fake_true, file_fake_pred)
    voice_eer = eer(
        np.asarray(voice_fake_true)[voice_present_true],
        np.asarray(voice_fake_pred)[voice_present_true],
    )
    music_eer = eer(
        np.asarray(music_fake_true)[music_present_true],
        np.asarray(music_fake_pred)[music_present_true],
    )

    voice_auc = roc_auc_score(voice_present_true.astype(int), voice_present_pred)
    music_auc = roc_auc_score(music_present_true.astype(int), music_present_pred)

    ads = 0.5 * (1 - file_eer) + 0.2 * (1 - voice_eer) + 0.3 * (1 - music_eer)
    cps = 0.5 * voice_auc + 0.5 * music_auc
    return ScoreBreakdown(
        score=0.9 * ads + 0.1 * cps,
        ads=ads,
        cps=cps,
        file_eer=file_eer,
        voice_eer=voice_eer,
        music_eer=music_eer,
        voice_presence_auc=float(voice_auc),
        music_presence_auc=float(music_auc),
    )


def score_frames(pred_df, truth_df, id_column: str = ID_COLUMN) -> ScoreBreakdown:
    """예측 DataFrame과 정답 DataFrame을 ID로 정렬해 점수를 낸다.

    truth_df 필요 컬럼:
      FILE_FAKE, VOICE_FAKE, MUSIC_FAKE, VOICE_PRESENT, MUSIC_PRESENT (0/1)
    """
    merged = truth_df.merge(pred_df, on=id_column, how="inner", validate="one_to_one")
    if len(merged) != len(truth_df):
        missing = len(truth_df) - len(merged)
        raise ValueError(f"예측에서 {missing}개 ID가 빠졌다")
    return competition_score(
        file_fake_true=merged["FILE_FAKE"].to_numpy(),
        file_fake_pred=merged["FILE_FAKE_PROB"].to_numpy(),
        voice_fake_true=merged["VOICE_FAKE"].to_numpy(),
        voice_fake_pred=merged["VOICE_FAKE_PROB"].to_numpy(),
        music_fake_true=merged["MUSIC_FAKE"].to_numpy(),
        music_fake_pred=merged["MUSIC_FAKE_PROB"].to_numpy(),
        voice_present_true=merged["VOICE_PRESENT"].to_numpy(),
        voice_present_pred=merged["VOICE_PRESENT_PROB"].to_numpy(),
        music_present_true=merged["MUSIC_PRESENT"].to_numpy(),
        music_present_pred=merged["MUSIC_PRESENT_PROB"].to_numpy(),
    )
