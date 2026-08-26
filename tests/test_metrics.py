"""metrics.py 검증.

리더보드 산식을 잘못 구현하면 로컬 CV가 전부 무의미해진다. 여기가 방어선이다.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from deepvoice.metrics import competition_score, eer  # noqa: E402


def test_eer_perfect_separation():
    y = [0, 0, 1, 1]
    s = [0.1, 0.2, 0.8, 0.9]
    assert eer(y, s) == pytest.approx(0.0)


def test_eer_inverted_is_one():
    y = [0, 0, 1, 1]
    s = [0.9, 0.8, 0.2, 0.1]
    assert eer(y, s) == pytest.approx(1.0)


def test_eer_random_is_half():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 20_000)
    s = rng.random(20_000)
    assert eer(y, s) == pytest.approx(0.5, abs=0.02)


def test_eer_single_class_is_nan():
    assert np.isnan(eer([1, 1, 1], [0.2, 0.5, 0.9]))


def test_perfect_prediction_scores_one():
    n = 200
    rng = np.random.default_rng(1)
    voice_present = rng.integers(0, 2, n)
    music_present = 1 - voice_present * rng.integers(0, 2, n)
    voice_fake = rng.integers(0, 2, n)
    music_fake = rng.integers(0, 2, n)
    file_fake = np.maximum(voice_fake * voice_present, music_fake * music_present)

    result = competition_score(
        file_fake_true=file_fake,
        file_fake_pred=file_fake.astype(float),
        voice_fake_true=voice_fake,
        voice_fake_pred=voice_fake.astype(float),
        music_fake_true=music_fake,
        music_fake_pred=music_fake.astype(float),
        voice_present_true=voice_present,
        voice_present_pred=voice_present.astype(float),
        music_present_true=music_present,
        music_present_pred=music_present.astype(float),
    )
    assert result.score == pytest.approx(1.0)
    assert result.ads == pytest.approx(1.0)
    assert result.cps == pytest.approx(1.0)


def test_weights_match_the_published_formula():
    """ADS 0.5/0.2/0.3, Score 0.9/0.1 가중치가 지켜지는지 직접 확인."""
    n = 400
    rng = np.random.default_rng(2)
    # presence는 양쪽 클래스가 다 있어야 ROC-AUC가 정의된다 (실제 평가셋도 그렇다).
    voice_present = rng.integers(0, 2, n)
    music_present = rng.integers(0, 2, n)
    voice_fake = rng.integers(0, 2, n)
    music_fake = rng.integers(0, 2, n)
    file_fake = np.maximum(voice_fake * voice_present, music_fake * music_present)

    # 음성 성분만 완벽하게 맞히고 나머지는 무작위.
    r = competition_score(
        file_fake_true=file_fake,
        file_fake_pred=rng.random(n),
        voice_fake_true=voice_fake,
        voice_fake_pred=voice_fake.astype(float),
        music_fake_true=music_fake,
        music_fake_pred=rng.random(n),
        voice_present_true=voice_present,
        voice_present_pred=rng.random(n),
        music_present_true=music_present,
        music_present_pred=rng.random(n),
    )
    expected_ads = 0.5 * (1 - r.file_eer) + 0.2 * (1 - r.voice_eer) + 0.3 * (1 - r.music_eer)
    assert r.ads == pytest.approx(expected_ads)
    assert r.score == pytest.approx(0.9 * r.ads + 0.1 * r.cps)
    assert r.voice_eer == pytest.approx(0.0)


def test_voice_eer_uses_only_voice_present_samples():
    """음성이 없는 샘플의 VOICE_FAKE 예측이 아무리 틀려도 Voice EER은 0이어야 한다."""
    voice_present = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    voice_fake = np.array([0, 0, 1, 1, 0, 0, 1, 1])
    voice_pred = np.array([0.1, 0.2, 0.8, 0.9, 0.99, 0.99, 0.01, 0.01])
    music_present = np.array([1, 1, 0, 0, 1, 1, 0, 0])
    music_fake = np.array([0, 1, 0, 1, 0, 1, 0, 1])

    r = competition_score(
        file_fake_true=np.maximum(voice_fake * voice_present, music_fake * music_present),
        file_fake_pred=np.full(8, 0.5),
        voice_fake_true=voice_fake,
        voice_fake_pred=voice_pred,
        music_fake_true=music_fake,
        music_fake_pred=music_fake.astype(float),
        voice_present_true=voice_present,
        voice_present_pred=voice_present.astype(float),
        music_present_true=music_present,
        music_present_pred=music_present.astype(float),
    )
    assert r.voice_eer == pytest.approx(0.0)
