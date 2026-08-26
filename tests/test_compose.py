"""compose_dataset.py 의 레시피 표와 라벨 유도 규칙 검증.

라벨이 틀리면 학습·검증·로컬 점수가 전부 조용히 무의미해진다. 오디오 없이
순수 로직만 검사하므로 데이터가 없어도 항상 돌아간다.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from compose_dataset import MAX_SEC, MIN_SEC, RECIPES  # noqa: E402

# 대회 규정에서 직접 읽은 기대값: (voice_present, music_present, voice_fake, music_fake)
EXPECTED = {
    "RS": (1, 0, 0, 0),
    "FS": (1, 0, 1, 0),
    "RM": (0, 1, 0, 0),
    "FM": (0, 1, 0, 1),
    "RS+RM": (1, 1, 0, 0),
    "FS+RM": (1, 1, 1, 0),
    "RS+FM": (1, 1, 0, 1),
    "FS+FM": (1, 1, 1, 1),
    "RV": (1, 1, 0, 0),
    "FV": (1, 1, 1, 1),
}


def derive(v_role, m_role, v_fake, m_fake):
    """compose_dataset.py 본문과 같은 유도 규칙."""
    vp = int(v_role is not None)
    mp = int(m_role is not None)
    vf = int(v_fake) if (vp and v_fake is not None) else 0
    mf = int(m_fake) if (mp and m_fake is not None) else 0
    # 규정: 음성/음악 중 하나라도 FAKE 면 파일 전체가 FAKE.
    ff = int(max(vf * vp, mf * mp))
    return vp, mp, vf, mf, ff


@pytest.mark.parametrize("recipe", RECIPES, ids=lambda r: r[0])
def test_recipe_matches_competition_rules(recipe):
    name, v_role, m_role, v_fake, m_fake, _ = recipe
    vp, mp, vf, mf, ff = derive(v_role, m_role, v_fake, m_fake)
    assert (vp, mp, vf, mf) == EXPECTED[name]
    assert ff == max(vf * vp, mf * mp)
    assert vp or mp, "성분이 하나도 없는 샘플은 만들면 안 된다"
    if not vp:
        assert vf == 0, "음성이 없으면 VOICE_FAKE 는 0이어야 한다 (평가에서 제외되는 항목)"
    if not mp:
        assert mf == 0, "음악이 없으면 MUSIC_FAKE 는 0이어야 한다"


def test_recipe_names_are_unique():
    names = [r[0] for r in RECIPES]
    assert len(names) == len(set(names))


def test_weights_sum_to_one():
    assert sum(r[5] for r in RECIPES) == pytest.approx(1.0)


def test_single_fake_component_is_well_represented():
    """한쪽만 FAKE 인 혼합이 30% 미만이면 모델이 지름길을 학습한다.

    FS+RM(진짜 음악 위의 가짜 음성), RS+FM(진짜 음성 위의 가짜 음악)이
    File EER(총점 45%)을 가르는 케이스다.
    """
    single = sum(r[5] for r in RECIPES if r[0] in ("FS+RM", "RS+FM"))
    assert single >= 0.30, f"한쪽만 FAKE 배분이 {single:.0%} 로 너무 낮다"


def test_both_fake_and_real_exist_for_each_component():
    """각 성분마다 진짜/가짜가 모두 있어야 EER 이 정의된다."""
    voice_fakes = {r[3] for r in RECIPES if r[1] is not None}
    music_fakes = {r[4] for r in RECIPES if r[2] is not None}
    assert voice_fakes == {0, 1}
    assert music_fakes == {0, 1}


def test_presence_labels_are_not_degenerate():
    """음성만/음악만/혼합 세 유형이 전부 있어야 CPS(존재 여부)가 학습된다."""
    combos = {(int(r[1] is not None), int(r[2] is not None)) for r in RECIPES}
    assert (1, 0) in combos, "음성 단독 샘플이 없다"
    assert (0, 1) in combos, "음악 단독 샘플이 없다"
    assert (1, 1) in combos, "혼합 샘플이 없다"


def test_duration_range_matches_evaluation_data():
    """평가 데이터는 4초 이상 1분 이하다."""
    assert MIN_SEC == 4.0
    assert MAX_SEC == 60.0


def test_stratified_allocation_is_exact():
    """층화 배분이 요청 수량을 정확히 채우고 비율을 지키는지."""
    w = np.array([r[5] for r in RECIPES], dtype=float)
    w /= w.sum()
    for n in (37, 300, 1000, 5001):
        counts = np.floor(w * n).astype(int)
        for j in np.argsort(-(w * n - counts))[: n - counts.sum()]:
            counts[j] += 1
        assert counts.sum() == n
        assert np.all(np.abs(counts / n - w) <= 1.0 / n + 1e-9)
