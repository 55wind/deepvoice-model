"""MLAAD 한국어 12종을 각각 독립 데이터셋으로 등록한다.

왜 생성기별로 쪼개는가
  `make_holdout_split.py` 는 **데이터셋 이름** 단위로 학습/검증을 가른다.
  12종을 한 덩어리로 넣으면 생성기 홀드아웃이 불가능해진다 — 그게 26번 실패의
  원인이었다(검증에 "학습에서 안 본 생성기" 가 0개였다).

  쪼개 두면 8종 학습 / 4종 검증처럼 배분할 수 있고, **음성 축에 처음으로
  진짜 생성기 홀드아웃**이 생긴다.

계열은 같은 쪽으로
  MOSS-TTS-1.7B 와 8B, Qwen3-TTS-0.6B 와 1.7B 는 같은 계열이다. 갈라 놓으면
  "같은 아키텍처를 검증에서 처음 본다" 가 거짓이 된다.

    python scripts/register_mlaad.py            # 계획만
    python scripts/register_mlaad.py --write    # raw/ 로 옮기고 yaml 에 등록
"""
from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "external" / "raw" / "mlaad" / "fake" / "ko"
RAW = ROOT / "data" / "external" / "raw"
YAML = ROOT / "configs" / "datasets.yaml"


def slug(model: str) -> str:
    s = model.lower().replace("tts_models_multilingual_multi-dataset_", "")
    s = re.sub(r"[^a-z0-9]+", "-", s).strip("-")
    return "mlaad-ko-" + s


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()

    if not SRC.is_dir():
        sys.exit(f"{SRC} 가 없다. 먼저 scripts/fetch_mlaad.py 를 돌려라")
    models = sorted(p.name for p in SRC.iterdir() if p.is_dir())
    print(f"MLAAD 한국어 TTS {len(models)}종\n")

    entries = []
    for m in models:
        name = slug(m)
        n = len(list((SRC / m).glob("*.wav")))
        print(f"  {m:46s} -> {name:38s} {n:5,}개")
        entries.append((name, m, n))

    if not a.write:
        print("\n--write 를 주면 raw/ 로 옮기고 configs/datasets.yaml 에 등록한다")
        return 0

    for name, m, _ in entries:
        dst = RAW / name
        if dst.exists():
            print(f"  건너뜀 {name} (이미 있다)")
            continue
        shutil.move(str(SRC / m), str(dst))
        print(f"  이동 {m} -> raw/{name}")

    s = YAML.read_text(encoding="utf-8")
    if "mlaad-ko-" in s:
        print("\nyaml 에 이미 등록돼 있다")
        return 0
    anchor = "  - name: mlaad"
    if anchor not in s:
        sys.exit("yaml 에서 삽입 위치(- name: mlaad)를 못 찾았다")

    block = """  # ===== MLAAD 한국어 TTS 12종 (2026-09-12 추가) =====
  # 왜: 우리 풀의 가짜 음성 56,684개가 **전부 영어 ASVspoof** 였고 한국어는
  #     진짜 쪽에만 있었다(진짜의 22.1%, 가짜의 0.0%). 모델이 "합성 흔적" 대신
  #     **"한국어면 진짜"** 를 배운다. 국과수 주최 한국어 보이스피싱 대회인데
  #     평가셋의 한국어 가짜를 전부 진짜로 분류하도록 학습된 셈이었다.
  #     S안이 로컬 0.0622 -> 실제 0.3442 로 뒤집힌 것이 이것으로 설명된다.
  # 전부 2025~2026년 TTS 라 ASVspoof(2019~2021)보다 평가셋 시점에 가깝다.
  # 12종이라 일부를 검증 전용으로 홀드아웃할 수 있다.
  # 주의: 한국어 발화지만 영어 원본 음성(M-AILABS)에 한국어 전사를 읽힌 것이라
  #       (is_original_language=False) 원어민 자연발화는 아니다.
  # 출처: mueller91/MLAAD (HF, gated auto). HF_TOKEN 필요.
"""
    for name, m, n in entries:
        block += f"""  - name: {name}
    tier: B
    role: FS
    license: CC-BY-NC-4.0
    attribution: "MLAAD v5, Mueller et al., arXiv 2401.09512 ({m})"
    enabled: true
    size_gb: 0.4
    url: https://huggingface.co/datasets/mueller91/MLAAD
    fetch: manual
    note: MLAAD 한국어 {m} 합성분 {n:,}개.

"""
    YAML.write_text(s.replace(anchor, block + anchor, 1), encoding="utf-8")
    print(f"\nconfigs/datasets.yaml 에 {len(entries)}종 등록")
    return 0


if __name__ == "__main__":
    sys.exit(main())
