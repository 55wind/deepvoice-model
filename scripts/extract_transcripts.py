"""KtelSpeech 라벨 zip 에서 전사를 뽑아 TTS 재합성용 코퍼스를 만든다.

왜 필요한가
  평가셋에 전화채널 오디오가 섞여 있는데, 공개된 한국어 딥보이스 데이터는 없다
  (AI Hub 검색 결과 오디오 딥페이크 0건, ASVspoof/WaveFake 는 영어).
  그래서 직접 만든다. 실제 전화음성의 **같은 문장**을 TTS 로 재합성하면
  내용은 같고 진위만 다른 쌍이 생겨 내용 편향이 제거된다.

    python scripts/extract_transcripts.py --limit 20000
    python scripts/extract_transcripts.py --all

출력
    <interim>/transcripts.csv   id, speaker, source_zip, text_raw, text_clean

AI Hub STT 표기 정제
    (CASH)/(캐시)  →  캐시      이중표기는 발음형(뒤)을 취한다
    n/ b/ l/ o/ u/ →  제거      잡음·숨소리·웃음 등 화자 외 소리 표기
    * +            →  제거      간투어·반복 표기
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import zipfile
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
_EXTERNAL = ROOT / "data" / "external"
AIHUB = (_EXTERNAL / "aihub") if _EXTERNAL.exists() else (ROOT / "data" / "aihub")
INTERIM = (_EXTERNAL / "interim") if _EXTERNAL.exists() else (ROOT / "data" / "interim")

# (표기)/(발음) 이중표기 → 발음형만 남긴다
DUAL = re.compile(r"\(([^()]*)\)\s*/\s*\(([^()]*)\)")
# 화자 외 소리 표기. 토큰 앞에 붙는다.
MARKERS = re.compile(r"(?:^|\s)[nblou]\s*/\s*")
# 남은 특수 표기
EXTRA = re.compile(r"[*+]")
SPACES = re.compile(r"\s+")
# TTS 에 넣기 곤란한 잔여 기호
KEEP = re.compile(r"[^가-힣0-9a-zA-Z\s.,?!%~\-]")

MIN_CHARS = 6
MAX_CHARS = 120


def clean(text: str) -> str:
    t = DUAL.sub(lambda m: m.group(2), text)
    t = MARKERS.sub(" ", t)
    t = EXTRA.sub("", t)
    t = KEEP.sub(" ", t)
    return SPACES.sub(" ", t).strip()


def usable(text: str) -> bool:
    if not (MIN_CHARS <= len(text) <= MAX_CHARS):
        return False
    hangul = sum(1 for c in text if "가" <= c <= "힣")
    return hangul >= len(text) * 0.5      # 한국어 문장만


def speaker_map(z: zipfile.ZipFile) -> dict[str, str]:
    """json 에서 오디오 경로 → 화자 ID. 화자 분리 분할에 쓴다."""
    out: dict[str, str] = {}
    for name in z.namelist():
        if not name.endswith(".json"):
            continue
        try:
            d = json.loads(z.read(name).decode("utf-8"))
        except Exception:
            continue
        for dlg in (d.get("dataSet", {}).get("dialogs") or []):
            ap = dlg.get("audioPath")
            sp = dlg.get("speaker")
            if ap and sp:
                out[Path(str(ap)).stem] = str(sp)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=20000, help="총 문장 수 상한")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("-o", "--output", default=None)
    args = ap.parse_args()
    limit = None if args.all else args.limit

    zips = sorted(p for p in AIHUB.rglob("*.zip") if "라벨" in p.name)
    if not zips:
        sys.exit(f"라벨 zip 을 찾지 못했다: {AIHUB}")
    print(f"라벨 zip {len(zips)}개")

    out = Path(args.output) if args.output else INTERIM / "transcripts.csv"
    out.parent.mkdir(parents=True, exist_ok=True)

    seen: set[str] = set()
    kept = dropped = 0
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "speaker", "source_zip",
                                          "text_raw", "text_clean"])
        w.writeheader()
        for zp in zips:
            with zipfile.ZipFile(zp) as z:
                spk = speaker_map(z)
                txts = [n for n in z.namelist() if n.endswith(".txt")]
                print(f"  {zp.name}: txt {len(txts):,} / 화자매핑 {len(spk):,}")
                for name in txts:
                    try:
                        raw = z.read(name).decode("utf-8", "replace").strip()
                    except Exception:
                        continue
                    c = clean(raw)
                    if not usable(c) or c in seen:
                        dropped += 1
                        continue
                    seen.add(c)
                    stem = Path(name).stem
                    w.writerow({
                        "id": stem,
                        "speaker": spk.get(stem, ""),
                        "source_zip": zp.name,
                        "text_raw": raw,
                        "text_clean": c,
                    })
                    kept += 1
                    if limit and kept >= limit:
                        break
            if limit and kept >= limit:
                break

    print(f"\n{kept:,}문장 저장 (중복·부적합 {dropped:,}개 제외)")
    print(f"  → {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
