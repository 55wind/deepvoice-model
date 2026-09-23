"""MLAAD 에서 필요한 언어만 받는다.

왜 (2026-09-12)
  우리 풀의 가짜 음성 56,684 개가 **전부 영어 ASVspoof** 였고, 한국어는
  진짜 쪽에만 있었다(진짜의 22.1%, 가짜의 0.0%). 모델이 배울 수 있는 가장 싼
  규칙이 "합성 흔적"이 아니라 **"한국어면 진짜"** 였다는 뜻이다.

  이 대회는 국립과학수사연구원이 주최하는 한국어 보이스피싱 탐지다.
  평가셋의 가짜 음성은 거의 확실히 한국어다. 우리 모델은 그것들을 진짜로
  분류하도록 학습된 셈이었다. S안이 로컬 0.0622 -> 실제 0.3442 로 뒤집힌 것이
  이것으로 설명된다.

  MLAAD 는 54개 언어 / TTS 175종이고 한국어가 12종 12,000개 있다.
  전부 2025~2026년 모델이라 ASVspoof(2019~2021)보다 평가셋 시점에 가깝다.

      Chatterbox Multilingual · Fish-S2-Pro · Higgs-Audio-V2
      MOSS-TTS-1.7B / 8B · OmniVoice · Qwen3-TTS-0.6B / 1.7B
      VoxCPM2 · minimax_speech-02-turbo · bark · xtts_v2

  생성기가 12종이라 일부를 **검증 전용으로 홀드아웃**할 수 있다. 음성 축에
  처음으로 진짜 홀드아웃이 생긴다.

라이선스
  CC-BY-NC-4.0. 데이콘이 2026-08-26·27 공식 답변으로 NC 사용을 허용했다.
  HF 에서 gated(auto) 라 토큰이 필요하다. **토큰은 환경변수로만 쓰고
  저장소에 기록하지 않는다.**

    set HF_TOKEN=...
    python scripts/fetch_mlaad.py --langs ko
    python scripts/fetch_mlaad.py --langs ko,ja,zh-cn,en --per-model 500
"""
from __future__ import annotations

import argparse
import os
import sys
import random
import time
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data" / "external" / "raw" / "mlaad"
REPO = "mueller91/MLAAD"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", default="ko", help="콤마 구분. 예: ko,ja,en")
    ap.add_argument("--per-model", type=int, default=0,
                    help="TTS 모델당 최대 파일 수. 0 이면 전부")
    ap.add_argument("--list-only", action="store_true")
    ap.add_argument("--pairs", default="",
                    help="[[언어, 모델], ...] JSON. 주면 --langs 대신 이 목록만 받는다(2026-09-23 가짜 쪽 다국어 확장)")
    a = ap.parse_args()

    tok = os.environ.get("HF_TOKEN")
    if not tok:
        sys.exit("HF_TOKEN 환경변수가 없다. MLAAD 는 gated 다.")

    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi(token=tok)
    langs = [x.strip() for x in a.langs.split(",") if x.strip()]

    if a.list_only:
        for lang in langs:
            models = [x.path.split("/")[-1] for x in
                      api.list_repo_tree(REPO, f"fake/{lang}", repo_type="dataset")
                      if x.__class__.__name__ == "RepoFolder"]
            print(f"\n=== {lang}: TTS {len(models)}종 ===")
            for m in models:
                files = [x.path for x in
                         api.list_repo_tree(REPO, f"fake/{lang}/{m}",
                                            repo_type="dataset")
                         if x.__class__.__name__ == "RepoFile"]
                w = sum(1 for f in files if f.lower().endswith(".wav"))
                print(f"  {m:46s} wav {w:5d}")
        return 0

    # 파일을 하나씩 순차로 받으면 요청 오버헤드가 지배한다 — 45초에 33개였고
    # 12,000개면 4시간이다. snapshot_download 는 이 환경의 tqdm 버전과 충돌해
    # thread_map 에서 터진다(ValueError: min() arg is an empty sequence).
    # 라이브러리를 건드리지 않고 ThreadPoolExecutor 로 직접 병렬화한다.
    from concurrent.futures import ThreadPoolExecutor, as_completed

    # list_repo_files 는 저장소 전체 99,411개를 페이지네이션한다 — 4분을 기다려도
    # 안 끝났다(CPU 6초, 나머지는 네트워크 대기). 디렉터리별 list_repo_tree 는
    # 호출당 1~2초라, 언어 하나에 모델 12개면 13번 호출로 끝난다.
    files = []
    if a.pairs:
        import json as _json
        for lang, m in _json.loads(Path(a.pairs).read_text(encoding="utf-8")):
            files += [x.path for x in api.list_repo_tree(REPO, f"fake/{lang}/{m}", repo_type="dataset")
                      if x.__class__.__name__ == "RepoFile"]
        langs = []
    for lang in langs:
        models = [x.path.split("/")[-1] for x in
                  api.list_repo_tree(REPO, f"fake/{lang}", repo_type="dataset")
                  if x.__class__.__name__ == "RepoFolder"]
        print(f"{lang}: TTS {len(models)}종", flush=True)
        for m in models:
            files += [x.path for x in
                      api.list_repo_tree(REPO, f"fake/{lang}/{m}",
                                         repo_type="dataset")
                      if x.__class__.__name__ == "RepoFile"]
    if a.per_model:
        keep, cnt = [], {}
        for f in sorted(files):
            if not f.lower().endswith(".wav"):
                keep.append(f)
                continue
            k = f.rsplit("/", 1)[0]
            cnt[k] = cnt.get(k, 0) + 1
            if cnt[k] <= a.per_model:
                keep.append(f)
        files = keep
    todo = [f for f in files if not (DEST / f).is_file()]
    print(f"대상 {len(files):,}개, 받을 것 {len(todo):,}개")

    def grab(f):
        # 워커 12개로 밀어붙이면 HF 가 429 로 막는다 — 12,000개 중 9,049개가
        # HfHubHTTPError 로 실패했다(2026-09-12). 워커를 줄이고 지수 백오프로
        # 재시도한다. 이미 받은 파일은 위에서 걸러지므로 재실행이 곧 이어받기다.
        for attempt in range(6):
            try:
                hf_hub_download(REPO, f, repo_type="dataset", token=tok,
                                local_dir=str(DEST))
                return None
            except Exception as e:
                if attempt == 5:
                    return f"{f}: {type(e).__name__}"
                time.sleep(2 ** attempt + random.random() * 2)
        return None

    t0, done, bad = time.time(), 0, []
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(grab, f) for f in todo]
        for fu in as_completed(futs):
            r = fu.result()
            if r:
                bad.append(r)
            done += 1
            if done % 500 == 0:
                el = time.time() - t0
                print(f"  {done:,}/{len(todo):,}  {el/60:.1f}분 경과, "
                      f"남은 {(len(todo)-done)*el/done/60:.1f}분", flush=True)
    total_done = sum(1 for _ in DEST.rglob("*.wav"))
    print(f"\n받은 wav {total_done:,}개 / {time.time()-t0:.0f}s   실패 {len(bad)}개")
    for x in bad[:5]:
        print("  ", x)

    print(f"\n완료 {total_done:,}개 → {DEST}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
