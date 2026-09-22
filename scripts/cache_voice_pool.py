"""음성 축: 한 번의 순방향으로 **제로샷 점수 + 학습용 임베딩**을 같이 뽑는다.

왜 한 번에 둘 다인가 (2026-09-13)
  음성 축은 리더보드 실측 V = 49/225 = 0.2178 이다. 그런데 우리는 음성 축을
  **한 번도 학습시킨 적이 없다** — DF-Arena 와 AntiDeepfake 제로샷이다.
  그래서 두 가지를 동시에 알아야 한다.

      (1) 제로샷이 한국어 TTS 를 애초에 잡는가   -> 잡으면 문제는 딴 데 있다
      (2) 잡지 못하면 헤드를 학습할 재료가 있는가 -> 임베딩이 필요하다

  따로 돌리면 1B SSL 을 두 번 통과시켜 시간이 2배다. 한 패스에서 같은
  hidden_states 로 점수와 임베딩을 모두 꺼낸다.

왜 제출 스크립트를 import 하는가
  학습 입력과 추론 입력이 어긋나면 무너진다(check_stem_shift.py 와 같은 이유).
  load_audio · get_segment_starts · extract_segment · df_shared_feature 를
  제출본에서 그대로 가져오면 경로가 정의상 일치한다.

홀드아웃
  pool_train/pool_val 의 FS(가짜 음성) / RS(진짜 음성) 만 쓴다.

      학습 TTS 8종   bark · xtts-v2 · omnivoice · chatterbox · moss(2) · qwen3(2)
      검증 TTS 4종   fish-s2-pro · minimax-02-turbo · voxcpm2 · higgs-audio-v2
                     <- 학습에 한 번도 안 나온다
      진짜          AI Hub 상담음성(한국어·전화채널) 학습 12,211 / 검증 4,043

    python scripts/cache_voice_pool.py --split val
    python scripts/cache_voice_pool.py --split train
"""
from __future__ import annotations

import argparse
import collections
import csv
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
INTERIM = ROOT / "data" / "external" / "interim"
FEATS = ROOT / "data" / "external" / "feats"
SUBMIT = ROOT / "submit_hybrid" / "script.py"

VOICE_ROLES = {"FS": 1, "RS": 0}
# 가창(노래 속 목소리). CtrSVDD 만 쓴다 — sonics-fv(가짜) 대 fma-rv(진짜) 는
# 출처가 달라서 "어느 코퍼스인가" 를 배우게 된다. CtrSVDD 는 같은 가수·같은
# 코퍼스 안에서 갈려 그 지름길이 구조적으로 없다.
SONG_ROLES = {"FV": 1, "RV": 0}
SONG_PREFIX = "ctrsvdd-"
MAX_WIN = 6                 # 4.04초 창 6개 = 24초까지. 비용 상한.


def load_submit_module():
    spec = importlib.util.spec_from_file_location("sub_hybrid", SUBMIT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["sub_hybrid"] = mod
    spec.loader.exec_module(mod)
    return mod


def eer(scores, y):
    scores, y = np.asarray(scores, float), np.asarray(y, int)
    ok = np.isfinite(scores)
    scores, y = scores[ok], y[ok]
    if len(np.unique(y)) < 2:
        return float("nan")
    o = np.argsort(-scores, kind="mergesort")
    t = y[o]
    nf, nr = int(t.sum()), int((1 - t).sum())
    fnr = 1.0 - np.cumsum(t) / nf
    fpr = np.cumsum(1 - t) / nr
    i = int(np.nanargmin(np.abs(fpr - fnr)))
    return float((fpr[i] + fnr[i]) / 2.0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val", choices=["train", "val"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--tag", default="voice")
    ap.add_argument("--datasets", default="",
                    help="쉼표로 데이터셋 이름을 주면 그것만 캐시한다. "
                         "채널 교차 검증용 — 학습에 안 쓴 코퍼스를 따로 뽑는다")
    ap.add_argument("--pool", default="", choices=["", "manifest"],
                    help="manifest 면 pool_manifest.csv 전체에서 고른다"
                         "(홀드아웃 배정과 무관하게 임의 코퍼스를 뽑을 때)")
    ap.add_argument("--manifest", default="",
                    help="pool CSV 대신 JSON 매니페스트에서 행을 읽는다(증강본 등). "
                         "path·dataset·role 키가 필요하다")
    ap.add_argument("--song", action="store_true",
                    help="말소리(FS/RS) 대신 CtrSVDD 가창(FV/RV)을 캐시한다")
    ap.add_argument("--no-tuned", action="store_true",
                    help="head_tuned.pt 를 올리지 않는다(약 0.7GB). tuned 점수 열은 NaN. "
                         "GPU 메모리가 10GB 에 닿으면 Windows 가 시스템 RAM 으로 넘겨 "
                         "10배 이상 느려진다(2026-09-13 실측)")
    ap.add_argument("--fp16", action="store_true", help="제출 경로는 fp32 다. 맞춰야 한다")
    a = ap.parse_args()

    import torch

    S = load_submit_module()
    torch.backends.cudnn.enabled = False        # 이 카드에서 conv1d 를 터뜨린다
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    src = (INTERIM / "pool_manifest.csv") if a.pool == "manifest"         else (INTERIM / f"pool_{a.split}.csv")
    roles = SONG_ROLES if a.song else VOICE_ROLES
    want = {d.strip() for d in a.datasets.split(",") if d.strip()}
    if a.manifest:
        rows = [r for r in json.loads(Path(a.manifest).read_text(encoding="utf-8"))
                if r["role"] in roles]
    else:
        rows = [r for r in csv.DictReader(src.open(encoding="utf-8"))
                if r["role"] in roles
                and (not want or r["dataset"] in want)
                and (want or not a.song or r["dataset"].startswith(SONG_PREFIX))]
    if a.limit:
        rng = np.random.default_rng(912)
        fk = [k for k, v in roles.items() if v == 1][0]
        fs = [r for r in rows if r["role"] == fk]
        rs = [r for r in rows if r["role"] != fk]
        rows = ([fs[i] for i in rng.permutation(len(fs))[:a.limit // 2]] +
                [rs[i] for i in rng.permutation(len(rs))[:a.limit // 2]])
    print(f"{a.split}: 음성 {len(rows):,}개  "
          f"{dict(collections.Counter(r['role'] for r in rows))}")
    print(f"  가짜 {dict(collections.Counter(r['dataset'] for r in rows if r['role']=='FS').most_common(12))}",
          flush=True)

    out_dir = FEATS / f"{a.tag}_{a.split}"
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    df, fake_index = S.load_df_arena_model(dev)
    if a.fp16:
        df.backbone.ssl_model.half()
    antidf = S.AntiDeepfakeModel(dev)
    # 파인튜닝 헤드(head_tuned.pt)도 **같은 공유특징**에 conformer 하나만 더
    # 얹는 것이라 사실상 공짜다. 파일 축이 max(df_tuned, noisy-OR) 인데
    # df_tuned 는 옛 깨진 데이터 산물이다. 새 헤드 옆에서 도움이 되는지
    # 판단할 점수가 없으면 가중치 0.5 축을 눈 감고 건드리는 셈이다.
    tuned = None if a.no_tuned else S.TunedHead(df.backbone, dev, fake_index)
    bb = df.backbone
    bm = {"first_bn": bb.first_bn, "selu": bb.selu, "conformer": bb.conformer}
    tm = None
    if tuned is not None and tuned.model is not None:
        t = tuned.model
        tm = {"first_bn": t.first_bn, "selu": t.selu, "conformer": t.conformer}
    print(f"모델 로드 {time.time()-t0:.0f}s  fake_index={fake_index}", flush=True)

    n = len(rows)
    # DF-Arena 공유특징은 1280, AntiDeepfake(MMS-300M) 풀링은 1024 다.
    # 첫 성공 시점에 실제 폭으로 잡는다 — 상수로 박으면 조용히 틀린다.
    emb_df = emb_ad = None
    # df_mean df_max ad_mean ad_max tuned_mean tuned_max
    sc = np.full((n, 6), np.nan, np.float32)
    t1 = time.time()
    for i, r in enumerate(rows):
        try:
            audio = S.load_audio(str(INTERIM / r["path"]))
            starts = S.get_segment_starts(audio.size)[:MAX_WIN]
            segs = np.stack([S.extract_segment(audio, s0) for s0 in starts])
            dfp, adp, tnp, fdf, fad = [], [], [], [], []
            for k in range(0, len(segs), a.batch):
                x = torch.from_numpy(segs[k:k + a.batch]).to(dev)
                with torch.inference_mode():
                    xi = x.half() if a.fp16 else x
                    feat = S.df_shared_feature(bb, xi).float()   # (B,T,D)
                    dfp.extend(S._conformer_prob(bm, feat, fake_index).tolist())
                    if tm is not None:
                        tnp.extend(S._conformer_prob(tm, feat, fake_index).tolist())
                    fdf.append(feat.mean(dim=1).cpu().numpy())
                    if antidf.model is not None:
                        h = antidf.ssl(x).last_hidden_state.mean(dim=1)
                        p = torch.softmax(antidf.model(h.float()), dim=-1)[:, 1]
                        if S.ANTIDF_SIGN < 0:
                            p = 1.0 - p
                        adp.extend(p.tolist())
                        fad.append(h.float().cpu().numpy())
            vdf = np.concatenate(fdf).mean(0)
            vad = np.concatenate(fad).mean(0) if fad else None
            if emb_df is None:
                emb_df = np.zeros((n, vdf.size), np.float32)
                emb_ad = np.zeros((n, vad.size if vad is not None else 1),
                                  np.float32)
                print(f"특징 폭 df={vdf.size} ad={0 if vad is None else vad.size}",
                      flush=True)
            emb_df[i] = vdf
            if vad is not None:
                emb_ad[i] = vad
            sc[i] = [np.mean(dfp), np.max(dfp),
                     np.mean(adp) if adp else np.nan,
                     np.max(adp) if adp else np.nan,
                     np.mean(tnp) if tnp else np.nan,
                     np.max(tnp) if tnp else np.nan]
        except Exception as e:
            print(f"  건너뜀 {r['path']}: {type(e).__name__} {e}", flush=True)
        if (i + 1) % 100 == 0:
            el = time.time() - t1
            print(f"  {i+1:,}/{n:,}  {el/(i+1)*1000:.0f} ms/개  "
                  f"남은 {(n-i-1)*el/(i+1)/60:.1f}분", flush=True)

    np.save(out_dir / "emb_df.npy", emb_df)
    np.save(out_dir / "emb_ad.npy", emb_ad)
    np.save(out_dir / "zeroshot.npy", sc)
    (out_dir / "manifest.json").write_text(json.dumps(
        [{"path": r["path"], "dataset": r["dataset"], "role": r["role"],
          "VOICE_FAKE": roles[r["role"]]} for r in rows],
        ensure_ascii=False), encoding="utf-8")

    y = np.array([roles[r["role"]] for r in rows])
    ds = np.array([r["dataset"] for r in rows])
    print(f"\n완료 {n:,}개 {time.time()-t1:.0f}s → {out_dir}")
    print(f"\n{'제로샷':16s} {'EER':>8s}")
    for j, nm in enumerate(["df_mean", "df_max", "antidf_mean", "antidf_max",
                            "tuned_mean", "tuned_max"]):
        print(f"{nm:16s} {eer(sc[:, j], y):8.4f}")
    # 두 모델 평균(FF안이 쓰는 앙상블 형태)
    ens = np.nanmean(sc[:, [0, 2]], axis=1)
    print(f"{'앙상블 mean':16s} {eer(ens, y):8.4f}")
    print(f"\n{'출처':34s} {'라벨':5s} {'n':>6s}  중앙 df  중앙 antidf")
    for d in sorted(set(ds), key=lambda z: -np.nanmedian(sc[ds == z, 0])):
        s = ds == d
        print(f"{d:34s} {'가짜' if y[s][0] else '진짜':5s} {int(s.sum()):6d}  "
              f"{np.nanmedian(sc[s,0]):7.4f}  {np.nanmedian(sc[s,2]):7.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
