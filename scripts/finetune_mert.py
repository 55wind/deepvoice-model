"""MERT-95M **백본 미세조정** (음악 축).

왜 (2026-09-22)
  우리는 백본을 한 번도 학습시킨 적이 없다 — 얼린 MERT 위에 0.8MB MLP 만 얹었다.
  그 천장이 LB 0.75 다(최근 제출 6개가 0.745±0.005 한 덩어리). 상위권 ADS 0.883 은
  백본을 과제에 맞추지 않고는 어렵다. 필요한 변화는 0.14 이고, 프로빙으로는 0.005 씩이다.

입력은 추론과 같다: render_music_stems.py 가 만든 반주 스템(16k) -> 24k -> MERT.
fp16 + 그래디언트 체크포인팅으로 10GB 카드(블랙박스와 공유)에 맞춘다.
에폭마다 저장해 꺼져도 이어간다 — 이 기계는 전원이 불안정하다.

    python scripts/finetune_mert.py --epochs 8 --batch 8
"""
from __future__ import annotations
import argparse, json, sys, time
from collections import Counter
from pathlib import Path
import numpy as np
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(__file__).resolve().parents[1]
FEATS, STEMS, MODELS = (ROOT / "data/external/feats", ROOT / "data/external/interim/ftstems",
                        ROOT / "models")
MERT_DIR = ROOT / "submit_hybrid" / "model" / "mert"
SR, MERT_SR = 16000, 24000
TRAIN = [("v2_train", "items_L_song_music_v2_train"), ("v2fma", "items_L_song_music_v2fma_train"),
         ("v2musan", "items_L_song_music_v2musan_train"), ("v5_ai", "items_v5_train_ai"),
         ("suno", "items_v4_train_suno"), ("mix", "items_v4_train_mix")]
VAL = [("v2_val", "items_L_song_music_v2_val"), ("bgm", "items_v4_val_bgm")]


def eer(s, y):
    s, y = np.asarray(s, float), np.asarray(y, int)
    o = np.argsort(-s, kind="mergesort"); t = y[o]
    fnr, fpr = 1 - np.cumsum(t) / t.sum(), np.cumsum(1 - t) / (1 - t).sum()
    i = int(np.argmin(np.abs(fpr - fnr))); return float((fnr[i] + fpr[i]) / 2)


def index(pairs):
    """렌더링된 스템만 모은다. (경로, 라벨, 도메인)"""
    out = []
    for tag, name in pairs:
        items = json.loads((FEATS / f"{name}.json").read_text(encoding="utf-8"))
        d = STEMS / tag
        for i, it in enumerate(items):
            p = d / f"{i:06d}.flac"
            if p.exists():
                dom = str(it.get("domain") or it.get("dataset") or tag)
                out.append((p, int(it["MUSIC_FAKE"]), "mix-ai" if dom.startswith("mix:") and int(it["MUSIC_FAKE"])
                            else "mix-real" if dom.startswith("mix:") else dom))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr-backbone", type=float, default=1e-5)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="music_ft")
    a = ap.parse_args()
    import librosa, soundfile as sf, torch, torch.nn as nn
    from transformers import AutoModel
    torch.manual_seed(a.seed)
    dev = torch.device("cuda")
    tr, va = index(TRAIN), index(VAL)
    if not tr:
        sys.exit("렌더링된 학습 스템이 없다 — render_music_stems.py 를 먼저 돌려라")
    yt = np.array([r[1] for r in tr]); dt = np.array([r[2] for r in tr])
    cells = np.array([f"{y}:{d}" for y, d in zip(yt, dt)]); size = Counter(cells)
    nd = {l: max(len(set(dt[yt == l])), 1) for l in (0, 1)}
    w = np.array([1 / (2 * nd[y] * size[c]) for y, c in zip(yt, cells)], np.float32); w *= len(w) / w.sum()
    print(f"학습 {len(tr):,} 가짜 {yt.mean():.1%} · 검증 {len(va):,}", flush=True)

    ssl = AutoModel.from_pretrained(str(MERT_DIR), trust_remote_code=True, local_files_only=True).to(dev)
    ssl.gradient_checkpointing_enable()
    head = nn.Sequential(nn.Linear(768, 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, 2)).to(dev)
    opt = torch.optim.AdamW([{"params": ssl.parameters(), "lr": a.lr_backbone},
                             {"params": head.parameters(), "lr": a.lr_head}], weight_decay=1e-2)
    scaler = torch.amp.GradScaler("cuda")
    lf = nn.CrossEntropyLoss(reduction="none")

    def load(p):
        x, _ = sf.read(str(p), dtype="float32", always_2d=False)
        return librosa.resample(np.asarray(x, np.float32), orig_sr=SR, target_sr=MERT_SR)

    def batch_x(rows):
        xs = [load(r[0]) for r in rows]
        n = max(x.size for x in xs)
        return torch.from_numpy(np.stack([np.pad(x, (0, n - x.size)) for x in xs])).to(dev)

    def score(rows):
        ssl.eval(); head.eval(); out = []
        with torch.inference_mode(), torch.autocast("cuda", torch.float16):
            for s in range(0, len(rows), a.batch):
                z = ssl(batch_x(rows[s:s + a.batch])).last_hidden_state.mean(1)
                out.extend(torch.softmax(head(z.float()), -1)[:, 1].float().cpu().numpy())
        return np.array(out)

    ck = MODELS / f"{a.out}.pt"
    start, best = 0, 9.0
    if ck.exists():
        st = torch.load(ck, map_location="cpu", weights_only=False)
        ssl.load_state_dict(st["ssl"]); head.load_state_dict(st["head"])
        start, best = st["epoch"], st["eer"]
        print(f"이어서 시작: epoch {start}, best {best:.4f}", flush=True)
    rng = np.random.default_rng(a.seed)
    yv = np.array([r[1] for r in va]); dv = np.array([r[2] for r in va])
    for ep in range(start + 1, a.epochs + 1):
        ssl.train(); head.train(); t0 = time.time()
        order = rng.permutation(len(tr))
        for s in range(0, len(order), a.batch):
            ix = order[s:s + a.batch]; rows = [tr[i] for i in ix]
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", torch.float16):
                z = ssl(batch_x(rows)).last_hidden_state.mean(1)
                loss = (lf(head(z.float()), torch.from_numpy(yt[ix]).long().to(dev))
                        * torch.from_numpy(w[ix]).to(dev)).mean()
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        p = score(va)
        e = eer(p, yv)
        print(f"epoch {ep}: 검증 EER {e:.4f}  {time.time()-t0:.0f}s"
              f"  GPU {torch.cuda.max_memory_allocated()/2**30:.1f}GB", flush=True)
        if e < best:
            best = e
            torch.save({"ssl": ssl.state_dict(), "head": head.state_dict(), "epoch": ep,
                        "eer": e, "crop_sec": 12.0, "pool": None}, ck)
            print("  ← 저장", flush=True)
    print(f"최고 검증 EER {best:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
