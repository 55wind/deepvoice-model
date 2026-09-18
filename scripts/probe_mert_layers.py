"""MERT **층별** 임베딩이 AI 음악 흔적을 더 담는지 r2 로 먼저 잰다 (탐침).

왜 (2026-09-18)
  음악 헤드는 MERT **마지막 층** 평균 임베딩만 쓴다. 말 밑에 깔린 AI 음악은
  EER 0.5630 — 겹침 예시 2,700개를 보여줘도 0.5279. 데이터가 아니라 표현의 한계로 본다.
  음성 딥페이크 탐지에서는 SSL 의 **아래쪽 층**(음향 흔적이 많이 남는 층)이 더 강하다.

  전체 학습 특징을 다시 캐싱하면 5~6시간이다. 그 전에 r2 스템(이미 캐시됨)만으로
  "층을 바꾸면 분리력이 오르는가" 를 교차검증으로 본다. 10분이면 끝난다.
  오르지 않으면 5시간을 아낀다.

  주의: r2 안에서 5겹 교차검증이라 같은 생성기가 학습·검증 양쪽에 걸친다.
  **절대값은 낙관적이고, 층끼리의 상대 비교만 의미가 있다.**

    python scripts/probe_mert_layers.py extract   # GPU, r2 1,200개
    python scripts/probe_mert_layers.py eval      # CPU
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
_TAG = sys.argv[2] if len(sys.argv) > 2 else "r2"      # extract r3 처럼 태그를 받는다
REP = ROOT / "data" / "external" / "interim" / "replica" / _TAG
OUT = REP / "mert_layers.npy"


def extract() -> int:
    import soundfile as sf
    import torch
    import librosa
    spec = importlib.util.spec_from_file_location("subm", ROOT / "submit_hybrid" / "script.py")
    S = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(S)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    M = S.MertMusicModel(dev)
    files = sorted((REP / "audio").glob("*.flac"))
    feats = None
    for k, p in enumerate(files):
        a, _ = sf.read(str(REP / "stems" / f"{p.stem}_m.flac"), dtype="float32", always_2d=False)
        a = librosa.resample(np.asarray(a, np.float32), orig_sr=S.AUDIO_SAMPLE_RATE, target_sr=M.sr)
        n = int(M.crop_sec * M.sr)                 # 제출 헤드와 같은 가운데 12초
        if a.size > n:
            s0 = (a.size - n) // 2
            a = a[s0:s0 + n]
        inp = M.fe(a, sampling_rate=M.sr, return_tensors="pt")
        with torch.inference_mode():
            hs = M.ssl(inp["input_values"].to(dev), output_hidden_states=True).hidden_states
        z = torch.stack([h.mean(dim=1)[0] for h in hs]).float().cpu().numpy()   # (층, 768)
        if feats is None:
            feats = np.zeros((len(files),) + z.shape, np.float32)
            print(f"층 {z.shape[0]}개 x {z.shape[1]}", flush=True)
        feats[k] = z
        if (k + 1) % 200 == 0:
            print(f"  {k+1}/{len(files)}", flush=True)
    np.save(OUT, feats)
    (REP / "mert_layers_ids.json").write_text(json.dumps([p.stem for p in files]), encoding="utf-8")
    print(f"완료 -> {OUT.name} {feats.shape}")
    return 0


def evaluate() -> int:
    sys.path.insert(0, str(ROOT / "scripts"))
    from check_voice_agg_replica import eer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler
    X = np.load(OUT)
    ids = json.loads((REP / "mert_layers_ids.json").read_text(encoding="utf-8"))
    meta = {m["id"]: m for m in json.loads((REP / "meta.json").read_text(encoding="utf-8"))}
    keep = np.array([meta[i]["MUSIC_PRESENT"] == 1 for i in ids])
    X, ids = X[keep], [i for i, k in zip(ids, keep) if k]
    y = np.array([meta[i]["MUSIC_FAKE"] for i in ids])
    how = np.array([meta[i]["how"] for i in ids]); kind = np.array([meta[i]["kind"] for i in ids])
    conc = (y == 1) & (kind == "mixed") & np.array([h.startswith("concurrent") for h in how])
    real = y == 0

    def cv(F):
        s = np.zeros(len(y))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(F, y):
            sc = StandardScaler().fit(F[tr])
            m = LogisticRegression(C=0.1, max_iter=2000).fit(sc.transform(F[tr]), y[tr])
            s[te] = m.predict_proba(sc.transform(F[te]))[:, 1]
        return s

    print(f"r2 음악존재 {len(y)} (가짜 {int(y.sum())}), 5겹 CV 로지스틱 — 층끼리 상대 비교만 볼 것\n")
    print(f"{'특징':16s} {'전체':>7s} {'말밑AI':>7s}")
    rows = []
    for L in range(X.shape[1]):
        s = cv(X[:, L]); e, ec = eer(s, y), eer(s[conc | real], y[conc | real])
        rows.append((f"층 {L:2d}", e, ec)); print(f"층 {L:2d}            {e:7.4f} {ec:7.4f}", flush=True)
    for name, F in [("층 평균(전체)", X.mean(1)), ("아래 1-6 평균", X[:, 1:7].mean(1)),
                    ("위 7-12 평균", X[:, 7:].mean(1)), ("전 층 이어붙임", X.reshape(len(X), -1))]:
        s = cv(F); print(f"{name:16s} {eer(s, y):7.4f} {eer(s[conc | real], y[conc | real]):7.4f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(extract() if sys.argv[1:2] == ["extract"] else evaluate())
