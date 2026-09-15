"""**측정 전용** 전화채널 시험 세트. 학습에는 쓰지 않는다.

왜 (2026-09-14)
  대회 개요: "일부 샘플에는 **전화채널** 오디오가 포함", "다양한 생성기술과
  **실제 통신환경에서 발생하는 음성 변형**에 대응". 보이스피싱 대회다.

  우리 한국어 음성 헤드(model/voice_pool.pt)의 학습 구성:
      가짜  MLAAD ko 8종            전부 스튜디오 음질
      진짜  AI Hub 상담음성          **전화채널**
            Zeroth · KsponSpeech      스튜디오
  **전화채널 가짜를 한 번도 본 적이 없다.** 전화채널이면 진짜라는 지름길이 남아
  있을 수 있다(HANDOFF 13.8 에서 대역 지름길을 한 번 잡았다).

  KK안이 LB 로 넘어간 방식 — 문서로 명시된 평가셋 성질을 로컬에서 흉내 낸다 — 을
  이 성질에도 쓴다.

전화채널 흉내 (ffmpeg 가 없어 scipy 로)
  300~3400 Hz 4차 버터워스 대역통과 -> 8 kHz 리샘플 -> G.711 μ-law 8bit 양자화
  -> 16 kHz 복원. 입력 RMS 는 보존한다.

세트 (검증 쪽 파일만)
  가짜   MLAAD ko 안 본 TTS 4종        clean / tel 두 벌
  진짜   Zeroth · KsponSpeech          clean / tel 두 벌
  진짜   AI Hub 상담음성                원래 전화채널이라 그대로(두 벌 모두)

    python scripts/make_tel_testset.py --n 160
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
INTERIM = ROOT / "data" / "external" / "interim"
OUT = INTERIM / "teltest"
SR = 16000


def telephone(x: np.ndarray) -> np.ndarray:
    from scipy.signal import butter, sosfiltfilt, resample_poly
    r0 = float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) + 1e-9
    sos = butter(4, [300, 3400], btype="bandpass", fs=SR, output="sos")
    y = sosfiltfilt(sos, x)
    y = resample_poly(y, 1, 2)                                  # 16k -> 8k
    peak = np.max(np.abs(y)) + 1e-9
    y = y / peak
    mu = 255.0
    c = np.sign(y) * np.log1p(mu * np.abs(y)) / np.log1p(mu)    # μ-law 압축
    c = np.round((c + 1) / 2 * 255) / 255 * 2 - 1               # 8bit
    y = np.sign(c) * (np.expm1(np.abs(c) * np.log1p(mu)) / mu)  # 신장
    y = resample_poly(y * peak, 2, 1)                            # 8k -> 16k
    y = y[: x.size] if y.size >= x.size else np.pad(y, (0, x.size - y.size))
    r1 = float(np.sqrt(np.mean(np.square(y, dtype=np.float64)))) + 1e-9
    return (y * (r0 / r1)).astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=160, help="묶음당 개수")
    ap.add_argument("--seed", type=int, default=915)
    a = ap.parse_args()

    import librosa
    import soundfile as sf
    rng = np.random.default_rng(a.seed)
    rows = list(csv.DictReader((INTERIM / "pool_val.csv").open(encoding="utf-8")))

    def take(pred, n):
        g = [r for r in rows if pred(r)]
        return [g[i] for i in rng.permutation(len(g))[:n]]

    groups = [
        ("fake_tts", take(lambda r: r["dataset"].startswith("mlaad-ko-"), a.n), 1, True),
        ("real_studio", take(lambda r: r["dataset"] in ("zeroth-korean", "aihub-korean-speech"), a.n), 0, True),
        ("real_phone", take(lambda r: r["dataset"] == "aihub-counsel-voice", a.n // 2), 0, False),
    ]
    (OUT / "clean").mkdir(parents=True, exist_ok=True)
    (OUT / "tel").mkdir(parents=True, exist_ok=True)
    meta = []
    for name, picks, label, apply in groups:
        for j, r in enumerate(picks):
            x, sr = sf.read(str(INTERIM / r["path"]), dtype="float32", always_2d=False)
            x = np.asarray(x)
            if x.ndim > 1:
                x = x.mean(axis=1)
            if sr != SR:
                x = librosa.resample(x, orig_sr=sr, target_sr=SR)
            fid = f"{name}_{j:03d}"
            sf.write(str(OUT / "clean" / f"{fid}.flac"), x, SR, format="FLAC")
            sf.write(str(OUT / "tel" / f"{fid}.flac"), telephone(x) if apply else x, SR, format="FLAC")
            meta.append({"id": fid, "group": name, "VOICE_FAKE": label,
                         "dataset": r["dataset"], "src": r["path"]})
        print(f"  {name}: {len(picks)}")
    (OUT / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"완료 {len(meta)}개 x 2벌 → {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
