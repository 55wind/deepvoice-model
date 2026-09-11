"""AntiDeepfake 체크포인트(fairseq 키)를 HuggingFace Wav2Vec2Model 로 옮긴다.

왜
  `SpeechAntiSpoofingBenchmarks/MMS-300M-AntiDeepfake` 는 config 는 HF 형식인데
  가중치 키는 fairseq 형식(`m_ssl.model.encoder.layers.N.fc1`)이다. 그대로는
  transformers 로 못 읽는다. fairseq 를 설치하는 것은 평가 서버(오프라인,
  10분 설치 예산)에서 불가능하다.

  키만 바꿔 끼우면 transformers 4.57.6(평가 서버 기본 설치)로 그냥 돌아간다.

왜 이 모델인가 — 제3자 실측
  SpeechAntiSpoofingBenchmarks 공개 결과 (EER%)

      데이터셋      DF_Arena_1B(현행)   MMS-300M-AD   MMS-1B-AD
      DeepVoice           8.29            4.62          3.84
      ODSS                4.19            0.57          0.60
      XMAD                1.86            0.92          0.49
      InTheWild           0.86            4.83          3.30

  이 대회가 **딥보이스** 탐지인데 DeepVoice 벤치마크에서 2배 가까이 앞선다.
  우리 로컬 검증(12번 틀렸다)이 아니라 제3자 실측이라는 점이 중요하다.

    python scripts/convert_antideepfake.py --repo SpeechAntiSpoofingBenchmarks/MMS-300M-AntiDeepfake \
        --out models/antideepfake_mms300m
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

DROP_PREFIX = ("m_ssl.model.quantizer.", "m_ssl.model.project_q.",
               "m_ssl.model.final_proj.")


def convert_key(k: str) -> str | None:
    """fairseq 키 하나를 HF Wav2Vec2Model 키로. 버릴 것은 None."""
    if k.startswith(DROP_PREFIX):
        return None                      # 사전학습 전용(대조학습) 파라미터
    if not k.startswith("m_ssl.model."):
        return None                      # proj_fc(헤드)는 따로 다룬다
    k = k[len("m_ssl.model."):]

    if k == "mask_emb":
        return "masked_spec_embed"
    if k.startswith("post_extract_proj."):
        return "feature_projection.projection." + k.split(".", 1)[1]
    if re.fullmatch(r"layer_norm\.(weight|bias)", k):
        return "feature_projection.layer_norm." + k.split(".")[-1]

    m = re.fullmatch(r"feature_extractor\.conv_layers\.(\d+)\.0\.(weight|bias)", k)
    if m:
        return f"feature_extractor.conv_layers.{m[1]}.conv.{m[2]}"
    m = re.fullmatch(r"feature_extractor\.conv_layers\.(\d+)\.2\.1\.(weight|bias)", k)
    if m:
        return f"feature_extractor.conv_layers.{m[1]}.layer_norm.{m[2]}"

    m = re.fullmatch(r"encoder\.pos_conv\.0\.(bias|weight_g|weight_v)", k)
    if m:
        # torch 2.1+ 는 weight_norm 을 parametrizations 로 저장한다.
        return {"bias": "encoder.pos_conv_embed.conv.bias",
                "weight_g": "encoder.pos_conv_embed.conv.parametrizations.weight.original0",
                "weight_v": "encoder.pos_conv_embed.conv.parametrizations.weight.original1"}[m[1]]

    m = re.fullmatch(r"encoder\.layers\.(\d+)\.self_attn\.(q|k|v|out)_proj\.(weight|bias)", k)
    if m:
        return f"encoder.layers.{m[1]}.attention.{m[2]}_proj.{m[3]}"
    m = re.fullmatch(r"encoder\.layers\.(\d+)\.self_attn_layer_norm\.(weight|bias)", k)
    if m:
        return f"encoder.layers.{m[1]}.layer_norm.{m[2]}"
    m = re.fullmatch(r"encoder\.layers\.(\d+)\.fc1\.(weight|bias)", k)
    if m:
        return f"encoder.layers.{m[1]}.feed_forward.intermediate_dense.{m[2]}"
    m = re.fullmatch(r"encoder\.layers\.(\d+)\.fc2\.(weight|bias)", k)
    if m:
        return f"encoder.layers.{m[1]}.feed_forward.output_dense.{m[2]}"
    m = re.fullmatch(r"encoder\.layers\.(\d+)\.final_layer_norm\.(weight|bias)", k)
    if m:
        return f"encoder.layers.{m[1]}.final_layer_norm.{m[2]}"
    if re.fullmatch(r"encoder\.layer_norm\.(weight|bias)", k):
        return "encoder.layer_norm." + k.split(".")[-1]
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import torch
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file
    from transformers import Wav2Vec2Config, Wav2Vec2Model

    src = Path(snapshot_download(a.repo,
                                 allow_patterns=["config.json", "model.safetensors"]))
    sd = load_file(str(src / "model.safetensors"))
    cfg = Wav2Vec2Config.from_pretrained(str(src))
    model = Wav2Vec2Model(cfg)
    want = set(model.state_dict())

    new, dropped, unmapped = {}, [], []
    for k, v in sd.items():
        if k.startswith("proj_fc."):
            continue
        nk = convert_key(k)
        if nk is None:
            dropped.append(k)
        elif nk not in want:
            unmapped.append((k, nk))
        else:
            new[nk] = v

    missing = sorted(want - set(new))
    print(f"체크포인트 {len(sd)}개 → 옮김 {len(new)}개 / 버림 {len(dropped)}개")
    if unmapped:
        print("모델에 없는 대상 키:", unmapped[:8])
    if missing:
        print("채워지지 않은 모델 키:", missing[:12])
    bad = [k for k in new if new[k].shape != model.state_dict()[k].shape]
    if bad:
        print("모양 불일치:", [(k, tuple(new[k].shape),
                                tuple(model.state_dict()[k].shape)) for k in bad[:6]])
        return 1
    if unmapped or missing:
        return 1

    model.load_state_dict(new, strict=True)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out), safe_serialization=True)
    torch.save({"weight": sd["proj_fc.weight"], "bias": sd["proj_fc.bias"],
                "repo": a.repo, "hidden": int(cfg.hidden_size)},
               str(out / "head.pt"))
    for f in ("config.json",):
        if (src / f).is_file():
            shutil.copy2(src / f, out / f"source_{f}")
    print(f"저장 완료 → {out}  (SSL + head.pt, 헤드 {tuple(sd['proj_fc.weight'].shape)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
