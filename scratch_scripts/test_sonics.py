import os, sys, json, numpy as np, torch
sys.path.insert(0, os.path.abspath("vendor/sonics_src"))
import soundfile as sf, librosa
from sonics.models.hf_model import HFAudioClassifier

dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cudnn.enabled = False
m = HFAudioClassifier.from_pretrained("awsaf49/sonics-spectttra-alpha-120s")
m = m.to(dev).eval()
n = sum(p.numel() for p in m.parameters())
print(f"로드 성공  {n/1e6:.1f}M 파라미터  device={dev}")
print("num_classes:", m.num_classes, "input_shape:", m.input_shape)
x = torch.randn(1, 16000 * 30).to(dev)
with torch.inference_mode():
    o = m(x)
print("출력", o.shape, o.flatten()[:4].tolist(), "→ sigmoid", torch.sigmoid(o).flatten()[:4].tolist())
