import sys, os, json, torch
sys.path.insert(0, os.path.abspath("submit_hybrid/model/sonics_pkg"))
D = os.path.abspath("submit_hybrid/model/sonics")
from sonics.models.hf_model import HFAudioClassifier
m = HFAudioClassifier.from_pretrained(D, strict=False)
sd = torch.load(os.path.join(D, "pytorch_model.bin"), map_location="cpu")
mk = set(m.state_dict()); ck = set(sd)
print("모델 키", len(mk), "체크포인트 키", len(ck))
print("체크포인트에만:", sorted(ck - mk)[:10])
print("모델에만:", sorted(mk - ck)[:10])
bad = [k for k in (mk & ck) if m.state_dict()[k].shape != sd[k].shape]
print("모양 불일치:", bad[:10])
import numpy as np
x = torch.zeros(1, 16000*10); x[0, ::37] = 0.3
with torch.inference_mode():
    print("출력", torch.sigmoid(m(x)).item())
