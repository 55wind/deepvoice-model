import importlib.util, sys, csv, traceback
from pathlib import Path
import numpy as np, torch
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
ROOT = Path('D:/ORCA/Deepvoice_Model')
spec = importlib.util.spec_from_file_location("sub", ROOT/'submit_hybrid'/'script.py')
S = importlib.util.module_from_spec(spec); sys.modules['sub']=S; spec.loader.exec_module(S)
torch.backends.cudnn.enabled = False
dev = torch.device('cuda')
df, fi = S.load_df_arena_model(dev)
df.backbone.ssl_model.half()
ad = S.AntiDeepfakeModel(dev)
bb = df.backbone
bm = {"first_bn": bb.first_bn, "selu": bb.selu, "conformer": bb.conformer}
rows=[r for r in csv.DictReader((ROOT/'data/external/interim/pool_val.csv').open(encoding='utf-8')) if r['role'] in ('FS','RS')][:2]
for r in rows:
    a = S.load_audio(str(ROOT/'data/external/interim'/r['path']))
    segs = np.stack([S.extract_segment(a,s0) for s0 in S.get_segment_starts(a.size)[:2]])
    x = torch.from_numpy(segs).to(dev)
    for name, fn in [("df_shared", lambda: S.df_shared_feature(bb, x.half())),
                     ("antidf_ssl", lambda: ad.ssl(x).last_hidden_state.mean(dim=1))]:
        try:
            with torch.inference_mode():
                o = fn()
            print(name, "ok", o.dtype, tuple(o.shape))
        except Exception:
            print(name, "FAIL"); traceback.print_exc(limit=8)
    # 제출본 그대로의 경로도 시험
    try:
        print("submit windows:", ad.windows(a)[:2])
    except Exception:
        traceback.print_exc(limit=5)
