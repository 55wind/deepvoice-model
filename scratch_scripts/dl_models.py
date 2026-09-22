"""새 후보 모델을 내려받는다. GPU 를 쓰지 않는다 (네트워크만)."""
import os, sys, time
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
from huggingface_hub import snapshot_download
TARGETS = [
    ("awsaf49/sonics-spectttra-alpha-120s", None),
    ("awsaf49/sonics-spectttra-gamma-120s", None),
    ("Gustking/wav2vec2-large-xlsr-deepfake-audio-classification", None),
    ("MelodyMachine/Deepfake-audio-detection-V2", None),
]
for repo, allow in TARGETS:
    t = time.time()
    try:
        p = snapshot_download(repo, allow_patterns=allow,
                              ignore_patterns=["*.msgpack", "*.h5", "runs/*", "*.ipynb",
                                               "logs/*", "training_args.bin"])
        print(f"OK  {repo}  {time.time()-t:.0f}s  -> {p}", flush=True)
    except Exception as e:
        print(f"FAIL {repo}: {type(e).__name__}: {e}", flush=True)
