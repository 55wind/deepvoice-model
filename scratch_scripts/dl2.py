import os, time
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
from huggingface_hub import snapshot_download
for repo in ["SpeechAntiSpoofingBenchmarks/MMS-300M-AntiDeepfake",
             "Gustking/wav2vec2-large-xlsr-deepfake-audio-classification"]:
    t = time.time()
    try:
        p = snapshot_download(repo,
                allow_patterns=["config.json", "*.safetensors", "preprocessor_config.json"])
        print(f"OK {repo} {time.time()-t:.0f}s -> {p}", flush=True)
    except Exception as e:
        print(f"FAIL {repo}: {type(e).__name__}: {e}", flush=True)
