import json, re, sys, urllib.request, concurrent.futures as cf
MODELS = ["DF_Arena_1B_V_1","DF_Arena_500M_V_1","XLS-R-2B-AntiDeepfake","XLS-R-1B-AntiDeepfake",
          "MMS-1B-AntiDeepfake","MMS-300M-AntiDeepfake","HuBERT-XL-AntiDeepfake",
          "Wav2Vec2-Large-AntiDeepfake","Wav2Vec2-Small-AntiDeepfake","XLSR-SLS",
          "W2V2-AASIST","AASIST","Nes2Net","RawTFNet","Res2TCNGuard","WhisperMFCCMesoNet"]
def get(u):
    try:
        return urllib.request.urlopen(u, timeout=40).read().decode("utf-8", "replace")
    except Exception as e:
        return ""
def files(m):
    t = get(f"https://huggingface.co/api/models/SpeechAntiSpoofingBenchmarks/{m}")
    if not t: return m, [], None
    d = json.loads(t)
    fs = [f["rfilename"] for f in d.get("siblings", [])]
    ds = sorted(set(re.findall(r"\.eval_results/[^/]+/([^/]+)/result\.yaml", "\n".join(fs))))
    return m, ds, (d.get("cardData") or {}).get("license")
with cf.ThreadPoolExecutor(8) as ex:
    info = list(ex.map(files, MODELS))
allds = sorted({d for _, ds, _ in info for d in ds})
print("datasets:", allds)
def fetch(args):
    m, ds = args
    t = get(f"https://huggingface.co/SpeechAntiSpoofingBenchmarks/{m}/resolve/main/.eval_results/SpeechAntiSpoofingBenchmarks/{ds}/result.yaml")
    v = re.search(r"eer[^0-9\-]*([0-9.]+)", t, re.I)
    return m, ds, (float(v.group(1)) if v else None), t[:200]
jobs = [(m, d) for m, ds, _ in info for d in ds]
res = {}
with cf.ThreadPoolExecutor(16) as ex:
    for m, ds, e, raw in ex.map(fetch, jobs):
        res[(m, ds)] = e
        if e is None and raw.strip():
            print("  raw", m, ds, raw.replace("\n", " ")[:120])
hdr = f"{'model':32s} {'lic':14s} " + " ".join(f"{d[:11]:>11s}" for d in allds)
print(hdr)
for m, ds, lic in info:
    row = " ".join((f"{res.get((m,d)):>11.2f}" if isinstance(res.get((m,d)), float) else f"{'-':>11s}") for d in allds)
    print(f"{m:32s} {str(lic)[:14]:14s} {row}")
