#!/bin/bash
# Fetch LHM++ weights from the official repos only, runs beside setup_lhmpp.sh.
#   LHMPP-Prior             7.1 GB  HF 3DAIGC/LHMPP-Prior (same 59 files as ModelScope Damo_XR_Lab/LHMPP-Prior)
#   LHMPP-Assets            0.3 GB  HF 3DAIGC/LHMPP-Assets (motion_video.tar: official SMPL-X JSON samples)
#   LHMPP-700M-PixelShuffle 4.9 GB  ModelScope Damo_XR_Lab only (HF repo not public as of 2026-12-15)
# snapshot_download from ModelScope ran at ~0.5 MB/s per file on Colab (Dec 2026), so the
# single 4.9 GB safetensors is fetched with parallel HTTP range requests and checked
# against the SHA-256 that the ModelScope file API reports.
# Weights: CC BY-NC 4.0 (LICENSE_WEIGHT). Keep them on the VM / in work/, never redistribute.
set -ex
cd /content
python3 -m pip install -q "huggingface_hub>=0.24" requests
ROOT=/content/LHM-plusplus/pretrained_models
mkdir -p $ROOT/Damo_XR_Lab/LHMPP-700M-PixelShuffle /content/lhmpp_assets
export HF_HUB_ENABLE_HF_TRANSFER=0

python3 - <<'EOF' &
from huggingface_hub import snapshot_download
print(snapshot_download("3DAIGC/LHMPP-Prior", local_dir="/content/LHM-plusplus/pretrained_models", max_workers=8))
print(snapshot_download("3DAIGC/LHMPP-Assets", local_dir="/content/lhmpp_assets"))
print("HF_DONE", flush=True)
EOF

python3 - <<'EOF'
import hashlib, os, requests, concurrent.futures as cf
repo = "Damo_XR_Lab/LHMPP-700M-PixelShuffle"
dst = "/content/LHM-plusplus/pretrained_models/" + repo
api = f"https://modelscope.cn/api/v1/models/{repo}/repo"
files = [f for f in requests.get(f"{api}/files?Recursive=true", timeout=60).json()["Data"]["Files"] if f["Type"] == "blob"]
for f in files:
    url = f"{api}?Revision=master&FilePath={f['Path']}"
    out = os.path.join(dst, f["Path"])
    size, n = f["Size"], 24
    if size < 64 << 20:
        open(out, "wb").write(requests.get(url, timeout=300).content)
    else:
        step = -(-size // n)
        def part(i):
            a, b = i * step, min(size, (i + 1) * step) - 1
            p = f"{out}.part{i:02d}"
            if os.path.exists(p) and os.path.getsize(p) == b - a + 1:
                return
            tmp = p + ".tmp"  # streamed; a broken connection resumes from the bytes already on disk
            for _ in range(60):
                have = os.path.getsize(tmp) if os.path.exists(tmp) else 0
                if have == b - a + 1:
                    os.rename(tmp, p); return
                try:
                    with requests.get(url, headers={"Range": f"bytes={a + have}-{b}"}, stream=True, timeout=120) as r:
                        if r.status_code != 206:
                            raise RuntimeError(f"HTTP {r.status_code}")
                        with open(tmp, "ab") as fh:
                            for chunk in r.iter_content(1 << 20):
                                fh.write(chunk)
                except Exception as e:
                    print("retry", i, have, e, flush=True)
            if os.path.exists(tmp) and os.path.getsize(tmp) == b - a + 1:  # the last attempt finished it
                os.rename(tmp, p); return
            raise RuntimeError(f"part {i} failed")
        with cf.ThreadPoolExecutor(n) as ex:
            list(ex.map(part, range(n)))
        with open(out, "wb") as w:
            for i in range(n):
                p = f"{out}.part{i:02d}"; w.write(open(p, "rb").read()); os.remove(p)
    if f.get("Sha256"):
        h = hashlib.sha256(open(out, "rb").read()).hexdigest()
        assert h == f["Sha256"], (f["Path"], h, f["Sha256"])
    print("ok", f["Path"], os.path.getsize(out), flush=True)
print("MS_DONE", flush=True)
EOF
wait
cd /content/LHM-plusplus && [ -d motion_video ] || tar -xf /content/lhmpp_assets/motion_video.tar -C /content/LHM-plusplus
ls /content/LHM-plusplus/pretrained_models /content/LHM-plusplus/motion_video | head -40
echo WEIGHTS_DONE
