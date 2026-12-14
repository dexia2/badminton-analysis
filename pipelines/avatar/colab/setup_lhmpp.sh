#!/bin/bash
# LHM++ (aigc3d/LHM-plusplus) environment on a Colab L4 VM.
# Follows the repo's INSTALL.md (Python 3.10, torch 2.3.0 + cu121, xformers 0.0.26.post1),
# in a uv-managed Python 3.10 venv so Colab's own Python is left alone.
# Weights: official ModelScope repos only (Damo_XR_Lab/*). Weights are CC BY-NC 4.0
# (LICENSE_WEIGHT) -- personal, non-commercial use; never redistribute them or the avatars.
set -ex
cd /content
[ -d LHM-plusplus ] || git clone --depth 1 https://github.com/aigc3d/LHM-plusplus.git
cd LHM-plusplus
git log -1 --format='LHMPP commit %H %cd'

unset UV_SYSTEM_PYTHON
command -v uv || pip install -q uv
[ -x /content/lvenv/bin/python ] || uv venv --managed-python -p 3.10 /content/lvenv
PY=/content/lvenv/bin/python
PIP="uv pip install --python $PY"
export TORCH_CUDA_ARCH_LIST="8.9"   # L4 (Ada); keeps the CUDA builds short
export MAX_JOBS=8

# The Colab image (Dec 2026: Ubuntu 24.04) ships nvcc 13.0, and torch.utils.cpp_extension refuses
# to build against a different CUDA *major* than torch's (cu121).  The ubuntu2404 NVIDIA repo has
# no 12.1, so use 12.5: the oldest 12.x there, and new enough for the image's gcc 13.
if [ ! -x /usr/local/cuda-12.5/bin/nvcc ]; then
  apt-get update -qq
  DEBIAN_FRONTEND=noninteractive apt-get install -y -qq cuda-toolkit-12-5 > /dev/null
fi
export CUDA_HOME=/usr/local/cuda-12.5
export PATH=$CUDA_HOME/bin:$PATH
nvcc --version | tail -1
# torch 2.3 headers fail under nvcc with the image's gcc 13
# ("boxing.h:42: expected primary-expression before '>'"): build with gcc 11.
command -v g++-11 || DEBIAN_FRONTEND=noninteractive apt-get install -y -qq gcc-11 g++-11 > /dev/null
export CC=gcc-11 CXX=g++-11 NVCC_PREPEND_FLAGS="-ccbin /usr/bin/g++-11"

$PIP pip "setuptools==74.0.0" wheel ninja packaging
$PIP torch==2.3.0 torchvision==0.18.0 torchaudio==2.3.0 --index-url https://download.pytorch.org/whl/cu121
$PIP xformers==0.0.26.post1 --index-url https://download.pytorch.org/whl/cu121
# requirements.txt pins torch/xformers again (same versions); chumpy needs no build isolation
$PIP --index-strategy unsafe-best-match --no-build-isolation-package chumpy \
     --extra-index-url https://download.pytorch.org/whl/cu121 -r requirements.txt
$PIP "rembg[cpu]==2.0.63"

# CUDA extensions (built against torch cu121 with the VM's nvcc)
$PY -c 'import torch, pointops_cuda' 2>/dev/null || (cd lib/pointops && $PY setup.py install)
$PIP spconv-cu121
$PIP torch_scatter -f https://data.pyg.org/whl/torch-2.3.0+cu121.html
# the pytorch3d wheel index has no deps, so install them first and the wheel with --no-deps
$PIP fvcore iopath
$PIP --no-index --no-deps --no-cache pytorch3d -f https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py310_cu121_pyt230/download.html
$PY -c 'import diff_gaussian_rasterization' 2>/dev/null || $PIP --no-build-isolation git+https://github.com/ashawkey/diff-gaussian-rasterization/
$PY -c 'import simple_knn' 2>/dev/null || $PIP --no-build-isolation git+https://github.com/camenduru/simple-knn/
# requirements.txt already pulled the PyPI gsplat (JIT-compiles at first use, needs ninja on PATH);
# replace it with the prebuilt CUDA wheel
$PIP --reinstall-package gsplat "gsplat==1.4.0+pt23cu121" --index-url https://docs.gsplat.studio/whl/pt23cu121
# Optional: flash-attn for the Sonata point encoder (falls back to plain attention without it)
$PIP --no-build-isolation flash-attn==2.5.8 || echo "flash-attn not installed (fallback attention)"

$PY - <<'EOF'
import torch, xformers, pytorch3d, gsplat, spconv, torch_scatter
from gsplat.cuda._backend import _C  # prebuilt kernels, no JIT
print("torch", torch.__version__, "cuda", torch.version.cuda, torch.cuda.get_device_name(0))
import diff_gaussian_rasterization, simple_knn, pointops_cuda
try:
    import flash_attn; print("flash_attn", flash_attn.__version__)
except Exception as e:
    print("flash_attn missing:", e)
EOF
echo SETUP_DONE
