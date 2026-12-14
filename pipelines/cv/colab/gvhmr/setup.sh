#!/bin/bash
# GVHMR env on Colab VM (per Dachengquan ツール/動画3D/README.md, 2026-12-13)
set -ex
cd /content
[ -d GVHMR ] || git clone --recursive https://github.com/zju3dv/GVHMR
cd GVHMR
unset UV_SYSTEM_PYTHON
command -v uv || pip install -q uv
uv venv --managed-python -p 3.10 /content/venv
PY=/content/venv/bin/python
uv pip install --python $PY pip "setuptools<70" wheel numpy==1.23.5 cython
uv pip install --python $PY --index-strategy unsafe-best-match --no-build-isolation-package chumpy --no-build-isolation-package cython_bbox --no-build-isolation-package lapx -r requirements.txt
uv pip install --python $PY -e .
mkdir -p inputs/checkpoints/body_models/smpl inputs/checkpoints/body_models/smplx
echo SETUP_DONE
