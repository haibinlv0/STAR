#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PACKAGE_ROOT=$(cd "${SCRIPT_DIR}/.." && pwd)

python3 -m pip install --upgrade pip setuptools wheel
python3 -m pip install -r "${PACKAGE_ROOT}/requirements-runtime.txt"
python3 -m pip install --no-build-isolation flash-attn==2.8.3
python3 -m pip install --no-deps -e "${PACKAGE_ROOT}"

python3 - <<'PY'
import torch
import transformers
import vllm

print("torch", torch.__version__, "cuda", torch.cuda.is_available())
print("transformers", transformers.__version__)
print("vllm", vllm.__version__)
PY
