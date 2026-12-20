#!/usr/bin/env bash
# LoRA/CPT eğitimi için ayrı venv (torch + unsloth büyük, ana backend'i şişirmesin).
set -euo pipefail
cd "$(dirname "$0")/../backend"
python3 -m venv .venv-train
.venv-train/bin/pip install -U pip
.venv-train/bin/pip install -r requirements-train.txt
.venv-train/bin/python -c "import torch;print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
