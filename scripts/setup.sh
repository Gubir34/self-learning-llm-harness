#!/usr/bin/env bash
# Tek seferde kurulum: llama.cpp + Python ortamı + modeller + istemciler.
set -euo pipefail
cd "$(dirname "$0")/.."
./scripts/build_llama.sh "${BACKEND:-auto}"
python3 -m venv backend/.venv
backend/.venv/bin/pip install -q -r backend/requirements.txt
./scripts/get_models.sh
./scripts/setup_searxng.sh || echo "SearXNG kurulamadı; DuckDuckGo yedeği kullanılacak"
(cd frontend && cargo build --release)
./scripts/install.sh
echo "Hazır. Başlat: sllh   (GUI için: sllh gui)"
