#!/usr/bin/env bash
# Aktif presetin (veya verilen presetin) eksik modellerini indirir. Devam ettirilebilir.
#   ./scripts/get_models.sh            # algılanan donanıma göre
#   ./scripts/get_models.sh 12gb
set -euo pipefail
cd "$(dirname "$0")/../backend"
.venv/bin/python -m harness.models plan
if [ -n "${1:-}" ]; then .venv/bin/python -m harness.models download --preset "$1"
else .venv/bin/python -m harness.models download; fi
