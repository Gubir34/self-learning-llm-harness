#!/usr/bin/env bash
# Backend'i (llama-server'larla birlikte) başlatır, sonra seçilen istemciyi açar.
#   ./scripts/run.sh            # TUI
#   ./scripts/run.sh gui | cli | tui
# Herhangi bir klasörden çalıştırılabilir.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CLIENT="${1:-tui}"
LOG="$ROOT/data/backend.log"
mkdir -p "$ROOT/data"

(cd "$ROOT/frontend" && cargo build --release -q -p "harness-$CLIENT")

# backend: harness paketi backend/ altında, o yüzden oradan başlat
(cd "$ROOT/backend" && exec .venv/bin/python -m harness.server) >"$LOG" 2>&1 &
BACK=$!
trap 'kill $BACK 2>/dev/null; wait $BACK 2>/dev/null || true' EXIT

# backend hemen düşerse istemciyi açıp sonsuza kadar bekletme
for _ in $(seq 20); do
  if ! kill -0 $BACK 2>/dev/null; then
    echo "backend başlatılamadı, son satırlar ($LOG):"; tail -20 "$LOG"; exit 1
  fi
  curl -sf -m 1 http://127.0.0.1:8765/health >/dev/null 2>&1 && break
  sleep 0.5
done

"$ROOT/frontend/target/release/harness-$CLIENT"
