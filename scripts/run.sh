#!/usr/bin/env bash
# Geriye dönük uyumluluk: ./scripts/run.sh [tui|gui|cli]  ==  sllh [tui|gui|cli]
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
[ -x "$ROOT/frontend/target/release/sllh" ] || (cd "$ROOT/frontend" && cargo build --release -q)
exec "$ROOT/frontend/target/release/sllh" "${@:-tui}"
