#!/usr/bin/env bash
# Geriye dönük uyumluluk: ./scripts/run.sh [tui|gui|cli]  ==  sllh [tui|gui|cli]
exec "$(dirname "$0")/sllh" "$@"
