#!/usr/bin/env bash
# SLLH komutlarını kurar: sllh, sllh-gui, sllh-tui, sllh-cli (~/.local/bin) + uygulama menüsü kısayolu.
#   ./scripts/install.sh            kur
#   ./scripts/install.sh uninstall  kaldır (proje klasörüne dokunmaz)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="$HOME/.local/bin"
APPS="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
CMDS=(sllh sllh-gui sllh-tui sllh-cli)

if [ "${1:-}" = uninstall ]; then
  for c in "${CMDS[@]}"; do [ -L "$BIN/$c" ] && rm -f "$BIN/$c"; done
  rm -f "$APPS/sllh.desktop"
  command -v update-desktop-database >/dev/null && update-desktop-database "$APPS" 2>/dev/null || true
  echo "kaldırıldı (proje klasörü yerinde: $ROOT)"; exit 0
fi

mkdir -p "$BIN" "$APPS"
chmod +x "$ROOT/scripts/sllh"
for c in "${CMDS[@]}"; do
  if [ -e "$BIN/$c" ] && [ ! -L "$BIN/$c" ]; then echo "atlandı: $BIN/$c başka bir dosya"; continue; fi
  ln -sf "$ROOT/scripts/sllh" "$BIN/$c"
done

# İstemcileri şimdi derle ki ilk açılış hızlı olsun
(cd "$ROOT/frontend" && cargo build --release -q -p sllh-tui -p sllh-gui -p sllh-cli)

cat > "$APPS/sllh.desktop" <<DESK
[Desktop Entry]
Type=Application
Name=SLLH
GenericName=Self-Learning LLM Harness
Comment=Yerel LLM ajanı: web'den öğrenir, RAG/LoRA ile kendini geliştirir
Exec=$BIN/sllh-gui
Icon=applications-science
Terminal=false
Categories=Development;Utility;
Keywords=llm;ai;agent;llama;
DESK
command -v update-desktop-database >/dev/null && update-desktop-database "$APPS" 2>/dev/null || true

echo "Kuruldu:"
for c in "${CMDS[@]}"; do echo "  $c -> $(readlink "$BIN/$c")"; done
echo "  uygulama menüsü: SLLH"
case ":$PATH:" in *":$BIN:"*) ;; *) echo "Not: $BIN PATH'te değil; kabuk ayarına ekle: export PATH=\"$BIN:\$PATH\"";; esac
