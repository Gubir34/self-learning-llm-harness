#!/bin/sh
# SLLH yükleyici (Linux / macOS). Kendi içinde paketi taşır, internet gerekmez.
#   sh sllh-<sürüm>-<platform>.sh                 kur  (~/.local/share/sllh/app + ~/.local/bin)
#   sh sllh-<sürüm>-<platform>.sh --prefix DIR    başka klasöre kur
#   sh sllh-<sürüm>-<platform>.sh --uninstall     kaldır (indirilen modeller ve verilere dokunmaz)
set -eu
PREFIX="${SLLH_PREFIX:-$HOME/.local/share/sllh/app}"
BIN="$HOME/.local/bin"
MODE=install
while [ $# -gt 0 ]; do
  case "$1" in
    --prefix) PREFIX="$2"; shift 2 ;;
    --uninstall) MODE=uninstall; shift ;;
    -h|--help) sed -n '2,6p' "$0"; exit 0 ;;
    *) echo "bilinmeyen argüman: $1"; exit 2 ;;
  esac
done
CMDS="sllh sllh-tui sllh-gui sllh-cli"
APPS="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
ICON="${XDG_DATA_HOME:-$HOME/.local/share}/icons/hicolor/256x256/apps/sllh.png"

if [ "$MODE" = uninstall ]; then
  for c in $CMDS; do [ -L "$BIN/$c" ] && rm -f "$BIN/$c"; done
  rm -rf "$PREFIX"
  rm -f "$APPS/sllh.desktop" "$ICON"
  echo "SLLH kaldırıldı. Veriler ve modeller yerinde (~/.local/share/sllh, ~/models/gguf)."
  exit 0
fi

echo "SLLH kuruluyor -> $PREFIX"
LINE=$(awk '/^__SLLH_PAYLOAD__$/ { print NR + 1; exit 0 }' "$0")
rm -rf "$PREFIX.new"
mkdir -p "$PREFIX.new"
tail -n +"$LINE" "$0" | tar -xzf - -C "$PREFIX.new" --strip-components=1
rm -rf "$PREFIX"
mv "$PREFIX.new" "$PREFIX"

mkdir -p "$BIN"
for c in $CMDS; do ln -sf "$PREFIX/$c" "$BIN/$c"; done

if [ "$(uname)" = Linux ]; then
  mkdir -p "$APPS" "$(dirname "$ICON")"
  cp "$PREFIX/sllh.png" "$ICON" 2>/dev/null || true
  cat > "$APPS/sllh.desktop" <<DESK
[Desktop Entry]
Type=Application
Name=SLLH
GenericName=Self-Learning LLM Harness
Comment=Yerel LLM ajanı: web'den öğrenir, RAG/LoRA ile kendini geliştirir
Exec=$PREFIX/sllh-gui
Icon=sllh
Terminal=false
Categories=Development;Utility;
DESK
  command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database "$APPS" 2>/dev/null || true
fi

echo "Kuruldu. Terminalde: sllh   (GUI: sllh gui)"
case ":$PATH:" in
  *":$BIN:"*) ;;
  *) echo "Not: $BIN PATH'te değil. Kabuk ayarına ekle: export PATH=\"$BIN:\$PATH\"" ;;
esac
echo "İlk açılışta llama.cpp ve modeller indirilir (~4-5 GB, donanıma göre)."
exit 0
__SLLH_PAYLOAD__
