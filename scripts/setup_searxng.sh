#!/usr/bin/env bash
# SLLH için yerel SearXNG arama motorunu Docker/Podman ile kurar (yalnızca 127.0.0.1:8888, JSON API açık).
#   ./scripts/setup_searxng.sh
#   SEARXNG_CONTACT_URL="mailto:sen@ornek.com" ./scripts/setup_searxng.sh   # Wikipedia/Wikidata motorlarını açar
#   ./scripts/setup_searxng.sh remove                                       # konteyneri kaldır
set -euo pipefail
NAME=searxng
PORT="${SEARXNG_PORT:-8888}"
CONF="${SEARXNG_CONF:-$HOME/.config/searxng}"
RT=$(command -v docker || command -v podman || true)
[ -n "$RT" ] || { echo "docker veya podman gerekli"; exit 1; }

if [ "${1:-}" = remove ]; then
  $RT rm -f $NAME && echo "kaldırıldı (ayarlar duruyor: $CONF)"; exit 0
fi

mkdir -p "$CONF"
if [ ! -f "$CONF/settings.yml" ]; then
  cat > "$CONF/settings.yml" <<YML
use_default_settings: true
general:
  instance_name: "sllh-search"
  contact_url: ${SEARXNG_CONTACT_URL:-false}
server:
  secret_key: "$(openssl rand -hex 32)"
  limiter: false          # yalnızca bu makineden erişiliyor
  image_proxy: false
  public_instance: false
search:
  safe_search: 0
  autocomplete: ""
  formats: [html, json]   # harness JSON kullanır
outgoing:
  request_timeout: 4.0
  max_request_timeout: 8.0
engines:
  - {name: brave, disabled: false}
  - {name: bing, disabled: false}
  - {name: mojeek, disabled: false}
  - {name: startpage, disabled: false}
  - {name: github, disabled: false}
  - {name: stackoverflow, disabled: false}
  - {name: ahmia, inactive: true}
  - {name: torch, inactive: true}
YML
  echo "ayarlar yazıldı: $CONF/settings.yml"
else
  echo "mevcut ayarlar kullanılıyor: $CONF/settings.yml"
fi

$RT rm -f $NAME >/dev/null 2>&1 || true
$RT run -d --name $NAME --restart unless-stopped -p 127.0.0.1:$PORT:8080 \
  -v "$CONF:/etc/searxng:rw" -e SEARXNG_BASE_URL="http://127.0.0.1:$PORT/" \
  docker.io/searxng/searxng:latest >/dev/null

printf "başlatılıyor"
for _ in $(seq 60); do
  curl -sf -m 3 "http://127.0.0.1:$PORT/healthz" >/dev/null && break
  printf .; sleep 2
done
echo
N=$(curl -s -m 20 -G "http://127.0.0.1:$PORT/search" --data-urlencode q=test -d format=json \
    | python3 -c "import json,sys; print(len(json.load(sys.stdin)['results']))" 2>/dev/null || echo 0)
if [ "$N" -gt 0 ]; then
  echo "Tamam: SearXNG http://127.0.0.1:$PORT ($N sonuç). config.toml [web].searxng_url bunu göstermeli."
else
  echo "Uyarı: JSON sonucu alınamadı. Kontrol: $RT logs $NAME"; exit 1
fi
