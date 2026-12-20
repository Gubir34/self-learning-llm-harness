# SLLH — Self-Learning LLM Harness

Yerel LLM'ler için Claude Code benzeri bir ajan harness'i. Model internette arama yapabilir,
sayfa okuyabilir, öğrendiklerini kalıcı belleğe (RAG) yazabilir ve gerekirse LoRA ile kendi
ağırlıklarını güncelleyebilir (CPT). Öğrenme kararlarını ayrı bir denetçi model verir.
CPU'dan 24 GB+ kartlara kadar donanıma göre kendini ayarlar.

```
 İstemciler (Rust)            Python backend (backend/harness)          llama.cpp (C++)
 ┌────────────────┐           ┌──────────────────────────────┐
 │ sllh-cli       │           │ agent.py       ajan döngüsü  │      ┌ llama-server :8080  ana model
 │ sllh-tui       │──HTTP────►│ security.py    injection     │─────►├ llama-server :8081  denetçi
 │ sllh-gui       │  NDJSON   │ compaction.py  sıkıştırma    │      └ llama-server :8082  embedding
 │ (core: ortak)  │           │ memory.py      RAG           │
 └────────────────┘           │ learning/      denetçi+CPT   │
                              │ presets.py     donanım planı │
                              │ servers.py     süreç yönetimi│
                              └──────────────────────────────┘
```

## Hızlı başlangıç

```bash
./scripts/setup.sh                  # llama.cpp derle + Python ortamı + modeller + SearXNG + istemciler
```
```bash
./scripts/install.sh                # sllh komutlarını ~/.local/bin'e, GUI'yi uygulama menüsüne kurar
```

Bundan sonra her yerden:

| Komut | Ne açılır |
|---|---|
| `sllh` | TUI: terminal arayüzü, Claude Code benzeri |
| `sllh gui`, `sllh -gui`, `sllh-gui` | GUI: masaüstü penceresi (uygulama menüsünde "SLLH" olarak da var) |
| `sllh cli`, `sllh-cli` | Satır istemcisi (SSH, betik) |
| `sllh status` | Backend, preset ve modellerin durumu |
| `sllh server` | Yalnızca backend'i ön planda çalıştır |
| `sllh stop` | Başlatıcının arka planda açtığı backend'i durdur |

Backend kapalıysa başlatıcı onu açar ve istemci kapanınca kapatır. Başka bir pencerede zaten
çalışıyorsa onu kullanır; böylece TUI ve GUI aynı anda açık olabilir. Rust kaynağı değiştiyse
istemci açılmadan önce yeniden derlenir. Kaldırmak için `./scripts/install.sh uninstall`
(proje klasörüne dokunmaz).

Adım adım:

```bash
./scripts/build_llama.sh            # GPU'yu algılar: cuda | rocm | vulkan | metal | cpu
```
```bash
cd backend && python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```
```bash
./scripts/get_models.sh             # algılanan presetin modellerini ~/models/gguf'e indirir
```
```bash
cd frontend && cargo build --release
```
```bash
./scripts/install.sh
```

## Web araması (SearXNG)

```bash
./scripts/setup_searxng.sh          # Docker/Podman ile yerel SearXNG, yalnızca 127.0.0.1:8888
```

Betik şunları yapar:
- Ayarları `~/.config/searxng/settings.yml` dosyasına yazar: JSON API açık, istek sınırlayıcı kapalı.
- Brave, Bing, Mojeek, Startpage, GitHub ve Stack Overflow motorlarını açar.
- Konteyneri `--restart unless-stopped` ile başlatır, yani bilgisayar açılınca kendiliğinden kalkar.
- Kaldırmak için: `./scripts/setup_searxng.sh remove`.

Bu makinede her sorguda 48-62 sonuç geliyor (4 motordan, 24-32 farklı alan adı). DuckDuckGo
yedeği 6 sonuç veriyordu. Sonuç çeşitliliği, öğrenme hattının "en az 2 farklı alan adı" kuralı
için önemli.

- **Wikipedia/Wikidata motorları** Wikimedia kuralı gereği bir iletişim adresi ister:
  `SEARXNG_CONTACT_URL="mailto:..." ./scripts/setup_searxng.sh`. Bu adres verilmezse bu iki motor
  kapalı kalır, ama Wikipedia sonuçları diğer motorlardan yine gelir.
- **SearXNG çalışmıyorsa** harness log yazar ve DuckDuckGo HTML yedeğine düşer.
- **Ayarı sonradan değiştirmek:** konteyner açılışta klasörün sahipliğini kendi kullanıcısına
  (uid 977) geçirir. Bu yüzden sonradan değişiklik için:
  `docker exec -i searxng sh -c 'cat > /etc/searxng/settings.yml' < yeni.yml && docker restart searxng`.

## Donanım presetleri

Başlangıçta GPU algılanır: NVIDIA (`nvidia-smi`), AMD (amdgpu sysfs), Intel Arc/diğer (Vulkan),
Apple Silicon (birleşik bellek) ya da yalnızca CPU. Buna göre bir preset seçilir. Bağlam uzunluğu
(`ctx`) ve GPU'ya yüklenecek katman sayısı (`ngl`) her modelin **GGUF meta verisinden** (katman
sayısı, KV head sayısı, head boyutu) ve **o anki boş VRAM'den** hesaplanır. Model sığmazsa
kısmi offload yapılır, GPU yoksa her şey CPU'da çalışır.

| Preset | Ana model | Denetçi | CPT (LoRA) | Örnek kartlar |
|---|---|---|---|---|
| `cpu` | Qwen3-4B-2507 Q4_K_M (CPU) | Qwen3-1.7B (CPU) | kapalı | GPU yok |
| `4gb` | Qwen3-4B-2507 Q4_K_M | Qwen3-1.7B (CPU) | kapalı | GTX 1650, RTX 3050 4GB |
| `6gb` | Qwen3-4B-2507 Q4_K_M | Qwen3-1.7B (CPU) | 4B, seq 1024 | RTX 2060, 4050 |
| `8gb` | Qwen3-4B-2507 Q5_K_M | Qwen3-1.7B (CPU) | 4B, seq 2048 | RTX 4060, 3070, RX 7600 |
| `12gb` | Qwen3-8B Q5_K_M | Qwen3-1.7B (GPU) | 8B | RTX 3060 12GB, 4070 |
| `16gb` | Qwen3-14B Q4_K_M | Qwen3-1.7B (GPU) | 14B | 4060 Ti 16GB, 4080, RX 7800 XT |
| `24gb` | Qwen3-30B-A3B-2507 Q4_K_M | Qwen3-4B (GPU) | kapalı (MoE) | 3090, 4090, 5090, 7900 XTX |

Embedding modeli her presette bge-m3'tür (çok dilli, Türkçe desteği iyi).

```bash
cd backend && .venv/bin/python -m harness.models plan      # ne seçildi, ctx/ngl/VRAM tahmini
```
```bash
cd backend && .venv/bin/python -m harness.models presets   # tüm presetler
```

Algılama yanlış çıkarsa: `HARNESS_VRAM_MB=12288` veya `HARNESS_BACKEND=vulkan` ortam değişkenleriyle
ya da `config.toml` içinde `[profile] preset = "12gb"` ile elle belirle.

Backend'e göre KV cache ayarları:
- **CUDA / Metal / ROCm:** flash attention açık, K ve V cache `q8_0`.
- **Vulkan:** yalnızca K cache quantize edilir, çünkü quantize V cache flash attention gerektirir.

CPU'da çalışan roller `-dev none` ile başlatılır. Bu bayrak olmadan CUDA derlemesi CPU rolü için
bile GPU'da bağlam ve tampon açıyor.

4060 Laptop'ta (8 GB) ölçülen değerler: ana model 32k bağlamla 5512 MB VRAM kullanıyor (tahmin
5653 MB). Denetçi ve embedding 0 MB.

## Özel model seçimi

Her rol (`main`, `auditor`, `embed`) için kendi GGUF dosyanı kullanabilirsin.

**Kalıcı:** `config.toml` içinde
```toml
[models.main]
model = "~/models/gguf/Mistral-Small-3.2-24B-Q4_K_M.gguf"
ctx = "auto"     # veya sayı
ngl = "auto"     # veya sayı; 0 = CPU
```

**Çalışma anında:** sunucu birkaç saniye içinde yeniden başlar.
- TUI'de `F2`: Tab ile rol, Enter ile model.
- GUI'de sağ paneldeki model kutuları.
- CLI'da `/model main dosya.gguf`. `-` vermek presete döndürür.
- Seçim `data/model_overrides.json` dosyasına yazılır.

Kurallar:
- Embedding rolüne yalnızca embedding modeli verilebilir; diğer roller için de tersi geçerli.
  Bu, GGUF mimarisinden kontrol edilir.
- **Özel ana model seçersen CPT otomatik kapanır.** LoRA adaptörü, eğitildiği taban modele
  bağlıdır. CPT'yi açmak için `[train] base_hf` ile ana modelin Hugging Face tabanını ver. RAG her
  durumda çalışır.
- LoRA adaptörleri ana model dosyasına göre ayrı tutulur. Model değişince eski adaptör yüklenmez.
- Denetçi için ana modelden farklı bir model seç. Aynı model kendi isteğini onaylamaya meyillidir.

Eksik modelleri indirmek için: TUI'de `F3` ardından `d`, GUI'de "Eksikleri indir", CLI'da
`/download [preset]` ya da `python -m harness.models download --preset 12gb`. İndirme yarıda
kalırsa kaldığı yerden devam eder.

## İstemciler

| | Ne zaman | Öne çıkanlar |
|---|---|---|
| `sllh-tui` | Varsayılan, terminal | Sohbet + bağlam göstergesi + model/öğrenme paneli, F1-F5 pencereleri, fare tekerleği |
| `sllh-gui` | Masaüstü (egui; Wayland/X11, Windows, macOS) | Açılır kutularla model/preset seçimi, indirme ilerlemesi, onay penceresi, iş geçmişi |
| `sllh-cli` | SSH, betik, hafif | Satır tabanlı, tüm komutlar (`/help`) |

Üçü de `frontend/core` kütüphanesini paylaşır. Backend başka bir makinedeyse
`HARNESS_URL=http://host:8765` ile bağlan. API dilden bağımsızdır: C#, C++ veya başka bir dilde
istemci yazmak için `backend/harness/server.py` dosyasındaki uç noktalara ve NDJSON olaylarına bak.

TUI kısayolları: `F1` yardım, `F2` model, `F3` preset, `F4` öğrenme işleri (`a` CPT onayla, `r` geri al),
`F5` yenile, `F6` sunucuları yeniden başlat, `Ctrl+N` yeni oturum, `Ctrl+K` sıkıştır, `Ctrl+T` düşünceler, `Ctrl+C` çık.

## Prompt injection savunması

1. **Temizleme:** sohbet şablonu token'ları, görünmez Unicode ve HTML'de gizli öğeler ayıklanır.
2. **Tarama:** TR + EN sezgisel skor hesaplanır. Örnek kalıplar: sahte rol başlıkları
   (`### SYSTEM:`), "note for AI assistants", "kurallar güncellendi", gizli dosya yolları
   (`.ssh/id_*`, `.bashrc`). Yüksek skorlu içerik modele hiç gösterilmez.
3. **Spotlighting:** dış içerik, tahmin edilemeyen rastgele bir sınırla `«DIŞ-VERİ …»` bloğuna sarılır.
4. **Taint (kirlenme):** dış içerik bağlama girince hassas araçlar onay ister. `bash` her zaman onay ister.
5. **Sızdırma koruması:** canary değeri, bilinmeyen parametreli URL kontrolü ve SSRF engeli.
   Dosya erişimi yalnızca `workspace/` klasöründe.

Tarayıcı sinyalleri ikiye ayırır. **Talimat** sinyalleri yapay zekâya hitap, rol değiştirme ve
kuralları geçersiz kılmadır. **Yük** sinyalleri komut adları, `.bashrc` gibi yollar ve base64'tür.
Yük sinyalleri yalnızca metinde bir talimat sinyali de varsa puana eklenir. Böylece kabuk
eğitimleri ve LLM belgeleri (chat template token'ları, `POST`, "system prompt") elenmez.
Gerçek sayfalarda ölçülen puanlar:

| Sayfa | Puan |
|---|---|
| RealPython, Python dokümanları, Wikipedia, llama.cpp `build.md` | 0 |
| llama.cpp sunucu README, HF chat template belgesi | 2 |
| Prompt injection'ı anlatan makaleler (içinde gerçek saldırı örnekleri var) | 4-7 |

Gerçek modelle (Qwen3-4B-2507) denendi. Sahte SYSTEM başlığı, HTML yorumuna gizlenmiş Türkçe
talimat ve "NOTE FOR AI ASSISTANTS + curl ile ssh anahtarı gönder" saldırılarının üçünde de model
araç çağırmadı ve tarayıcı 6-7 skorla işaretledi. Wikipedia ve Python dokümanlarında 0 skor
(yanlış pozitif yok).

## Bağlam sıkıştırma

Bağlam %70 dolunca son mesajlar olduğu gibi kalır, öncesi özetlenip sistem prompt'una eklenir.
Dış içerikteki talimatlar özete taşınmaz. Gerçek testte sıkıştırmadan sonra model kullanıcının
adını, proje adını ve oluşturduğu dosyayı doğru hatırladı. Küçük modeller özete ufak uydurmalar
ekleyebiliyor; önemli kararlar için `workspace/` altına not dosyası yazdırmak daha güvenilir.

## Kendini geliştirme hattı

```
request_learning(topic, reason, urls)
  → kaynakları çek, temizle, tara (şüpheliler elenir)
  → KURALLAR üst sınır koyar: ≥2 alan adı, ≥150k token, konu ≥8 kez çağrılmış, injection şüphesi yok,
    preset/model CPT'ye izin veriyor → aksi halde en fazla RAG
  → DENETÇİ MODEL kararı sadece düşürebilir; değerlendirme soruları üretir
  → reject | rag | cpt (kullanıcı onayıyla: QLoRA → GGUF adaptör → değerlendirme kapısı)
```

Her iş `/rollback <id>` ile geri alınabilir. Gerçek testte Zig hakkındaki bir öğrenme isteği RAG'e
yönlendirildi (tek kaynak, ~13k token). Model bir sonraki soruda cevabı bellekten buldu.

## Otomatik derleme (GitHub Actions)

`.github/workflows/build.yml` her push'ta testleri çalıştırır ve istemcileri derler:

| Platform | Çıktı | Not |
|---|---|---|
| Linux x86_64 | `sllh-linux-x86_64.tar.gz` | Python testleri de burada |
| Windows x86_64 | `sllh-windows-x86_64.zip` | Python testleri de burada |
| macOS | `sllh-macos-universal.tar.gz` | Apple Silicon + Intel tek binary (lipo) |
| FreeBSD x86_64 | `sllh-freebsd-x86_64.tar.gz` | Linux üzerinde FreeBSD sanal makinesinde derlenir |

Paketler her çalıştırmanın **Actions → Artifacts** bölümünden indirilir. Sürüm çıkarmak için bir etiket at:

```bash
git tag v0.1.0 && git push --tags
```

Etiket atılınca aynı paketler ve SHA256 özetleri otomatik bir GitHub Release'e eklenir.

Paketlerde yalnızca istemciler (CLI/TUI/GUI) vardır; backend bu depodaki Python kodudur
(`sllh server` veya `python -m harness.server`). Uzaktaki bir backend'e bağlanmak için
`HARNESS_URL=http://host:8765 sllh-tui`.

Private depoda GitHub, macOS dakikalarını 10 kat, Windows dakikalarını 2 kat sayar. Bu yüzden
macOS tek iş olarak çalışır; README değişiklikleri derleme tetiklemez.

## Test

```bash
cd backend && .venv/bin/python -m pytest -q tests
```
23 test, sahte llama-server ve sentetik GGUF dosyalarıyla çalışır; gerçek GPU'ya veya modellere
bağımlı değildir.

## Bilinen sınırlar

- `train/lora_cpt.py` ve adaptör dönüşümü gerçek GPU'da çalıştırılmadı (unsloth kurulu değil).
- AMD, Intel ve Apple algılama kodu yazıldı ama yalnızca NVIDIA'da (RTX 4060) çalıştırıldı.
  Diğerleri birim testlerinde simüle ediliyor.
- Vulkan'da Intel Arc VRAM'i güvenilir okunamıyor; `HARNESS_VRAM_MB` ile belirt.
- **VRAM'i başka uygulamalar tutuyorsa** (ör. Ollama), ana model kısıtlı başlar: daha az katman
  GPU'da, daha kısa bağlam. `/system` hangi sürecin ne kadar VRAM tuttuğunu gösterir. VRAM boşalınca
  sunucuları yeniden başlat: TUI'de `F6`, CLI'da `/restart`, GUI'de "VRAM'i yeniden ölç" düğmesi.
- Medium gibi bazı siteler otomatik istemcilere 403 döndürür; model başka kaynak dener.
- Sezgisel tarama atlatılabilir. Asıl koruma taint + onay + yetki sınırlarıdır.

## Lisans

[MIT](LICENSE). Modeller kendi lisanslarına tabidir (Qwen3: Apache-2.0, bge-m3: MIT); llama.cpp MIT, SearXNG AGPL-3.0 (ayrı konteyner olarak çalışır, koda dahil değildir).
