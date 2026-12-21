//! SLLH satır istemcisi (en hafif seçenek; SSH üzerinden de rahat çalışır).
use sllh_core::{ctx_ratio, ensure_backend, file_name, setup_line, short, BackendProc, Client, Event};
use serde_json::Value;
use std::io::{self, Write};
use std::time::Duration;

const DIM: &str = "\x1b[2m";
const CYAN: &str = "\x1b[36m";
const YEL: &str = "\x1b[33m";
const RED: &str = "\x1b[31m";
const GRN: &str = "\x1b[32m";
const MAG: &str = "\x1b[35m";
const RST: &str = "\x1b[0m";

const HELP: &str = "komutlar:
  /new                     yeni oturum
  /status                  bağlam doluluğu ve güvenlik durumu
  /compact                 bağlamı şimdi sıkıştır
  /jobs                    öğrenme işleri
  /approve <id>            CPT (LoRA eğitimi) işini onayla
  /rollback <id>           bir öğrenme işini geri al
  /system                  GPU, preset, modeller, VRAM planı
  /models                  diskteki GGUF modelleri
  /model <rol> <dosya|->   rol (main|auditor|embed) için model seç; '-' presete döndür
  /presets                 presetleri listele
  /preset <ad|auto>        preset değiştir (sunucular yeniden başlar)
  /download [preset]       eksik modelleri indir
  /restart                 VRAM'i yeniden ölç, sunucuları yeniden başlat
  /think                   model düşüncelerini göster/gizle
  /quit                    çık";

fn read_line() -> String {
    let mut s = String::new();
    io::stdin().read_line(&mut s).ok();
    s.trim().to_string()
}

fn flush() {
    io::stdout().flush().ok();
}

fn chat(c: &Client, sid: &str, msg: &str, show_reasoning: bool) {
    let rx = c.chat_stream(sid, msg, None);
    let mut in_reason = false;
    for ev in rx {
        if in_reason && !matches!(ev, Event::Reasoning(_)) {
            println!("{RST}");
            in_reason = false;
        }
        match ev {
            Event::Token(t) => {
                print!("{t}");
                flush();
            }
            Event::Reasoning(t) if show_reasoning => {
                if !in_reason {
                    print!("{DIM}[düşünce] ");
                    in_reason = true;
                }
                print!("{t}");
                flush();
            }
            Event::ToolCall { name, args, .. } => println!("\n{CYAN}⚙ {name}{RST} {DIM}{}{RST}", short(&args, 160)),
            Event::ToolResult { preview, score, .. } => {
                let p: String = preview.replace('\n', " ").chars().take(120).collect();
                let w = if score >= 3 { format!(" {RED}⚠ injection skoru {score}{RST}") } else { String::new() };
                println!("{DIM}  ↳ {p}{RST}{w}");
            }
            Event::Confirm { id, name, args, reason } => {
                println!("\n{YEL}┌ ONAY GEREKİYOR: {name}{RST}");
                println!("{YEL}│ neden: {reason}{RST}");
                println!("{YEL}│ argümanlar: {}{RST}", serde_json::to_string_pretty(&args).unwrap_or_default());
                print!("{YEL}└ izin ver? [e/H] {RST}");
                flush();
                let ok = matches!(read_line().to_lowercase().as_str(), "e" | "evet" | "y" | "yes");
                if let Err(e) = c.confirm(sid, &id, ok) {
                    println!("{RED}onay gönderilemedi: {e}{RST}");
                }
            }
            Event::Blocked { name, reason } => println!("\n{RED}⛔ {name} engellendi: {reason}{RST}"),
            Event::Compaction { mode, before, after } => {
                println!("\n{MAG}⟲ bağlam sıkıştırıldı ({mode}): {before} → {after} token{RST}")
            }
            Event::Learning { job, status, message } => println!("\n{GRN}📚 [öğrenme {job}] {status} — {message}{RST}"),
            Event::Error(e) => println!("\n{RED}hata: {e}{RST}"),
            Event::Done { note } if !note.is_empty() => println!("\n{DIM}({note}){RST}"),
            Event::End => println!(),
            _ => {}
        }
    }
}

fn print_system(v: &Value) {
    let g = &v["gpu"];
    println!("GPU: {} ({}/{})  VRAM {} MB, boş {} MB", g["name"].as_str().unwrap_or(""),
             g["vendor"].as_str().unwrap_or(""), g["backend"].as_str().unwrap_or(""), g["vram_mb"], g["free_mb"]);
    println!("preset: {GRN}{}{RST} — {}", v["preset"].as_str().unwrap_or(""), v["preset_label"].as_str().unwrap_or(""));
    if let Some(m) = v["models"].as_object() {
        for role in ["main", "auditor", "embed"] {
            let x = &m[role];
            let ok = if x["exists"].as_bool() == Some(true) { format!("{GRN}✓{RST}") } else { format!("{RED}✗ eksik{RST}") };
            println!("  {role:8} {:44} ctx={:<6} ngl={:<4} ~{} MB VRAM  {ok}",
                     file_name(x["path"].as_str().unwrap_or("")), x["ctx"], x["ngl"], x["est_vram_mb"]);
        }
    }
    if v["train_enabled"].as_bool() == Some(false) {
        println!("{DIM}CPT kapalı: {}{RST}", v["train_note"].as_str().unwrap_or(""));
    }
    if let Some(w) = v["warning"].as_str() {
        println!("{YEL}⚠ {w}{RST}");
    }
    for p in v["external_vram"].as_array().into_iter().flatten() {
        println!("{DIM}  başka süreç: {} (pid {}) {} MB VRAM{RST}", p["name"].as_str().unwrap_or(""), p["pid"], p["mb"]);
    }
}

fn wait_ready(c: &Client, proc: &mut Option<BackendProc>) -> bool {
    print!("{DIM}backend bekleniyor{RST}");
    flush();
    let mut asked = false;
    let mut last = String::new();
    for _ in 0..3600 {
        if let Some(p) = proc.as_mut() {
            if let Some(err) = p.exited() {
                println!("\n{RED}{err}{RST}");
                return false;
            }
        }
        if let Ok(v) = c.health() {
            if v["main"].as_bool() == Some(true) {
                println!(" {GRN}hazır{RST}");
                if v["auditor"].as_bool() != Some(true) {
                    println!("{YEL}uyarı: denetçi model çalışmıyor; öğrenme istekleri en fazla RAG'e izin verir{RST}");
                }
                if v["embed"].as_bool() != Some(true) {
                    println!("{YEL}uyarı: embedding sunucusu yok; bellek sadece anahtar kelimeyle arar{RST}");
                }
                return true;
            }
            let st = &v["setup"];
            if st["running"].as_bool() == Some(true) {
                let line = setup_line(st);
                if line != last {
                    print!("\r\x1b[2K{DIM}kurulum: {line}{RST}");
                    flush();
                    last = line;
                }
            } else if st["stage"] == "error" {
                println!("\n{RED}kurulum başarısız: {}{RST}", st["error"].as_str().unwrap_or(""));
                return false;
            } else if let Some(err) = v["error"].as_str() {
                println!("\n{RED}sunucular başlatılamadı: {err}{RST}\n{DIM}(/restart veya /model ile tekrar dene){RST}");
                return true;
            } else if v["setup_needed"].is_string() && !asked {
                asked = true;
                let info = c.setup_info().unwrap_or(Value::Null);
                println!("\n{YEL}İlk kurulum gerekli.{RST} GPU: {} ({})  preset: {}",
                         info["gpu"]["name"].as_str().unwrap_or("?"), info["gpu"]["backend"].as_str().unwrap_or("?"),
                         info["preset"].as_str().unwrap_or("?"));
                if info["llama_server"].is_null() {
                    println!("  · llama.cpp indirilecek (GPU'ya uygun hazır sürüm)");
                }
                for m in info["missing_models"].as_array().into_iter().flatten() {
                    println!("  · model: {}", m.as_str().unwrap_or(""));
                }
                print!("Şimdi indirilsin mi? [E/h] ");
                flush();
                let ans = read_line().to_lowercase();
                if matches!(ans.as_str(), "h" | "hayır" | "n" | "no") {
                    println!("iptal edildi. Sonra: sllh setup");
                    return false;
                }
                if let Err(e) = c.start_setup() {
                    println!("{RED}kurulum başlatılamadı: {e}{RST}");
                    return false;
                }
            }
        } else {
            print!(".");
            flush();
        }
        std::thread::sleep(Duration::from_secs(1));
    }
    println!("{RED} zaman aşımı{RST}");
    false
}

fn main() {
    let c = Client::from_env();
    println!("{CYAN}SLLH{RST} {DIM}Self-Learning LLM Harness{RST}  {DIM}{}  (/help){RST}", c.base);
    let mut backend = match ensure_backend(&c) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("{RED}{e}{RST}");
            std::process::exit(1);
        }
    };
    if !wait_ready(&c, &mut backend) {
        drop(backend); // exit() yıkıcıları çalıştırmaz: backend'i önce kapat
        std::process::exit(1);
    }
    let mut sid = match c.new_session() {
        Ok(s) => s,
        Err(e) => {
            eprintln!("{RED}oturum açılamadı: {e}{RST}");
            drop(backend);
            std::process::exit(1);
        }
    };
    if let Ok(v) = c.system() {
        print_system(&v);
    }
    let mut show_reasoning = false;
    loop {
        print!("\n{GRN}›{RST} ");
        flush();
        let mut line = String::new();
        if io::stdin().read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        let arg = |i: usize| parts.get(i).copied().unwrap_or("");
        let res: Result<(), String> = match parts[0] {
            "/quit" | "/exit" => break,
            "/help" => Ok(println!("{HELP}")),
            "/new" => c.new_session().map(|s| {
                sid = s;
                println!("{DIM}yeni oturum: {sid}{RST}")
            }),
            "/think" => {
                show_reasoning = !show_reasoning;
                Ok(println!("düşünceler: {}", if show_reasoning { "açık" } else { "kapalı" }))
            }
            "/status" => c.status(&sid).map(|v| {
                println!("bağlam: {}/{} token (%{:.0})  mesaj: {}  özet: {}  dış içerik: {}  şüpheli: {}",
                         v["tokens"], v["ctx"], 100.0 * ctx_ratio(&v), v["messages"], v["has_summary"],
                         v["tainted"], v["suspicious"])
            }),
            "/compact" => c.compact(&sid).map(|v| println!("{v}")),
            "/jobs" => c.jobs().map(|v| {
                let list = v.as_array().cloned().unwrap_or_default();
                if list.is_empty() {
                    println!("{DIM}öğrenme işi yok{RST}");
                }
                for j in list {
                    println!("{GRN}{}{RST}  {:<18} karar={:<6} konu={}  ~{} token", j["id"].as_str().unwrap_or(""),
                             j["status"].as_str().unwrap_or(""), j["decision"].as_str().unwrap_or("-"),
                             j["topic"].as_str().unwrap_or(""), j["corpus_tokens"]);
                    for r in j["reasons"].as_array().into_iter().flatten().take(4) {
                        println!("{DIM}    · {}{RST}", r.as_str().unwrap_or(""));
                    }
                }
            }),
            "/approve" => c.approve_job(arg(1)).map(|v| println!("{GRN}onaylandı: {}{RST}", v["status"])),
            "/rollback" => c.rollback_job(arg(1)).map(|v| println!("{}", v["message"])),
            "/system" => c.system().map(|v| print_system(&v)),
            "/models" => c.models().map(|v| {
                println!("{DIM}{}{RST}", v["models_dir"].as_str().unwrap_or(""));
                let cur: Vec<String> = v["current"].as_object().map(|o| o.values().filter_map(|x| x.as_str().map(String::from)).collect()).unwrap_or_default();
                for m in v["local"].as_array().into_iter().flatten() {
                    let p = m["path"].as_str().unwrap_or("");
                    let mark = if cur.iter().any(|c| c == p) { format!("{GRN}●{RST}") } else { " ".into() };
                    println!("{mark} {:48} {:10} {:>6} MB  ctx {}{}", m["file"].as_str().unwrap_or(""),
                             m["arch"].as_str().unwrap_or("?"), m["size_mb"], m["train_ctx"],
                             if m["embedding"].as_bool() == Some(true) { "  [embedding]" } else { "" });
                }
            }),
            "/model" => {
                if parts.len() < 3 {
                    Err("kullanım: /model <main|auditor|embed> <dosya|yol|->".into())
                } else {
                    println!("{DIM}model değiştiriliyor, sunucu yeniden başlıyor...{RST}");
                    let m = if arg(2) == "-" { None } else { Some(parts[2..].join(" ")) };
                    c.select_model(arg(1), m.as_deref()).map(|v| print_system(&v))
                }
            }
            "/restart" => {
                println!("{DIM}VRAM yeniden ölçülüyor, sunucular yeniden başlıyor...{RST}");
                c.restart_servers().map(|v| print_system(&v))
            }
            "/presets" => c.system().map(|v| {
                for p in v["presets"].as_array().into_iter().flatten() {
                    let cur = p["name"] == v["preset"];
                    let miss = p["missing"].as_array().map(|a| a.len()).unwrap_or(0);
                    println!("{} {:5} {}{}", if cur { "←" } else { " " }, p["name"].as_str().unwrap_or(""),
                             p["label"].as_str().unwrap_or(""),
                             if miss > 0 { format!("  {DIM}({miss} model eksik){RST}") } else { String::new() });
                }
            }),
            "/preset" => {
                println!("{DIM}preset değiştiriliyor, sunucular yeniden başlıyor...{RST}");
                c.select_preset(arg(1)).map(|v| print_system(&v))
            }
            "/download" => {
                let p = if arg(1).is_empty() { None } else { Some(arg(1)) };
                c.download(p).and_then(|v| {
                    let started = v["started"].as_array().cloned().unwrap_or_default();
                    if started.is_empty() {
                        println!("eksik model yok");
                        return Ok(());
                    }
                    loop {
                        let d = c.downloads()?;
                        let mut running = false;
                        print!("\r");
                        for x in d.as_array().into_iter().flatten() {
                            let (done, total) = (x["done"].as_f64().unwrap_or(0.0), x["total"].as_f64().unwrap_or(1.0).max(1.0));
                            running |= x["status"] == "running";
                            print!("{} %{:.0} [{}]  ", x["file"].as_str().unwrap_or(""), 100.0 * done / total, x["status"].as_str().unwrap_or(""));
                        }
                        flush();
                        if !running {
                            println!();
                            return Ok(());
                        }
                        std::thread::sleep(Duration::from_secs(1));
                    }
                })
            }
            p if p.starts_with('/') => Ok(println!("bilinmeyen komut. /help")),
            _ => {
                chat(&c, &sid, line, show_reasoning);
                Ok(())
            }
        };
        if let Err(e) = res {
            println!("{RED}hata: {e}{RST}");
        }
    }
}
