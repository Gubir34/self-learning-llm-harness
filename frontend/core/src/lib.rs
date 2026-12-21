//! SLLH (Self-Learning LLM Harness) istemci çekirdeği: CLI, TUI ve GUI bu kütüphaneyi paylaşır.
//! Backend'e HTTP ile bağlanır; sohbet akışı ayrı bir thread'de okunur ve olaylar
//! bir kanal üzerinden arayüze iletilir, böylece arayüz hiç bloklanmaz.
use reqwest::blocking::Client as Http;
use serde_json::{json, Value};
use std::io::{BufRead, BufReader};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::time::Duration;

pub type Res<T> = Result<T, String>;

#[derive(Debug, Clone)]
pub enum Event {
    Token(String),
    Reasoning(String),
    ToolCall { id: String, name: String, args: Value },
    ToolResult { id: String, name: String, preview: String, score: i64 },
    Confirm { id: String, name: String, args: Value, reason: String },
    Blocked { name: String, reason: String },
    Compaction { mode: String, before: i64, after: i64 },
    Learning { job: String, status: String, message: String },
    Error(String),
    Done { note: String },
    /// Akış bitti (Done gelmese bile, ör. bağlantı koptuysa) — her zaman en son gelir.
    End,
}

impl Event {
    pub fn parse(v: &Value) -> Option<Event> {
        let s = |k: &str| v.get(k).and_then(|x| x.as_str()).unwrap_or("").to_string();
        let i = |k: &str| v.get(k).and_then(|x| x.as_i64()).unwrap_or(0);
        Some(match v.get("type")?.as_str()? {
            "token" => Event::Token(s("text")),
            "reasoning" => Event::Reasoning(s("text")),
            "tool_call" => Event::ToolCall { id: s("id"), name: s("name"), args: v["args"].clone() },
            "tool_result" => Event::ToolResult {
                id: s("id"), name: s("name"), preview: s("preview"), score: i("injection_score"),
            },
            "confirm" => Event::Confirm { id: s("id"), name: s("name"), args: v["args"].clone(), reason: s("reason") },
            "blocked" => Event::Blocked { name: s("name"), reason: s("reason") },
            "compaction" => Event::Compaction { mode: s("mode"), before: i("before"), after: i("after") },
            "learning" => Event::Learning { job: s("job"), status: s("status"), message: s("message") },
            "error" => Event::Error(s("message")),
            "done" => Event::Done { note: s("note") },
            _ => return None,
        })
    }
}

#[derive(Clone)]
pub struct Client {
    pub base: String,
    http: Http,
    long: Http,
}

impl Client {
    pub fn new(base: impl Into<String>) -> Self {
        Client {
            base: base.into().trim_end_matches('/').to_string(),
            http: Http::builder().timeout(Duration::from_secs(30)).build().unwrap(),
            // model değiştirme / sıkıştırma / akış dakikalar sürebilir
            long: Http::builder().timeout(None).build().unwrap(),
        }
    }

    pub fn from_env() -> Self {
        Self::new(std::env::var("HARNESS_URL").unwrap_or_else(|_| "http://127.0.0.1:8765".into()))
    }

    pub fn url(&self, p: &str) -> String {
        format!("{}{}", self.base, p)
    }

    fn handle(r: reqwest::Result<reqwest::blocking::Response>) -> Res<Value> {
        let r = r.map_err(|e| e.to_string())?;
        let status = r.status();
        let v: Value = r.json().unwrap_or(Value::Null);
        if !status.is_success() {
            let d = v.get("detail").map(|d| d.as_str().map(String::from).unwrap_or(d.to_string()));
            return Err(format!("{}: {}", status.as_u16(), d.unwrap_or_else(|| v.to_string())));
        }
        Ok(v)
    }

    pub fn get(&self, p: &str) -> Res<Value> {
        Self::handle(self.http.get(self.url(p)).send())
    }
    pub fn post(&self, p: &str, body: Value) -> Res<Value> {
        Self::handle(self.http.post(self.url(p)).json(&body).send())
    }
    pub fn post_long(&self, p: &str, body: Value) -> Res<Value> {
        Self::handle(self.long.post(self.url(p)).json(&body).send())
    }

    // ------------------------------------------------------------ uç noktalar
    pub fn health(&self) -> Res<Value> { self.get("/health") }
    pub fn new_session(&self) -> Res<String> {
        Ok(self.post("/sessions", json!({}))?["id"].as_str().unwrap_or_default().to_string())
    }
    pub fn confirm(&self, sid: &str, id: &str, approve: bool) -> Res<Value> {
        self.post(&format!("/sessions/{sid}/confirm"), json!({"id": id, "approve": approve}))
    }
    pub fn status(&self, sid: &str) -> Res<Value> { self.get(&format!("/sessions/{sid}/status")) }
    pub fn compact(&self, sid: &str) -> Res<Value> { self.post_long(&format!("/sessions/{sid}/compact"), json!({})) }
    pub fn jobs(&self) -> Res<Value> { self.get("/jobs") }
    pub fn approve_job(&self, id: &str) -> Res<Value> { self.post(&format!("/jobs/{id}/approve"), json!({})) }
    pub fn rollback_job(&self, id: &str) -> Res<Value> { self.post(&format!("/jobs/{id}/rollback"), json!({})) }
    pub fn system(&self) -> Res<Value> { self.get("/system") }
    pub fn models(&self) -> Res<Value> { self.get("/models") }
    /// model: None = o rolü presetin varsayılanına döndür
    pub fn select_model(&self, role: &str, model: Option<&str>) -> Res<Value> {
        self.post_long("/models/select", json!({"role": role, "model": model}))
    }
    pub fn select_preset(&self, name: &str) -> Res<Value> {
        self.post_long("/presets/select", json!({"name": name}))
    }
    pub fn download(&self, preset: Option<&str>) -> Res<Value> {
        self.post("/models/download", json!({"preset": preset}))
    }
    pub fn downloads(&self) -> Res<Value> { self.get("/downloads") }
    /// VRAM'i yeniden ölçüp tüm llama-server'ları yeniden başlatır (ör. Ollama belleği bıraktıktan sonra).
    pub fn restart_servers(&self) -> Res<Value> { self.post_long("/servers/restart", json!({})) }

    /// Sohbet mesajı gönderir; olaylar dönen kanaldan gelir. `notify` her olaydan sonra
    /// çağrılır (GUI'de yeniden çizim tetiklemek için).
    pub fn chat_stream(&self, sid: &str, msg: &str, notify: Option<Box<dyn Fn() + Send>>) -> Receiver<Event> {
        let (tx, rx) = channel();
        let (c, url, msg) = (self.long.clone(), self.url(&format!("/sessions/{sid}/chat")), msg.to_string());
        std::thread::spawn(move || {
            let send = |tx: &Sender<Event>, e: Event| {
                let _ = tx.send(e);
                if let Some(n) = &notify {
                    n();
                }
            };
            match c.post(url).json(&json!({"message": msg})).send() {
                Ok(r) if r.status().is_success() => {
                    for line in BufReader::new(r).lines() {
                        let Ok(line) = line else { break };
                        if let Ok(v) = serde_json::from_str::<Value>(&line) {
                            if let Some(e) = Event::parse(&v) {
                                send(&tx, e);
                            }
                        }
                    }
                }
                Ok(r) => send(&tx, Event::Error(format!("sunucu {}", r.status()))),
                Err(e) => send(&tx, Event::Error(e.to_string())),
            }
            send(&tx, Event::End);
        });
        rx
    }
}

/// Bağlam doluluk oranı (0..1) — status yanıtından.
pub fn ctx_ratio(status: &Value) -> f64 {
    let t = status["tokens"].as_f64().unwrap_or(0.0);
    let c = status["ctx"].as_f64().unwrap_or(1.0).max(1.0);
    (t / c).clamp(0.0, 1.0)
}

pub fn short(v: &Value, n: usize) -> String {
    let s = v.to_string();
    if s.chars().count() > n { s.chars().take(n).collect::<String>() + "…" } else { s }
}

pub fn file_name(p: &str) -> &str {
    p.rsplit('/').next().unwrap_or(p)
}

// ====================================================================== backend süreci
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};

pub const EXE: &str = if cfg!(windows) { ".exe" } else { "" };

/// Çalışan programın klasörü (sembolik bağlar çözülmüş).
pub fn exe_dir() -> PathBuf {
    std::env::current_exe()
        .ok()
        .and_then(|p| p.canonicalize().ok())
        .and_then(|p| p.parent().map(Path::to_path_buf))
        .unwrap_or_else(|| PathBuf::from("."))
}

/// Backend'i başlatacak komut. Sıra: SLLH_SERVER ortam değişkeni, istemcinin yanındaki
/// paketlenmiş sllh-server (PyInstaller), geliştirme ortamında depodaki Python backend'i.
pub fn server_command() -> Option<Command> {
    if let Ok(p) = std::env::var("SLLH_SERVER") {
        return Some(Command::new(p));
    }
    let dir = exe_dir();
    for cand in [dir.join("sllh-server").join(format!("sllh-server{EXE}")), dir.join(format!("sllh-server{EXE}"))] {
        if cand.is_file() {
            return Some(Command::new(cand));
        }
    }
    for anc in dir.ancestors() {
        let backend = anc.join("backend");
        if backend.join("harness").join("server.py").is_file() {
            let py = [backend.join(".venv/bin/python"), backend.join(".venv/Scripts/python.exe")]
                .into_iter()
                .find(|p| p.is_file())?;
            let mut cmd = Command::new(py);
            cmd.args(["-m", "harness.server"]).current_dir(&backend);
            return Some(cmd);
        }
    }
    None
}

pub fn backend_log_path() -> PathBuf {
    std::env::temp_dir().join("sllh-backend.log")
}

/// Bu istemcinin başlattığı backend. Düşürülünce (istemci kapanınca) backend'i düzgünce kapatır.
pub struct BackendProc {
    child: Child,
    client: Client,
}

impl BackendProc {
    /// Backend beklenmedik şekilde kapandıysa log dosyasının sonunu döndürür.
    pub fn exited(&mut self) -> Option<String> {
        match self.child.try_wait() {
            Ok(Some(status)) => {
                let log = std::fs::read_to_string(backend_log_path()).unwrap_or_default();
                let tail: Vec<&str> = log.lines().rev().take(15).collect();
                Some(format!("backend kapandı ({status}). Log ({}):\n{}",
                             backend_log_path().display(),
                             tail.into_iter().rev().collect::<Vec<_>>().join("\n")))
            }
            _ => None,
        }
    }
}

impl Drop for BackendProc {
    fn drop(&mut self) {
        let _ = self.client.post("/shutdown", json!({}));
        for _ in 0..40 {
            if let Ok(Some(_)) = self.child.try_wait() {
                return;
            }
            std::thread::sleep(Duration::from_millis(250));
        }
        let _ = self.child.kill();
    }
}

/// Backend erişilebilir değilse başlatır. Zaten çalışıyorsa (başka pencere) None döner.
pub fn ensure_backend(c: &Client) -> Res<Option<BackendProc>> {
    if Http::builder().timeout(Duration::from_secs(2)).build().unwrap()
        .get(c.url("/health")).send().is_ok() {
        return Ok(None);
    }
    let mut cmd = server_command().ok_or(
        "backend bulunamadı: sllh-server bu programın yanında değil ve geliştirme ortamı (backend/.venv) yok")?;
    let log = std::fs::File::create(backend_log_path()).map_err(|e| e.to_string())?;
    cmd.stdin(Stdio::null()).stdout(log.try_clone().map_err(|e| e.to_string())?).stderr(log);
    // backend bu süreci izler; istemci çökerse/öldürülürse kendini ve llama-server'ları kapatır
    cmd.env("SLLH_PARENT_PID", std::process::id().to_string());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW: GUI'de konsol penceresi açılmasın
    }
    let child = cmd.spawn().map_err(|e| format!("backend başlatılamadı: {e}"))?;
    Ok(Some(BackendProc { child, client: c.clone() }))
}

impl Client {
    pub fn setup_info(&self) -> Res<Value> { self.get("/setup") }
    pub fn start_setup(&self) -> Res<Value> { self.post("/setup", json!({})) }
    pub fn shutdown(&self) -> Res<Value> { self.post("/shutdown", json!({})) }
}

/// Kurulum ilerlemesini tek satır metne çevirir.
pub fn setup_line(state: &Value) -> String {
    let stage = state["stage"].as_str().unwrap_or("");
    let file = state["file"].as_str().unwrap_or("");
    let (d, t) = (state["done"].as_f64().unwrap_or(0.0), state["total"].as_f64().unwrap_or(0.0));
    if t > 0.0 {
        format!("{stage}: {file}  %{:.0}  ({:.0}/{:.0} MB)", 100.0 * d / t, d / 1048576.0, t / 1048576.0)
    } else {
        let msg = state["msg"].as_str().unwrap_or("");
        format!("{stage} {file} {msg}").trim().to_string()
    }
}
