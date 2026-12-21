//! SLLH GUI (egui/eframe). Sohbet + model/preset seçimi + öğrenme işleri + araç onayları.
// Windows'ta GUI açılırken arkada konsol penceresi açılmasın
#![cfg_attr(windows, windows_subsystem = "windows")]
use eframe::egui::{self, Align2, Color32, ComboBox, Key, ProgressBar, RichText, ScrollArea, TextEdit};
use sllh_core::{ctx_ratio, ensure_backend, file_name, setup_line, short, BackendProc, Client, Event};
use serde_json::Value;
use std::sync::mpsc::{channel, Receiver, Sender};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, PartialEq)]
enum Kind { User, Assistant, Reasoning, Tool, Warn, Info, Error }

struct ChatLine { kind: Kind, text: String }

enum Msg { Ready, Health(Value), SetupInfo(Value), Session(String), System(Value), Status(Value), Jobs(Value), Models(Value), Downloads(Value),
           Info(String), Err(String) }

struct Confirm { id: String, name: String, args: Value, reason: String }

const ROLES: [&str; 3] = ["main", "auditor", "embed"];
const PRESET_DEFAULT: &str = "(preset varsayılanı)";

struct Gui {
    backend: Option<BackendProc>,
    backend_err: Option<String>,
    health: Value,
    setup_info: Value,
    c: Client,
    ctx: egui::Context,
    ready: bool,
    sid: String,
    lines: Vec<ChatLine>,
    input: String,
    stream: Option<Receiver<Event>>,
    confirm: Option<Confirm>,
    system: Value,
    status: Value,
    jobs: Value,
    models: Value,
    downloads: Value,
    tx: Sender<Msg>,
    rx: Receiver<Msg>,
    busy: String,
    last_refresh: Instant,
    show_reasoning: bool,
    sel_model: [String; 3],
    sel_preset: String,
}

impl Gui {
    fn new(cc: &eframe::CreationContext, backend: Option<BackendProc>, backend_err: Option<String>) -> Self {
        let (tx, rx) = channel();
        let mut style = (*cc.egui_ctx.style()).clone();
        style.text_styles.iter_mut().for_each(|(_, f)| f.size *= 1.08);
        cc.egui_ctx.set_style(style);
        let g = Gui {
            backend, backend_err, health: Value::Null, setup_info: Value::Null,
            c: Client::from_env(), ctx: cc.egui_ctx.clone(), ready: false, sid: String::new(), lines: vec![],
            input: String::new(), stream: None, confirm: None, system: Value::Null, status: Value::Null,
            jobs: Value::Null, models: Value::Null, downloads: Value::Null, tx, rx, busy: String::new(),
            last_refresh: Instant::now(), show_reasoning: false,
            sel_model: Default::default(), sel_preset: String::new(),
        };
        // backend hazır olana kadar bekle
        let (c, tx, ctx) = (g.c.clone(), g.tx.clone(), g.ctx.clone());
        std::thread::spawn(move || loop {
            let h = c.health().unwrap_or(Value::Null);
            let ready = h["main"].as_bool() == Some(true);
            let _ = tx.send(Msg::Health(h));
            if ready {
                let _ = tx.send(Msg::Ready);
                ctx.request_repaint();
                break;
            }
            ctx.request_repaint();
            std::thread::sleep(Duration::from_millis(700));
        });
        g
    }

    fn bg<F: FnOnce(&Client) -> Result<Msg, String> + Send + 'static>(&self, f: F) {
        let (c, tx, ctx) = (self.c.clone(), self.tx.clone(), self.ctx.clone());
        std::thread::spawn(move || {
            let _ = tx.send(f(&c).unwrap_or_else(Msg::Err));
            ctx.request_repaint();
        });
    }

    fn push(&mut self, kind: Kind, text: impl Into<String>) {
        self.lines.push(ChatLine { kind, text: text.into() });
    }

    fn append(&mut self, kind: Kind, t: &str) {
        match self.lines.last_mut() {
            Some(l) if l.kind == kind => l.text.push_str(t),
            _ => self.push(kind, t),
        }
    }

    fn refresh(&mut self) {
        self.last_refresh = Instant::now();
        let sid = self.sid.clone();
        if !sid.is_empty() {
            self.bg(move |c| c.status(&sid).map(Msg::Status));
        }
        self.bg(|c| c.jobs().map(Msg::Jobs));
        self.bg(|c| c.system().map(Msg::System));
        self.bg(|c| c.models().map(Msg::Models));
        self.bg(|c| c.downloads().map(Msg::Downloads));
    }

    fn send(&mut self) {
        let text = self.input.trim().to_string();
        if text.is_empty() || self.stream.is_some() || self.sid.is_empty() {
            return;
        }
        self.input.clear();
        self.push(Kind::User, text.clone());
        let ctx = self.ctx.clone();
        self.stream = Some(self.c.chat_stream(&self.sid, &text, Some(Box::new(move || ctx.request_repaint()))));
    }

    fn drain(&mut self) {
        while let Ok(m) = self.rx.try_recv() {
            match m {
                Msg::Health(v) => {
                    if v["setup_needed"].is_string() && self.setup_info.is_null() {
                        self.bg(|c| c.setup_info().map(Msg::SetupInfo));
                    }
                    if let Some(e) = v["error"].as_str() {
                        if !self.ready {
                            self.push(Kind::Error, format!("sunucular başlatılamadı: {e}"));
                            let _ = self.tx.send(Msg::Ready); // arayüze geç, model/preset değiştirilebilsin
                        }
                    }
                    self.health = v;
                }
                Msg::SetupInfo(v) => self.setup_info = v,
                Msg::Ready => {
                    self.ready = true;
                    self.bg(|c| c.new_session().map(Msg::Session));
                }
                Msg::Session(s) => {
                    self.sid = s;
                    self.lines.clear();
                    self.push(Kind::Info, format!("oturum {}", self.sid));
                    self.refresh();
                    // test/demo kancası: HARNESS_AUTOSEND="mesaj" ilk oturumda mesajı otomatik gönderir
                    if let Ok(m) = std::env::var("HARNESS_AUTOSEND") {
                        std::env::remove_var("HARNESS_AUTOSEND");
                        self.input = m;
                        self.send();
                    }
                }
                Msg::System(v) => {
                    if self.sel_preset.is_empty() {
                        self.sel_preset = v["preset"].as_str().unwrap_or("auto").to_string();
                    }
                    self.system = v;
                }
                Msg::Status(v) => {
                    if !v.is_null() {
                        self.status = v
                    }
                }
                Msg::Jobs(v) => self.jobs = v,
                Msg::Models(v) => {
                    for (i, r) in ROLES.iter().enumerate() {
                        if self.sel_model[i].is_empty() {
                            self.sel_model[i] = v["current"][r].as_str().unwrap_or("").to_string();
                        }
                    }
                    self.models = v;
                }
                Msg::Downloads(v) => self.downloads = v,
                Msg::Info(s) => {
                    self.busy.clear();
                    self.push(Kind::Info, s);
                    self.refresh();
                }
                Msg::Err(e) => {
                    self.busy.clear();
                    self.push(Kind::Error, e);
                }
            }
        }
        let mut evs = vec![];
        if let Some(rx) = &self.stream {
            while let Ok(e) = rx.try_recv() {
                evs.push(e);
            }
        }
        for e in evs {
            match e {
                Event::Token(t) => self.append(Kind::Assistant, &t),
                Event::Reasoning(t) => {
                    if self.show_reasoning {
                        self.append(Kind::Reasoning, &t)
                    }
                }
                Event::ToolCall { name, args, .. } => self.push(Kind::Tool, format!("⚙ {name}  {}", short(&args, 180))),
                Event::ToolResult { preview, score, .. } => {
                    let p: String = preview.replace('\n', " ").chars().take(160).collect();
                    self.push(Kind::Tool, format!("   ↳ {p}"));
                    if score >= 3 {
                        self.push(Kind::Warn, format!("   ⚠ injection skoru {score}"));
                    }
                }
                Event::Confirm { id, name, args, reason } => self.confirm = Some(Confirm { id, name, args, reason }),
                Event::Blocked { name, reason } => self.push(Kind::Error, format!("⛔ {name} engellendi: {reason}")),
                Event::Compaction { mode, before, after } => {
                    self.push(Kind::Info, format!("⟲ bağlam sıkıştırıldı ({mode}): {before} → {after} token"))
                }
                Event::Learning { job, status, message } => self.push(Kind::Info, format!("[öğrenme {job}] {status}: {message}")),
                Event::Error(e) => self.push(Kind::Error, e),
                Event::Done { note } => {
                    if !note.is_empty() {
                        self.push(Kind::Info, note)
                    }
                }
                Event::End => {
                    self.stream = None;
                    self.refresh();
                }
            }
        }
    }

    fn answer(&mut self, ok: bool) {
        if let Some(cf) = self.confirm.take() {
            self.push(if ok { Kind::Info } else { Kind::Warn },
                      format!("{} {}", if ok { "✔ izin verildi:" } else { "✘ reddedildi:" }, cf.name));
            let sid = self.sid.clone();
            self.bg(move |c| c.confirm(&sid, &cf.id, ok).map(|_| Msg::Status(Value::Null)));
        }
    }

    // ------------------------------------------------------------ paneller
    fn side_panel(&mut self, ui: &mut egui::Ui) {
        ui.heading("Durum");
        let r = ctx_ratio(&self.status) as f32;
        let col = if r > 0.7 { Color32::from_rgb(220, 80, 80) } else if r > 0.5 { Color32::from_rgb(220, 180, 60) }
                  else { Color32::from_rgb(80, 180, 120) };
        ui.add(ProgressBar::new(r).fill(col).text(format!("bağlam {}/{}", self.status["tokens"], self.status["ctx"])));
        ui.horizontal(|ui| {
            if self.status["suspicious"].as_bool() == Some(true) {
                ui.label(RichText::new("⚠ şüpheli içerik görüldü").color(Color32::LIGHT_RED));
            } else if self.status["tainted"].as_bool() == Some(true) {
                ui.label(RichText::new("dış içerik var: hassas araçlar onay ister").color(Color32::YELLOW));
            } else {
                ui.label(RichText::new("bağlam temiz").color(Color32::LIGHT_GREEN));
            }
        });
        ui.horizontal(|ui| {
            if ui.button("Yeni oturum").clicked() {
                self.bg(|c| c.new_session().map(Msg::Session));
            }
            if ui.button("Sıkıştır").clicked() && !self.sid.is_empty() {
                let sid = self.sid.clone();
                self.busy = "bağlam sıkıştırılıyor…".into();
                self.bg(move |c| c.compact(&sid).map(|v| Msg::Info(format!("sıkıştırma: {v}"))));
            }
            ui.checkbox(&mut self.show_reasoning, "düşünceler");
        });

        ui.separator();
        ui.heading("Donanım");
        let g = &self.system["gpu"];
        ui.label(format!("{}  ({} / {})", g["name"].as_str().unwrap_or("?"), g["vendor"].as_str().unwrap_or(""),
                         g["backend"].as_str().unwrap_or("")));
        ui.label(format!("VRAM {} MB · boş {} MB", g["vram_mb"], g["free_mb"]));
        for p in self.system["external_vram"].as_array().into_iter().flatten() {
            ui.label(RichText::new(format!("başka süreç: {} {} MB", p["name"].as_str().unwrap_or(""), p["mb"])).small().weak());
        }
        if let Some(w) = self.system["warning"].as_str() {
            ui.label(RichText::new(format!("⚠ {w}")).color(Color32::YELLOW).small());
        }
        if ui.button("VRAM'i yeniden ölç ve sunucuları yeniden başlat").clicked() {
            self.busy = "sunucular yeniden başlıyor…".into();
            self.bg(|c| c.restart_servers().map(|v| Msg::Info(format!("sunucular yeniden başladı: ana model ctx {} · ngl {}",
                v["models"]["main"]["ctx"], v["models"]["main"]["ngl"]))));
        }

        ui.separator();
        ui.heading("Preset");
        let presets: Vec<(String, String, usize)> = std::iter::once(("auto".to_string(), "donanıma göre".to_string(), 0))
            .chain(self.system["presets"].as_array().into_iter().flatten().map(|p| (
                p["name"].as_str().unwrap_or("").to_string(), p["label"].as_str().unwrap_or("").to_string(),
                p["missing"].as_array().map(|a| a.len()).unwrap_or(0))))
            .collect();
        ComboBox::from_id_salt("preset").width(330.0).selected_text(self.sel_preset.clone()).show_ui(ui, |ui| {
            for (n, l, miss) in &presets {
                let t = if *miss > 0 { format!("{n} — {l}  ({miss} eksik)") } else { format!("{n} — {l}") };
                ui.selectable_value(&mut self.sel_preset, n.clone(), t);
            }
        });
        ui.horizontal(|ui| {
            if ui.button("Uygula").clicked() {
                let n = self.sel_preset.clone();
                self.busy = format!("preset {n} uygulanıyor, sunucular yeniden başlıyor…");
                self.bg(move |c| c.select_preset(&n).map(|v| Msg::Info(v["warning"].as_str().map(String::from)
                    .unwrap_or(format!("preset: {}", v["preset"].as_str().unwrap_or(""))))));
            }
            if ui.button("Eksikleri indir").clicked() {
                let n = self.sel_preset.clone();
                let p = if n == "auto" { None } else { Some(n) };
                self.bg(move |c| c.download(p.as_deref()).map(|v| Msg::Info(format!("indirme: {}", v["started"]))));
            }
        });
        for d in self.downloads.as_array().into_iter().flatten() {
            let (done, total) = (d["done"].as_f64().unwrap_or(0.0), d["total"].as_f64().unwrap_or(1.0).max(1.0));
            ui.add(ProgressBar::new((done / total) as f32).text(format!("{} {}", d["file"].as_str().unwrap_or(""),
                                                                       d["status"].as_str().unwrap_or(""))));
        }

        ui.separator();
        ui.heading("Modeller");
        let local: Vec<(String, String, bool)> = self.models["local"].as_array().into_iter().flatten()
            .filter(|m| m.get("error").is_none())
            .map(|m| (m["path"].as_str().unwrap_or("").to_string(),
                      format!("{}  ({} MB)", m["file"].as_str().unwrap_or(""), m["size_mb"]),
                      m["embedding"].as_bool() == Some(true)))
            .collect();
        egui::Grid::new("models").num_columns(2).spacing([8.0, 6.0]).show(ui, |ui| {
            for (i, role) in ROLES.iter().enumerate() {
                ui.label(RichText::new(*role).strong());
                ui.vertical(|ui| {
                    let cur = if self.sel_model[i].is_empty() { PRESET_DEFAULT.to_string() }
                              else { file_name(&self.sel_model[i]).to_string() };
                    ComboBox::from_id_salt(*role).width(260.0).selected_text(cur).show_ui(ui, |ui| {
                        ui.selectable_value(&mut self.sel_model[i], String::new(), PRESET_DEFAULT);
                        for (path, label, emb) in &local {
                            if (*role == "embed") == *emb {
                                ui.selectable_value(&mut self.sel_model[i], path.clone(), label);
                            }
                        }
                    });
                    let m = &self.system["models"][*role];
                    ui.label(RichText::new(format!("ctx {} · ngl {} · ~{:.1} GB VRAM", m["ctx"], m["ngl"],
                                                   m["est_vram_mb"].as_f64().unwrap_or(0.0) / 1024.0)).small().weak());
                    let active = m["path"].as_str().unwrap_or("");
                    let wanted = &self.sel_model[i];
                    if !wanted.is_empty() && wanted != active {
                        if ui.button("Bu modeli yükle").clicked() {
                            let (role, path) = (role.to_string(), wanted.clone());
                            self.busy = format!("{role} modeli değiştiriliyor…");
                            self.bg(move |c| c.select_model(&role, Some(&path)).map(|v| Msg::Info(format!(
                                "{role} → {} (ctx {}, ngl {})", file_name(v["models"][&role]["path"].as_str().unwrap_or("")),
                                v["models"][&role]["ctx"], v["models"][&role]["ngl"]))));
                        }
                    }
                    if wanted.is_empty() && ui.small_button("presete döndür").clicked() {
                        let role = role.to_string();
                        self.bg(move |c| c.select_model(&role, None).map(|_| Msg::Info(format!("{role}: preset modeli"))));
                    }
                });
                ui.end_row();
            }
        });
        if self.system["train_enabled"].as_bool() == Some(false) {
            ui.label(RichText::new(format!("CPT kapalı: {}", self.system["train_note"].as_str().unwrap_or(""))).small().weak());
        }

        ui.separator();
        ui.heading("Öğrenme işleri");
        let jobs = self.jobs.as_array().cloned().unwrap_or_default();
        if jobs.is_empty() {
            ui.label(RichText::new("henüz yok").weak());
        }
        ScrollArea::vertical().id_salt("jobs").max_height(260.0).show(ui, |ui| {
            for j in jobs.iter().take(20) {
                let id = j["id"].as_str().unwrap_or("").to_string();
                let st = j["status"].as_str().unwrap_or("");
                let col = match st { "done" => Color32::LIGHT_GREEN, "awaiting_approval" => Color32::YELLOW,
                                     "rejected" | "rejected_by_eval" | "failed" => Color32::LIGHT_RED, _ => Color32::GRAY };
                ui.collapsing(RichText::new(format!("{id}  {}  [{st} · {}]", j["topic"].as_str().unwrap_or(""),
                                                    j["decision"].as_str().unwrap_or("-"))).color(col), |ui| {
                    for r in j["reasons"].as_array().into_iter().flatten() {
                        ui.label(RichText::new(format!("· {}", r.as_str().unwrap_or(""))).small());
                    }
                    ui.horizontal(|ui| {
                        if st == "awaiting_approval" && ui.button("CPT'yi onayla").clicked() {
                            let id = id.clone();
                            self.bg(move |c| c.approve_job(&id).map(|_| Msg::Info(format!("{id}: CPT başladı"))));
                        }
                        if ui.button("Geri al").clicked() {
                            let id = id.clone();
                            self.bg(move |c| c.rollback_job(&id).map(|v| Msg::Info(format!("{id}: {}", v["message"]))));
                        }
                    });
                });
            }
        });
    }

    /// Backend hazır değilken: bekleme, ilk kurulum sorusu ve ilerlemesi, hata.
    fn waiting_panel(&mut self, ui: &mut egui::Ui) {
        ui.vertical_centered(|ui| {
            ui.add_space(ui.available_height() * 0.25);
            ui.heading("SLLH");
            ui.add_space(12.0);
            if let Some(err) = &self.backend_err {
                ui.label(RichText::new("Backend başlatılamadı").color(Color32::LIGHT_RED).strong());
                ui.add(egui::Label::new(RichText::new(err).monospace().small()).wrap());
                return;
            }
            let h = self.health.clone();
            let st = &h["setup"];
            if h.is_null() {
                ui.add(egui::Spinner::new());
                ui.label(format!("backend başlatılıyor… ({})", self.c.base));
            } else if st["running"].as_bool() == Some(true) {
                ui.label(RichText::new("İlk kurulum sürüyor").strong());
                let (d, t) = (st["done"].as_f64().unwrap_or(0.0), st["total"].as_f64().unwrap_or(0.0));
                ui.add(ProgressBar::new(if t > 0.0 { (d / t) as f32 } else { 0.0 })
                    .desired_width(520.0).text(setup_line(st)).animate(t == 0.0));
            } else if st["stage"] == "error" {
                ui.label(RichText::new("Kurulum başarısız").color(Color32::LIGHT_RED).strong());
                ui.label(st["error"].as_str().unwrap_or(""));
                if ui.button("Tekrar dene").clicked() {
                    self.bg(|c| c.start_setup().map(|_| Msg::Health(Value::Null)));
                }
            } else if h["setup_needed"].is_string() {
                let i = &self.setup_info;
                ui.label(RichText::new("İlk kurulum gerekli").strong().color(Color32::YELLOW));
                ui.label(format!("GPU: {} ({})  ·  preset: {}", i["gpu"]["name"].as_str().unwrap_or("?"),
                                 i["gpu"]["backend"].as_str().unwrap_or("?"), i["preset"].as_str().unwrap_or("?")));
                ui.add_space(6.0);
                if i["llama_server"].is_null() {
                    ui.label("· llama.cpp (GPU'ya uygun hazır sürüm)");
                }
                for m in i["missing_models"].as_array().into_iter().flatten() {
                    ui.label(format!("· model: {}", m.as_str().unwrap_or("")));
                }
                ui.add_space(10.0);
                if ui.button(RichText::new("İndir ve kur").size(16.0)).clicked() {
                    self.bg(|c| c.start_setup().map(|_| Msg::Health(Value::Null)));
                }
            } else {
                ui.add(egui::Spinner::new());
                ui.label("llama.cpp sunucuları başlatılıyor…");
            }
        });
    }

    fn chat_panel(&mut self, ui: &mut egui::Ui) {
        ScrollArea::vertical().stick_to_bottom(true).auto_shrink([false, false]).show(ui, |ui| {
            ui.set_width(ui.available_width());
            for l in &self.lines {
                let t = RichText::new(&l.text);
                let t = match l.kind {
                    Kind::User => {
                        ui.add_space(6.0);
                        RichText::new(format!("› {}", l.text)).strong().color(Color32::from_rgb(110, 200, 140))
                    }
                    Kind::Assistant => t,
                    Kind::Reasoning => t.italics().weak(),
                    Kind::Tool => t.monospace().small().color(Color32::from_rgb(110, 180, 220)),
                    Kind::Warn => t.color(Color32::YELLOW),
                    Kind::Info => t.small().color(Color32::from_rgb(190, 140, 220)),
                    Kind::Error => t.color(Color32::LIGHT_RED),
                };
                ui.add(egui::Label::new(t).wrap().selectable(true));
            }
            if self.stream.is_some() {
                ui.add(egui::Spinner::new());
            }
        });
    }
}

impl eframe::App for Gui {
    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        drop(self.backend.take()); // başlattığımız backend'i kapat
    }

    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.drain();
        if self.ready && self.stream.is_none() && self.last_refresh.elapsed() > Duration::from_secs(5) {
            self.refresh();
        }
        ctx.request_repaint_after(Duration::from_secs(2));

        egui::TopBottomPanel::top("top").show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.label(RichText::new("SLLH").strong().size(18.0));
                ui.separator();
                ui.label(format!("preset {}", self.system["preset"].as_str().unwrap_or("?")));
                ui.separator();
                ui.label(file_name(self.system["models"]["main"]["path"].as_str().unwrap_or("…")));
                if !self.busy.is_empty() {
                    ui.separator();
                    ui.add(egui::Spinner::new());
                    ui.label(RichText::new(&self.busy).color(Color32::YELLOW));
                }
            });
        });

        if !self.ready {
            if self.backend_err.is_none() {
                if let Some(p) = self.backend.as_mut() {
                    self.backend_err = p.exited();
                }
            }
            egui::CentralPanel::default().show(ctx, |ui| self.waiting_panel(ui));
            return;
        }

        egui::SidePanel::right("side").resizable(true).default_width(380.0).show(ctx, |ui| {
            ScrollArea::vertical().id_salt("side").show(ui, |ui| self.side_panel(ui));
        });

        egui::TopBottomPanel::bottom("input").show(ctx, |ui| {
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                let busy = self.stream.is_some();
                let te = ui.add_enabled(!busy && self.confirm.is_none(),
                    TextEdit::singleline(&mut self.input).desired_width(ui.available_width() - 90.0)
                        .hint_text("Mesaj yaz… (Enter gönder)"));
                let enter = te.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter));
                if (ui.add_enabled(!busy, egui::Button::new("Gönder")).clicked() || enter) && !busy {
                    self.send();
                    te.request_focus();
                }
            });
            ui.add_space(4.0);
        });

        egui::CentralPanel::default().show(ctx, |ui| self.chat_panel(ui));

        // araç onayı (modal benzeri pencere)
        let mut decision = None;
        if let Some(cf) = &self.confirm {
            egui::Window::new(RichText::new("Onay gerekiyor").strong().color(Color32::YELLOW))
                .collapsible(false).resizable(false).anchor(Align2::CENTER_CENTER, [0.0, 0.0]).show(ctx, |ui| {
                    ui.label(RichText::new(format!("Araç: {}", cf.name)).strong());
                    ui.label(RichText::new(format!("Neden: {}", cf.reason)).color(Color32::YELLOW));
                    ui.add_space(6.0);
                    let mut args = serde_json::to_string_pretty(&cf.args).unwrap_or_default();
                    ScrollArea::vertical().max_height(240.0).show(ui, |ui| {
                        ui.add(TextEdit::multiline(&mut args).code_editor().interactive(false).desired_width(480.0));
                    });
                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        if ui.button(RichText::new("İzin ver").color(Color32::LIGHT_GREEN)).clicked() {
                            decision = Some(true);
                        }
                        if ui.button(RichText::new("Reddet").color(Color32::LIGHT_RED)).clicked()
                            || ui.input(|i| i.key_pressed(Key::Escape)) {
                            decision = Some(false);
                        }
                    });
                });
        }
        if let Some(ok) = decision {
            self.answer(ok);
        }
    }
}

fn main() -> eframe::Result {
    let opts = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([1280.0, 820.0]).with_title("SLLH — Self-Learning LLM Harness"),
        ..Default::default()
    };
    let (backend, err) = match ensure_backend(&Client::from_env()) {
        Ok(p) => (p, None),
        Err(e) => (None, Some(e)),
    };
    eframe::run_native("sllh", opts, Box::new(move |cc| Ok(Box::new(Gui::new(cc, backend, err)))))
}
