//! SLLH TUI (ratatui). Kısayollar: F1 yardım · F2 model · F3 preset · F4 öğrenme işleri
//! F5 yenile · Ctrl+N yeni oturum · Ctrl+K sıkıştır · Ctrl+T düşünceler · PgUp/PgDn kaydır · Ctrl+C çık
use crossterm::event::{self, Event as CEvent, KeyCode, KeyEvent, KeyEventKind, KeyModifiers, MouseEventKind};
use crossterm::{execute, terminal};
use sllh_core::{ctx_ratio, ensure_backend, file_name, setup_line, short, BackendProc, Client, Event};
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style, Stylize};
use ratatui::text::{Line, Span, Text};
use ratatui::widgets::{Block, BorderType, Borders, Clear, Gauge, List, ListItem, ListState, Paragraph, Wrap};
use ratatui::{DefaultTerminal, Frame};
use serde_json::Value;
use std::sync::mpsc::{channel, Receiver, Sender};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, PartialEq)]
enum Kind { User, Assistant, Reasoning, Tool, Warn, Info, Error }

struct ChatLine { kind: Kind, text: String }

enum Msg { System(Value), Status(Value), Jobs(Value), Models(Value), Info(String), Err(String), Session(String) }

#[derive(PartialEq)]
enum Popup { None, Help, Models, Presets, Jobs }

const ROLES: [&str; 3] = ["main", "auditor", "embed"];

struct Confirm { id: String, name: String, args: Value, reason: String }

struct App {
    c: Client,
    sid: String,
    lines: Vec<ChatLine>,
    input: String,
    cursor: usize,
    scroll_up: u16,
    stream: Option<Receiver<Event>>,
    confirm: Option<Confirm>,
    system: Value,
    status: Value,
    jobs: Value,
    models: Value,
    popup: Popup,
    role_idx: usize,
    list: ListState,
    tx: Sender<Msg>,
    rx: Receiver<Msg>,
    show_reasoning: bool,
    busy_note: String,
    last_refresh: Instant,
    quit: bool,
}

impl App {
    fn new(c: Client) -> Self {
        let (tx, rx) = channel();
        App {
            c, sid: String::new(), lines: vec![], input: String::new(), cursor: 0, scroll_up: 0, stream: None,
            confirm: None, system: Value::Null, status: Value::Null, jobs: Value::Null, models: Value::Null,
            popup: Popup::None, role_idx: 0, list: ListState::default(), tx, rx, show_reasoning: false,
            busy_note: String::new(), last_refresh: Instant::now() - Duration::from_secs(60), quit: false,
        }
    }

    fn push(&mut self, kind: Kind, text: impl Into<String>) {
        self.lines.push(ChatLine { kind, text: text.into() });
        self.scroll_up = 0;
    }

    /// Akan metni son satıra ekle (aynı türdeyse), değilse yeni satır aç.
    fn append(&mut self, kind: Kind, text: &str) {
        match self.lines.last_mut() {
            Some(l) if l.kind == kind => l.text.push_str(text),
            _ => self.push(kind, text),
        }
    }

    // ------------------------------------------------------------ arka plan istekleri
    fn bg<F: FnOnce(&Client) -> Result<Msg, String> + Send + 'static>(&self, f: F) {
        let (c, tx) = (self.c.clone(), self.tx.clone());
        std::thread::spawn(move || {
            let _ = tx.send(f(&c).unwrap_or_else(Msg::Err));
        });
    }

    fn refresh(&mut self) {
        self.last_refresh = Instant::now();
        let sid = self.sid.clone();
        if !sid.is_empty() {
            self.bg(move |c| c.status(&sid).map(Msg::Status));
        }
        self.bg(|c| c.jobs().map(Msg::Jobs));
        self.bg(|c| c.system().map(Msg::System));
    }

    fn send(&mut self) {
        let text = self.input.trim().to_string();
        if text.is_empty() || self.stream.is_some() {
            return;
        }
        self.input.clear();
        self.cursor = 0;
        if text.starts_with('/') {
            return self.command(&text);
        }
        self.push(Kind::User, text.clone());
        self.stream = Some(self.c.chat_stream(&self.sid, &text, None));
    }

    fn command(&mut self, t: &str) {
        let p: Vec<&str> = t.split_whitespace().collect();
        match p[0] {
            "/new" => self.new_session(),
            "/compact" => self.compact(),
            "/help" => self.popup = Popup::Help,
            "/model" | "/models" => self.open(Popup::Models),
            "/preset" | "/presets" => self.open(Popup::Presets),
            "/jobs" => self.open(Popup::Jobs),
            "/restart" => self.restart(),
            "/quit" => self.quit = true,
            _ => self.push(Kind::Warn, format!("bilinmeyen komut: {} (F1 yardım)", p[0])),
        }
    }

    fn new_session(&mut self) {
        self.lines.clear();
        self.bg(|c| c.new_session().map(Msg::Session));
    }

    fn restart(&mut self) {
        self.busy_note = "VRAM yeniden ölçülüyor, sunucular yeniden başlıyor…".into();
        self.bg(|c| c.restart_servers().map(|v| {
            let m = &v["models"]["main"];
            Msg::Info(format!("sunucular yeniden başladı: ana model ctx {} · ngl {}{}", m["ctx"], m["ngl"],
                              v["warning"].as_str().map(|w| format!(" — ⚠ {w}")).unwrap_or_default()))
        }));
    }

    fn compact(&mut self) {
        let sid = self.sid.clone();
        self.busy_note = "bağlam sıkıştırılıyor…".into();
        self.bg(move |c| c.compact(&sid).map(|v| Msg::Info(format!("sıkıştırma: {}", v))));
    }

    fn open(&mut self, p: Popup) {
        if p == Popup::Models {
            self.bg(|c| c.models().map(Msg::Models));
        }
        self.list.select(Some(0));
        self.popup = p;
    }

    // ------------------------------------------------------------ olaylar
    fn drain(&mut self) {
        while let Ok(m) = self.rx.try_recv() {
            match m {
                Msg::System(v) => self.system = v,
                Msg::Status(v) => self.status = v,
                Msg::Jobs(v) => self.jobs = v,
                Msg::Models(v) => self.models = v,
                Msg::Session(s) => {
                    self.sid = s;
                    self.push(Kind::Info, format!("yeni oturum {}", self.sid));
                    self.refresh();
                }
                Msg::Info(s) => {
                    self.busy_note.clear();
                    self.push(Kind::Info, s);
                    self.refresh();
                }
                Msg::Err(e) => {
                    self.busy_note.clear();
                    self.push(Kind::Error, e);
                }
            }
        }
        let mut events = vec![];
        if let Some(rx) = &self.stream {
            while let Ok(e) = rx.try_recv() {
                events.push(e);
            }
        }
        for e in events {
            match e {
                Event::Token(t) => self.append(Kind::Assistant, &t),
                Event::Reasoning(t) => {
                    if self.show_reasoning {
                        self.append(Kind::Reasoning, &t)
                    }
                }
                Event::ToolCall { name, args, .. } => self.push(Kind::Tool, format!("⚙ {name} {}", short(&args, 140))),
                Event::ToolResult { preview, score, .. } => {
                    let p: String = preview.replace('\n', " ").chars().take(110).collect();
                    self.push(Kind::Tool, format!("  ↳ {p}"));
                    if score >= 3 {
                        self.push(Kind::Warn, format!("  ⚠ injection skoru {score}"));
                    }
                }
                Event::Confirm { id, name, args, reason } => self.confirm = Some(Confirm { id, name, args, reason }),
                Event::Blocked { name, reason } => self.push(Kind::Error, format!("⛔ {name} engellendi: {reason}")),
                Event::Compaction { mode, before, after } => {
                    self.push(Kind::Info, format!("⟲ bağlam sıkıştırıldı ({mode}): {before} → {after} token"))
                }
                Event::Learning { job, status, message } => self.push(Kind::Info, format!("📚 [{job}] {status}: {message}")),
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

    fn answer_confirm(&mut self, ok: bool) {
        if let Some(cf) = self.confirm.take() {
            self.push(if ok { Kind::Info } else { Kind::Warn },
                      format!("{} {}", if ok { "✔ izin verildi:" } else { "✘ reddedildi:" }, cf.name));
            let sid = self.sid.clone();
            self.bg(move |c| c.confirm(&sid, &cf.id, ok).map(|_| Msg::Status(Value::Null)));
        }
    }

    fn popup_items(&self) -> Vec<(String, Option<String>)> {
        match self.popup {
            Popup::Models => {
                let role = ROLES[self.role_idx];
                let mut v = vec![("(preset varsayılanı)".to_string(), None)];
                for m in self.models["local"].as_array().into_iter().flatten() {
                    let emb = m["embedding"].as_bool() == Some(true);
                    if (role == "embed") != emb || m.get("error").is_some() {
                        continue;
                    }
                    let path = m["path"].as_str().unwrap_or("").to_string();
                    let cur = self.models["current"][role].as_str() == Some(&path);
                    v.push((format!("{} {:44} {:>6} MB  {}", if cur { "●" } else { " " },
                                    m["file"].as_str().unwrap_or(""), m["size_mb"], m["arch"].as_str().unwrap_or("")),
                            Some(path)));
                }
                v
            }
            Popup::Presets => {
                let mut v = vec![("auto  (donanıma göre seç)".to_string(), Some("auto".to_string()))];
                for p in self.system["presets"].as_array().into_iter().flatten() {
                    let name = p["name"].as_str().unwrap_or("");
                    let miss = p["missing"].as_array().map(|a| a.len()).unwrap_or(0);
                    v.push((format!("{} {:5} {}{}", if self.system["preset"] == p["name"] { "●" } else { " " }, name,
                                    p["label"].as_str().unwrap_or(""),
                                    if miss > 0 { format!("  ({miss} model eksik — d: indir)") } else { String::new() }),
                            Some(name.to_string())));
                }
                v
            }
            Popup::Jobs => self.jobs.as_array().into_iter().flatten().map(|j| {
                (format!("{}  {:<18} {:<6} {}", j["id"].as_str().unwrap_or(""), j["status"].as_str().unwrap_or(""),
                         j["decision"].as_str().unwrap_or("-"), j["topic"].as_str().unwrap_or("")),
                 j["id"].as_str().map(String::from))
            }).collect(),
            _ => vec![],
        }
    }

    fn popup_key(&mut self, k: KeyEvent) {
        let n = self.popup_items().len();
        let sel = self.list.selected().unwrap_or(0);
        match k.code {
            KeyCode::Esc | KeyCode::Char('q') => self.popup = Popup::None,
            KeyCode::Down | KeyCode::Char('j') if n > 0 => self.list.select(Some((sel + 1) % n)),
            KeyCode::Up | KeyCode::Char('k') if n > 0 => self.list.select(Some((sel + n - 1) % n)),
            KeyCode::Tab if self.popup == Popup::Models => {
                self.role_idx = (self.role_idx + 1) % 3;
                self.list.select(Some(0));
            }
            KeyCode::Enter => {
                let item = self.popup_items().get(sel).cloned();
                match (&self.popup, item) {
                    (Popup::Models, Some((_, path))) => {
                        let role = ROLES[self.role_idx];
                        self.busy_note = format!("{role} modeli değiştiriliyor, sunucu yeniden başlıyor…");
                        self.bg(move |c| c.select_model(role, path.as_deref()).map(|v| {
                            Msg::Info(format!("{role} → {} (ctx {}, ngl {})",
                                              file_name(v["models"][role]["path"].as_str().unwrap_or("")),
                                              v["models"][role]["ctx"], v["models"][role]["ngl"]))
                        }));
                        self.popup = Popup::None;
                    }
                    (Popup::Presets, Some((_, Some(name)))) => {
                        self.busy_note = format!("preset {name} uygulanıyor, sunucular yeniden başlıyor…");
                        self.bg(move |c| c.select_preset(&name).map(|v| {
                            Msg::Info(v["warning"].as_str().map(String::from)
                                .unwrap_or(format!("preset: {}", v["preset"].as_str().unwrap_or(""))))
                        }));
                        self.popup = Popup::None;
                    }
                    _ => {}
                }
            }
            KeyCode::Char('d') if self.popup == Popup::Presets => {
                if let Some((_, Some(name))) = self.popup_items().get(sel).cloned() {
                    let p = if name == "auto" { None } else { Some(name) };
                    self.bg(move |c| c.download(p.as_deref()).map(|v| Msg::Info(format!("indirme başladı: {}", v["started"]))));
                }
            }
            KeyCode::Char('a') if self.popup == Popup::Jobs => {
                if let Some((_, Some(id))) = self.popup_items().get(sel).cloned() {
                    self.bg(move |c| c.approve_job(&id).map(|v| Msg::Info(format!("CPT onaylandı: {}", v["id"]))));
                }
            }
            KeyCode::Char('r') if self.popup == Popup::Jobs => {
                if let Some((_, Some(id))) = self.popup_items().get(sel).cloned() {
                    self.bg(move |c| c.rollback_job(&id).map(|v| Msg::Info(format!("geri alındı: {}", v["message"]))));
                }
            }
            _ => {}
        }
    }

    fn key(&mut self, k: KeyEvent) {
        let ctrl = k.modifiers.contains(KeyModifiers::CONTROL);
        if ctrl && matches!(k.code, KeyCode::Char('c') | KeyCode::Char('q')) {
            self.quit = true;
            return;
        }
        if self.confirm.is_some() {
            match k.code {
                KeyCode::Char('e') | KeyCode::Char('y') => self.answer_confirm(true),
                KeyCode::Char('h') | KeyCode::Char('n') | KeyCode::Esc => self.answer_confirm(false),
                _ => {}
            }
            return;
        }
        if self.popup != Popup::None {
            return self.popup_key(k);
        }
        match k.code {
            KeyCode::F(1) => self.popup = Popup::Help,
            KeyCode::F(2) => self.open(Popup::Models),
            KeyCode::F(3) => self.open(Popup::Presets),
            KeyCode::F(4) => self.open(Popup::Jobs),
            KeyCode::F(5) => self.refresh(),
            KeyCode::F(6) => self.restart(),
            KeyCode::Char('n') if ctrl => self.new_session(),
            KeyCode::Char('k') if ctrl => self.compact(),
            KeyCode::Char('t') if ctrl => {
                self.show_reasoning = !self.show_reasoning;
                self.push(Kind::Info, format!("düşünceler {}", if self.show_reasoning { "açık" } else { "kapalı" }));
            }
            KeyCode::PageUp => self.scroll_up = self.scroll_up.saturating_add(10),
            KeyCode::PageDown => self.scroll_up = self.scroll_up.saturating_sub(10),
            KeyCode::Enter => self.send(),
            KeyCode::Char(ch) => {
                let at = self.input.char_indices().nth(self.cursor).map(|(i, _)| i).unwrap_or(self.input.len());
                self.input.insert(at, ch);
                self.cursor += 1;
            }
            KeyCode::Backspace if self.cursor > 0 => {
                self.cursor -= 1;
                let at = self.input.char_indices().nth(self.cursor).map(|(i, _)| i).unwrap();
                self.input.remove(at);
            }
            KeyCode::Delete if self.cursor < self.input.chars().count() => {
                let at = self.input.char_indices().nth(self.cursor).map(|(i, _)| i).unwrap();
                self.input.remove(at);
            }
            KeyCode::Left => self.cursor = self.cursor.saturating_sub(1),
            KeyCode::Right => self.cursor = (self.cursor + 1).min(self.input.chars().count()),
            KeyCode::Home => self.cursor = 0,
            KeyCode::End => self.cursor = self.input.chars().count(),
            _ => {}
        }
    }
}

// ================================================================ çizim
fn style(k: Kind) -> Style {
    match k {
        Kind::User => Style::new().fg(Color::Green).add_modifier(Modifier::BOLD),
        Kind::Assistant => Style::new(),
        Kind::Reasoning => Style::new().fg(Color::DarkGray).add_modifier(Modifier::ITALIC),
        Kind::Tool => Style::new().fg(Color::Cyan),
        Kind::Warn => Style::new().fg(Color::Yellow),
        Kind::Info => Style::new().fg(Color::Magenta),
        Kind::Error => Style::new().fg(Color::Red),
    }
}

fn centered(area: Rect, w: u16, h: u16) -> Rect {
    let w = w.min(area.width.saturating_sub(2));
    let h = h.min(area.height.saturating_sub(2));
    Rect { x: area.x + (area.width - w) / 2, y: area.y + (area.height - h) / 2, width: w, height: h }
}

fn block(title: &str) -> Block<'_> {
    Block::new().borders(Borders::ALL).border_type(BorderType::Rounded).title(Span::styled(
        format!(" {title} "), Style::new().fg(Color::Cyan).add_modifier(Modifier::BOLD)))
}

fn draw(f: &mut Frame, app: &mut App) {
    let rows = Layout::new(Direction::Vertical, [Constraint::Length(1), Constraint::Min(5), Constraint::Length(3)])
        .split(f.area());
    // üst çubuk
    let g = &app.system["gpu"];
    let main = file_name(app.system["models"]["main"]["path"].as_str().unwrap_or("?"));
    let mut top = vec![
        Span::styled(" SLLH ", Style::new().bg(Color::Cyan).fg(Color::Black).bold()),
        Span::raw(format!(" preset {} │ {} {}/{} MB │ {} ", app.system["preset"].as_str().unwrap_or("?"),
                          g["name"].as_str().unwrap_or("?"), g["free_mb"], g["vram_mb"], main)),
    ];
    if app.system["warning"].is_string() {
        top.push(Span::styled(" ⚠ VRAM kısıtlı (F6) ", Style::new().bg(Color::Yellow).fg(Color::Black)));
    }
    if app.status["suspicious"].as_bool() == Some(true) {
        top.push(Span::styled(" ⚠ ŞÜPHELİ İÇERİK ", Style::new().bg(Color::Red).fg(Color::White)));
    } else if app.status["tainted"].as_bool() == Some(true) {
        top.push(Span::styled(" dış içerik ", Style::new().bg(Color::Yellow).fg(Color::Black)));
    }
    f.render_widget(Line::from(top), rows[0]);

    let cols = Layout::new(Direction::Horizontal, [Constraint::Min(40), Constraint::Length(40)]).split(rows[1]);
    // sohbet
    let mut text = Text::default();
    for l in &app.lines {
        let prefix = match l.kind { Kind::User => "› ", Kind::Assistant => "", _ => "" };
        for (i, part) in l.text.split('\n').enumerate() {
            let p = if i == 0 { prefix } else { "  " };
            text.lines.push(Line::styled(format!("{p}{part}"), style(l.kind)));
        }
        if matches!(l.kind, Kind::Assistant | Kind::User) {
            text.lines.push(Line::raw(""));
        }
    }
    let streaming = app.stream.is_some();
    let title = if streaming { "Sohbet · yazıyor…".to_string() } else { format!("Sohbet · {}", app.sid) };
    let para = Paragraph::new(text).wrap(Wrap { trim: false });
    let inner_h = cols[0].height.saturating_sub(2);
    let total = para.line_count(cols[0].width.saturating_sub(2)) as u16;
    let max_up = total.saturating_sub(inner_h);
    app.scroll_up = app.scroll_up.min(max_up);
    let offset = max_up - app.scroll_up;
    f.render_widget(para.block(block(&title)).scroll((offset, 0)), cols[0]);

    // yan panel
    let side = Layout::new(Direction::Vertical, [Constraint::Length(3), Constraint::Length(8), Constraint::Min(4)])
        .split(cols[1]);
    let r = ctx_ratio(&app.status);
    let gcol = if r > 0.7 { Color::Red } else if r > 0.5 { Color::Yellow } else { Color::Green };
    f.render_widget(Gauge::default().block(block("Bağlam")).gauge_style(Style::new().fg(gcol)).ratio(r)
        .label(format!("{}/{}", app.status["tokens"], app.status["ctx"])), side[0]);
    let mut ml = vec![];
    for role in ROLES {
        let m = &app.system["models"][role];
        ml.push(Line::from(vec![
            Span::styled(format!("{role:7} "), Style::new().fg(Color::Cyan)),
            Span::raw(file_name(m["path"].as_str().unwrap_or("?")).chars().take(30).collect::<String>()),
        ]));
        ml.push(Line::styled(format!("        ctx {} · ngl {} · {:.1} GB", m["ctx"], m["ngl"],
                                     m["est_vram_mb"].as_f64().unwrap_or(0.0) / 1024.0),
                             Style::new().fg(Color::DarkGray)));
    }
    f.render_widget(Paragraph::new(ml).block(block("Modeller (F2)")), side[1]);
    let jobs: Vec<ListItem> = app.jobs.as_array().into_iter().flatten().take(12).map(|j| {
        let st = j["status"].as_str().unwrap_or("");
        let col = match st { "done" => Color::Green, "rejected" | "rejected_by_eval" | "failed" => Color::Red,
                             "awaiting_approval" => Color::Yellow, _ => Color::Gray };
        ListItem::new(vec![
            Line::from(vec![Span::styled(format!("{} ", j["id"].as_str().unwrap_or("")), Style::new().fg(col)),
                            Span::raw(j["topic"].as_str().unwrap_or("").chars().take(24).collect::<String>())]),
            Line::styled(format!("  {st} · {}", j["decision"].as_str().unwrap_or("-")), Style::new().fg(Color::DarkGray)),
        ])
    }).collect();
    f.render_widget(List::new(jobs).block(block("Öğrenme (F4)")), side[2]);

    // giriş
    let hint = if !app.busy_note.is_empty() { app.busy_note.clone() }
        else { "Enter gönder · F1 yardım · F2 model · F3 preset · Ctrl+C çık".into() };
    f.render_widget(Paragraph::new(app.input.as_str()).block(block(&hint)), rows[2]);
    if app.popup == Popup::None && app.confirm.is_none() {
        let before: String = app.input.chars().take(app.cursor).collect();
        let w = ratatui::text::Line::raw(before).width() as u16;
        f.set_cursor_position((rows[2].x + 1 + w.min(rows[2].width.saturating_sub(3)), rows[2].y + 1));
    }

    // açılır pencereler
    if let Some(cf) = &app.confirm {
        let area = centered(f.area(), 72, 14);
        f.render_widget(Clear, area);
        let body = Text::from(vec![
            Line::styled(format!("Araç: {}", cf.name), Style::new().bold()),
            Line::styled(format!("Neden: {}", cf.reason), Style::new().fg(Color::Yellow)),
            Line::raw(""),
            Line::raw(serde_json::to_string_pretty(&cf.args).unwrap_or_default()),
            Line::raw(""),
            Line::styled("[e] izin ver    [h / Esc] reddet", Style::new().fg(Color::Cyan).bold()),
        ]);
        f.render_widget(Paragraph::new(body).wrap(Wrap { trim: false })
            .block(block("ONAY GEREKİYOR").border_style(Style::new().fg(Color::Yellow))), area);
    }
    match app.popup {
        Popup::Help => {
            let area = centered(f.area(), 64, 18);
            f.render_widget(Clear, area);
            let help = "F1  bu yardım\nF2  model seç (Tab: rol değiştir, Enter: uygula)\nF3  preset seç (Enter: uygula, d: eksikleri indir)\nF4  öğrenme işleri (a: CPT onayla, r: geri al)\nF5  yenile\nF6  VRAM'i yeniden ölç, sunucuları yeniden başlat\nCtrl+N  yeni oturum\nCtrl+K  bağlamı sıkıştır\nCtrl+T  model düşüncelerini göster/gizle\nPgUp/PgDn  sohbeti kaydır (fare tekerleği de olur)\nCtrl+C  çık\n\nKomutlar: /new /compact /model /preset /jobs /restart /quit";
            f.render_widget(Paragraph::new(help).block(block("Yardım (Esc)")), area);
        }
        Popup::Models | Popup::Presets | Popup::Jobs => {
            let area = centered(f.area(), 96, 20);
            f.render_widget(Clear, area);
            let title = match app.popup {
                Popup::Models => format!("Model seç · rol: [{}]  (Tab rol · Enter uygula · Esc)", ROLES[app.role_idx]),
                Popup::Presets => "Preset seç (Enter uygula · d indir · Esc)".into(),
                _ => "Öğrenme işleri (a CPT onayla · r geri al · Esc)".into(),
            };
            let items: Vec<ListItem> = app.popup_items().into_iter().map(|(l, _)| ListItem::new(l)).collect();
            let empty = items.is_empty();
            let list = List::new(items).block(block(&title))
                .highlight_style(Style::new().bg(Color::Cyan).fg(Color::Black)).highlight_symbol("▶ ");
            f.render_stateful_widget(list, area, &mut app.list);
            if empty {
                f.render_widget(Paragraph::new("  (boş)"), Rect { y: area.y + 1, height: 1, ..area });
            }
        }
        Popup::None => {}
    }
}

/// Backend hazır olana kadar bekle; ilk kurulum gerekiyorsa sor ve ilerlemeyi göster.
/// false: kullanıcı çıktı veya backend kapandı.
fn wait_backend(term: &mut DefaultTerminal, app: &mut App, proc: &mut Option<BackendProc>) -> std::io::Result<bool> {
    let started = Instant::now();
    let mut info = Value::Null;
    let mut fatal: Option<String> = None;
    loop {
        if fatal.is_none() {
            if let Some(p) = proc.as_mut() {
                fatal = p.exited();
            }
        }
        let h = app.c.health().ok();
        let mut lines: Vec<Line> = vec![];
        let mut can_start = false;
        if let Some(err) = &fatal {
            lines.push(Line::styled("Backend kapandı", Style::new().fg(Color::Red).bold()));
            lines.extend(err.lines().skip(1).map(|l| Line::raw(l.to_string())));
            lines.push(Line::styled("Çıkmak için bir tuşa bas", Style::new().fg(Color::DarkGray)));
        } else if let Some(v) = &h {
            if v["main"].as_bool() == Some(true) {
                return Ok(true);
            }
            let st = &v["setup"];
            if st["running"].as_bool() == Some(true) {
                lines.push(Line::styled("İlk kurulum sürüyor…", Style::new().fg(Color::Cyan).bold()));
                lines.push(Line::raw(setup_line(st)));
                if let (Some(d), Some(t)) = (st["done"].as_f64(), st["total"].as_f64()) {
                    if t > 0.0 {
                        let w = 50usize;
                        let fill = ((d / t) * w as f64) as usize;
                        lines.push(Line::raw(format!("[{}{}]", "█".repeat(fill.min(w)), "·".repeat(w - fill.min(w)))));
                    }
                }
            } else if st["stage"] == "error" {
                lines.push(Line::styled("Kurulum başarısız", Style::new().fg(Color::Red).bold()));
                lines.push(Line::raw(st["error"].as_str().unwrap_or("").to_string()));
                lines.push(Line::styled("Enter: tekrar dene · Ctrl+C: çık", Style::new().fg(Color::Cyan)));
                can_start = true;
            } else if let Some(err) = v["error"].as_str() {
                app.push(Kind::Error, format!("sunucular başlatılamadı: {err} (F6 ile yeniden dene)"));
                return Ok(true);
            } else if v["setup_needed"].is_string() {
                if info.is_null() {
                    info = app.c.setup_info().unwrap_or(Value::Null);
                }
                lines.push(Line::styled("İlk kurulum gerekli", Style::new().fg(Color::Yellow).bold()));
                lines.push(Line::raw(format!("GPU: {} ({})   preset: {}", info["gpu"]["name"].as_str().unwrap_or("?"),
                                             info["gpu"]["backend"].as_str().unwrap_or("?"), info["preset"].as_str().unwrap_or("?"))));
                if info["llama_server"].is_null() {
                    lines.push(Line::raw("· llama.cpp (GPU'ya uygun hazır sürüm)"));
                }
                for m in info["missing_models"].as_array().into_iter().flatten() {
                    lines.push(Line::raw(format!("· model: {}", m.as_str().unwrap_or(""))));
                }
                lines.push(Line::raw(""));
                lines.push(Line::styled("Enter: indir ve kur · Ctrl+C: çık", Style::new().fg(Color::Cyan)));
                can_start = true;
            } else {
                lines.push(Line::raw(format!("llama.cpp sunucuları başlatılıyor… ({} sn)", started.elapsed().as_secs())));
            }
        } else {
            lines.push(Line::raw(format!("backend bekleniyor {} … ({} sn)", app.c.base, started.elapsed().as_secs())));
        }
        let h_lines = lines.len() as u16 + 2;
        term.draw(|f| {
            let a = centered(f.area(), 76, h_lines.max(3));
            f.render_widget(Clear, a);
            f.render_widget(Paragraph::new(lines.clone()).wrap(Wrap { trim: false }).block(block("SLLH")), a);
        })?;
        if event::poll(Duration::from_millis(500))? {
            if let CEvent::Key(k) = event::read()? {
                if k.kind != KeyEventKind::Press {
                    continue;
                }
                if fatal.is_some() || (k.code == KeyCode::Char('c') && k.modifiers.contains(KeyModifiers::CONTROL)) {
                    return Ok(false);
                }
                if k.code == KeyCode::Enter && can_start {
                    let _ = app.c.start_setup();
                }
            }
        }
    }
}

fn run(term: &mut DefaultTerminal, mut app: App, proc: &mut Option<BackendProc>) -> std::io::Result<()> {
    if !wait_backend(term, &mut app, proc)? {
        return Ok(());
    }
    app.new_session();
    app.push(Kind::Info, "SLLH TUI — F1 yardım");
    while !app.quit {
        app.drain();
        if app.last_refresh.elapsed() > Duration::from_secs(5) && app.stream.is_none() {
            app.refresh();
        }
        term.draw(|f| draw(f, &mut app))?;
        if event::poll(Duration::from_millis(40))? {
            match event::read()? {
                CEvent::Key(k) if k.kind == KeyEventKind::Press => app.key(k),
                CEvent::Mouse(m) => match m.kind {
                    MouseEventKind::ScrollUp => app.scroll_up = app.scroll_up.saturating_add(3),
                    MouseEventKind::ScrollDown => app.scroll_up = app.scroll_up.saturating_sub(3),
                    _ => {}
                },
                CEvent::Paste(s) => {
                    for ch in s.chars().filter(|c| *c != '\r') {
                        app.key(KeyEvent::new(KeyCode::Char(if ch == '\n' { ' ' } else { ch }), KeyModifiers::NONE));
                    }
                }
                _ => {}
            }
        }
    }
    Ok(())
}

fn main() -> std::io::Result<()> {
    let client = Client::from_env();
    let mut backend = match ensure_backend(&client) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(1);
        }
    };
    let app = App::new(client);
    let mut term = ratatui::init();
    execute!(std::io::stdout(), crossterm::event::EnableMouseCapture, crossterm::event::EnableBracketedPaste)?;
    let res = run(&mut term, app, &mut backend);
    execute!(std::io::stdout(), crossterm::event::DisableMouseCapture, crossterm::event::DisableBracketedPaste)?;
    ratatui::restore();
    let _ = terminal::disable_raw_mode();
    if backend.is_some() {
        eprintln!("backend kapatılıyor…");
    }
    drop(backend);
    res
}
