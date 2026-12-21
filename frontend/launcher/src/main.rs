//! sllh başlatıcı: doğru istemciyi açar. Terminalden argümansız -> TUI, kısayoldan/çift tıkla -> GUI.
use sllh_core::{exe_dir, server_command, Client, EXE};
use std::io::IsTerminal;
use std::process::{Command, ExitCode};

const HELP: &str = "SLLH — Self-Learning LLM Harness

kullanım: sllh [komut]
  (boş)            terminalde TUI, kısayoldan açılınca GUI
  tui              terminal arayüzü (Claude Code benzeri)
  gui | -gui       masaüstü penceresi
  cli | -cli       satır istemcisi
  setup            llama.cpp ve modelleri indir (ilk kurulum)
  server           backend'i ön planda çalıştır
  status           backend ve modellerin durumu
  stop             çalışan backend'i kapat
  help             bu yardım

ortam: HARNESS_URL (varsayılan http://127.0.0.1:8765), SLLH_HOME (veri klasörü)";

fn run_client(name: &str, args: &[String]) -> ExitCode {
    let bin = exe_dir().join(format!("sllh-{name}{EXE}"));
    if !bin.is_file() {
        eprintln!("bulunamadı: {}", bin.display());
        return ExitCode::from(1);
    }
    match Command::new(&bin).args(args).status() {
        Ok(s) if s.success() => ExitCode::SUCCESS,
        Ok(s) => ExitCode::from(s.code().unwrap_or(1).clamp(1, 255) as u8),
        Err(e) => {
            eprintln!("{} başlatılamadı: {e}", bin.display());
            ExitCode::from(1)
        }
    }
}

fn run_server(extra: &[&str], args: &[String]) -> ExitCode {
    let Some(mut cmd) = server_command() else {
        eprintln!("backend bulunamadı (sllh-server ya da geliştirme ortamı backend/.venv yok)");
        return ExitCode::from(1);
    };
    match cmd.args(extra).args(args).status() {
        Ok(s) if s.success() => ExitCode::SUCCESS,
        _ => ExitCode::from(1),
    }
}

fn status(c: &Client) -> ExitCode {
    let h = match c.health() {
        Ok(h) => h,
        Err(_) => {
            println!("backend: kapalı ({})", c.base);
            return ExitCode::SUCCESS;
        }
    };
    if h["setup_needed"].is_string() {
        println!("backend: çalışıyor, ilk kurulum gerekli (sllh setup)");
    }
    if let Ok(s) = c.system() {
        let g = &s["gpu"];
        println!("backend: çalışıyor  |  preset {}  |  {}  boş {}/{} MB", s["preset"].as_str().unwrap_or("?"),
                 g["name"].as_str().unwrap_or("?"), g["free_mb"], g["vram_mb"]);
        for r in ["main", "auditor", "embed"] {
            let m = &s["models"][r];
            let file = m["path"].as_str().unwrap_or("").rsplit(['/', '\\']).next().unwrap_or("");
            let up = h[r].as_bool() == Some(true);
            println!("  {r:8} {file:44} ctx {:<6} ngl {:<4} {}", m["ctx"], m["ngl"], if up { "●" } else { "○" });
        }
        if let Some(w) = s["warning"].as_str() {
            println!("  ⚠ {w}");
        }
    }
    ExitCode::SUCCESS
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let rest = if args.is_empty() { &args[..] } else { &args[1..] };
    match args.first().map(String::as_str) {
        None => {
            let interactive = std::io::stdin().is_terminal() && std::io::stdout().is_terminal();
            run_client(if interactive { "tui" } else { "gui" }, &[])
        }
        Some("tui" | "-tui" | "--tui" | "-t") => run_client("tui", rest),
        Some("gui" | "-gui" | "--gui" | "-g") => run_client("gui", rest),
        Some("cli" | "-cli" | "--cli" | "-c") => run_client("cli", rest),
        Some("setup" | "-setup" | "--setup") => run_server(&["--setup"], rest),
        Some("server" | "-server" | "--server") => run_server(&[], rest),
        Some("status" | "-status" | "--status") => status(&Client::from_env()),
        Some("stop" | "-stop" | "--stop") => match Client::from_env().shutdown() {
            Ok(_) => {
                println!("backend kapatılıyor");
                ExitCode::SUCCESS
            }
            Err(_) => {
                println!("backend zaten kapalı");
                ExitCode::SUCCESS
            }
        },
        Some("help" | "-h" | "--help") => {
            println!("{HELP}");
            ExitCode::SUCCESS
        }
        Some("version" | "-V" | "--version") => {
            println!("sllh {}", env!("CARGO_PKG_VERSION"));
            ExitCode::SUCCESS
        }
        Some(other) => {
            eprintln!("bilinmeyen komut: {other}\n\n{HELP}");
            ExitCode::from(2)
        }
    }
}
