"""SLLH paketleyici. CI'da ve yerelde aynı şekilde çalışır.

    python packaging/package.py stage   --target <rust-target>      # dist/stage/SLLH klasörünü hazırla
    python packaging/package.py archive --name sllh-0.2.0-linux-x86_64       # .tar.gz (Windows'ta .zip)
    python packaging/package.py sh      --name sllh-0.2.0-linux-x86_64       # kendi kendini açan .sh yükleyici
    python packaging/package.py appimage --name sllh-0.2.0-linux-x86_64 --tool appimagetool
    python packaging/package.py dmg     --name sllh-0.2.0-macos-arm64 --version 0.2.0

Önce: backend (packaging/build_server.py -> dist/sllh-server) ve Rust istemcileri derlenmiş olmalı.
Paket düzeni (tüm platformlarda aynı):
    SLLH/
      sllh, sllh-tui, sllh-gui, sllh-cli   (+ .exe)
      sllh-server/                          (PyInstaller, Python gerekmez)
      llama.cpp/bin/llama-server            (yalnızca Intel Mac paketinde)
      README.md, LICENSE, sllh.png
"""
import argparse
import os
import platform
import shutil
import stat
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist"
STAGE = DIST / "stage" / "SLLH"
OUT = DIST / "packages"
EXE = ".exe" if os.name == "nt" else ""
BINS = ["sllh", "sllh-tui", "sllh-gui", "sllh-cli"]


def stage(target: str | None) -> None:
    rel = ROOT / "frontend" / "target" / (target or "") / "release"
    if STAGE.exists():
        shutil.rmtree(STAGE)
    STAGE.mkdir(parents=True)
    for b in BINS:
        src = rel / f"{b}{EXE}"
        if not src.is_file():
            sys.exit(f"eksik: {src} (önce cargo build --release)")
        shutil.copy2(src, STAGE / src.name)
    server = DIST / "sllh-server"
    if not server.is_dir():
        sys.exit("eksik: dist/sllh-server (önce python packaging/build_server.py)")
    shutil.copytree(server, STAGE / "sllh-server", symlinks=True)
    # İsteğe bağlı gömülü llama.cpp (Intel Mac: hazır sürüm yok, CI'da derlenip dist/llama.cpp'ye konur)
    if (DIST / "llama.cpp").is_dir():
        shutil.copytree(DIST / "llama.cpp", STAGE / "llama.cpp", symlinks=True)
    for f in ("README.md", "LICENSE"):
        shutil.copy2(ROOT / f, STAGE / f)
    shutil.copy2(ROOT / "packaging" / "icons" / "sllh.png", STAGE / "sllh.png")
    print(f"stage: {STAGE}")


def _tar(path: Path) -> None:
    with tarfile.open(path, "w:gz") as t:
        t.add(STAGE, arcname="SLLH")


def archive(name: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        path = OUT / f"{name}.zip"
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            for p in STAGE.rglob("*"):
                z.write(p, Path("SLLH") / p.relative_to(STAGE))
    else:
        path = OUT / f"{name}.tar.gz"
        _tar(path)
    print(f"arşiv: {path} ({path.stat().st_size // 2**20} MB)")
    return path


def sh_installer(name: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    payload = DIST / "payload.tar.gz"
    _tar(payload)
    path = OUT / f"{name}.sh"
    with open(path, "wb") as f:
        f.write((ROOT / "packaging" / "installer_header.sh").read_bytes())
        f.write(payload.read_bytes())
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    payload.unlink()
    print(f"yükleyici: {path} ({path.stat().st_size // 2**20} MB)")
    return path


def appimage(name: str, tool: str) -> Path:
    appdir = DIST / "SLLH.AppDir"
    if appdir.exists():
        shutil.rmtree(appdir)
    shutil.copytree(STAGE, appdir / "usr" / "bin", symlinks=True)
    (appdir / "AppRun").write_text(
        '#!/bin/sh\nHERE="$(dirname "$(readlink -f "$0")")"\nexec "$HERE/usr/bin/sllh" "$@"\n', encoding="utf-8")
    (appdir / "AppRun").chmod(0o755)
    (appdir / "sllh.desktop").write_text(
        "[Desktop Entry]\nType=Application\nName=SLLH\nGenericName=Self-Learning LLM Harness\n"
        "Comment=Yerel LLM ajanı\nExec=sllh\nIcon=sllh\nTerminal=false\nCategories=Development;Utility;\n",
        encoding="utf-8")
    shutil.copy2(ROOT / "packaging" / "icons" / "sllh.png", appdir / "sllh.png")
    shutil.copy2(ROOT / "packaging" / "icons" / "sllh.png", appdir / ".DirIcon")
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.AppImage"
    env = {**os.environ, "ARCH": "x86_64" if platform.machine() in ("x86_64", "AMD64") else "aarch64",
           "APPIMAGE_EXTRACT_AND_RUN": "1"}
    subprocess.run([tool, "--no-appstream", str(appdir), str(path)], check=True, env=env)
    print(f"AppImage: {path} ({path.stat().st_size // 2**20} MB)")
    return path


def dmg(name: str, version: str) -> Path:
    app = DIST / "dmg" / "SLLH.app"
    if app.parent.exists():
        shutil.rmtree(app.parent)
    # Uygulama dosyaları Resources altında: codesign, MacOS/ içindeki kod dışı klasörleri
    # (ör. numpy-*.dist-info) bozuk paket sayıp reddediyor.
    res = app / "Contents" / "Resources"
    shutil.copytree(STAGE, res / "SLLH", symlinks=True)
    shutil.copy2(ROOT / "packaging" / "icons" / "sllh.icns", res / "sllh.icns")
    macos = app / "Contents" / "MacOS"
    macos.mkdir(parents=True)
    (macos / "sllh").write_text(
        '#!/bin/sh\n# Finder\'dan açılınca terminal yok -> sllh GUI\'yi açar\n'
        'DIR="$(cd "$(dirname "$0")/../Resources/SLLH" && pwd)"\nexec "$DIR/sllh" "$@"\n', encoding="utf-8")
    (macos / "sllh").chmod(0o755)
    (app / "Contents" / "Info.plist").write_text(f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleName</key><string>SLLH</string>
  <key>CFBundleDisplayName</key><string>SLLH</string>
  <key>CFBundleIdentifier</key><string>io.github.gubir34.sllh</string>
  <key>CFBundleVersion</key><string>{version}</string>
  <key>CFBundleShortVersionString</key><string>{version}</string>
  <key>CFBundleExecutable</key><string>sllh</string>
  <key>CFBundleIconFile</key><string>sllh</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>LSMinimumSystemVersion</key><string>12.0</string>
  <key>NSHighResolutionCapable</key><true/>
</dict></plist>
""", encoding="utf-8")
    # İçteki Mach-O programlar zaten ad-hoc imzalı (rustc bağlayıcısı, PyInstaller). Paketi de ad-hoc
    # mühürle; notarize edilmediği için Gatekeeper yine de ilk açılışta onay ister (README).
    r = subprocess.run(["codesign", "--force", "--sign", "-", str(app)], capture_output=True, text=True)
    print("codesign:", "tamam" if r.returncode == 0 else f"atlandı ({r.stderr.strip()[:200]})")
    os.symlink("/Applications", app.parent / "Applications")
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.dmg"
    subprocess.run(["hdiutil", "create", "-volname", "SLLH", "-srcfolder", str(app.parent),
                    "-ov", "-format", "UDZO", str(path)], check=True)
    print(f"dmg: {path} ({path.stat().st_size // 2**20} MB)")
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["stage", "archive", "sh", "appimage", "dmg"])
    ap.add_argument("--target")
    ap.add_argument("--name")
    ap.add_argument("--tool", default="appimagetool")
    ap.add_argument("--version", default="0.0.0")
    a = ap.parse_args()
    if a.cmd == "stage":
        stage(a.target)
    elif a.cmd == "archive":
        archive(a.name)
    elif a.cmd == "sh":
        sh_installer(a.name)
    elif a.cmd == "appimage":
        appimage(a.name, a.tool)
    elif a.cmd == "dmg":
        dmg(a.name, a.version)


if __name__ == "__main__":
    main()
