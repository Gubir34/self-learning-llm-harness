"""Backend'i PyInstaller ile tek klasörlük bir programa çevirir: dist/sllh-server/sllh-server[.exe]

    python packaging/build_server.py        (backend'in bağımlılıkları + pyinstaller kurulu olmalı)

Çıktı, istemcilerin yanına `sllh-server/` klasörü olarak konur; istemciler onu kendileri başlatır.
"""
import os
import sys
from pathlib import Path

import PyInstaller.__main__

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build" / "pyi"
sep = os.pathsep


def data(src: str, dest: str) -> str:
    return f"{ROOT / src}{sep}{dest}"


PyInstaller.__main__.run([
    str(ROOT / "backend" / "sllh_server.py"),
    "--name", "sllh-server",
    "--onedir", "--console", "--noconfirm", "--clean",
    "--distpath", str(ROOT / "dist"),
    "--workpath", str(BUILD),
    "--specpath", str(BUILD),
    "--paths", str(ROOT / "backend"),
    "--add-data", data("config.toml", "."),
    "--add-data", data("data/eval_retention.jsonl", "data"),
    "--collect-submodules", "harness",
    "--collect-submodules", "uvicorn",
    "--hidden-import", "harness.learning.pipeline",
    "--hidden-import", "harness.learning.auditor",
    "--exclude-module", "tkinter",
    "--exclude-module", "pytest",
])
exe = ROOT / "dist" / "sllh-server" / ("sllh-server.exe" if sys.platform == "win32" else "sllh-server")
print(f"\nhazır: {exe}")
