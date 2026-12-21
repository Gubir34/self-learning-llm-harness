"""PyInstaller giriş noktası: sllh-server."""
import sys

# Windows'ta yönlendirilmiş konsol çıktısı cp1252 olur ve Türkçe karakterlerde (ı, ş, ğ) çöker.
for stream in (sys.stdout, sys.stderr):
    if stream is not None and hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8", errors="replace")

from harness.server import main  # noqa: E402

if __name__ == "__main__":
    main()
