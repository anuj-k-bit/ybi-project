"""Cross-platform supervisor for `make app` (starts API + Streamlit UI, stops both on Ctrl+C)."""

from __future__ import annotations

import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def main() -> int:
    """Launch uvicorn and streamlit side-by-side and terminate both on interrupt."""
    api_host = os.getenv("HOST", "127.0.0.1")
    api_port = os.getenv("PORT", "8000")
    ui_port = os.getenv("UI_PORT", "8501")
    app_path = Path(__file__).resolve().parent / "app.py"

    env = os.environ.copy()
    env.setdefault("API_URL", f"http://{api_host}:{api_port}")

    api_proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "bondengine_api.main:create_app",
            "--factory",
            "--host",
            api_host,
            "--port",
            api_port,
        ],
        env=env,
    )
    ui_proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(app_path),
            "--server.address",
            api_host,
            "--server.port",
            ui_port,
        ],
        env=env,
    )

    def _shutdown(*_args: object) -> None:
        for proc in (ui_proc, api_proc):
            if proc.poll() is None:
                proc.terminate()
        for proc in (ui_proc, api_proc):
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()

    signal.signal(signal.SIGINT, lambda *a: (_shutdown(), sys.exit(0)))
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, lambda *a: (_shutdown(), sys.exit(0)))

    try:
        while True:
            if api_proc.poll() is not None or ui_proc.poll() is not None:
                break
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        _shutdown()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
