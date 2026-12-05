"""Launch the research dashboard in a native Windows desktop window."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


def _resource_path(name: str) -> Path:
    root = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    return root / name


def _child_command() -> list[str]:
    if getattr(sys, "frozen", False):
        return [sys.executable, "--streamlit-child"]
    return [sys.executable, str(Path(__file__).resolve()), "--streamlit-child"]


def _run_streamlit_child() -> None:
    if getattr(sys, "frozen", False):
        log_dir = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "HydroponicMonitor" / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        child_log = (log_dir / "streamlit-server.log").open("a", encoding="utf-8", buffering=1)
        sys.stdout = child_log
        sys.stderr = child_log

    from streamlit.web import bootstrap

    app_path = _resource_path("app.py")
    if not app_path.is_file():
        raise FileNotFoundError(f"Dashboard entry point was not found: {app_path}")
    port = os.environ.get("HYDROPONIC_MONITOR_PORT")
    if not port:
        raise RuntimeError("The desktop launcher did not provide a local server port.")
    flag_options = {
        "server_address": "127.0.0.1",
        "server_port": int(port),
        "server_headless": True,
        "server_fileWatcherType": "none",
        "browser_gatherUsageStats": False,
        "global_developmentMode": False,
    }
    bootstrap.load_config_options(flag_options)
    bootstrap.run(str(app_path), False, [], flag_options)


def _available_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        return int(listener.getsockname()[1])


def _wait_for_server(process: subprocess.Popen[bytes], url: str, timeout: float = 60) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"The dashboard server exited unexpectedly (exit code {process.returncode}).")
        try:
            with urllib.request.urlopen(url, timeout=1) as response:
                if response.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError, OSError):
            time.sleep(0.25)
    raise TimeoutError("The dashboard server did not become ready within 60 seconds.")


def _run_desktop() -> int:
    try:
        import webview
    except ImportError as error:
        raise RuntimeError("Desktop dependencies are missing. Install requirements.txt and try again.") from error

    port = _available_port()
    url = f"http://127.0.0.1:{port}"
    log_dir = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "HydroponicMonitor" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "desktop-app.log"
    environment = os.environ.copy()
    environment["HYDROPONIC_MONITOR_PORT"] = str(port)

    with log_path.open("a", encoding="utf-8") as log_file:
        process = subprocess.Popen(
            _child_command(),
            stdin=subprocess.DEVNULL,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            env=environment,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            _wait_for_server(process, url)
            window = webview.create_window(
                "Hydroponic Sensor–Crop Consistency Monitor",
                url,
                width=1440,
                height=960,
                min_size=(960, 680),
                text_select=True,
            )
            window.events.closed += lambda: process.terminate() if process.poll() is None else None
            webview.start(debug=False)
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)

    return 0


def main() -> int:
    if "--streamlit-child" in sys.argv[1:]:
        _run_streamlit_child()
        return 0
    try:
        return _run_desktop()
    except Exception as error:
        message = f"{error}\n\nDesktop app log: {Path(os.environ.get('LOCALAPPDATA', Path.home())) / 'HydroponicMonitor' / 'logs' / 'desktop-app.log'}"
        try:
            import tkinter
            from tkinter import messagebox

            root = tkinter.Tk()
            root.withdraw()
            messagebox.showerror("Hydroponic Monitor could not start", message)
            root.destroy()
        except Exception:
            print(message, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
