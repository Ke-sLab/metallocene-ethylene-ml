#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Launch Waitress + one screening worker from a single terminal.

Keep this script at the project root next to app.py; server modules live in server/:
    conda activate web_new
    python start_platform.py

No changes to prediction logic or model files. The two child processes receive
JOB_MODE=async and use the *same* Python interpreter, directory and queue DB.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import importlib.util

PROJECT = Path(__file__).resolve().parent
PORT = int(os.environ.get("WEB_PORT", "5000"))  # match server/run_waitress.py
HEALTH_URL = f"http://127.0.0.1:{PORT}/api/health"


class LogSink:
    def __init__(self, folder: Path):
        folder.mkdir(parents=True, exist_ok=True)
        suffix = dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self.paths = {
            label: folder / f"{suffix}_{label.lower()}.log"
            for label in ("LAUNCHER", "WORKER", "WEB")
        }
        self.files = {name: path.open("a", encoding="utf-8", buffering=1)
                      for name, path in self.paths.items()}
        self.lock = threading.Lock()

    def write(self, label: str, message: str):
        text = f"{dt.datetime.now():%Y-%m-%d %H:%M:%S} [{label}] {message.rstrip()}"
        with self.lock:
            print(text, flush=True)
            self.files[label].write(text + "\n")
            if label != "LAUNCHER":
                self.files["LAUNCHER"].write(text + "\n")

    def close(self):
        for file in self.files.values():
            file.close()


def port_in_use(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.5):
            return True
    except OSError:
        return False


def spawn(script: str, env: dict[str, str]) -> subprocess.Popen:
    options = {"cwd": str(PROJECT), "env": env,
               "stdout": subprocess.PIPE, "stderr": subprocess.STDOUT,
               "text": True, "encoding": "utf-8", "errors": "replace",
               "bufsize": 1}
    if os.name == "nt":
        options["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        options["start_new_session"] = True
    return subprocess.Popen([sys.executable, "-u", "-m", script], **options)


def capture(proc: subprocess.Popen, label: str, sink: LogSink,
            ready: threading.Event | None = None):
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            sink.write(label, line)
            if ready is not None and "Screening worker ready" in line:
                ready.set()
    except Exception as exc:
        sink.write("LAUNCHER", f"Cannot read {label} output: {exc}")


def await_worker(proc: subprocess.Popen, ready: threading.Event, timeout: float):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if ready.is_set():
            return
        if proc.poll() is not None:
            raise RuntimeError(f"Worker exited with code {proc.returncode}; check worker log.")
        time.sleep(0.2)
    raise TimeoutError("Worker did not report ready in time. Check its log.")


def await_web(proc: subprocess.Popen, timeout: float) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Web server exited with code {proc.returncode}; check web log.")
        try:
            with urllib.request.urlopen(HEALTH_URL, timeout=1.5) as reply:
                status = json.loads(reply.read().decode("utf-8"))
            if not status.get("ok"):
                raise RuntimeError(f"Health check rejected: {status}")
            if status.get("job_mode") != "async":
                raise RuntimeError(f"Web did not use async mode: {status.get('job_mode')!r}")
            if status.get("deployment_ready") is False:
                raise RuntimeError(
                    "Model setup is incomplete: " + "; ".join(status.get("setup_items", []))
                )
            return status
        except (OSError, TimeoutError, urllib.error.URLError, ValueError):
            time.sleep(0.35)
    raise TimeoutError("Web health check timed out; check web log and port 5000.")


def stop(proc: subprocess.Popen | None, label: str, sink: LogSink):
    if proc is None or proc.poll() is not None:
        return
    sink.write("LAUNCHER", f"Stopping {label} (PID {proc.pid}) ...")
    try:
        if os.name == "nt":
            proc.send_signal(signal.CTRL_BREAK_EVENT)
        else:
            os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=7)
    except (OSError, subprocess.TimeoutExpired):
        if proc.poll() is None:
            sink.write("LAUNCHER", f"{label} did not stop; terminating its process tree.")
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                               check=False)
            else:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                sink.write("LAUNCHER", f"WARNING: {label} PID {proc.pid} may still be running.")


def main():
    parser = argparse.ArgumentParser(description="Start the web application + one screening worker from one terminal")
    parser.add_argument("--startup-timeout", type=float, default=90,
                        help="seconds to wait for each process at startup (default: 90)")
    browser = parser.add_mutually_exclusive_group()
    browser.add_argument("--open-browser", dest="open_browser", action="store_true", help="open local browser when ready (default)")
    browser.add_argument("--no-browser", dest="open_browser", action="store_false", help="do not open a browser")
    parser.set_defaults(open_browser=True)
    parser.add_argument("--check-only", action="store_true", help="verify assets and build indexes without starting services")
    args = parser.parse_args()
    dependencies=['flask','numpy','pandas','openpyxl','joblib','sklearn','xgboost','catboost','waitress']
    missing_dependencies=[name for name in dependencies if importlib.util.find_spec(name) is None]
    if missing_dependencies:
        parser.error('Missing packages: '+', '.join(missing_dependencies)+'. Use the documented environment or install requirements.txt with this Python interpreter.')
    if not args.check_only and port_in_use(PORT):
        parser.error(f'Port {PORT} is already in use; stop the previous platform first.')
    env = os.environ.copy()
    env['PYTHONIOENCODING']='utf-8'
    env['PYTHONUTF8']='1'
    env.setdefault('WEB_HOST','127.0.0.1')
    subprocess.run([sys.executable,'-m','scripts.bootstrap'],cwd=str(PROJECT),env=env,check=True)
    if args.check_only:
        return 0
    required = ["app.py", "server/worker.py", "server/run_waitress.py"]
    missing = [name for name in required if not (PROJECT / name).is_file()]
    if missing:
        parser.error("Run start_platform.py from the web_app project root. Missing: " + ", ".join(missing))
    if port_in_use(PORT):
        parser.error(f"Port {PORT} is already in use; stop the previous run_waitress.py first.")

    sink = LogSink(PROJECT / "runtime" / "logs")
    worker = web = None
    threads = []
    env["JOB_MODE"] = "async"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    env["JOB_DB_PATH"] = str(PROJECT / "runtime" / "jobs" / "jobs.sqlite3")
    env["CONDITION_RESULTS_DIR"] = str(PROJECT / "runtime" / "results")
    rc = 0
    try:
        sink.write("LAUNCHER", f"Project: {PROJECT}")
        sink.write("LAUNCHER", f"Python: {sys.executable}")
        sink.write("LAUNCHER", "JOB_MODE=async is automatically set for BOTH child processes.")
        sink.write("LAUNCHER", "Starting one worker ...")
        worker = spawn("server.worker", env)
        ready = threading.Event()
        thread = threading.Thread(target=capture, args=(worker, "WORKER", sink, ready), daemon=True)
        thread.start(); threads.append(thread)
        await_worker(worker, ready, args.startup_timeout)
        sink.write("LAUNCHER", "Starting Waitress web server ...")
        web = spawn("server.run_waitress", env)
        thread = threading.Thread(target=capture, args=(web, "WEB", sink), daemon=True)
        thread.start(); threads.append(thread)
        await_web(web, args.startup_timeout)
        sink.write("LAUNCHER", f"READY: local address = http://127.0.0.1:{PORT}")
        sink.write("LAUNCHER", f"Bind address: {env['WEB_HOST']}; local-only by default.")
        sink.write("LAUNCHER", "ONE heavy screening job runs at a time; other users can queue tasks.")
        sink.write("LAUNCHER", "No public internet or user account security is configured: use trusted private LAN only.")
        sink.write("LAUNCHER", f"Logs: {sink.paths['LAUNCHER'].parent}")
        sink.write("LAUNCHER", "Press Ctrl+C here to stop BOTH services; finish active jobs first.")
        if args.open_browser:
            import webbrowser
            webbrowser.open(f"http://127.0.0.1:{PORT}")
        while True:
            if worker.poll() is not None:
                raise RuntimeError(f"Worker stopped unexpectedly (exit {worker.returncode}).")
            if web.poll() is not None:
                raise RuntimeError(f"Web server stopped unexpectedly (exit {web.returncode}).")
            time.sleep(0.5)
    except KeyboardInterrupt:
        sink.write("LAUNCHER", "Ctrl+C received; stopping both services.")
    except Exception as exc:
        sink.write("LAUNCHER", "ERROR: " + str(exc))
        rc = 1
    finally:
        stop(web, "WEB", sink)
        stop(worker, "WORKER", sink)
        for thread in threads:
            thread.join(timeout=2)
        sink.write("LAUNCHER", "All launcher-managed services stopped (check warnings if any).")
        sink.close()
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
