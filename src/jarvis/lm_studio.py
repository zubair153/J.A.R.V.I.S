"""Helpers for an optional headless LM Studio server."""

from __future__ import annotations

import shutil
import subprocess
import time
import urllib.request
from typing import Optional, Tuple
from urllib.parse import urlparse

from jarvis.debug import debug_log


def _base_url(cfg) -> str:
    return str(getattr(cfg, "llm_base_url", "") or "http://127.0.0.1:1234/v1").rstrip("/")


def server_reachable(base_url: str, timeout: float = 2.0) -> bool:
    url = base_url.rstrip("/") + "/models"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            return 200 <= getattr(response, "status", 200) < 300
    except Exception:
        return False


def _port(base_url: str) -> int:
    parsed = urlparse(base_url)
    if parsed.port:
        return parsed.port
    return 1234


def ensure_lm_studio_server(cfg, timeout_sec: float = 15.0) -> Tuple[bool, str]:
    """Ensure the configured LM Studio server is reachable.

    Returns (ok, message). Never starts a GUI and never installs anything.
    """
    if not getattr(cfg, "lm_studio_auto_start_server", False):
        return True, "disabled"
    base_url = _base_url(cfg)
    if server_reachable(base_url):
        return True, "already running"

    cli = shutil.which("lms")
    if not cli:
        return False, "lms CLI not found; install LM Studio CLI or start the server manually"

    port = _port(base_url)
    try:
        subprocess.run([cli, "server", "start", "--port", str(port)],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       timeout=10, check=False)
    except Exception as exc:
        debug_log(f"LM Studio server start failed: {exc}", "llm")
        return False, f"failed to start LM Studio server: {exc}"

    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if server_reachable(base_url):
            return True, "started"
        time.sleep(0.5)
    return False, "LM Studio server did not become reachable in time"


# Compatibility aliases
start_lm_studio_server = ensure_lm_studio_server
ensure_server = ensure_lm_studio_server
