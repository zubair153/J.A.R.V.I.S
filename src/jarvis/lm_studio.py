"""Helpers for an optional headless LM Studio server.

All functions are non-GUI and never open the LM Studio application window.
They only interact with the ``lms`` CLI and the OpenAI-compatible HTTP
endpoint.
"""

from __future__ import annotations

import shutil
import subprocess
import time
import urllib.request
from typing import Optional, Tuple
from urllib.parse import urlparse

from jarvis.debug import debug_log

DEFAULT_BASE_URL = "http://127.0.0.1:1234/v1"
LM_STUDIO_CLI = "lms"


def _base_url(cfg) -> str:
    """Return the configured LM Studio base URL, without trailing slash."""
    return str(getattr(cfg, "llm_base_url", "") or DEFAULT_BASE_URL).rstrip("/")


def server_reachable(base_url: str, timeout: float = 2.0) -> bool:
    """Check whether the LM Studio OpenAI-compatible /models endpoint answers."""
    url = base_url.rstrip("/") + "/models"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            return 200 <= getattr(response, "status", 200) < 300
    except Exception:
        return False


def _port(base_url: str) -> int:
    """Extract the port from a base URL, defaulting to LM Studio's 1234."""
    parsed = urlparse(base_url)
    if parsed.port:
        return parsed.port
    return 1234


def cli_available() -> bool:
    """Return True when the ``lms`` CLI is installed and on PATH."""
    return shutil.which(LM_STUDIO_CLI) is not None


def start_headless_server(port: int, timeout_sec: float = 10.0) -> Tuple[bool, str]:
    """Start the LM Studio headless server via ``lms server start``.

    Returns (ok, message). Never starts a GUI.
    """
    cli = shutil.which(LM_STUDIO_CLI)
    if not cli:
        return False, (
            f"LM Studio CLI '{LM_STUDIO_CLI}' not found. "
            "Install LM Studio (https://lmstudio.ai) or start the server manually."
        )

    try:
        subprocess.run(
            [cli, "server", "start", "--port", str(port)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout_sec,
            check=False,
        )
    except Exception as exc:
        debug_log(f"LM Studio server start failed: {exc}", "llm")
        return False, f"failed to start LM Studio server: {exc}"

    return True, "start command issued"


def ensure_lm_studio_server(cfg, timeout_sec: float = 15.0) -> Tuple[bool, str]:
    """Ensure the configured LM Studio server is reachable.

    Returns (ok, message). Never starts a GUI and never installs anything.
    If auto-start is disabled, returns (True, "disabled") so the caller can
    decide whether to proceed without a local server.
    """
    if not getattr(cfg, "lm_studio_auto_start_server", False):
        return True, "disabled"

    base_url = _base_url(cfg)

    # 1. Already running?
    if server_reachable(base_url):
        return True, "already running"

    # 2. CLI missing?
    if not cli_available():
        return False, (
            f"LM Studio server cannot be started: '{LM_STUDIO_CLI}' CLI not found. "
            "Install LM Studio (https://lmstudio.ai) or start the server manually, "
            f"then point Jarvis to {base_url}."
        )

    # 3. Start headless server.
    port = _port(base_url)
    ok, message = start_headless_server(port)
    if not ok:
        return False, message

    # 4. Wait for the server to become reachable (non-blocking poll loop).
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if server_reachable(base_url):
            return True, "started"
        time.sleep(0.5)

    return False, (
        f"LM Studio server did not become reachable at {base_url} "
        f"within {timeout_sec}s. Check that LM Studio is installed and the port "
        "is not blocked by a firewall."
    )


def wait_for_server(base_url: str, timeout_sec: float = 30.0) -> Tuple[bool, str]:
    """Wait for a server that may just have started, without starting it.

    Used when the initial start attempt was issued but the server was slow
    to come up (e.g. the daemon's startup check reported "not reachable" and
    the first chat turn arrives while LM Studio is still loading). Never
    launches a second server process.
    """
    if server_reachable(base_url):
        return True, "already running"
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if server_reachable(base_url):
            return True, "started"
        time.sleep(0.5)
    return False, (
        f"LM Studio server did not become reachable at {base_url} "
        f"within {timeout_sec}s."
    )


# Compatibility aliases
start_lm_studio_server = ensure_lm_studio_server
ensure_server = ensure_lm_studio_server
