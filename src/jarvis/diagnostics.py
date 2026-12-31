"""Honest, read-mostly diagnostics for Jarvis components.

Design rules:
- A reachable endpoint is not reported as functional without a positive check.
- UDP is reported as "sent/unconfirmed"; DDP has no acknowledgment.
- A started process is not reported as a completed task.
- Tokens, API keys and full raw user input are never included in output/logs.
- Every check is isolated; one failure cannot abort the whole report.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import socket
import sqlite3
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Optional
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse, urlunsplit
from urllib.request import Request, urlopen


def _safe_url(url: str) -> str:
    """Strip userinfo/query/fragment so diagnostics never leak secrets."""
    try:
        parsed = urlparse(str(url))
        return urlunsplit((parsed.scheme, parsed.netloc.split("@")[-1],
                          parsed.path, "", ""))
    except Exception:
        return "<invalid-url>"


def _result(name: str, status: str, detail: str, *,
            reachable: Optional[bool] = None,
            functional: Optional[bool] = None,
            hint: Optional[str] = None) -> dict:
    return {
        "name": name,
        "status": status,  # ok / degraded / error / skipped / unavailable
        "reachable": reachable,
        "functional": functional,
        "detail": detail,
        "hint": hint,
    }


def _http_json(url: str, timeout: float, headers: Optional[dict] = None):
    req = Request(
        url,
        headers={"Accept": "application/json", **(headers or {})},
    )
    try:
        with urlopen(req, timeout=timeout) as resp:
            body = resp.read()
            return resp.status, json.loads(body or b"{}")
    except HTTPError as exc:
        # Try to parse a JSON error body but never return it wholesale.
        try:
            payload = json.loads(exc.read() or b"{}")
        except Exception:
            payload = {}
        return exc.code, payload


def check_lm_studio(cfg, *, timeout: float = 2.0) -> dict:
    base = str(getattr(cfg, "llm_base_url", "http://localhost:12345")).rstrip("/")
    models_url = base + ("/models" if base.endswith("/v1") else "/v1/models")
    started = time.monotonic()
    try:
        status, payload = _http_json(models_url, timeout)
        latency = int((time.monotonic() - started) * 1000)
        if status == 200:
            models = payload.get("data") if isinstance(payload, dict) else None
            if models:
                return _result("lm_studio", "ok",
                               f"LM Studio reachable; {len(models)} model(s) listed.",
                               reachable=True, functional=True,
                               hint="Use the model selected in Settings.")
            return _result("lm_studio", "degraded",
                           "LM Studio is reachable but /v1/models returned no models.",
                           reachable=True, functional=False,
                           hint="Start/load a model in LM Studio.")
        return _result("lm_studio", "degraded",
                       f"LM Studio responded with HTTP {status}.",
                       reachable=True, functional=False)
    except Exception as exc:
        return _result("lm_studio", "error",
                       f"LM Studio not reachable at {_safe_url(base)}: "
                       f"{type(exc).__name__}.",
                       reachable=False, functional=False,
                       hint="Start LM Studio and verify the configured port.")


def check_stt(cfg, *, timeout: float = 2.0) -> dict:
    engine = str(getattr(cfg, "stt_engine", "vosk") or "vosk").lower()
    started = time.monotonic()
    vad_available = importlib.util.find_spec("webrtcvad") is not None
    try:
        if engine in ("vosk", "auto"):
            from .listening.vosk_stt import VoskSTT

            client = VoskSTT(cfg)
            healthy = client.check_connection(timeout=min(2.0, max(0.5, timeout)))
            latency = int((time.monotonic() - started) * 1000)
            if healthy and vad_available:
                return _result("stt", "ok",
                               "Wyoming/Vosk reachable; webrtcvad available.",
                               reachable=True, functional=True,
                               hint="Mic/audio checks are separate.")
            if healthy:
                return _result("stt", "degraded",
                               "Wyoming/Vosk reachable, but webrtcvad is missing; "
                               "the energy fallback is active.",
                               reachable=True, functional=True,
                               hint="Install webrtcvad for endpoint/VAD detection.")
            return _result("stt", "error",
                           "Wyoming/Vosk is not reachable or did not answer Describe/Info.",
                           reachable=False, functional=False,
                           hint="Check Home Assistant's Wyoming/STT integration and port.")
        # Whisper path: verify the Python backend; the model itself may be
        # downloaded lazily, so report that explicitly.
        try:
            import faster_whisper  # noqa: F401
        except Exception as exc:
            return _result("stt", "degraded",
                           f"Whisper selected but faster-whisper is unavailable: {type(exc).__name__}.",
                           reachable=None, functional=False,
                           hint="Install the Whisper extras or select Vosk.")
        return _result("stt", "degraded",
                       "Whisper backend importable; model load/first transcription "
                       "is not verified by this lightweight check.",
                       reachable=None, functional=None,
                       hint="Run a short test transcription for a full check.")
    except Exception as exc:
        return _result("stt", "error",
                       f"STT check failed: {type(exc).__name__}: {exc}",
                       reachable=False, functional=False)


def check_tts(cfg, *, timeout: float = 2.0, deep: bool = False) -> dict:
    engine = str(getattr(cfg, "tts_engine", "home_assistant") or "home_assistant").lower()
    started = time.monotonic()
    if engine == "piper":
        binary = shutil.which("piper") or shutil.which("piper.exe")
        model = getattr(cfg, "tts_piper_model_path", None)
        if not binary:
            return _result("tts", "error",
                           "Piper TTS selected but the piper executable was not found.",
                           reachable=None, functional=False,
                           hint="Install Piper or configure another tts_engine.")
        if not model or not os.path.exists(str(model)):
            return _result("tts", "degraded",
                           "Piper executable found but the voice model is missing.",
                           reachable=None, functional=False,
                           hint="Set tts_piper_model_path to a valid .onnx model.")
        if not deep:
            return _result("tts", "ok",
                           "Piper executable and model path are present; "
                           "audio playback was not audibly verified.",
                           reachable=None, functional=True)
        # Deep: synthesize a short phrase to a temporary file and remove it.
        out = tempfile.mkstemp(suffix=".wav")[1]
        try:
            proc = subprocess.run(
                [binary, "--model", str(model), "--output_file", out],
                input=("Jarvis diagnostik.").encode(),
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                timeout=max(3.0, timeout),
            )
            ok = proc.returncode == 0 and os.path.exists(out) and os.path.getsize(out) > 0
            return _result("tts", "ok" if ok else "degraded",
                           "Piper synthesis test succeeded." if ok
                           else "Piper synthesis test failed.",
                           reachable=None, functional=ok)
        except Exception as exc:
            return _result("tts", "degraded",
                           f"Piper synthesis test failed: {type(exc).__name__}.",
                           reachable=None, functional=False)
        finally:
            try:
                os.unlink(out)
            except OSError:
                pass
    if engine == "home_assistant":
        result = check_home_assistant(
            cfg, timeout=timeout, url_attr="tts_home_assistant_url"
        )
        result["name"] = "tts"
        return result
    # chatterbox/unknown: verify the Python package if importable.
    try:
        import chatterbox  # noqa: F401
        return _result("tts", "degraded",
                       f"TTS engine '{engine}' selected; runtime/model not verified.",
                       reachable=None, functional=None)
    except Exception:
        return _result("tts", "degraded",
                       f"TTS engine '{engine}' selected but its runtime is not installed.",
                       reachable=None, functional=False)


def _audio_devices(deep: bool):
    try:
        import sounddevice as sd
    except Exception as exc:
        return None, None, f"sounddevice/PortAudio unavailable: {type(exc).__name__}."
    try:
        devices = sd.query_devices()
        default_in, default_out = sd.default.device
        inputs = [
            i for i in range(len(devices))
            if int(devices[i].get("max_input_channels", 0)) > 0
        ]
        outputs = [
            i for i in range(len(devices))
            if int(devices[i].get("max_output_channels", 0)) > 0
        ]
        if not deep:
            return (bool(inputs), bool(outputs),
                    f"Input devices: {len(inputs)}; output devices: {len(outputs)}.")
        # Open a very short mono stream to verify the device stack, but do
        # not play audio (microphone/output device availability only).
        if inputs:
            stream = sd.InputStream(samplerate=16000, channels=1, blocksize=256)
            try:
                stream.start(); stream.stop(); stream.close()
                mic_ok = True
            except Exception:
                mic_ok = False
        else:
            mic_ok = False
        return (mic_ok, bool(outputs),
                f"Input device open: {'ok' if mic_ok else 'failed'}; "
                f"output devices: {len(outputs)}.")
    except Exception as exc:
        return None, None, f"Audio device query failed: {type(exc).__name__}: {exc}."


def check_microphone(cfg, *, deep: bool = False) -> dict:
    started = time.monotonic()
    inputs_ok, _outputs, detail = _audio_devices(deep)
    latency = int((time.monotonic() - started) * 1000)
    if inputs_ok is None:
        return _result("microphone", "unavailable", detail,
                       reachable=False, functional=False)
    if inputs_ok:
        return _result("microphone", "ok",
                       ("Microphone device opened successfully." if deep else detail)
                       + (" Actual capture/level was not measured." if not deep else ""),
                       reachable=True, functional=True)
    return _result("microphone", "degraded", detail,
                   reachable=True, functional=False,
                   hint="Select a working input device in Settings.")


def check_audio_output(cfg, *, deep: bool = False) -> dict:
    _inputs, outputs_ok, detail = _audio_devices(deep)
    if outputs_ok is None:
        return _result("audio_output", "unavailable", detail,
                       reachable=False, functional=False)
    if outputs_ok:
        return _result("audio_output", "ok",
                       ("Audio output device is available." if deep else detail)
                       + (" Audible playback was not tested." if not deep else ""),
                       reachable=True, functional=True)
    return _result("audio_output", "degraded", detail,
                   reachable=True, functional=False,
                   hint="Select a working output device.")


def _read_token(cfg, attr: str) -> Optional[str]:
    path = getattr(cfg, attr, None)
    if not path:
        return None
    try:
        with open(os.path.expanduser(str(path)), encoding="utf-8") as handle:
            token = handle.read().strip()
        return token or None
    except OSError:
        return None


def check_home_assistant(cfg, *, timeout: float = 2.0,
                        url_attr: str = "home_assistant_url") -> dict:
    url = str(getattr(cfg, url_attr, "http://homeassistant.local:8123")).rstrip("/")
    # Ignore any token/query in the configured URL; the token comes from the
    # token file and must not be carried in the request URL.
    parsed = urlparse(url)
    url = urlunsplit((parsed.scheme, parsed.netloc, parsed.path.rstrip("/"), "", ""))
    token = _read_token(cfg, "home_assistant_token_file")
    started = time.monotonic()
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    try:
        api_url = url + "/api/" if not url.endswith("/api/") else url
        status, _payload = _http_json(api_url, timeout, headers)
        latency = int((time.monotonic() - started) * 1000)
        if status == 200:
            return _result("home_assistant", "ok",
                           "Home Assistant API reachable and authenticated.",
                           reachable=True, functional=True)
        if status in (401, 403):
            return _result("home_assistant", "degraded",
                           "Home Assistant is reachable but authentication failed "
                           "or the token is missing.",
                           reachable=True, functional=False,
                           hint="Configure the HA token file; it is not printed.")
        return _result("home_assistant", "degraded",
                       f"Home Assistant responded with HTTP {status}.",
                       reachable=True, functional=False)
    except Exception as exc:
        return _result("home_assistant", "error",
                       f"Home Assistant not reachable at {_safe_url(url)}: "
                       f"{type(exc).__name__}.",
                       reachable=False, functional=False,
                       hint="Check HA, the configured URL and network.")


def base_url(url: str) -> str:
    return str(url).rstrip("/")


def check_openrgb(cfg, *, timeout: float = 2.0) -> dict:
    started = time.monotonic()
    try:
        from .rgb.openrgb_controller import OpenRGBClient

        client = OpenRGBClient(
            host=str(getattr(cfg, "rgb_host", "127.0.0.1")),
            port=int(getattr(cfg, "rgb_port", 6742)),
            timeout=max(0.5, timeout),
        )
        try:
            connected = client.connect()
            devices = client.get_devices() if connected else []
            latency = int((time.monotonic() - started) * 1000)
            if connected and devices:
                return _result("openrgb", "ok",
                               f"OpenRGB reachable; {len(devices)} device(s) discovered.",
                               reachable=True, functional=True)
            if connected:
                return _result("openrgb", "degraded",
                               "OpenRGB reachable but reported 0 devices.",
                               reachable=True, functional=False,
                               hint="Check USB/OpenRGB device enumeration.")
            return _result("openrgb", "error",
                           f"OpenRGB not reachable: {client.last_error or 'unknown error'}",
                           reachable=False, functional=False)
        finally:
            try:
                client.disconnect()
            except Exception:
                pass
    except Exception as exc:
        return _result("openrgb", "error",
                       f"OpenRGB check failed: {type(exc).__name__}: {exc}",
                       reachable=False, functional=False)


def check_wled(cfg, *, deep: bool = False, allow_write: bool = False,
              timeout: float = 2.0) -> dict:
    if not getattr(cfg, "wled_enabled", False):
        return _result("wled", "skipped", "WLED is disabled in configuration.",
                       reachable=None, functional=None)
    host = str(getattr(cfg, "wled_host", "") or "")
    port = int(getattr(cfg, "wled_port", 4048))
    count = int(getattr(cfg, "wled_led_count", 0))
    if not host or count <= 0:
        return _result("wled", "error",
                       "WLED is enabled but host/led_count is incomplete.",
                       reachable=False, functional=False,
                       hint="Configure wled_host and wled_led_count.")
    try:
        from .rgb.wled_driver import WLEDConfig

        WLEDConfig.from_mapping({
            "enabled": True, "host": host, "port": port,
            "led_count": count,
            "segments": getattr(cfg, "wled_segments", None) or None,
            "fps": getattr(cfg, "wled_fps", 20.0),
        })
    except Exception as exc:
        return _result("wled", "error",
                       f"WLED configuration is invalid: {exc}",
                       reachable=False, functional=False)
    if not deep or not allow_write:
        return _result(
            "wled", "ok",
            "WLED configuration is valid. UDP/DDP send was not performed; "
            "DDP has no acknowledgment, so device reception is not confirmed.",
            reachable=None, functional=None,
            hint="Use an explicit test/deep write only when you accept changing the strip.",
        )
    # Explicit deep write: a black frame is the least intrusive diagnostic.
    try:
        from .rgb.wled_driver import WLEDDriver

        driver = WLEDDriver(WLEDConfig.from_mapping({
            "enabled": True, "host": host, "port": port, "led_count": count,
            "segments": getattr(cfg, "wled_segments", None) or None,
            "fps": getattr(cfg, "wled_fps", 20.0),
        }))
        driver.start()
        try:
            sent = driver.force_black()
            status = driver.get_status()
        finally:
            driver.stop()
        if sent and status.get("udp_sent"):
            return _result("wled", "ok",
                           "Black DDP frame was sent locally. WLED reception is "
                           "unconfirmed because DDP has no ACK.",
                           reachable=True, functional=None)
        return _result("wled", "degraded",
                       "WLED driver did not report a local UDP send; "
                       f"error={status.get('last_error')!r}.",
                       reachable=False, functional=False)
    except Exception as exc:
        return _result("wled", "error",
                       f"WLED deep check failed: {type(exc).__name__}: {exc}",
                       reachable=False, functional=False)


def check_skills(cfg, *_, **__ ) -> dict:
    enabled = bool(getattr(cfg, "skills_enabled", False))
    if not enabled:
        return _result("skills", "skipped", "Skills are disabled in configuration.",
                       reachable=None, functional=None)
    try:
        from .skill_system import execute_task_from_text  # noqa: F401

        return _result("skills", "ok",
                       "Skills are enabled and the skill runtime imports.",
                       reachable=None, functional=True)
    except Exception as exc:
        return _result("skills", "degraded",
                       f"Skills are enabled but the skill runtime is unavailable: "
                       f"{type(exc).__name__}.",
                       reachable=None, functional=False)


def check_memory(cfg, *_, **__ ) -> dict:
    path = getattr(cfg, "db_path", None)
    if not path:
        return _result("memory", "degraded", "No db_path is configured.",
                       reachable=None, functional=False)
    expanded = os.path.expanduser(str(path))
    if not os.path.exists(expanded):
        return _result("memory", "degraded",
                       f"Memory database does not exist yet: {expanded}",
                       reachable=None, functional=False,
                       hint="Start Jarvis once to initialize the database.")
    try:
        conn = sqlite3.connect(expanded, timeout=1.0)
        try:
            conn.execute("SELECT 1").fetchone()
        finally:
            conn.close()
        return _result("memory", "ok",
                       "Memory database is open and responds to a trivial query.",
                       reachable=True, functional=True)
    except Exception as exc:
        return _result("memory", "error",
                       f"Memory database check failed: {type(exc).__name__}: {exc}",
                       reachable=False, functional=False)


def check_network(cfg, *, timeout: float = 2.0) -> dict:
    targets = []
    for url in (
        getattr(cfg, "llm_base_url", None),
        getattr(cfg, "home_assistant_url", None),
    ):
        if not url:
            continue
        parsed = urlparse(str(url))
        if parsed.scheme in {"http", "https"} and parsed.hostname:
            targets.append((parsed.hostname, parsed.port or (443 if parsed.scheme == "https" else 80)))
    if not targets:
        return _result("network", "skipped", "No network endpoint configured.",
                       reachable=None, functional=None)
    reachable = []
    for host, port in targets:
        try:
            socket.create_connection((host, int(port)), timeout=max(0.5, timeout)).close()
            reachable.append(host)
        except OSError:
            pass
    if reachable:
        return _result("network", "ok",
                       f"TCP reachability OK for: {', '.join(reachable)}.",
                       reachable=True, functional=None)
    return _result("network", "degraded",
                   "No configured TCP endpoint was reachable.",
                   reachable=False, functional=None,
                   hint="Check DNS/routing and the configured service ports.")


_DEFAULT_CHECKS = {
    "lm_studio": check_lm_studio,
    "stt": check_stt,
    "tts": check_tts,
    "microphone": check_microphone,
    "audio_output": check_audio_output,
    "home_assistant": check_home_assistant,
    "openrgb": check_openrgb,
    "wled": check_wled,
    "skills": check_skills,
    "memory": check_memory,
    "network": check_network,
}


def run_diagnostics(cfg, *, deep: bool = False, timeout: float = 2.0,
                    checks: Optional[dict[str, Callable[..., dict]]] = None) -> dict:
    selected = checks or _DEFAULT_CHECKS
    results = []
    for name, check in selected.items():
        started = time.monotonic()
        try:
            if name in {"tts"}:
                result = check(cfg, timeout=timeout, deep=deep)
            elif name in {"microphone", "audio_output"}:
                result = check(cfg, deep=deep)
            elif name == "wled":
                result = check(cfg, deep=deep, allow_write=bool(deep and getattr(cfg, "_diagnostics_allow_wled_write", False)))
            elif name == "network":
                result = check(cfg, timeout=timeout)
            else:
                result = check(cfg, timeout=timeout)
        except Exception as exc:
            result = _result(name, "error",
                             f"Diagnostic crashed: {type(exc).__name__}: {exc}",
                             reachable=False, functional=False)
        result["latency_ms"] = int((time.monotonic() - started) * 1000)
        results.append(result)
    statuses = {item["status"] for item in results}
    if "error" in statuses:
        overall = "error"
    elif "degraded" in statuses or "unavailable" in statuses:
        overall = "degraded"
    else:
        overall = "ok"
    return {
        "overall": overall,
        "checks": results,
        "honesty": [
            "reachable means the endpoint/socket responded, not that a task succeeded",
            "WLED UDP send is not a WLED reception acknowledgment (DDP has no ACK)",
            "a started process is not a completed task",
        ],
    }


def format_diagnostics(report: dict) -> str:
    lines = [f"Overall: {report['overall'].upper()}"]
    for item in report["checks"]:
        reach = "?" if item.get("reachable") is None else ("yes" if item["reachable"] else "no")
        func = "?" if item.get("functional") is None else ("yes" if item["functional"] else "no")
        lines.append(
            f"  {item['name']:<18} {item['status']:<11} "
            f"reachable={reach:<3} functional={func:<3} "
            f"({item.get('latency_ms', 0)} ms)  {item['detail']}"
        )
        if item.get("hint"):
            lines.append(f"  {'':<18} hint: {item['hint']}")
    lines.append("  " + " | ".join(report.get("honesty", [])))
    return "\n".join(lines)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run Jarvis diagnostics")
    parser.add_argument("--json", action="store_true", help="JSON output")
    parser.add_argument("--deep", action="store_true",
                        help="Run deeper checks (may synthesize audio / write a WLED black frame only with --allow-wled-write)")
    parser.add_argument("--allow-wled-write", action="store_true")
    parser.add_argument("--timeout", type=float, default=2.0)
    args = parser.parse_args(argv)
    try:
        from .config import load_settings

        cfg = load_settings()
    except Exception as exc:
        print(f"Cannot load configuration: {exc}", file=sys.stderr)
        return 2
    if args.deep:
        cfg._diagnostics_allow_wled_write = args.allow_wled_write  # type: ignore[attr-defined]
    report = run_diagnostics(cfg, deep=args.deep, timeout=args.timeout)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(format_diagnostics(report))
    return 0 if report["overall"] in {"ok", "degraded"} else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
