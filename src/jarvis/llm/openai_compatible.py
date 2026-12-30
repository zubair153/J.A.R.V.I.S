"""OpenAI-compatible implementation of :class:`LLMBackend`.

Targets any local server that exposes the OpenAI Chat Completions
shape: LM Studio, oMLX, llama.cpp's ``llama-server``, vLLM, LocalAI,
and similar. The wire shape differs from Ollama in three important
ways, all hidden inside this module so callers see one response
shape:

1. **Endpoints** are ``/chat/completions`` and ``/embeddings`` rather
   than ``/api/chat`` and ``/api/embeddings``. Model listing is at
   ``/models`` rather than ``/api/tags``.
2. **Streaming uses Server-Sent Events** (``data: {...}\\n\\n`` with a
   ``data: [DONE]`` terminator) instead of Ollama's JSON-lines.
3. **Tool-call arguments arrive as a JSON-encoded string**
   (``"{\\"x\\": 1}"``) rather than a dict; the reply engine expects
   a dict, so :meth:`chat` decodes them. The same method also lifts
   ``choices[0].message`` to top-level ``message`` so the engine's
   existing parsing path works without branching on provider.

The error handling and ``ToolsNotSupportedError`` semantics mirror
:class:`OllamaBackend` so callers get a single contract regardless of
which backend is active.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import json
import re
import time
import uuid

import requests

from ..debug import debug_log
from . import http
from .errors import is_timeout_error
from .streaming import check_stream_deadline, iter_stream_lines
from .backend import (
    CHAT_CONTEXT_TOKENS, ContextOverflowError, LLMBackend, LLMServerError,
    ToolsNotSupportedError, response_is_incomplete,
    strip_nonstandard_message_fields,
)


@dataclass
class ServerCapabilities:
    """What an OpenAI-compatible server can actually do, probed with real
    requests. ``reachable`` is False when the server did not respond at all
    (wrong URL, server down); the per-feature flags are only meaningful when
    ``reachable`` is True. ``models`` is the advertised model list."""

    reachable: bool = False
    chat: bool = False
    tools: bool = False
    embeddings: bool = False
    models: List[str] = field(default_factory=list)


def _normalise_response(data: Dict[str, Any]) -> Dict[str, Any]:
    """Lift OpenAI's ``choices[0].message`` to top-level ``message``
    (matching Ollama's shape) and JSON-decode any tool-call arguments.

    If the server already returns Ollama's shape (some hybrid servers
    expose both endpoints), the response is passed through unchanged.

    Response normalisation stays inside the provider backend.
    """
    if "message" in data and isinstance(data["message"], dict):
        return data

    choices = data.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        msg = choices[0].get("message")
        if isinstance(msg, dict):
            normalised = dict(data)
            decoded_msg = dict(msg)
            tool_calls = decoded_msg.get("tool_calls")
            if isinstance(tool_calls, list):
                decoded_calls: List[Dict[str, Any]] = []
                for tc in tool_calls:
                    if not isinstance(tc, dict):
                        decoded_calls.append(tc)
                        continue
                    decoded_tc = dict(tc)
                    func = decoded_tc.get("function")
                    if isinstance(func, dict):
                        decoded_func = dict(func)
                        args = decoded_func.get("arguments")
                        if isinstance(args, str):
                            try:
                                decoded_func["arguments"] = json.loads(args)
                            except (json.JSONDecodeError, ValueError):
                                # Retain malformed data for the reply
                                # engine to reject without execution.
                                pass
                        decoded_tc["function"] = decoded_func
                    decoded_calls.append(decoded_tc)
                decoded_msg["tool_calls"] = decoded_calls
            normalised["message"] = decoded_msg
            return normalised

    return data


def _redact_error_text(text: str, secrets: tuple[str, ...] = ()) -> str:
    """Remove credentials/URLs from an error message before logging."""
    if not text:
        return ""
    for secret in secrets:
        if secret and secret in text:
            text = text.replace(secret, "<redacted>")
    text = re.sub(r"(?i)authorization\s*[:=]\s*\S+", "authorization: <redacted>", text)
    text = re.sub(r"https?://\S+", "<url>", text)
    return text


def _log_error_bodies_enabled() -> bool:
    """Opt-in full sanitized error bodies (privacy-safe by default)."""
    return os.environ.get("JARVIS_LLM_LOG_ERROR_BODY", "0") == "1"


def _response_error_detail(
    response, secrets: tuple[str, ...] = (), include_message: bool | None = None
) -> str:
    """Build a safe status + sanitized server error from an HTTP response.

    The sanitized server message is included by default so the actual 400
    reason is visible; credentials, URLs and private request content are
    redacted. Set ``JARVIS_LLM_LOG_ERROR_BODY=1`` for the full sanitized
    body. Non-JSON bodies are reported by length only, never echoed.
    """
    if include_message is None:
        include_message = True
    status = getattr(response, "status_code", "?")
    code = ""
    message = ""
    non_json = False
    body = ""
    try:
        body = response.text or ""
    except Exception:
        body = ""
    if isinstance(body, str) and body:
        try:
            data = json.loads(body)
            err = data.get("error") if isinstance(data, dict) else None
            if isinstance(err, dict):
                code = str(err.get("code") or err.get("type") or "")
                message = str(err.get("message") or "")
            elif isinstance(err, str):
                message = err
        except (json.JSONDecodeError, ValueError):
            non_json = True
    if non_json:
        detail = f"<non-JSON error body, {len(body)} chars>"
    elif include_message and message:
        detail = _redact_error_text(message, secrets).strip()
        if not detail:
            detail = f"server error ({code})" if code else "server rejected the request"
    else:
        detail = f"server error ({code})" if code else "server rejected the request"
    if len(detail) > 600:
        detail = detail[:600] + "..."
    return f"HTTP {status}: {detail}"


_CAPABILITY_FLAGS: dict[tuple[str, str], set[str]] = {}
_STRUCTURED_OUTPUT_UNSUPPORTED = "structured_output"
_NATIVE_TOOLS_UNSUPPORTED = "native_tools"

# Sampling/format parameters that are safe to send to an OpenAI-compatible
# server. Ollama-only knobs and unknown keys are dropped so a bad option
# cannot turn a normal text request into an HTTP 400.
_OPENAI_SAFE_OPTIONS = frozenset({
    "temperature", "top_p", "top_k", "max_tokens", "max_completion_tokens",
    "stop", "presence_penalty", "frequency_penalty", "logit_bias", "seed",
})


def _capability_unsupported(base_url: str, model: str, capability: str) -> bool:
    return capability in _CAPABILITY_FLAGS.get((base_url.rstrip("/"), model), set())


def _mark_capability_unsupported(base_url: str, model: str, capability: str) -> None:
    _CAPABILITY_FLAGS.setdefault((base_url.rstrip("/"), model), set()).add(capability)


def _http_error_detail(exc: Exception, secrets: tuple[str, ...] = ()) -> str:
    response = getattr(exc, "response", None)
    if response is None:
        if _log_error_bodies_enabled():
            return f"HTTP ?: {_redact_error_text(str(exc), secrets)[:300]}"
        return f"HTTP ?: {type(exc).__name__}"
    return _response_error_detail(response, secrets)


_RETRYABLE_HTTP_STATUS = frozenset({429, 500, 502, 503, 504})


def _is_connection_refused(exc: BaseException) -> bool:
    return "refused" in str(exc).lower()


def _describe_connection_error(exc: BaseException) -> str:
    """Return a short, URL-free reason for a connection failure."""
    text = str(exc).lower()
    if "refused" in text:
        return "connection refused"
    if "name or service not known" in text or "nodename nor servname" in text:
        return "host name could not be resolved"
    if "timed out" in text:
        return "timed out"
    return type(exc).__name__


def _log_llm_success(endpoint: str, model: str, status: int,
                     normalised: Dict[str, Any], elapsed_s: float) -> None:
    """Log a completed chat request without prompt or reply content."""
    message = normalised.get("message")
    if not isinstance(message, dict):
        message = {}
    content = message.get("content")
    reasoning = message.get("reasoning_content")
    finish = None
    choices = normalised.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        finish = choices[0].get("finish_reason")
    debug_log(
        f"LLM reply: endpoint={endpoint} model={model} status={status} "
        f"finish={finish or '-'} "
        f"content_chars={len(content) if isinstance(content, str) else 0} "
        f"reasoning_chars={len(reasoning) if isinstance(reasoning, str) else 0} "
        f"elapsed_s={elapsed_s:.2f}",
        "llm",
    )


class OpenAICompatibleBackend(LLMBackend):
    """:class:`LLMBackend` implementation for OpenAI-compatible servers."""

    def __init__(self, base_url: str, api_key: Optional[str] = None) -> None:
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key or None
        # Set by chat() when a request fails in a way the reply engine should
        # surface as an LLM outage (as opposed to an empty model completion,
        # which keeps its existing recovery path). Callers that do not use
        # the exception path still see None from chat().
        self.last_error: Optional[LLMServerError] = None

    @property
    def base_url(self) -> str:
        return self._base_url

    def _headers(self) -> Dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    # ── chat ───────────────────────────────────────────────────────────

    def direct(
        self,
        chat_model: str,
        system_prompt: str,
        user_content: str,
        timeout_sec: float = 10.0,
        thinking: bool = False,
        num_ctx: int = CHAT_CONTEXT_TOKENS,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        response_format: Optional[Dict[str, Any]] = None,
    ) -> Optional[str]:
        # ``num_ctx`` and ``thinking`` have no equivalent in the OpenAI
        # shape; servers that need a fixed context window configure it
        # at load time, and reasoning is a model attribute rather than
        # a request flag. Both are accepted for signature parity with
        # OllamaBackend and silently ignored here.
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]
        payload: Dict[str, Any] = {
            "model": chat_model,
            "messages": messages,
            "stream": False,
        }
        if temperature is not None:
            payload["temperature"] = temperature
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if response_format is not None:
            payload["response_format"] = response_format
        if not thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False}

        try:
            for _attempt in range(2):
                try:
                    with http.post(
                        f"{self._base_url}/chat/completions",
                        json=payload,
                        headers=self._headers(),
                        timeout=timeout_sec,
                    ) as resp:
                        resp.raise_for_status()
                        data = resp.json()
                    break
                except requests.exceptions.HTTPError as e:
                    if _attempt == 0 and 'chat_template_kwargs' in payload and e.response is not None and e.response.status_code == 400:
                        payload.pop('chat_template_kwargs', None)
                        continue
                    raise
            else:
                return None

            normalised = _normalise_response(data) if isinstance(data, dict) else None
            if normalised:
                if response_is_incomplete(normalised):
                    debug_log("OpenAICompatibleBackend.direct: incomplete generation", "llm")
                    return None
                msg = normalised.get("message")
                if isinstance(msg, dict):
                    content = msg.get("content")
                    if isinstance(content, str) and content.strip():
                        return content
                debug_log(
                    f"OpenAICompatibleBackend.direct: empty content from response keys={list(data.keys())}",
                    "llm",
                )
        except requests.exceptions.Timeout:
            debug_log(f"OpenAICompatibleBackend.direct: timeout after {timeout_sec}s", "llm")
            return None
        except requests.exceptions.HTTPError as e:
            print(
                f"  ❌ LLM HTTP error: "
                f"{_http_error_detail(e, (self._api_key,))}",
                flush=True,
            )
            return None
        except Exception as e:
            # The exception string can embed the full URL (and any query-string
            # credentials); log only the class so nothing sensitive leaks.
            debug_log(f"OpenAICompatibleBackend.direct: request failed ({type(e).__name__})", "llm")
            return None

        return None

    def streaming(
        self,
        chat_model: str,
        system_prompt: str,
        user_content: str,
        on_token: Optional[Callable[[str], None]] = None,
        timeout_sec: float = 30.0,
        thinking: bool = False,
    ) -> Optional[str]:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]
        payload: Dict[str, Any] = {
            "model": chat_model,
            "messages": messages,
            "stream": True,
        }
        if not thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False}

        deadline = time.monotonic() + timeout_sec
        for _attempt in range(2):
            try:
                with http.post(
                    f"{self._base_url}/chat/completions",
                    json=payload,
                    headers=self._headers(),
                    timeout=timeout_sec,
                    stream=True,
                ) as resp:
                    resp.raise_for_status()
                    # Process the stream
                    full_response: List[str] = []
                    for raw in iter_stream_lines(resp, deadline):
                        if not raw:
                            continue
                        line = raw.decode("utf-8", errors="ignore") if isinstance(raw, bytes) else raw
                        if not line.startswith("data:"):
                            continue
                        payload_str = line[len("data:"):].strip()
                        if payload_str == "[DONE]":
                            break
                        try:
                            chunk = json.loads(payload_str)
                        except json.JSONDecodeError:
                            continue
                        choices = chunk.get("choices") if isinstance(chunk, dict) else None
                        if not isinstance(choices, list) or not choices:
                            continue
                        delta = choices[0].get("delta") if isinstance(choices[0], dict) else None
                        if not isinstance(delta, dict):
                            continue
                        content = delta.get("content")
                        if isinstance(content, str) and content:
                            full_response.append(content)
                            if on_token:
                                on_token(content)
                    check_stream_deadline(deadline)
                    result = "".join(full_response)
                    return result if result.strip() else None
            except requests.exceptions.HTTPError as e:
                if _attempt == 0 and 'chat_template_kwargs' in payload and e.response is not None and e.response.status_code == 400:
                    payload.pop('chat_template_kwargs', None)
                    continue
                print(
                    f"  ❌ LLM streaming HTTP error: "
                    f"{_http_error_detail(e, (self._api_key,))}",
                    flush=True,
                )
                return None
            except Exception:
                return None
        return None

    @staticmethod
    def _encode_tool_call_arguments(
        messages: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Return copied messages with tool-call arguments encoded for the wire.

        The provider requires ``arguments`` to be a JSON string. Response
        normalisation decodes JSON values for the reply engine, so outbound
        history re-encodes every non-string value. Invalid object shapes
        retain their values in failed-call history rather than breaking the
        provider's wire format. Caller-owned messages and decoded responses
        retain their original tool-call values, including when a request fails.
        """
        encoded_messages = []
        for msg in messages:
            encoded_msg = dict(msg)
            encoded_messages.append(encoded_msg)
            if msg.get("role") != "assistant":
                continue
            tc_list = msg.get("tool_calls")
            if not isinstance(tc_list, list):
                continue
            encoded_calls = []
            for tc in tc_list:
                func = tc.get("function")
                encoded_call = dict(tc)
                encoded_calls.append(encoded_call)
                if not isinstance(func, dict):
                    continue
                encoded_func = dict(func)
                args = func.get("arguments", {})
                if not isinstance(args, str):
                    encoded_func["arguments"] = json.dumps(args)
                encoded_call["function"] = encoded_func
            encoded_msg["tool_calls"] = encoded_calls
        return encoded_messages

    def chat(
        self,
        chat_model: str,
        messages: List[Dict[str, Any]],
        timeout_sec: float = 30.0,
        extra_options: Optional[Dict[str, Any]] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        thinking: bool = False,
    ) -> Optional[Dict[str, Any]]:
        sanitised = strip_nonstandard_message_fields(messages)
        sanitised = self._encode_tool_call_arguments(sanitised)
        extra = dict(extra_options) if isinstance(extra_options, dict) else {}
        # Once a backend has rejected a feature, stop sending it. The flag is
        # per server/model so one bad request cannot poison other models, and
        # it prevents a repeated 400 on every turn.
        if _capability_unsupported(
            self._base_url, chat_model, _STRUCTURED_OUTPUT_UNSUPPORTED
        ):
            extra.pop("response_schema", None)
            extra.pop("response_format", None)
        if _capability_unsupported(
            self._base_url, chat_model, _NATIVE_TOOLS_UNSUPPORTED
        ):
            tools = None

        payload: Dict[str, Any] = {
            "model": chat_model,
            "messages": sanitised,
            "stream": False,
        }
        if extra:
            # ``temperature``, ``max_tokens``, ``top_p`` etc. live at the
            # payload root in the OpenAI shape, not under an ``options``
            # nest. Ollama-only knobs (``keep_alive``, ``num_ctx``,
            # ``num_predict``, ``think``) are silently dropped — they have
            # no equivalent in the OpenAI shape and would 400 against most
            # servers. Sampling fields nested under ``options`` are lifted
            # to the payload root. Unknown keys and tool_choice are dropped:
            # the default tool choice is auto and an unsupported
            # tool_choice/response_format is a common 400 source.
            for key, value in extra.items():
                if key == 'response_schema':
                    if value is not None:
                        payload['response_format'] = {'type': 'json_schema', 'json_schema': {
                            'name': 'jarvis_reply', 'strict': False, 'schema': value,
                        }}
                    continue
                elif key in {"keep_alive", "num_ctx", "num_predict", "think",
                             "tool_choice"}:
                    continue
                elif key == "options" and isinstance(value, dict):
                    for inner_key, inner_value in value.items():
                        if inner_key in {"num_ctx", "num_predict", "tool_choice"}:
                            continue
                        if inner_key in _OPENAI_SAFE_OPTIONS or inner_key == "response_format":
                            payload[inner_key] = inner_value
                elif key in _OPENAI_SAFE_OPTIONS or key == "response_format":
                    payload[key] = value
                # Any other key (Ollama-only or unknown) is deliberately
                # omitted rather than forwarded.
        if tools and isinstance(tools, list) and len(tools) > 0:
            payload["tools"] = tools

        # Qwen3 (and other reasoning models) emit long <think> blocks by
        # default. Disable them unless the caller explicitly requests
        # thinking: the reasoning tokens dominate latency and often crowd
        # out the actual answer. Servers that do not understand this field
        # reject it with 400; the handler below drops it and retries.
        if not thinking and "chat_template_kwargs" not in payload:
            payload["chat_template_kwargs"] = {"enable_thinking": False}

        deadline = time.monotonic() + timeout_sec
        self.last_error = None
        request_id = uuid.uuid4().hex[:8]
        debug_log(f"LLM-REQ {request_id} started endpoint={self._base_url} model={chat_model} timeout={timeout_sec:g}s", "llm")
        attempt = 0
        while attempt < 2:
            remaining = timeout_sec if attempt == 0 else deadline - time.monotonic()
            if remaining <= 0:
                break
            attempt_started = time.monotonic()
            try:
                with http.post(
                    f"{self._base_url}/chat/completions",
                    json=payload, headers=self._headers(), timeout=remaining,
                ) as resp:
                    resp.raise_for_status()
                    data = resp.json()
                if not isinstance(data, dict):
                    self.last_error = LLMServerError(
                        "LLM returned a non-object response",
                        endpoint=self._base_url, model=chat_model,
                        error_type="invalid_format",
                    )
                    debug_log(
                        f"LLM invalid format: endpoint={self._base_url} "
                        f"model={chat_model} response_type={type(data).__name__}",
                        "llm",
                    )
                    return None
                normalised = _normalise_response(data)
                message = normalised.get("message")
                has_content = (
                    isinstance(message, dict)
                    and isinstance(message.get("content"), str)
                    and bool(message.get("content", "").strip())
                )
                has_tool_calls = (
                    isinstance(message, dict)
                    and isinstance(message.get("tool_calls"), list)
                    and bool(message.get("tool_calls"))
                )
                if not has_content and not has_tool_calls:
                    # Empty/placeholder completions are not a usable answer.
                    # Return None without last_error so the engine can use its
                    # existing one-turn recovery instead of claiming the
                    # connection is down.
                    debug_log("LLM returned an empty completion", "llm")
                    return None
                _log_llm_success(
                    self._base_url, chat_model, 200, normalised,
                    time.monotonic() - attempt_started,
                )
                debug_log(f"LLM-REQ {request_id} completed endpoint={self._base_url} model={chat_model} content={len(normalised.get('message', {}).get('content', '') or '')} reasoning={len(normalised.get('message', {}).get('reasoning_content', '') or '')} elapsed={time.monotonic() - attempt_started:.2f}s", "llm")
                return normalised
            except requests.exceptions.HTTPError as exc:
                status = exc.response.status_code if exc.response is not None else None
                detail = _http_error_detail(exc, (self._api_key,))
                # Structured output unsupported: retry once without it.
                if (
                    attempt == 0
                    and status == 400
                    and 'response_format' in payload
                ):
                    _mark_capability_unsupported(
                        self._base_url, chat_model,
                        _STRUCTURED_OUTPUT_UNSUPPORTED,
                    )
                    print(
                        f"  ⚠️ LLM HTTP 400 (structured output): {detail}",
                        flush=True,
                    )
                    payload.pop('response_format')
                    debug_log(
                        'structured output unavailable; requesting validated '
                        'text within the original deadline',
                        'llm',
                    )
                    attempt += 1
                    continue
                if status in (400, 422) and re.search(r"context|token|maximum", detail, re.IGNORECASE):
                    # Never retry the same oversized payload; let the reply engine
                    # return a concise German explanation instead.
                    self.last_error = LLMServerError(
                        "LLM request exceeded the model context",
                        endpoint=self._base_url, model=chat_model,
                        status=status, error_type="context_overflow", detail=detail,
                    )
                    print(f"  ⚠️ LLM HTTP 400 (context overflow): {detail}", flush=True)
                    raise ContextOverflowError(detail) from exc
                if status == 400 and re.search(r"no models loaded|load a model", detail, re.IGNORECASE):
                    self.last_error = LLMServerError(
                        "No model loaded in LM Studio",
                        endpoint=self._base_url, model=chat_model,
                        status=status, error_type="no_model_loaded", detail=detail,
                    )
                    print(f"  ⚠️ LLM HTTP 400 (no model loaded): {detail}", flush=True)
                    raise LLMServerError(
                        "No model loaded in LM Studio. Please load a model in "
                        "the LM Studio developer page or use 'lms load'.",
                        endpoint=self._base_url, model=chat_model,
                        status=status, error_type="no_model_loaded", detail=detail,
                    ) from exc
                if status == 400 and tools:
                    self.last_error = LLMServerError(
                        "Model rejected native tool calls",
                        endpoint=self._base_url, model=chat_model,
                        status=status, error_type="tools_unsupported", detail=detail,
                    )
                    _mark_capability_unsupported(
                        self._base_url, chat_model, _NATIVE_TOOLS_UNSUPPORTED
                    )
                    print(f"  ⚠️ LLM HTTP 400 (native tools): {detail}", flush=True)
                    raise ToolsNotSupportedError(
                        f"Model {chat_model!r} returned HTTP 400 — native tools API "
                        f"not supported ({detail})"
                    ) from exc
                if attempt == 0 and status in _RETRYABLE_HTTP_STATUS:
                    self.last_error = LLMServerError(
                        f"LLM server temporarily unavailable (HTTP {status})",
                        endpoint=self._base_url, model=chat_model,
                        status=status, error_type=f"http_{status}",
                        detail=detail, retryable=True,
                    )
                    print(f"  ⏳ LLM HTTP {status} (transient); retrying once", flush=True)
                    attempt += 1
                    time.sleep(0.4)
                    continue
                self.last_error = LLMServerError(
                    f"LLM request failed (HTTP {status})",
                    endpoint=self._base_url, model=chat_model,
                    status=status, error_type=f"http_{status}", detail=detail,
                )
                print(f"  ❌ LLM HTTP error: {detail}", flush=True)
                return None
            except requests.exceptions.Timeout:
                self.last_error = LLMServerError(
                    "LLM request timed out",
                    endpoint=self._base_url, model=chat_model,
                    error_type="timeout", detail=f"timeout after {timeout_sec:g}s",
                )
                print(f"  ⏱️ LLM request timed out (configured timeout: {timeout_sec:g}s)", flush=True)
                return None
            except requests.exceptions.ConnectionError as exc:
                if is_timeout_error(exc):
                    self.last_error = LLMServerError(
                        "LLM response read timed out",
                        endpoint=self._base_url, model=chat_model,
                        error_type="timeout", detail="read timeout",
                    )
                    print(f"  ⏱️ LLM request timed out (configured timeout: {timeout_sec:g}s)", flush=True)
                    return None
                if attempt == 0 and not _is_connection_refused(exc):
                    self.last_error = LLMServerError(
                        "LLM connection failed transiently",
                        endpoint=self._base_url, model=chat_model,
                        error_type="connection_error",
                        detail="transient connection failure", retryable=True,
                    )
                    print("  ⏳ LLM connection lost; retrying once", flush=True)
                    attempt += 1
                    time.sleep(0.4)
                    continue
                self.last_error = LLMServerError(
                    "LLM connection failed",
                    endpoint=self._base_url, model=chat_model,
                    error_type=("connection_refused" if _is_connection_refused(exc)
                                else "connection_error"),
                    detail=_describe_connection_error(exc),
                )
                debug_log(f"LLM-REQ {request_id} failed endpoint={self._base_url} model={chat_model} error=connection", "llm")
                # ConnectionError messages embed the configured URL via the
                # underlying urllib3 exception, which can leak account-bearing
                # query strings to stdout. Print only the failure mode and
                # keep the full exception in the debug log.
                print("  ❌ LLM connection error", flush=True)
                debug_log(
                    f"LLM connection error: endpoint={self._base_url} "
                    f"model={chat_model} exc={type(exc).__name__}: {exc}",
                    "llm",
                )
                return None
            except Exception as exc:
                self.last_error = LLMServerError(
                    "LLM request failed",
                    endpoint=self._base_url, model=chat_model,
                    error_type=type(exc).__name__,
                )
                # Generic exception messages can carry whatever the caller
                # embedded (URLs, tokens). Print only the exception class so
                # the user knows *something* failed without leaking what.
                print(f"  ❌ LLM error ({type(exc).__name__})", flush=True)
                return None

        if self.last_error is not None:
            return None
        return None

    def _build_stream_payload(
        self,
        chat_model: str,
        messages: List[Dict[str, Any]],
        extra_options: Optional[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]],
        thinking: bool,
    ) -> Dict[str, Any]:
        """Build the streaming request payload using the same wire rules as chat()."""
        sanitised = strip_nonstandard_message_fields(messages)
        sanitised = self._encode_tool_call_arguments(sanitised)
        extra = dict(extra_options) if isinstance(extra_options, dict) else {}
        if _capability_unsupported(
            self._base_url, chat_model, _STRUCTURED_OUTPUT_UNSUPPORTED
        ):
            extra.pop("response_schema", None)
            extra.pop("response_format", None)
        if _capability_unsupported(
            self._base_url, chat_model, _NATIVE_TOOLS_UNSUPPORTED
        ):
            tools = None

        payload: Dict[str, Any] = {
            "model": chat_model,
            "messages": sanitised,
            "stream": True,
            # Ask servers that support it for usage in the final SSE chunk.
            "stream_options": {"include_usage": True},
        }
        if extra:
            for key, value in extra.items():
                if key == 'response_schema':
                    if value is not None:
                        payload['response_format'] = {'type': 'json_schema', 'json_schema': {
                            'name': 'jarvis_reply', 'strict': False, 'schema': value,
                        }}
                    continue
                elif key in {"keep_alive", "num_ctx", "num_predict", "think",
                             "tool_choice"}:
                    continue
                elif key == "options" and isinstance(value, dict):
                    for inner_key, inner_value in value.items():
                        if inner_key in {"num_ctx", "num_predict", "tool_choice"}:
                            continue
                        if inner_key in _OPENAI_SAFE_OPTIONS or inner_key == "response_format":
                            payload[inner_key] = inner_value
                elif key in _OPENAI_SAFE_OPTIONS or key == "response_format":
                    payload[key] = value
        if tools and isinstance(tools, list) and len(tools) > 0:
            payload["tools"] = tools
        if not thinking and "chat_template_kwargs" not in payload:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        return payload

    def _consume_stream(
        self,
        resp: "requests.Response",
        deadline: float,
        on_token: Optional[Callable[[str], None]],
        chat_model: str,
        request_id: str,
    ) -> Dict[str, Any]:
        """Consume one SSE stream, assemble tool calls and return the chat shape.

        Content deltas are forwarded to ``on_token`` exactly once per SSE
        delta. Tool-call fragments are buffered by index/id/name/arguments
        and only returned after every argument string is valid JSON; an
        incomplete tool call is an error and is never executed by the caller.
        """
        states: Dict[int, Dict[str, Any]] = {}
        usage: Optional[Dict[str, Any]] = None
        completed = False
        emitted_content = False
        emitted_tools = False

        try:
            for raw in iter_stream_lines(resp, deadline):
                if not raw:
                    continue
                line = raw.decode("utf-8", errors="ignore") if isinstance(raw, bytes) else raw
                if not line.startswith("data:"):
                    continue
                payload_str = line[len("data:"):].strip()
                if payload_str == "[DONE]":
                    completed = True
                    break
                try:
                    chunk = json.loads(payload_str)
                except json.JSONDecodeError:
                    # Keep-alive or malformed frame: skip it. A stream that
                    # never finishes is caught below.
                    debug_log("LLM stream: invalid SSE JSON chunk skipped", "llm")
                    continue
                if not isinstance(chunk, dict):
                    continue
                if isinstance(chunk.get("usage"), dict):
                    usage = chunk["usage"]
                choices = chunk.get("choices")
                if not isinstance(choices, list):
                    continue
                for choice in choices:
                    if not isinstance(choice, dict):
                        continue
                    index = choice.get("index", 0)
                    state = states.setdefault(index, {
                        "content": "",
                        "tool_calls": {},
                        "finish_reason": None,
                    })
                    delta = choice.get("delta")
                    if not isinstance(delta, dict):
                        delta = {}
                    content = delta.get("content")
                    if isinstance(content, str) and content:
                        state["content"] += content
                        emitted_content = True
                        if on_token is not None:
                            on_token(content)
                    tool_deltas = delta.get("tool_calls")
                    if isinstance(tool_deltas, list):
                        for tool_delta in tool_deltas:
                            if not isinstance(tool_delta, dict):
                                continue
                            tool_index = tool_delta.get("index", 0)
                            tool_state = state["tool_calls"].setdefault(tool_index, {
                                "id": "",
                                "name": "",
                                "arguments": "",
                            })
                            if tool_delta.get("id") is not None:
                                tool_state["id"] = str(tool_delta["id"])
                            function = tool_delta.get("function")
                            if isinstance(function, dict):
                                name = function.get("name")
                                if isinstance(name, str) and name:
                                    if not tool_state["name"]:
                                        tool_state["name"] = name
                                    elif not tool_state["name"].endswith(name):
                                        tool_state["name"] += name
                                arguments = function.get("arguments")
                                if isinstance(arguments, str) and arguments:
                                    tool_state["arguments"] += arguments
                                    emitted_tools = True
                    finish_reason = choice.get("finish_reason")
                    if isinstance(finish_reason, str) and finish_reason:
                        state["finish_reason"] = finish_reason
        except requests.exceptions.Timeout:
            if emitted_content or emitted_tools:
                raise LLMServerError(
                    "LLM stream timed out after partial output",
                    error_type="stream_partial", detail="read timeout",
                ) from None
            raise
        except requests.exceptions.ConnectionError:
            if emitted_content or emitted_tools:
                raise LLMServerError(
                    "LLM stream disconnected after partial output",
                    error_type="stream_partial", detail="connection error",
                ) from None
            raise
        except Exception as exc:
            if emitted_content or emitted_tools:
                raise LLMServerError(
                    "LLM stream failed after partial output",
                    error_type="stream_partial", detail=type(exc).__name__,
                ) from exc
            raise

        check_stream_deadline(deadline)

        tool_calls: List[Dict[str, Any]] = []
        for index in sorted(states):
            state = states[index]
            for tool_index in sorted(state["tool_calls"]):
                tool_state = state["tool_calls"][tool_index]
                if not tool_state["name"]:
                    if emitted_content:
                        raise LLMServerError(
                            "LLM stream ended with an incomplete tool call name",
                            error_type="stream_partial",
                        )
                    raise LLMServerError(
                        "LLM stream contained an incomplete tool call",
                        error_type="incomplete_stream",
                    )
                raw_arguments = tool_state["arguments"]
                try:
                    arguments = json.loads(raw_arguments) if raw_arguments else {}
                except json.JSONDecodeError:
                    if emitted_content:
                        raise LLMServerError(
                            "LLM stream ended with incomplete tool arguments",
                            error_type="stream_partial",
                        )
                    raise LLMServerError(
                        "LLM stream contained incomplete tool arguments",
                        error_type="incomplete_stream",
                    )
                if not isinstance(arguments, dict):
                    if emitted_content:
                        raise LLMServerError(
                            "LLM stream tool arguments are not an object",
                            error_type="stream_partial",
                        )
                    raise LLMServerError(
                        "LLM stream tool arguments are not an object",
                        error_type="invalid_tool_call",
                    )
                tool_calls.append({
                    "id": tool_state["id"] or f"call_{index}_{tool_index}",
                    "type": "function",
                    "function": {
                        "name": tool_state["name"],
                        "arguments": arguments,
                    },
                })

        content = next(
            (state["content"] for state in states.values() if state["content"]),
            "",
        )
        finish_reason = next(
            (state["finish_reason"] for state in states.values() if state["finish_reason"]),
            None,
        )
        if not completed and not finish_reason:
            if emitted_content or emitted_tools:
                raise LLMServerError(
                    "LLM stream ended without a finish marker",
                    error_type="stream_partial",
                )
            raise LLMServerError(
                "LLM stream ended without content or finish marker",
                error_type="incomplete_stream",
            )

        normalised: Dict[str, Any] = {
            "message": {
                "role": "assistant",
                "content": content,
                "tool_calls": tool_calls or None,
            },
            "choices": [{
                "index": 0,
                "finish_reason": finish_reason,
                "message": {
                    "role": "assistant",
                    "content": content,
                    "tool_calls": tool_calls or None,
                },
            }],
        }
        if usage is not None:
            normalised["usage"] = usage
        debug_log(
            f"LLM-REQ {request_id} stream complete content_chars={len(content)} "
            f"tool_calls={len(tool_calls)} usage={usage}",
            "llm",
        )
        return normalised

    def chat_stream(
        self,
        chat_model: str,
        messages: List[Dict[str, Any]],
        *,
        timeout_sec: float = 30.0,
        extra_options: Optional[Dict[str, Any]] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        thinking: bool = False,
        on_token: Optional[Callable[[str], None]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Stream a chat completion and return the normalized chat response.

        ``on_token`` is called once per content delta. If the stream fails
        after content or tool fragments were emitted, an ``LLMServerError``
        with ``error_type='stream_partial'`` is raised; the caller can keep
        the partial output instead of re-running the full request. Failures
        before any output are raised as normal errors so the caller can fall
        back to a non-streaming request.
        """
        payload = self._build_stream_payload(
            chat_model, messages, extra_options, tools, thinking,
        )
        deadline = time.monotonic() + timeout_sec
        self.last_error = None
        request_id = uuid.uuid4().hex[:8]
        debug_log(
            f"LLM-STREAM {request_id} started endpoint={self._base_url} "
            f"model={chat_model} timeout={timeout_sec:g}s tools={len(tools or [])}",
            "llm",
        )
        attempt = 0
        while attempt < 2:
            remaining = timeout_sec if attempt == 0 else deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                with http.post(
                    f"{self._base_url}/chat/completions",
                    json=payload,
                    headers=self._headers(),
                    timeout=remaining,
                    stream=True,
                ) as resp:
                    resp.raise_for_status()
                    return self._consume_stream(
                        resp, deadline, on_token, chat_model, request_id,
                    )
            except requests.exceptions.HTTPError as exc:
                status = exc.response.status_code if exc.response is not None else None
                detail = _http_error_detail(exc, (self._api_key,))
                if attempt == 0 and status == 400 and "stream_options" in payload:
                    payload.pop("stream_options", None)
                    attempt += 1
                    continue
                if attempt == 0 and status == 400 and 'response_format' in payload:
                    payload.pop('response_format', None)
                    attempt += 1
                    continue
                if status == 400 and tools:
                    self.last_error = LLMServerError(
                        "Model rejected native tool calls",
                        endpoint=self._base_url, model=chat_model,
                        status=status, error_type="tools_unsupported", detail=detail,
                    )
                    _mark_capability_unsupported(
                        self._base_url, chat_model, _NATIVE_TOOLS_UNSUPPORTED,
                    )
                    raise ToolsNotSupportedError(
                        f"Model {chat_model!r} returned HTTP 400 - native tools API "
                        f"not supported ({detail})"
                    ) from exc
                if status == 400 and re.search(r"context|token|maximum", detail, re.IGNORECASE):
                    self.last_error = LLMServerError(
                        "LLM request exceeded the model context",
                        endpoint=self._base_url, model=chat_model,
                        status=status, error_type="context_overflow", detail=detail,
                    )
                    raise ContextOverflowError(detail) from exc
                if status == 400 and re.search(r"no models loaded|load a model", detail, re.IGNORECASE):
                    self.last_error = LLMServerError(
                        "No model loaded in LM Studio",
                        endpoint=self._base_url, model=chat_model,
                        status=status, error_type="no_model_loaded", detail=detail,
                    )
                    raise LLMServerError(
                        "No model loaded in LM Studio. Please load a model in "
                        "the LM Studio developer page or use 'lms load'.",
                        endpoint=self._base_url, model=chat_model,
                        status=status, error_type="no_model_loaded", detail=detail,
                    ) from exc
                if attempt == 0 and status in _RETRYABLE_HTTP_STATUS:
                    self.last_error = LLMServerError(
                        f"LLM server temporarily unavailable (HTTP {status})",
                        endpoint=self._base_url, model=chat_model,
                        status=status, error_type=f"http_{status}",
                        detail=detail, retryable=True,
                    )
                    attempt += 1
                    time.sleep(0.4)
                    continue
                self.last_error = LLMServerError(
                    f"LLM request failed (HTTP {status})",
                    endpoint=self._base_url, model=chat_model,
                    status=status, error_type=f"http_{status}", detail=detail,
                )
                raise self.last_error
            except requests.exceptions.Timeout:
                self.last_error = LLMServerError(
                    "LLM stream timed out",
                    endpoint=self._base_url, model=chat_model,
                    error_type="timeout", detail="timeout after timeout",
                )
                raise self.last_error
            except requests.exceptions.ConnectionError as exc:
                if attempt == 0 and not _is_connection_refused(exc):
                    self.last_error = LLMServerError(
                        "LLM stream connection failed transiently",
                        endpoint=self._base_url, model=chat_model,
                        error_type="connection_error",
                        detail="transient connection failure", retryable=True,
                    )
                    attempt += 1
                    time.sleep(0.4)
                    continue
                self.last_error = LLMServerError(
                    "LLM stream connection failed",
                    endpoint=self._base_url, model=chat_model,
                    error_type=("connection_refused" if _is_connection_refused(exc)
                                else "connection_error"),
                    detail=_describe_connection_error(exc),
                )
                raise self.last_error
            except LLMServerError:
                raise
            except Exception as exc:
                self.last_error = LLMServerError(
                    "LLM stream failed",
                    endpoint=self._base_url, model=chat_model,
                    error_type=type(exc).__name__,
                )
                raise self.last_error

        if self.last_error is not None:
            raise self.last_error
        raise LLMServerError(
            "LLM stream did not complete",
            endpoint=self._base_url, model=chat_model,
            error_type="incomplete_stream",
        )

    # ── embeddings & discovery ────────────────────────────────────────

    def embed(
        self,
        text: str,
        model: str,
        timeout_sec: float = 15.0,
    ) -> Optional[List[float]]:
        try:
            with http.post(
                f"{self._base_url}/embeddings",
                json={"model": model, "input": text},
                headers=self._headers(),
                timeout=timeout_sec,
            ) as resp:
                resp.raise_for_status()
                data = resp.json()
                arr = data.get("data") if isinstance(data, dict) else None
                if isinstance(arr, list) and arr and isinstance(arr[0], dict):
                    vec = arr[0].get("embedding")
                    if isinstance(vec, list):
                        return [float(x) for x in vec]
        except Exception:
            return None
        return None

    def list_models(self, timeout_sec: float = 5.0) -> List[str]:
        try:
            with http.get(
                f"{self._base_url}/models",
                headers=self._headers(),
                timeout=timeout_sec,
            ) as resp:
                resp.raise_for_status()
                data = resp.json()
                arr = data.get("data", []) if isinstance(data, dict) else []
                names: List[str] = []
                for m in arr:
                    if isinstance(m, dict):
                        name = m.get("id")
                        if isinstance(name, str) and name:
                            names.append(name)
                return names
        except Exception:
            return []

    def warm_up(
        self,
        model: str,
        timeout_sec: float = 60.0,
        keep_alive: str = "30m",
    ) -> bool:
        """Warm up the model by sending a minimal inference request.

        Phase 1 (reachability check): calls ``GET /models`` to confirm
        the server is up and has models loaded. Fast (capped at 25 % of
        the budget, max 5 s).

        Phase 2 (model loading): sends a single-token chat completion
        (``max_tokens=1``) so the runtime actually loads the model into
        memory. Without this, an OpenAI-compatible server may leave the
        model cold until the first real request, incurring latency on the
        user's first query. This mirrors what ``OllamaBackend.warm_up()``
        does.

        ``keep_alive`` is accepted for signature parity with
        ``OllamaBackend.warm_up`` but ignored: OpenAI-compatible servers
        manage model residency at server load time and have no per-call
        keep-alive knob.

        Best-effort: errors are swallowed; ``False`` is returned when the
        server is unreachable, the model name is missing, or the inference
        request fails, so the listener can warn the user early."""
        if not self._base_url or not model:
            return False

        # Non-fatal model listing for diagnostics. Do not gate the warmup on
        # it: servers may auto-load models without listing them, and a GET
        # failure must not mask a working chat ping (the reported warmup
        # false-negatives). The chat probes below are authoritative.
        list_to = min(max(timeout_sec * 0.25, 1.0), 5.0)
        try:
            listed = self.list_models(timeout_sec=list_to)
        except Exception as exc:
            listed = []
            debug_log(
                f"warm_up model listing failed (non-fatal): {type(exc).__name__}",
                "llm",
            )
        if not listed:
            debug_log(
                "warm_up: model list empty/unavailable; attempting chat ping anyway",
                "llm",
            )

        # Minimal inference to force model loading. Try the max_tokens=1
        # probe, then retry without max_tokens; log a sanitized reason on
        # failure so startup diagnostics are actionable.
        first_remaining = max(0.1, timeout_sec - list_to)
        chat_deadline = time.monotonic() + first_remaining
        last_detail = ""
        for index, use_max_tokens in enumerate((True, False)):
            # Use the nominal split for the first probe so callers/tests see
            # the documented timeout split; the retry gets whatever remains.
            remaining = (first_remaining if index == 0
                         else max(0.1, chat_deadline - time.monotonic()))
            if remaining <= 0:
                break
            payload = {
                "model": model,
                "messages": [{"role": "user", "content": "ping"}],
                "stream": False,
            }
            if use_max_tokens:
                payload["max_tokens"] = 1
            try:
                with http.post(
                    f"{self._base_url}/chat/completions",
                    json=payload,
                    headers=self._headers(),
                    timeout=remaining,
                ) as resp:
                    if resp.ok:
                        return True
                    last_detail = _response_error_detail(
                        resp, (self._api_key,)
                    )
            except requests.exceptions.Timeout:
                last_detail = f"timeout after {remaining:g}s"
            except Exception as exc:
                last_detail = type(exc).__name__
        debug_log(f"warm_up failed for {model}: {last_detail}", "llm")
        return False

    def check_capabilities(
        self,
        chat_model: str,
        embed_model: Optional[str] = None,
        timeout_sec: float = 8.0,
    ) -> ServerCapabilities:
        """Probe what the server can actually do with real requests: list its
        models, send a tiny chat completion, try a trivial tool call, and ask
        for an embedding. Returns raw booleans (formatting is the caller's
        job). Never raises — every failure mode collapses to a False flag so
        the setup wizard and startup check can report honestly.

        ``chat`` covers both a plain reply and a tool-call-only reply (an empty
        ``content`` with ``tool_calls`` still proves the chat endpoint works)."""
        caps = ServerCapabilities(models=self.list_models(timeout_sec=timeout_sec))
        if caps.models:
            caps.reachable = True

        # Cap generation: we only need to know the endpoint answers, so a short
        # reply keeps the probe fast on large models and avoids a long
        # generation tripping the timeout and reporting a false "chat broken".
        probe = [{"role": "user", "content": "ping"}]
        probe_opts = {"max_tokens": 16}
        try:
            resp = self.chat(chat_model, probe, timeout_sec=timeout_sec, extra_options=probe_opts)
            if isinstance(resp, dict):
                caps.reachable = True
                msg = resp.get("message")
                msg = msg if isinstance(msg, dict) else {}
                caps.chat = bool((msg.get("content") or "").strip()) or bool(msg.get("tool_calls"))
        except requests.exceptions.ConnectionError:
            # Server unreachable — nothing else can succeed either.
            caps.reachable = False
            return caps
        except Exception:
            pass

        if caps.chat:
            trivial_tool = [{
                "type": "function",
                "function": {
                    "name": "ping",
                    "description": "A no-op used to probe tool support.",
                    "parameters": {"type": "object", "properties": {}},
                },
            }]
            try:
                tool_resp = self.chat(chat_model, probe, tools=trivial_tool,
                                       timeout_sec=timeout_sec, extra_options=probe_opts)
                caps.tools = isinstance(tool_resp, dict)
            except ToolsNotSupportedError:
                caps.tools = False
            except Exception:
                caps.tools = False

        em = (embed_model or "").strip() or chat_model
        if self.embed("ping", em, timeout_sec=timeout_sec):
            caps.embeddings = True
            caps.reachable = True

        return caps
