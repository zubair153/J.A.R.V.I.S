"""Shared, lazily built speech entity index.

The index is process-cached because scanning desktop entries/Flatpak and tool
metadata on every utterance would be wasteful.  Callers can force a refresh
when applications/skills change or in tests.  Conversation-specific boosts are
applied per turn by the resolver without rebuilding the base index.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

from .entities import Entity, SpeechEntityIndex, build_entity_index


_INDEX_CACHE: Optional[SpeechEntityIndex] = None
_INDEX_TOOLS_SIG: Optional[tuple] = None


def _tool_description(tool: Any) -> str:
    getter = getattr(tool, "description", None)
    if callable(getter):
        try:
            return str(getter() or "")
        except Exception:
            return ""
    if isinstance(tool, Mapping):
        return str(tool.get("description") or "")
    return ""


def _tools_signature(tools: Optional[Mapping[str, Any]]) -> Optional[tuple]:
    if tools is None:
        return None
    try:
        return tuple(
            (str(name), _tool_description(tool)[:200])
            for name, tool in tools.items()
        )
    except Exception:
        return tuple(str(name) for name in tools)


def get_speech_entity_index(
    cfg: Optional[Any] = None,
    *,
    tools: Optional[Mapping[str, Any]] = None,
    refresh: bool = False,
) -> SpeechEntityIndex:
    """Return the cached dynamic entity index.

    ``tools`` may be a tool mapping (as in ``BUILTIN_TOOLS``) or None to use
    the built-in registry lazily.  Smart-home devices/services can be supplied
    through ``cfg.smart_home_devices`` / ``cfg.smart_home_services`` when the
    deployment has them; otherwise the index uses the system/technical/tool
    seeds and installed apps/skills.
    """
    global _INDEX_CACHE, _INDEX_TOOLS_SIG
    signature = _tools_signature(tools)
    if refresh or _INDEX_CACHE is None or (signature is not None and signature != _INDEX_TOOLS_SIG):
        if tools is None:
            try:
                from ..tools.registry import BUILTIN_TOOLS as tools  # type: ignore
            except Exception:
                tools = None
        devices = getattr(cfg, "smart_home_devices", None) or []
        services = getattr(cfg, "smart_home_services", None) or []
        descriptions = None
        if tools:
            descriptions = {str(name): _tool_description(tool) for name, tool in tools.items()}
        _INDEX_CACHE = build_entity_index(
            devices=devices,
            services=services,
            tool_names=list(tools.keys()) if tools else None,
            tool_descriptions=descriptions,
            include_defaults=True,
        )
        _INDEX_TOOLS_SIG = signature
    return _INDEX_CACHE


def reset_speech_entity_index() -> None:
    """Clear the cached index (tests/runtime reloads)."""
    global _INDEX_CACHE, _INDEX_TOOLS_SIG
    _INDEX_CACHE = None
    _INDEX_TOOLS_SIG = None