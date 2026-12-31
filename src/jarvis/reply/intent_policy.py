"""Turn intent policy: knowledge vs small talk vs action vs complex task.

The engine already has deterministic routes and an LLM planner.  This module
adds a conservative, explainable decision layer so that:

* pure small talk never pays for memory/tools/planner,
* factual/explanatory questions normally go straight to the LLM without a
  memory or web-search round trip,
* clear single actions can use the deterministic route,
* ambiguous transcripts never trigger an action,
* multi-step/debug/compare/project requests use the LLM/planner/skills and
  may use tools/memory,
* follow-ups and language switches use conversation context,
* missing information is left for the normal clarification/tool-argument
  path instead of being guessed.

It is a policy, not a second engine: the deterministic router and the existing
planner/tool execution remain authoritative once a route/plan is chosen.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable, Mapping, Optional, Sequence

from ..listening.intent_router import (
    clarification_reply,
    is_incomplete_input,
    looks_knowledge_chat,
    looks_reply_only,
    route_deterministic,
)
from .smalltalk import is_smalltalk
from .coreference import has_reference_cue, is_followup_reference
from ..speech.entities import SpeechEntityIndex
from ..speech.resolver import ResolutionContext, TranscriptResult, detect_language


class IntentKind(str, Enum):
    SMALLTALK = "smalltalk"
    KNOWLEDGE = "knowledge"
    REPLY_ONLY = "reply_only"
    ACTION = "action"
    SMART_HOME = "smart_home"
    FOLLOW_UP = "follow_up"
    COMPLEX = "complex"
    AMBIGUOUS = "ambiguous"
    UNKNOWN = "unknown"


_ACTION_CUE_RE = re.compile(
    r"\b(?:öffne|öffnen|starte|start|launch|open|close|schließe|beende|stop|"
    r"setze|set|toggle|schalt|activate|aktiviere|deactivate|deaktiviere|"
    r"check|prüfe|pruefe|zeig|show|restart|fullscreen|vollbild|dimme|dim|"
    r"play|spiele|pause|resume|such|search|find|finde|explain|erklär|erklare|"
    r"vergleiche|plan|diagnose|mach|mache|turn|lauf|run)\b",
    re.IGNORECASE,
)
_COMPLEX_RE = re.compile(
    r"\b(?:debug|fehler|error|vergleiche|compare|plan|planung|mehrstufig|"
    r"multi-step|was ist besser|what is better|mein projekt|my project|"
    r"langsam|slow|diagnose|problem|ursache|cause|lösung|solution)\b"
    r"|funktioniert\b[^\n?]{0,60}\bnicht\b"
    r"|doesn'?t work|does not work"
    r"|warum ist [^?]{0,80}(?:langsam|slow)"
    r"|why \w+ \w* slow",
    re.IGNORECASE,
)
_WEB_SEARCH_RE = re.compile(
    r"\b(?:such|search|find|finde|google|web|online|aktuell|current|news|"
    r"preis|price|wetter|weather|letzte|latest|look up|after schlagen)\b",
    re.IGNORECASE,
)
_FOLLOWUP_CUE_RE = re.compile(
    r"\b(?:und|dann|darauf|davon|daraus|damit|danach|dort|das|denn|noch|"
    r"same|that|it|this|them|there|again|weiter|continue)\b",
    re.IGNORECASE,
)
_CORRECTION_RE = re.compile(
    r"\b(?:nein|statt|stattdessen|ich meinte|ich mein|korrektur|korrigiere|"
    r"noch mal|enspricht|not|actually|i meant|rather)\b",
    re.IGNORECASE,
)
_LANGUAGE_SWITCH_RE = re.compile(
    r"\b(?:auf\s+(?:dem\s+)?(?:deutsch|englisch|französisch|franzosisch|"
    r"spanisch|italienisch|niederländisch|portugiesisch|ürkisch|türkisch)|"
    r"in\s+(?:dem\s+)?(?:deutsch|englisch|französisch|franzosisch|"
    r"spanisch|italienisch|niederländisch|portugiesisch|ürkisch|türkisch)|"
    r"sprich\s+(?:auf\s+)?(?:deutsch|englisch)|respond\s+in\s+(?:german|english)|"
    r"speak\s+(?:german|english)|in\s+(?:german|english)|on\s+(?:german|english))\b",
    re.IGNORECASE,
)
_LANGUAGE_WORD_RE = re.compile(
    r"\b(deutsch|german|englisch|english|französisch|franzosisch|french|"
    r"spanisch|spanish|italienisch|italian|niederländisch|dutch|"
    r"portugiesisch|portuguese|ürkisch|turkish)\b",
    re.IGNORECASE,
)
_LANGUAGE_CODES = {
    "deutsch": "de", "german": "de", "englisch": "en", "english": "en",
    "französisch": "fr", "franzosisch": "fr", "french": "fr",
    "spanisch": "es", "spanish": "es", "italienisch": "it", "italian": "it",
    "niederländisch": "nl", "dutch": "nl",
    "portugiesisch": "pt", "portuguese": "pt", "ürkisch": "tr", "turkish": "tr",
}


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").casefold()).strip()


def _language_target(text: str) -> Optional[str]:
    match = _LANGUAGE_SWITCH_RE.search(text or "")
    if not match:
        # Fall back to any named language near the request phrases.
        window = (text or "").lower()
        if any(word in window for word in ("auf", "in", "sprich", "respond", "speak", "on")):
            match = _LANGUAGE_WORD_RE.search(window)
    if not match:
        return None
    token = match.group(0)
    found = _LANGUAGE_WORD_RE.search(token)
    if not found:
        # The switch regex may consume the language word; search the tail.
        found = _LANGUAGE_WORD_RE.search(text or "")
    if not found:
        return None
    return _LANGUAGE_CODES.get(found.group(0).casefold())


def _strip_language_switch(text: str, target: Optional[str]) -> str:
    if not target:
        return text or ""
    # Remove the matched switch phrase and any immediately adjacent filler.
    remaining = _LANGUAGE_SWITCH_RE.sub(" ", text or "")
    remaining = re.sub(r"\b(?:bitte|danke|gerne|mal|jetzt|danach)\b", " ", remaining, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", remaining).strip(" ?.,!")


def _is_language_only(text: str, target: Optional[str]) -> bool:
    if not target:
        return False
    remaining = _strip_language_switch(text, target)
    if not remaining:
        return True
    # Pure acknowledgments/politeness around the switch.
    if re.fullmatch(r"(?:bitte|danke|gerne|ok|okay|alright|gut|ja|nein|thats all|that's all)[?.! ]*",
                   remaining, flags=re.IGNORECASE):
        return True
    # If the remaining text has no action/question/knowledge cue, treat it as
    # a language acknowledgement rather than a new request.
    if not _ACTION_CUE_RE.search(remaining) and not re.search(r"\?|\b(?:was|what|warum|why|erklär|explain|woher|where|wer|who|wann|when)\b",
                                                      remaining, flags=re.IGNORECASE):
        return True
    return False


_SMART_HOME_RE = re.compile(
    r"(?:licht|lampe|lampen|led|rgb|strip|stripe|strips|fixture|devices?|"
    r"device|heimnetz|smart home|smarthome|beleuchtung|rollos|thermostat|"
    r"klima|steckdose|steckdosen|switch|schalter)",
    re.IGNORECASE,
)


def _looks_smarthome(text: str) -> bool:
    return bool(_SMART_HOME_RE.search(text or ""))


def _has_action_cue(text: str) -> bool:
    return bool(_ACTION_CUE_RE.search(text or ""))


_MUTATING_RE = re.compile(
    r"\b(?:restart|neu starten|start|stop|schließe|schliesse|beende|deactivate|"
    r"deaktiviere|activate|aktiviere|setze|set|turn|öffne|öffnen|starte|start|"
    r"launch|open|close|dimme|dim|fullscreen|vollbild)\b",
    re.IGNORECASE,
)
_READONLY_SYSTEM_TOOLS = {"getSystemInfo", "getSystemStats"}
_LAUNCH_VAGUE_RE = re.compile(
    r"\b(?:dienst|service|prozess|process|fenster|window|musik|music|"
    r"strip|stripe|licht|light|system|pc|rechner|computer|daemon|daemon)\b",
    re.IGNORECASE,
)
_ARTICLES = ("den", "die", "das", "der", "the", "meinen", "meine", "meinem",
             "meiner", "deinen", "deine", "deinem", "deiner", "mein", "mein")


def _clean_app_target(value: str) -> str:
    target = (value or "").strip()
    changed = True
    while changed:
        changed = False
        words = target.split()
        if words and words[0].casefold() in _ARTICLES:
            target = " ".join(words[1:]).strip()
            changed = True
    return target


def _launch_target_is_safe(app: str, text: str) -> bool:
    """Reject vague launch targets such as "den Dienst" or "den Prozess"."""
    clean = _clean_app_target(app)
    if not clean:
        return False
    if _LAUNCH_VAGUE_RE.search(clean):
        return False
    # A restart/start/stop of a service/process must not be turned into a
    # launch of an app named after that service.
    if re.search(r"\b(?:restart|neu starten|stop|deactivate|deaktiviere|start)\b",
                 text or "", re.IGNORECASE) and re.search(
        r"\b(?:dienst|service|prozess|process|daemon|systemd)\b", text or "",
        re.IGNORECASE,
    ):
        return False
    return True


def _is_readonly_inventory_route(route, text: str) -> bool:
    """Do not execute a read-only inventory for a clearly mutating request."""
    if route is None or route.tool not in _READONLY_SYSTEM_TOOLS:
        return False
    return bool(_MUTATING_RE.search(text or ""))


def _mixed_action_clauses(text: str) -> list[str]:
    """Split command-like conjunctions without breaking 'and' inside words."""
    normalised = text or ""
    parts = re.split(r"\s+(?:und|and|then)\s+", normalised, flags=re.IGNORECASE)
    if len(parts) < 2:
        return []
    return [part.strip() for part in parts if part.strip() and _has_action_cue(part)]


_PICK_ONE_RE = re.compile(
    r"\b(?:such(?:e| en)? dir? (?:eine|einen|irgendetwas|etwas) aus|"
    r"pick (?:one|something)|choose (?:one|something)|"
    r"mir (?:egal|egal aus)|sag mir eine)\b",
    re.IGNORECASE,
)


def _needs_web_search(text: str) -> bool:
    if _PICK_ONE_RE.search(text or ""):
        return False
    return bool(_WEB_SEARCH_RE.search(text or ""))


def _looks_complex(text: str, mixed_actions: Sequence[str]) -> bool:
    if len(mixed_actions) > 1:
        return True
    if _COMPLEX_RE.search(text or ""):
        return True
    words = len((text or "").split())
    if words >= 28:
        return True
    # A question plus an action/request is usually a multi-step task.
    if "?" in (text or "") and _has_action_cue(text or ""):
        return True
    return False


def _mentioned_keys(index: Optional[SpeechEntityIndex], texts: Iterable[str]) -> tuple[str, ...]:
    if index is None:
        return ()
    keys: list[str] = []
    for text in texts:
        if not text:
            continue
        try:
            for match in index.find(text, limit=8):
                if match.entity.key not in keys:
                    keys.append(match.entity.key)
        except Exception:
            continue
    return tuple(keys)


def _last_tool_name(messages: Sequence[Mapping[str, object]]) -> Optional[str]:
    for message in reversed(messages):
        if not isinstance(message, Mapping):
            continue
        role = str(message.get("role") or "")
        tool_name = message.get("tool_name")
        if role == "tool" and tool_name:
            return str(tool_name)
        if role == "assistant":
            tool_calls = message.get("tool_calls")
            if isinstance(tool_calls, list) and tool_calls:
                first = tool_calls[0]
                if isinstance(first, Mapping):
                    name = first.get("function", {}).get("name") if isinstance(first.get("function"), Mapping) else None
                    if name:
                        return str(name)
    return None


def _last_action_text(messages: Sequence[Mapping[str, object]]) -> str:
    for message in reversed(messages):
        if not isinstance(message, Mapping):
            continue
        role = str(message.get("role") or "")
        content = message.get("content")
        if role == "tool":
            return str(content or "")[:500]
        if role == "assistant" and not message.get("tool_calls"):
            text = str(content or "").strip()
            if text:
                return text[:500]
    return ""


@dataclass
class ConversationContext:
    recent_messages: tuple[Mapping[str, object], ...] = ()
    last_user: str = ""
    last_assistant: str = ""
    recent_texts: tuple[str, ...] = ()
    mentioned_keys: tuple[str, ...] = ()
    last_tool: Optional[str] = None
    last_action: str = ""
    topic: str = ""
    response_language: Optional[str] = None
    language_switch: Optional[str] = None
    language_only: bool = False
    is_correction: bool = False
    mixed_actions: tuple[str, ...] = ()
    follow_up: bool = False

    def as_resolution_context(self) -> ResolutionContext:
        return ResolutionContext(
            recent_texts=self.recent_texts,
            mentioned_keys=self.mentioned_keys,
            response_language=self.response_language,
        )


def build_conversation_context(
    recent_messages: Sequence[Mapping[str, object]],
    current_text: str,
    *,
    index: Optional[SpeechEntityIndex] = None,
    meta: Optional[TranscriptResult] = None,
    current_response_language: Optional[str] = None,
) -> ConversationContext:
    messages = tuple(m for m in (recent_messages or []) if isinstance(m, Mapping))
    texts = [str(m.get("content") or "") for m in messages if str(m.get("role") or "") in {"user", "assistant"}]
    texts = [t for t in texts if t.strip()]
    last_user = next(iter(reversed(texts)), "") if texts else ""
    # last_assistant: the most recent assistant text (tool results are not
    # natural-language answers, but they are useful as last_action).
    assistant_texts = [
        str(m.get("content") or "") for m in reversed(messages)
        if str(m.get("role") or "") == "assistant" and str(m.get("content") or "").strip()
    ]
    last_assistant = assistant_texts[0] if assistant_texts else ""
    recent_texts = tuple((texts[-6:] + [current_text])[-8:]) if texts else (current_text,)
    if not recent_texts or not recent_texts[-1]:
        recent_texts = (current_text,)

    switch_text = current_text
    for message in reversed(messages):
        if str(message.get("role") or "") == "user":
            candidate = str(message.get("content") or "")
            if _language_target(candidate):
                switch_text = candidate
                break
    target = _language_target(current_text) or _language_target(switch_text)
    language_only = _is_language_only(current_text, target) if target else False
    response_language = target or current_response_language
    if response_language not in {"de", "en"} and response_language is not None:
        # Other languages are valid for the LLM/TTS if configured; keep them.
        pass

    mentioned = _mentioned_keys(index, [current_text, *recent_texts[-4:]])
    if meta is not None:
        # The resolver already knows its candidates; surface their keys for
        # follow-up/context use without re-running matching.
        for candidate in meta.alternatives[:3]:
            for key in candidate.entity_keys:
                if key not in mentioned:
                    mentioned.append(key)
    last_tool = _last_tool_name(messages)
    last_action = _last_action_text(messages)
    correction = bool(_CORRECTION_RE.search(current_text or "")) and bool(last_action or last_assistant)
    mixed = tuple(_mixed_action_clauses(current_text or ""))
    follow_up = bool(
        is_followup_reference(current_text or "")
        or has_reference_cue(current_text or "")
        or bool(re.search(r"\b(?:und jetzt|und dann|danach|noch mal|same again|wieder)\b", current_text or "", re.IGNORECASE))
    ) and bool(last_user or last_assistant or last_tool)

    topic = ""
    if index is not None:
        for text in (current_text, last_user):
            matches = index.find(text or "", limit=3)
            if matches:
                topic = matches[0].entity.name
                break

    return ConversationContext(
        recent_messages=messages,
        last_user=last_user,
        last_assistant=last_assistant,
        recent_texts=recent_texts,
        mentioned_keys=tuple(mentioned),
        last_tool=last_tool,
        last_action=last_action,
        topic=topic,
        response_language=response_language,
        language_switch=target,
        language_only=language_only,
        is_correction=correction,
        mixed_actions=mixed,
        follow_up=follow_up,
    )


@dataclass
class TurnIntent:
    kind: IntentKind
    text: str
    reason: str
    response_language: Optional[str] = None
    clarification: Optional[str] = None
    context: ConversationContext = field(default_factory=ConversationContext)
    allow_tools: bool = False
    allow_memory: bool = False
    allow_planner: bool = False
    allow_web_search: bool = False
    use_deterministic_route: bool = False
    language_only: bool = False
    action_like: bool = False
    mixed_actions: tuple[str, ...] = ()

    @property
    def actionable(self) -> bool:
        return self.kind in {IntentKind.ACTION, IntentKind.SMART_HOME, IntentKind.FOLLOW_UP, IntentKind.COMPLEX}


def _default_response_language(
    text: str,
    *,
    current: Optional[str],
    stt_language: Optional[str],
) -> str:
    if current in {"de", "en"}:
        return current
    if stt_language in {"de", "en"}:
        return stt_language
    detected, _confidence, _mixed = detect_language(text)
    return detected if detected in {"de", "en"} else "de"


def classify_turn(
    text: str,
    *,
    cfg: Optional[object] = None,
    index: Optional[SpeechEntityIndex] = None,
    meta: Optional[TranscriptResult] = None,
    recent_messages: Sequence[Mapping[str, object]] = (),
    stt_language: Optional[str] = None,
    current_response_language: Optional[str] = None,
) -> TurnIntent:
    """Classify one user turn without executing anything.

    ``meta.text`` is the corrected transcript when available; routing should
    use that, while the original is retained for logs/clarification.  The
    policy is deliberately conservative: unknown/ambiguous turns fall back to
    the LLM/chat path rather than a guessed action.
    """
    raw_text = text or ""
    effective_text = meta.text if meta is not None and meta.text else raw_text
    context = build_conversation_context(
        recent_messages,
        raw_text,
        index=index,
        meta=meta,
        current_response_language=current_response_language,
    )
    # If the resolver corrected the text, language detection should use the
    # corrected form for response language, but keep the original for any
    # user-facing clarification already produced by the resolver.
    response_language = context.response_language
    if response_language not in {"de", "en"}:
        response_language = _default_response_language(
            effective_text,
            current=current_response_language,
            stt_language=stt_language,
        )
    if context.language_switch in {"de", "en"}:
        response_language = context.language_switch

    def intent(
        kind: IntentKind,
        reason: str,
        *,
        clarification: Optional[str] = None,
        allow_tools: bool = False,
        allow_memory: bool = False,
        allow_planner: bool = False,
        allow_web_search: bool = False,
        use_deterministic_route: bool = False,
        language_only: bool = False,
        action_like: bool = False,
        mixed_actions: Sequence[str] = (),
    ) -> TurnIntent:
        return TurnIntent(
            kind=kind,
            text=effective_text,
            reason=reason,
            response_language=response_language,
            clarification=clarification,
            context=context,
            allow_tools=allow_tools,
            allow_memory=allow_memory,
            allow_planner=allow_planner,
            allow_web_search=allow_web_search,
            use_deterministic_route=use_deterministic_route,
            language_only=language_only,
            action_like=action_like,
            mixed_actions=tuple(mixed_actions),
        )

    # 1. An uncertain/ambiguous actionable transcript is never executed.
    if meta is not None and meta.needs_clarification:
        return intent(
            IntentKind.AMBIGUOUS,
            "transcript_ambiguous_or_low_confidence",
            clarification=meta.clarification or clarification_reply(raw_text),
            allow_tools=False,
            allow_memory=False,
            allow_planner=False,
            action_like=meta.action_like,
        )
    if meta is not None and meta.ambiguous and meta.action_like:
        return intent(
            IntentKind.AMBIGUOUS,
            "transcript_ambiguous",
            clarification=meta.clarification or clarification_reply(raw_text),
            allow_tools=False,
            allow_memory=False,
            allow_planner=False,
            action_like=True,
        )

    # 2. Language-only acknowledgements and explicit switches.
    if context.language_switch in {"de", "en"}:
        if context.language_only:
            return intent(
                IntentKind.REPLY_ONLY,
                "language_switch",
                allow_tools=False,
                allow_memory=False,
                allow_planner=False,
                language_only=True,
            )
        # A real request with an explicit response language: continue below
        # but keep the requested language for the answer/TTS.

    # 3. Small talk / bare social turns.
    if is_smalltalk(effective_text):
        return intent(IntentKind.SMALLTALK, "deterministic_smalltalk")

    # 4. Incomplete input (without an active follow-up/answer context).
    if is_incomplete_input(effective_text) and not (
        context.follow_up or context.is_correction or meta is not None
    ):
        return intent(
            IntentKind.AMBIGUOUS,
            "incomplete_input",
            clarification=clarification_reply(effective_text),
            allow_tools=False,
            allow_memory=False,
        )

    # 5. Deterministic single actions (and local replies).
    mixed = context.mixed_actions
    route = route_deterministic(effective_text, cfg)
    if _is_readonly_inventory_route(route, effective_text):
        # "Restart den Dienst" must not run the service *listing* tool.
        route = None
    if route is not None and route.tool == "launchApp":
        if not _launch_target_is_safe(str((route.args or {}).get("app") or ""), effective_text):
            route = None
    if route is not None and not mixed:
        if route.reply and not route.tool:
            return intent(
                IntentKind.REPLY_ONLY,
                "deterministic_reply",
                allow_tools=False,
                allow_memory=False,
                allow_planner=False,
                use_deterministic_route=True,
            )
        if route.tool == "setLight":
            return intent(
                IntentKind.SMART_HOME,
                "deterministic_smarthome",
                allow_tools=True,
                allow_memory=False,
                allow_planner=False,
                use_deterministic_route=True,
                action_like=True,
            )
        return intent(
            IntentKind.ACTION,
            "deterministic_action",
            allow_tools=True,
            allow_memory=False,
            allow_planner=False,
            use_deterministic_route=True,
            action_like=True,
        )

    # 6. Complex / multi-step / debugging / comparison / project requests.
    complex_like = _looks_complex(effective_text, mixed) or bool(mixed)
    if complex_like:
        return intent(
            IntentKind.COMPLEX,
            "complex_or_multi_step",
            allow_tools=True,
            allow_memory=True,
            allow_planner=True,
            allow_web_search=_needs_web_search(effective_text),
            action_like=_has_action_cue(effective_text),
            mixed_actions=mixed,
        )

    # 7. Knowledge / reply-only requests: normally no memory/tools/web search.
    knowledge = looks_knowledge_chat(effective_text) or looks_reply_only(effective_text)
    if knowledge:
        return intent(
            IntentKind.KNOWLEDGE if looks_knowledge_chat(effective_text) else IntentKind.REPLY_ONLY,
            "knowledge_or_reply_only",
            allow_tools=_needs_web_search(effective_text),
            allow_memory=False,
            allow_planner=False,
            allow_web_search=_needs_web_search(effective_text),
        )

    # 8. Explicit action-like requests without a deterministic route: let the
    # LLM/tool selection resolve them, and ask for missing arguments via the
    # existing tool schema path rather than guessing here.  Smart-home wording
    # is kept separate so tool selection can prefer device/light tools.
    if _has_action_cue(effective_text) or meta is not None and meta.action_like:
        kind = IntentKind.SMART_HOME if _looks_smarthome(effective_text) else IntentKind.ACTION
        return intent(
            kind,
            "action_requires_llm_tool_selection",
            allow_tools=True,
            allow_memory=True,
            allow_planner=True,
            allow_web_search=_needs_web_search(effective_text),
            action_like=True,
            mixed_actions=mixed,
        )

    # 9. Follow-ups with conversation context but no new action cue.
    if context.follow_up and (context.last_user or context.last_assistant or context.last_tool):
        return intent(
            IntentKind.FOLLOW_UP,
            "conversation_followup",
            allow_tools=True,
            allow_memory=True,
            allow_planner=True,
            allow_web_search=_needs_web_search(effective_text),
            action_like=False,
            mixed_actions=mixed,
        )

    # 10. General knowledge / open question: LLM answer, no forced tools or
    # memory unless the user explicitly asked for current/search information.
    return intent(
        IntentKind.KNOWLEDGE,
        "general_knowledge",
        allow_tools=_needs_web_search(effective_text),
        allow_memory=False,
        allow_planner=False,
        allow_web_search=_needs_web_search(effective_text),
    )