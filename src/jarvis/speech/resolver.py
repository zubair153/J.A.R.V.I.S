"""Transcript resolution, uncertainty handling and clarification.

STT output is treated as a hypothesis, not ground truth.  This module combines:

* dynamic entities from :mod:`jarvis.speech.entities` (apps, skills, devices,
  services, system components, tools and technical terms),
* optional ASR alternatives/word probabilities,
* recent conversation mentions/context,
* a light action heuristic, so app names are only substituted when the user
  is plausibly asking for an app action.

It never invents a dictionary translation and never replaces an unknown word.
When several actionable interpretations are similarly plausible it returns an
ambiguity instead of choosing one, so the caller can ask a targeted question
rather than execute a risky action.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Optional, Sequence

from .entities import Entity, EntityMatch, SpeechEntityIndex, normalise_key

_WORD = re.compile(r"\w+", re.UNICODE)
_ACTION_RE = re.compile(
    r"\b(?:öffne|öffnen|starte|starte|start|launch|open|close|schließe|schliesse|"
    r"beende|stop|setze|set|toggle|schalt|activate|aktiviere|deactivate|"
    r"deaktiviere|check|prüfe|pruefe|zeig|show|restart|fullscreen|vollbild|"
    r"dimme|dim|increase|vermehrde|decrease|vermehrde|play|spiele|pause|"
    r"resume|fortschritt|zurück|previous|next|nächste|explain|erklär|erklare|"
    r"vergleiche|plan|planung|summarize|fasse|zusammenfasse|diagnose|"
    r"mach|mache|turn|such|search|find|finde|go|geh|navigate|navigiere)\b",
    re.IGNORECASE,
)

_APP_ACTION_KINDS = {"app", "tool", "process"}
_DEVICE_ACTION_KINDS = {"system", "service", "device", "light", "technical"}
_CHECK_ACTION_KINDS = {"system", "technical", "tool", "service", "device"}
_MEDIA_ACTION_KINDS = {"system", "technical", "tool", "service"}

_DE_STOPWORDS = frozenset({
    "und", "oder", "das", "die", "der", "den", "dem", "des", "ein", "eine",
    "einen", "einem", "einer", "ich", "du", "er", "sie", "es", "wir", "ihr",
    "nicht", "ist", "sind", "war", "waren", "bitte", "mal", "mein", "meine",
    "meinen", "meinem", "meiner", "dein", "deine", "denn", "dann", "dort",
    "hier", "noch", "auch", "mit", "von", "zu", "zum", "zur", "für", "auf",
    "nach", "bei", "aus", "über", "unter", "führ", "mach", "mache", "mein",
    "wie", "was", "wo", "wer", "warum", "wann", "welcher", "welche",
    "öffne", "öffnen", "starte", "starte", "start", "launch", "check",
    "prüfe", "pruefe", "zeig", "show", "erklär", "erklare", "such",
    "search", "restart", "fullscreen", "vollbild",
})
# Command cues must never be rewritten as entities.  Without this, a
# seeded "service" term with the alias "restart" turns "Restart den Dienst"
# into "service den Dienst", which is both ungrammatical and ambiguous.
_ACTION_VERBS = frozenset({
    "öffne", "öffnen", "starte", "start", "launch", "open", "close",
    "schließe", "schliesse", "beende", "stop", "setze", "set", "toggle",
    "schalt", "activate", "aktiviere", "deactivate", "deaktiviere",
    "check", "prüfe", "pruefe", "zeig", "show", "restart", "fullscreen",
    "vollbild", "dimme", "dim", "increase", "vermehrde", "decrease",
    "vermehrde", "play", "spiele", "pause", "resume", "fortschritt",
    "zurück", "previous", "next", "nächste", "explain", "erklär",
    "erklare", "vergleiche", "plan", "planung", "summarize", "fasse",
    "zusammenfasse", "diagnose", "mach", "mache", "turn", "such", "search",
    "find", "finde", "go", "geh", "navigate", "navigiere",
})
_EN_STOPWORDS = frozenset({
    "the", "a", "an", "and", "or", "to", "of", "in", "on", "for", "with",
    "my", "your", "our", "me", "us", "i", "you", "he", "she", "it", "we",
    "they", "is", "are", "was", "were", "not", "please", "can", "could",
    "would", "should", "what", "how", "where", "who", "why", "when",
    "which", "open", "start", "launch", "close", "stop", "check", "show",
    "explain", "search", "find", "restart", "fullscreen", "turn", "set",
    "activate", "deactivate", "increase", "decrease", "play", "pause",
    "next", "previous", "plan", "compare", "summarize", "diagnose",
})


def _normalise(text: str) -> str:
    return normalise_key(text or "")


def detect_language(text: str) -> tuple[str, float, bool]:
    """Cheap de/en/mixed detection for prompting and response language.

    Returns ``(code, confidence, mixed)``.  This is not a full language ID;
    it intentionally ignores product/technical tokens and uses function
    words, so "Öffne Brave und search nach Linux" stays German-dominant while
    "Check mal meine GPU usage" is mixed.  Explicit user language requests
    take precedence in the policy.
    """
    tokens = [t for t in _WORD.findall((text or "").casefold()) if t]
    if not tokens:
        return "unknown", 0.0, False
    de = sum(1 for t in tokens if t in _DE_STOPWORDS)
    en = sum(1 for t in tokens if t in _EN_STOPWORDS)
    if de == 0 and en == 0:
        # A short technical/product-only utterance: do not guess a language.
        return "unknown", 0.2, False
    if de and en:
        if abs(de - en) >= 2:
            code = "de" if de > en else "en"
            return code, min(0.9, 0.55 + 0.1 * abs(de - en)), False
        return "mixed", 0.55, True
    if de:
        return "de", min(0.95, 0.6 + 0.08 * de), False
    return "en", min(0.95, 0.6 + 0.08 * en), False


def _action_kinds(text: str) -> Optional[set[str]]:
    """Return compatible entity kinds for a command-like utterance.

    ``None`` means no clear command cue (a question/statement/explanation).
    The heuristic is intentionally broad for verbs, while nouns alone do not
    trigger an action.
    """
    if not text:
        return None
    normalised = _normalise(text)
    # A question mark alone is not an action; explicit interrogatives about
    # how/why something works go to the LLM, not to a device/app action.
    if re.search(r"\b(?:warum|why|erklär|explain|was is|what is|wie funkt|how does)\b", normalised):
        # "check why ..." is still diagnostic; allow system/technical.
        if re.search(r"\b(?:check|prüfe|pruefe|diagnose|debug|fehler|error)\b", normalised):
            return set(_CHECK_ACTION_KINDS)
        return None
    if not _ACTION_RE.search(normalised):
        return None
    if re.search(r"\b(öffne|öffnen|starte|start|launch|open|close|schließe|beende|stop)\b", normalised):
        return set(_APP_ACTION_KINDS)
    if re.search(r"\b(turn|schalt|setze|set|activate|aktiviere|deactivate|deaktiviere|dimme|dim|fullscreen|vollbild|restart|neu starten|check|prüfe|pruefe|zeig|show|such|search|find|finde|explain|erklär|erklare|vergleiche|plan|diagnose)\b", normalised):
        return set(_DEVICE_ACTION_KINDS) | set(_CHECK_ACTION_KINDS) | set(_MEDIA_ACTION_KINDS)
    return set(_CHECK_ACTION_KINDS)


def _replace_all(raw: str, surface: str, replacement: str) -> tuple[str, int]:
    if not surface:
        return raw, 0
    pattern = re.compile(re.escape(surface), re.IGNORECASE)
    return pattern.sub(replacement, raw), len(pattern.findall(raw))


def _edit_penalty(original: str, candidate: str) -> float:
    if original == candidate:
        return 0.0
    # Small penalty for each additional edit; keeps one precise correction
    # preferable to a cascade of fuzzy substitutions.
    import difflib

    ratio = difflib.SequenceMatcher(None, original, candidate).ratio()
    return max(0.0, (1.0 - ratio)) * 0.35


def _matched_surface(raw: str, match: EntityMatch) -> str:
    """Return the actual raw-token surface for a match, if it can be found."""
    for candidate in (match.surface, match.phrase):
        if not candidate:
            continue
        found = re.search(re.escape(candidate), raw, re.IGNORECASE)
        if found:
            return found.group(0)
    return match.surface or match.phrase


def _candidate_text(raw: str, matches: Sequence[EntityMatch]) -> tuple[str, list[EntityMatch]]:
    """Apply a bounded set of entity substitutions in one pass."""
    ordered = sorted(
        matches,
        key=lambda m: (-m.score, -len(m.surface or m.phrase), m.entity.key),
    )
    chosen: list[EntityMatch] = []
    used_spans: list[tuple[int, int]] = []
    result = raw
    for match in ordered[:4]:
        surface = _matched_surface(result, match)
        if not surface:
            continue
        # Skip overlaps with an already replaced span (approximate: compare
        # the lower-cased surface occurrences).
        pattern = re.compile(re.escape(surface), re.IGNORECASE)
        match_obj = pattern.search(result)
        if not match_obj:
            continue
        start, end = match_obj.span()
        if any(start < old_end and end > old_start for old_start, old_end in used_spans):
            continue
        result, _count = _replace_all(result, surface, match.entity.name)
        used_spans.append((start, end))
        chosen.append(match)
    return result, chosen


def _raw_has_capitalized_entity(raw: str, entity: Entity) -> bool:
    for phrase in entity.phrases():
        if re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", raw):
            return True
    return False


def _clarification_text(
    candidates: Sequence[EntityMatch],
    language: str,
    *,
    uncertain_only: bool = False,
) -> str:
    names = []
    for item in candidates[:3]:
        entity = getattr(item, "entity", item)
        name = entity.name
        if name not in names:
            names.append(name)
    if not names:
        if language.startswith("en"):
            return "Sorry, I didn't catch that. Could you say that again?"
        return "Wie hast du das gesagt? Könntest du es wiederholen?"
    if uncertain_only:
        if language.startswith("en"):
            return f"I'm not sure which one you mean: {', '.join(names)}. Could you clarify?"
        return f"Ich bin mir nicht sicher, ob du {', '.join(names)} meinst. Könntest du es präzisieren?"
    if language.startswith("en"):
        return f"Did you mean {', '.join(names)}? Please clarify."
    return f"Meintest du {', '.join(names)}? Bitte präzisiere."


@dataclass(frozen=True)
class TranscriptCandidate:
    text: str
    score: float
    source: str  # original | entity_correction | asr_alternative
    entity_keys: tuple[str, ...] = ()
    match_type: str = ""


@dataclass
class TranscriptResult:
    raw_text: str
    text: str
    language: str
    language_confidence: float
    language_mixed: bool
    confidence: Optional[float]
    uncertain: bool
    ambiguous: bool
    action_like: bool
    needs_clarification: bool
    clarification: str
    corrections: tuple[str, ...]
    alternatives: tuple[TranscriptCandidate, ...]
    action_kinds: tuple[str, ...]
    diagnostic: dict

    @property
    def empty(self) -> bool:
        return not self.text.strip()


@dataclass
class ResolutionContext:
    """Conversation context used to disambiguate a transcript."""

    recent_texts: tuple[str, ...] = ()
    mentioned_keys: tuple[str, ...] = ()
    response_language: Optional[str] = None
    action_hint: Optional[set[str]] = None


class TranscriptResolver:
    def __init__(
        self,
        index: SpeechEntityIndex,
        *,
        ambiguity_margin: float = 0.12,
        confidence_threshold: float = 0.50,
        very_low_confidence: float = 0.35,
    ):
        self.index = index
        self.ambiguity_margin = ambiguity_margin
        self.confidence_threshold = confidence_threshold
        self.very_low_confidence = very_low_confidence

    def resolve(
        self,
        raw: str,
        *,
        language: Optional[str] = None,
        confidence: Optional[float] = None,
        alternatives: Optional[Sequence[str | TranscriptCandidate]] = None,
        words: Optional[Sequence[Mapping[str, Any]]] = None,
        context: Optional[ResolutionContext] = None,
        action_hint: Optional[set[str]] = None,
        include_raw_diagnostic: bool = False,
    ) -> TranscriptResult:
        raw_text = raw or ""
        ctx = context or ResolutionContext()
        detected_code, detected_conf, mixed = detect_language(raw_text)
        language = language or detected_code
        if language == "mixed":
            # Keep "mixed" for diagnostics; the policy/delivery layer picks a
            # concrete response language from the request/default.
            language_for_text = "mixed"
        else:
            language_for_text = language or "unknown"

        word_confidence: Optional[float] = None
        if words:
            values: list[float] = []
            for word in words:
                if isinstance(word, Mapping):
                    value = word.get("probability", word.get("conf", word.get("confidence")))
                else:
                    value = getattr(word, "probability", None) or getattr(word, "conf", None)
                try:
                    values.append(max(0.0, min(1.0, float(value))))
                except (TypeError, ValueError):
                    continue
            if values:
                word_confidence = sum(values) / len(values)

        effective_confidence = confidence
        if effective_confidence is None and word_confidence is not None:
            effective_confidence = word_confidence

        # Boost entities mentioned recently; this is the context-aware part.
        search_index = self.index
        if ctx.recent_texts:
            search_index = self.index.boost_texts(ctx.recent_texts)
        boost_keys = set(ctx.mentioned_keys)
        matches = search_index.find(raw_text, limit=24, boost_keys=boost_keys)
        # Keep the strongest/longest match per entity.  This prevents a
        # short alias ("code") from replacing a token inside a longer named
        # app ("Kilo Code" must not become "kilo Visual Studio Code").
        best_by_entity: dict[str, EntityMatch] = {}
        for match in sorted(
            matches,
            key=lambda m: (-m.score, -len(m.surface or m.phrase), m.entity.key),
        ):
            best_by_entity.setdefault(match.entity.key, match)
        ranked_matches = list(best_by_entity.values())
        filtered_matches: list[EntityMatch] = []
        for match in ranked_matches:
            my_surface = normalise_key(match.surface or match.phrase)
            redundant = False
            for other in ranked_matches:
                if other.entity.key == match.entity.key:
                    continue
                other_surface = normalise_key(other.surface or other.phrase)
                if len(other_surface) <= len(my_surface) or not my_surface:
                    continue
                if my_surface in other_surface and re.search(
                    re.escape(other_surface), raw_text, re.IGNORECASE
                ):
                    redundant = True
                    break
            if not redundant:
                filtered_matches.append(match)
        matches = filtered_matches
        # Never replace a command cue itself, even when a technical seed
        # lists a similar word (e.g. "service" aliases once included
        # "restart").  The cue remains part of the corrected text.
        replacement_matches = [
            match for match in matches
            if normalise_key(match.surface or match.phrase) not in _ACTION_VERBS
        ]
        action_kinds = set(action_hint or _action_kinds(raw_text) or ())
        action_like = bool(action_kinds)

        candidates: dict[str, TranscriptCandidate] = {}
        original = TranscriptCandidate(raw_text, 1.0, "original")
        candidates[raw_text] = original

        # ASR alternatives (if a backend supplies them) are first-class
        # hypotheses; score them with the same entity/action heuristics.
        for item in alternatives or []:
            if isinstance(item, TranscriptCandidate):
                alt_text = item.text
                alt_score = item.score
                alt_keys = item.entity_keys
                alt_type = item.match_type
                alt_source = item.source
            else:
                alt_text = str(item)
                alt_score = 0.0
                alt_keys = ()
                alt_type = ""
                alt_source = "asr_alternative"
            if not alt_text or alt_text == raw_text:
                continue
            alt_matches = search_index.find(alt_text, limit=16, boost_keys=boost_keys)
            if alt_matches:
                alt_text2, chosen = _candidate_text(alt_text, alt_matches[:4])
                if alt_text2 != alt_text:
                    alt_matches = chosen
                # Prefer an alternative that yields a strong actionable match.
                actionable = [
                    m for m in alt_matches
                    if (not action_kinds or any(k in m.entity.kinds for k in action_kinds))
                ]
                if actionable:
                    best = actionable[0]
                    alt_score = max(alt_score, best.score + 0.05)
                    alt_keys = (best.entity.key,)
                    alt_type = best.match_type
                else:
                    alt_score = max(alt_score, 0.55)
            candidates.setdefault(alt_text, TranscriptCandidate(
                alt_text2 if alt_text != alt_text else alt_text,
                max(0.0, min(1.0, alt_score)),
                alt_source,
                tuple(alt_keys),
                alt_type,
            ))

        # Generate entity corrections from the original transcript.
        corrections: list[str] = []
        correction_candidates: list[tuple[str, TranscriptCandidate]] = []
        for match in replacement_matches[:10]:
            if action_kinds:
                if not any(kind in match.entity.kinds for kind in action_kinds):
                    continue
            else:
                # Without an action cue, avoid rewriting ordinary prose
                # ("der brave Vogel").  Exact/alias product mentions and
                # recently discussed entities are still corrected.
                recently_mentioned = bool(ctx.mentioned_keys and match.entity.key in ctx.mentioned_keys)
                if not (_raw_has_capitalized_entity(raw_text, match.entity)
                        or recently_mentioned):
                    # Never rewrite ordinary prose on the basis of a
                    # case-insensitive STT match alone ("der brave Vogel").
                    continue
            candidate_text, chosen = _candidate_text(raw_text, [match])
            if candidate_text == raw_text or not chosen:
                continue
            # Prefer the entity's canonical name; the match surface is the
            # ASR/alias form.
            chosen = chosen[0]
            score = match.score
            if ctx.mentioned_keys and match.entity.key in ctx.mentioned_keys:
                score += 0.10
            if match.entity.mentions:
                score += min(0.10, 0.02 * match.entity.mentions)
            if match.match_type in {"fuzzy", "phonetic"}:
                score -= 0.03
            if effective_confidence is not None and effective_confidence < self.confidence_threshold:
                score -= 0.05
            score -= _edit_penalty(raw_text, candidate_text)
            score = max(0.0, min(1.0, score))
            if candidate_text in candidates:
                # Keep the higher-scoring representation.
                existing = candidates[candidate_text]
                if score > existing.score:
                    candidates[candidate_text] = TranscriptCandidate(
                        candidate_text, score, "entity_correction",
                        (match.entity.key,), match.match_type,
                    )
                continue
            corrections.append(
                f"'{_matched_surface(raw_text, match)}' -> '{match.entity.name}' "
                f"({match.match_type})"
            )
            correction_candidates.append((candidate_text, TranscriptCandidate(
                candidate_text, score, "entity_correction",
                (match.entity.key,), match.match_type,
            )))
            candidates[candidate_text] = correction_candidates[-1][1]

        # Combined multi-entity correction when all matches are strong and
        # compatible (e.g. "open Brave and search Linux").
        if len(replacement_matches) >= 2:
            compatible = [
                m for m in replacement_matches
                if (not action_kinds or any(k in m.entity.kinds for k in action_kinds))
            ]
            if len(compatible) >= 2 and all(m.score >= 0.82 for m in compatible[:2]):
                combined_text, combined_matches = _candidate_text(raw_text, compatible[:3])
                if combined_text != raw_text and len({m.entity.key for m in combined_matches}) >= 2:
                    score = min(m.score for m in combined_matches) - 0.05
                    candidates.setdefault(combined_text, TranscriptCandidate(
                        combined_text, max(0.0, min(1.0, score)),
                        "entity_correction",
                        tuple(m.entity.key for m in combined_matches),
                        "combined",
                    ))

        # Choose among actionable candidates when this is a command.
        ranked = sorted(
            candidates.values(),
            key=lambda c: (-c.score, len(c.text)),
        )
        chosen = ranked[0]
        ambiguous = False
        needs_clarification = False
        clarification = ""
        # Actionable candidates are those carrying a known entity whose
        # kinds are compatible with the detected command.
        entity_by_key = {e.key: e for e in self.index.entities}
        actionable = []
        for candidate in ranked:
            if not candidate.entity_keys:
                continue
            keys = candidate.entity_keys
            kinds: set[str] = set()
            for key in keys:
                entity = entity_by_key.get(key)
                if entity is not None:
                    kinds.update(entity.kinds)
            if not action_kinds or any(k in kinds for k in action_kinds):
                actionable.append(candidate)

        if action_like and actionable:
            # A unique actionable interpretation may be a phonetic/ASR
            # correction; execute it, but mark uncertainty.  Several equally
            # plausible actionable targets require a clarifying question.
            best = actionable[0]
            runners = [c for c in actionable[1:] if c.score >= best.score - self.ambiguity_margin]
            if runners:
                ambiguous = True
                needs_clarification = True
                chosen = best
                clarification = _clarification_text(
                    [entity_by_key[k] for k in best.entity_keys if k in entity_by_key]
                    + [
                        entity_by_key[k]
                        for c in runners[:2]
                        for k in c.entity_keys
                        if k in entity_by_key
                    ],
                    language_for_text,
                )
            else:
                chosen = best
                if effective_confidence is not None and effective_confidence < self.very_low_confidence:
                    # Very low ASR confidence plus only a fuzzy/phonetic
                    # target: do not execute blindly.
                    if best.match_type in {"fuzzy", "phonetic", "combined"}:
                        needs_clarification = True
                        clarification = _clarification_text(
                            [entity_by_key[k] for k in best.entity_keys if k in entity_by_key],
                            language_for_text,
                            uncertain_only=True,
                        )
        elif action_like and not actionable:
            # The action cue has no known target; leave the text to the LLM
            # rather than inventing an entity.  If ASR confidence is very low,
            # ask for a repeat.
            if effective_confidence is not None and effective_confidence < self.very_low_confidence:
                needs_clarification = True
                clarification = _clarification_text([], language_for_text, uncertain_only=True)

        # Non-action text: still surface high-confidence corrections, but do
        # not force a clarification just because two technical terms are close.
        if not action_like:
            if ambiguous:
                # Keep the best candidate but let the LLM/chat answer; a
                # clarification would be inappropriate for an explanation.
                chosen = ranked[0]
            elif effective_confidence is not None and effective_confidence < self.confidence_threshold:
                # Low confidence without an actionable target: mark uncertain
                # but do not block an explanation/knowledge answer.
                chosen = ranked[0]

        if chosen.source == "original" and len(corrections) == 0:
            text = raw_text
        else:
            text = chosen.text
        # If a strong exact/alias correction exists but the original is also
        # actionable and equal, prefer the exact/original to avoid churn.
        if not action_like:
            exact = next(
                (c for c in ranked if c.source == "entity_correction" and c.score >= 0.94),
                None,
            )
            if exact is not None and (not actionable or exact.score >= (actionable[0].score if actionable else 0)):
                chosen = exact
                text = exact.text

        # Several actionable entities can collapse to the same corrected
        # text (for example two apps both named "Task Manager").  The
        # transcript alone cannot choose between them, so ask instead of
        # silently executing one.  A single combined multi-entity correction
        # is a deliberate request for several targets and is not ambiguity.
        if action_like and not needs_clarification:
            actionable_matches = [
                match for match in replacement_matches
                if not action_kinds or any(k in match.entity.kinds for k in action_kinds)
            ]
            groups: dict[str, list[EntityMatch]] = {}
            for match in actionable_matches:
                candidate_text, _ = _candidate_text(raw_text, [match])
                groups.setdefault(candidate_text, []).append(match)
            same_text_groups = [
                group for group in groups.values()
                if len({match.entity.key for match in group}) > 1
                and max(match.score for match in group)
                - min(match.score for match in group) <= self.ambiguity_margin
            ]
            if same_text_groups:
                ambiguous = True
                needs_clarification = True
                ambiguous_entities: list[Entity] = []
                for group in same_text_groups[:2]:
                    for match in group:
                        if all(match.entity.key != entity.key for entity in ambiguous_entities):
                            ambiguous_entities.append(match.entity)
                clarification = _clarification_text(
                    ambiguous_entities, language_for_text
                )

        uncertain = bool(
            ambiguous
            or (effective_confidence is not None and effective_confidence < self.confidence_threshold)
            or (chosen.source == "entity_correction" and chosen.match_type in {"fuzzy", "phonetic", "combined"})
        )
        if needs_clarification:
            uncertain = True
        if not clarification and needs_clarification:
            clarification = _clarification_text([], language_for_text, uncertain_only=True)

        # Stable, bounded diagnostics.  Raw transcript text is omitted by
        # default (it is private); include it only for explicit debug calls,
        # after secret scrubbing and truncation.
        diagnostic = {
            "component": "transcript_resolver",
            "language": language_for_text,
            "language_confidence": round(detected_conf, 3),
            "language_mixed": bool(mixed),
            "confidence": None if effective_confidence is None else round(effective_confidence, 3),
            "uncertain": bool(uncertain),
            "ambiguous": bool(ambiguous),
            "action_like": bool(action_like),
            "action_kinds": sorted(action_kinds),
            "corrections": list(corrections[:8]),
            "candidate_keys": list(dict.fromkeys(
                key for candidate in ranked[:5] for key in candidate.entity_keys
            )),
            "candidate_scores": [round(c.score, 3) for c in ranked[:5]],
            "raw_length": len(raw_text),
            "text_length": len(text),
            "raw_sha256": hashlib.sha256(raw_text.encode("utf-8")).hexdigest()[:16] if raw_text else "",
        }
        if include_raw_diagnostic and raw_text:
            from ..utils.redact import scrub_secrets

            diagnostic["raw_preview"] = scrub_secrets(raw_text)[:240]

        alternatives = tuple(
            c for c in ranked[:5]
        )
        return TranscriptResult(
            raw_text=raw_text,
            text=text,
            language=language_for_text,
            language_confidence=detected_conf,
            language_mixed=bool(mixed),
            confidence=effective_confidence,
            uncertain=uncertain,
            ambiguous=ambiguous,
            action_like=action_like,
            needs_clarification=needs_clarification,
            clarification=clarification,
            corrections=tuple(dict.fromkeys(corrections)),
            alternatives=alternatives,
            action_kinds=tuple(sorted(action_kinds)),
            diagnostic=diagnostic,
        )


def correct_transcript(
    text: str,
    index: SpeechEntityIndex,
    **kwargs: Any,
) -> TranscriptResult:
    """Convenience wrapper for callers that only need the resolved text."""
    return TranscriptResolver(index).resolve(text, **kwargs)


def format_alternatives(result: TranscriptResult, limit: int = 3) -> str:
    """Return a compact, diagnostic-friendly list of candidate texts."""
    return " | ".join(candidate.text[:120] for candidate in result.alternatives[:limit])