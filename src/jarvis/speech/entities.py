"""Dynamic speech-entity index for multilingual recognition.

The index is built from the machine Jarvis actually knows: desktop/Flatpak
applications, skills, smart-home devices/services when supplied, system
components, tool names/descriptions and a small technical/product seed.  It is
not a command grammar and it is not a static list of every possible command.
Unknown words remain unknown; the resolver only replaces a token when a known
entity is a strong, context-appropriate candidate.

Consumers:
* Whisper/faster-whisper/MLX: ``hotwords`` / ``initial_prompt`` / ``prompt``.
* Wyoming Vosk: ``transcript_terms`` / ``context`` (when the provider
  supports them; the event schema exposes both).
* Post-transcription resolution: candidate generation and ambiguity checks.

The seed lists are deliberately small and data-only.  They make common
developer/IT products and technical terms recognizable on minimal systems, but
they do not encode commands.  App/skill/device discovery is dynamic; callers
can pass explicit entities or empty lists to control scanning.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

_UI_UNDERSCORE = re.compile(r"[_-]+")
_WHITESPACE = re.compile(r"\s+")
_NON_WORD = re.compile(r"[^\w\s]+", re.UNICODE)
_WORD = re.compile(r"\w+", re.UNICODE)


def normalise_key(text: str) -> str:
    """Case/accent-insensitive matching key that keeps word boundaries."""
    value = unicodedata.normalize("NFKC", text or "").casefold()
    value = value.replace("&", " and ")
    value = _UI_UNDERSCORE.sub(" ", value)
    value = _NON_WORD.sub(" ", value)
    return _WHITESPACE.sub(" ", value).strip()


def _phonetic_key(text: str) -> str:
    """Cheap consonant skeleton for rough name matching.

    This is not a full metaphone implementation; it is intentionally conservative
    so only genuinely similar spellings are considered.  Vowels are ignored and
    a few common confusions are folded.
    """
    value = normalise_key(text)
    value = re.sub(r"[^a-z]", "", value)
    if not value:
        return ""
    # Fold common phonetic equivalents before keeping consonants.
    folds = {
        "c": "k", "f": "v", "g": "j", "k": "k", "q": "k", "s": "z",
        "t": "d", "w": "v", "x": "s", "y": "i",
    }
    value = "".join(folds.get(ch, ch) for ch in value)
    # Remove vowels and duplicate consonants; keep a rough skeleton.
    value = re.sub(r"[aeiou]", "", value)
    value = re.sub(r"(.)\1+", r"\1", value)
    return value


@dataclass(frozen=True)
class Entity:
    key: str
    name: str
    aliases: tuple[str, ...] = ()
    kinds: tuple[str, ...] = ("app",)
    source: str = "seed"
    installed: bool = True
    mentions: int = 0
    extra: Mapping[str, Any] = field(default_factory=dict)

    def phrases(self) -> tuple[str, ...]:
        values: list[str] = [self.name, *self.aliases]
        # A compact key is useful for typed/config entities, but not for
        # fuzzy matching very short internal keys.
        if len(self.key) >= 4:
            values.append(self.key)
        seen: set[str] = set()
        result: list[str] = []
        for value in values:
            if not value:
                continue
            normalised = normalise_key(value)
            if normalised and normalised not in seen:
                seen.add(normalised)
                result.append(value)
        return tuple(result)


@dataclass(frozen=True)
class EntityMatch:
    entity: Entity
    phrase: str
    score: float
    match_type: str  # exact | alias | keyword | fuzzy | phonetic
    surface: str = ""

    @property
    def entity_key(self) -> str:
        return self.entity.key


def _coerce_entity(value: Mapping[str, Any] | Entity) -> Entity:
    if isinstance(value, Entity):
        return value
    aliases = value.get("aliases") or ()
    if isinstance(aliases, str):
        aliases = (aliases,)
    kinds = value.get("kinds") or value.get("kind") or "app"
    if isinstance(kinds, str):
        kinds = (kinds,)
    extra = dict(value.get("extra") or {})
    if "installed" in value:
        extra["installed"] = bool(value["installed"])
    return Entity(
        key=str(value.get("key") or value.get("name") or "").strip(),
        name=str(value.get("name") or value.get("key") or "").strip(),
        aliases=tuple(str(a) for a in aliases if a),
        kinds=tuple(str(k) for k in kinds if k),
        source=str(value.get("source") or "extra"),
        installed=bool(value.get("installed", True)),
        mentions=int(value.get("mentions") or 0),
        extra=extra,
    )


def _desktop_entries(directories: Sequence[Path]) -> Iterable[Entity]:
    for directory in directories:
        try:
            paths = sorted(Path(directory).glob("*.desktop"))
        except OSError:
            continue
        for desktop_file in paths:
            try:
                if not desktop_file.is_file():
                    continue
                name = None
                localised: dict[str, str] = {}
                exec_line = None
                no_display = False
                hidden = False
                with desktop_file.open("r", encoding="utf-8", errors="ignore") as handle:
                    for line in handle:
                        line = line.strip()
                        if line.startswith("NoDisplay="):
                            no_display = line.split("=", 1)[1].strip().lower() == "true"
                        elif line.startswith("Hidden="):
                            hidden = line.split("=", 1)[1].strip().lower() == "true"
                        elif line.startswith("Name[de]="):
                            localised.setdefault("de", line.split("=", 1)[1])
                        elif line.startswith("Name[en]="):
                            localised.setdefault("en", line.split("=", 1)[1])
                        elif line.startswith("Name=") and name is None:
                            name = line.split("=", 1)[1]
                        elif line.startswith("Exec=") and exec_line is None:
                            exec_line = line.split("=", 1)[1]
                if no_display or hidden or not name:
                    continue
                name = localised.get("de") or localised.get("en") or name
                executable = _executable_from_desktop_exec(exec_line or "")
                installed = bool(executable) and shutil.which(executable) is not None
                aliases = [desktop_file.stem, executable or ""]
                aliases.extend(localised.values())
                yield Entity(
                    key=f"app:{normalise_key(name)}",
                    name=name,
                    aliases=tuple(a for a in aliases if a),
                    kinds=("app",),
                    source="desktop",
                    installed=installed,
                    extra={
                        "desktop_id": desktop_file.stem,
                        "executable": executable or "",
                        "flatpak_id": None,
                    },
                )
            except OSError:
                continue


def _executable_from_desktop_exec(exec_line: str) -> Optional[str]:
    if not exec_line:
        return None
    try:
        # Strip simple field codes; do not attempt a full desktop-entry parser.
        line = re.sub(r"%[fFuUdDpNnVmMkK]", " ", exec_line)
        tokens = line.split()
        if not tokens:
            return None
        index = 0
        # Handle `env VAR=value ...` and `flatpak run ...` by finding the
        # actual executable rather than treating "env"/"flatpak" as one.
        while index < len(tokens):
            token = tokens[index]
            if token == "env":
                index += 1
                while index < len(tokens) and "=" in tokens[index] and not tokens[index].startswith("/"):
                    index += 1
                continue
            if token == "flatpak" and index + 1 < len(tokens) and tokens[index + 1] == "run":
                # The app id is not an executable on PATH; desktop entries for
                # Flatpak apps are covered by the Flatpak scan too.
                return None
            return token.strip('"')
            index += 1
    except Exception:
        return None
    return None


def _flatpak_entities() -> Iterable[Entity]:
    if shutil.which("flatpak") is None:
        return
    try:
        result = subprocess.run(
            ["flatpak", "list", "--app", "--columns=application,name"],
            capture_output=True, text=True, timeout=3.0, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return
    if result.returncode != 0:
        return
    for line in (result.stdout or "").splitlines():
        parts = line.split("\t")
        if len(parts) < 2:
            continue
        app_id, name = parts[0].strip(), parts[1].strip()
        if not name:
            continue
        yield Entity(
            key=f"app:{normalise_key(name)}",
            name=name,
            aliases=(app_id,),
            kinds=("app",),
            source="flatpak",
            installed=True,
            extra={"flatpak_id": app_id, "executable": None},
        )


def _skill_entities(directories: Sequence[Path]) -> Iterable[Entity]:
    for directory in directories:
        try:
            path = Path(directory)
            if not path.exists():
                continue
            files = [path] if path.name == "SKILL.md" else sorted(path.glob("**/SKILL.md"))
        except OSError:
            continue
        for skill_file in files:
            try:
                text = skill_file.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            name = None
            description = None
            if text.startswith("---"):
                end = text.find("\n---", 3)
                if end != -1:
                    front = text[3:end]
                    for line in front.splitlines():
                        if line.startswith("name:") and name is None:
                            name = line.split(":", 1)[1].strip().strip('"\'')
                        elif line.startswith("description:") and description is None:
                            description = line.split(":", 1)[1].strip().strip('"\'')
            if not name:
                match = re.search(r"^#\s+(.+?)\s*$", text, re.MULTILINE)
                name = match.group(1) if match else skill_file.parent.name
            aliases = [skill_file.parent.name]
            if description:
                aliases.append(description[:120])
            yield Entity(
                key=f"skill:{normalise_key(name)}",
                name=name,
                aliases=tuple(dict.fromkeys(a for a in aliases if a)),
                kinds=("skill",),
                source="skill",
                extra={"path": str(skill_file)},
            )


def _tool_entities(tools: Optional[Mapping[str, Any]]) -> Iterable[Entity]:
    if not tools:
        return
    for name, tool in tools.items():
        if name is None:
            continue
        description = ""
        getter = getattr(tool, "description", None)
        if callable(getter):
            try:
                description = str(getter() or "")
            except Exception:
                description = ""
        elif isinstance(tool, Mapping):
            description = str(tool.get("description") or "")
        aliases = [str(name)]
        if description:
            # A short description helps match spoken phrases such as "the
            # system statistics tool"; do not use it as a raw hotword dump.
            aliases.append(description[:180])
        yield Entity(
            key=f"tool:{normalise_key(str(name))}",
            name=str(name),
            aliases=tuple(dict.fromkeys(a for a in aliases if a)),
            kinds=("tool",),
            source="tool",
            extra={"description": description[:500]},
        )


def _system_entities() -> list[Entity]:
    definitions = {
        "CPU": ("cpu", "prozessor", "processor", "core", "cores", "load", "lauflast"),
        "GPU": ("gpu", "grafikkarte", "graphics card", "vram", "cuda"),
        "RAM": ("ram", "arbeitsspeicher", "working memory", "memory"),
        "Disk": ("disk", "platte", "speicherplatz", "storage", "laufwerk", "drive"),
        "Network": ("network", "netzwerk", "bandwidth", "bandbreite", "interfaces", "interfaces"),
        "Temperature": ("temperature", "temperatur", "thermals", "luftfuehrung"),
        "Battery": ("battery", "akku", "ladezustand"),
        "Processes": ("processes", "prozesse", "tasks", "tasks"),
        # Keep generic German nouns out of the entity aliases: "Dienst" in
        # "Restart den Dienst" is a common noun, not the system component
        # "Services".  This avoids rewriting the user's request.
        "Services": ("services", "systemd", "daemon"),
        "Operating System": ("operating system", "operating system", "os", "betriebssystem", "linux", "windows"),
        "Display": ("display", "bildschirm", "monitor", "resolution", "aufloesung"),
        "Window": ("window", "fenster", "fullscreen", "vollbild", "workspace"),
        "Audio": ("audio", "audio", "sound", "ton", "volume", "lautstärke"),
        "Media": ("media", "musik", "music", "player", "wiedergabe", "playlist"),
        "Power": ("power", "strom", "verbrauch", "watt"),
        "Fan": ("fan", "lüfter", "luefter", "kuehlung", "kuehlung"),
    }
    entities: list[Entity] = []
    for name, aliases in definitions.items():
        entities.append(Entity(
            key=f"system:{normalise_key(name)}",
            name=name,
            aliases=tuple(dict.fromkeys(a for a in aliases if a)),
            kinds=("system",),
            source="system",
        ))
    return entities


# Bounded seed for products/terms that may not have a desktop entry in a
# minimal container.  Dynamic discovery still wins; this is data, not a
# command grammar.  Add products via build_entity_index(extra_entities=...).
_DEFAULT_PRODUCTS: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    ("Brave", ("brave browser", "brave-browser"), ("browser", "web")),
    ("Firefox", ("firefox esr",), ("browser", "web")),
    ("Google Chrome", ("chrome", "google chrome"), ("browser", "web")),
    ("Chromium", ("chromium browser",), ("browser", "web")),
    ("Visual Studio Code", ("vscode", "vs code", "code", "codium", "vscodium"),
     ("editor", "ide", "development")),
    ("Discord", ("discord app",), ("chat", "messaging")),
    ("OpenRGB", ("open rgb",), ("rgb", "peripherals", "lighting")),
    ("WLED", ("w led", "led strip", "ledstrippe"), ("led", "lighting", "rgb", "smart home")),
    ("Home Assistant", ("homeassistant", "hass"), ("smart home", "home automation", "ha")),
    ("Kilo Code", ("kilo", "kilo code"), ("coding", "ai assistant", "development")),
    ("Task Manager", ("taskmanager", "task manager app", "system monitor"),
     ("processes", "performance", "applications")),
    ("Docker", ("docker engine",), ("container", "containers")),
    ("Kubernetes", ("k8s",), ("containers", "orchestration")),
    ("Homebrew", ("home brew",), ("package manager", "macos")),
    ("Spotify", ("spotify desktop",), ("music", "media", "streaming")),
    ("VLC", ("videolan",), ("media", "video", "player")),
)

_DEFAULT_TERMINAL_TERMS: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    ("Python", ("python3", "pip", "venv", "virtualenv"), ("programming", "language")),
    ("JavaScript", ("javascript", "js", "node.js", "nodejs"), ("programming", "language", "web")),
    ("TypeScript", ("typescript", "ts"), ("programming", "language", "web")),
    ("Java", ("java jdk", "jdk"), ("programming", "language", "jvm")),
    ("C++", ("cpp", "c plus plus"), ("programming", "language")),
    ("C#", ("c sharp", "dotnet", ".net"), ("programming", "language", "microsoft")),
    ("Rust", ("rust lang",), ("programming", "language")),
    ("Go", ("golang",), ("programming", "language")),
    ("Ruby", ("ruby on rails", "rails"), ("programming", "language", "web")),
    ("PHP", ("php-fpm",), ("programming", "language", "web")),
    ("Kotlin", ("kotlin multiplatform",), ("programming", "language", "android")),
    ("Swift", ("swift ios",), ("programming", "language", "apple")),
    ("API", ("rest api", "endpoint", "endpoints"), ("technology", "web", "software")),
    ("SDK", ("software development kit",), ("technology", "software")),
    ("HTTP", ("https", "rest", "request", "response"), ("web", "network", "protocol")),
    ("WebSocket", ("web socket", "ws"), ("network", "realtime", "protocol")),
    ("MQTT", ("mqtt broker",), ("iot", "network", "protocol")),
    ("Git", ("version control", "commit", "branch", "repository", "rebase", "merge"),
     ("development", "version control")),
    ("SSH", ("secure shell",), ("network", "remote", "terminal")),
    ("Docker", ("container", "containers", "image", "compose"), ("devops", "containers")),
    ("Kubernetes", ("pod", "pods", "deployment", "cluster", "helm"), ("devops", "containers")),
    ("SQL", ("database", "query", "queries", "schema", "postgresql", "mysql"), ("database", "data")),
    ("LLM", ("large language model", "language model", "tokens", "prompt", "rag"),
     ("ai", "technology", "model")),
    ("DDP", ("digital display pipeline", "led protocol", "wled protocol"),
     ("lighting", "protocol", "led", "network")),
    ("WLED", ("led strip", "ledstrippe", "effect", "effects"), ("lighting", "rgb", "smart home")),
    ("OpenRGB", ("peripheral", "peripherals", "keyboard lighting", "mouse lighting"),
     ("rgb", "lighting", "devices")),
    ("Home Assistant", ("smart home", "home automation", "entity", "entities",
                        "automation", "automations", "hass"),
     ("smart home", "iot", "devices")),
    ("compiler", ("compile", "compilation", "clang", "gcc"), ("programming", "build")),
    ("interpreter", ("interpret", "runtime", "bytecode"), ("programming", "runtime")),
    ("debugger", ("debug", "debugging", "stack trace", "traceback", "exception",
                  "segfault", "crash", "error"), ("programming", "debugging")),
    ("regex", ("regular expression", "regexp"), ("text", "pattern", "programming")),
    ("ORM", ("object relational mapper",), ("database", "programming")),
    ("CI/CD", ("continuous integration", "continuous deployment", "pipeline",
               "pipeline"), ("devops", "automation")),
    ("VPN", ("virtual private network",), ("network", "security", "privacy")),
    ("firewall", ("pf firewall", "ufw", "iptables"), ("network", "security")),
    ("kernel", ("linux kernel",), ("operating system", "linux")),
    ("driver", ("device driver", "grafiktreiber", "treiber"), ("system", "drivers")),
    ("package", ("packages", "dependency", "dependencies", "install", "repository"),
     ("software", "development")),
    ("latency", ("lag", "delay", "delayed"), ("network", "performance", "audio")),
    ("throughput", ("bandwidth", "speed", "download", "upload"), ("network", "performance")),
    ("temperature", ("temp", "fan", "cooling", "cold", "hot"), ("system", "hardware")),
    ("fullscreen", ("full screen", "maximise", "maximize", "maximize window"),
     ("window", "display", "ui")),
    # Action verbs are intentionally not aliases: they are command cues,
    # not application/service names.  Replacing "Restart" with "service"
    # turns a valid command into a malformed entity phrase.
    ("service", ("systemd", "daemon", "unit"),
     ("system", "server", "operating system")),
    ("process", ("processes", "task", "tasks", "pid"), ("system", "operating system")),
)

_DEFAULT_TECHNICAL: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    _DEFAULT_PRODUCTS + _DEFAULT_TERMINAL_TERMS
)


def _seed_entities() -> list[Entity]:
    entities: list[Entity] = []
    for name, aliases, kinds in _DEFAULT_TECHNICAL:
        entities.append(Entity(
            key=f"technical:{normalise_key(name)}",
            name=name,
            aliases=aliases,
            kinds=tuple(dict.fromkeys(("technical", *kinds))),
            source="seed",
        ))
    # Products are also apps when a desktop entry exists; keep the seed kind
    # broad so recognition works on minimal systems, while dynamic app entries
    # add the app kind/installed information.
    for name, aliases, kinds in _DEFAULT_PRODUCTS:
        entities.append(Entity(
            key=f"app:{normalise_key(name)}",
            name=name,
            aliases=aliases,
            kinds=("app", "technical", *kinds),
            source="seed",
            installed=False,
        ))
    entities.extend(_system_entities())
    return entities


def _merge_entities(existing: Sequence[Entity], additions: Iterable[Entity]) -> list[Entity]:
    merged: dict[str, Entity] = {entity.key: entity for entity in existing}
    for entity in additions:
        if not entity.key:
            continue
        current = merged.get(entity.key)
        if current is None:
            merged[entity.key] = entity
            continue
        # Prefer installed/dynamic entries and richer aliases; preserve mentions.
        aliases = tuple(dict.fromkeys((*current.aliases, *entity.aliases)))
        kinds = tuple(dict.fromkeys((*current.kinds, *entity.kinds)))
        merged[entity.key] = Entity(
            key=current.key,
            name=current.name,
            aliases=aliases,
            kinds=kinds,
            source=entity.source if entity.source != "seed" else current.source,
            installed=current.installed or entity.installed,
            mentions=max(current.mentions, entity.mentions),
            extra={**current.extra, **entity.extra},
        )
    return list(merged.values())


def app_launch_argv(entity: Entity) -> Optional[list[str]]:
    """Return a safe launch argv for an installed app entity, if known."""
    if not entity.installed:
        return None
    flatpak_id = entity.extra.get("flatpak_id")
    if flatpak_id and shutil.which("flatpak"):
        return ["flatpak", "run", str(flatpak_id)]
    executable = entity.extra.get("executable")
    if executable and shutil.which(str(executable)):
        return [str(executable)]
    return None


class SpeechEntityIndex:
    """Immutable-ish dynamic index of entities relevant to speech."""

    def __init__(self, entities: Iterable[Entity], *, boosts: Optional[Mapping[str, int]] = None):
        self._entities: tuple[Entity, ...] = tuple(_merge_entities((), entities))
        self._boosts = dict(boosts or {})

    def __len__(self) -> int:
        return len(self._entities)

    def __iter__(self):
        return iter(self._entities)

    @property
    def entities(self) -> tuple[Entity, ...]:
        return self._entities

    def boost_texts(self, texts: Iterable[str]) -> "SpeechEntityIndex":
        """Return a copy with mentions from recent/conversation text boosted."""
        boosts = dict(self._boosts)
        texts = [t for t in texts if t]
        if not texts:
            return SpeechEntityIndex(self._entities, boosts=boosts)
        # Count mentions cheaply with the same matcher used at lookup time.
        for text in texts:
            for match in self.find(text, limit=200):
                boosts[match.entity.key] = boosts.get(match.entity.key, 0) + 1
        return SpeechEntityIndex(self._entities, boosts=boosts)

    def find(
        self,
        text: str,
        *,
        limit: int = 20,
        boost_keys: Optional[Iterable[str]] = None,
    ) -> list[EntityMatch]:
        if not text:
            return []
        normalised = normalise_key(text)
        if not normalised:
            return []
        boosts = set(boost_keys or ())
        boost_counts = self._boosts
        candidates: dict[str, EntityMatch] = {}

        def consider(
            entity: Entity,
            phrase: str,
            score: float,
            match_type: str,
            surface: str = "",
        ) -> None:
            if score <= 0:
                return
            boost = 0.0
            if entity.key in boosts:
                boost += 0.12
            boost += min(0.12, 0.03 * max(0, boost_counts.get(entity.key, 0) - 1))
            score = min(1.0, score + boost)
            current = candidates.get(entity.key)
            if current is None or score > current.score:
                candidates[entity.key] = EntityMatch(
                    entity, phrase, score, match_type,
                    surface=surface or phrase,
                )

        # Exact/alias/keyword phrase matches.  Use word boundaries for simple
        # phrases so "brave" does not match "bravement" in ordinary prose.
        for entity in self._entities:
            for phrase in entity.phrases():
                key = normalise_key(phrase)
                if not key:
                    continue
                if len(key) < 3:
                    continue
                if re.search(rf"(?<!\w){re.escape(key)}(?!\w)", normalised):
                    match_type = "exact" if key == normalise_key(entity.name) else (
                        "alias" if key in {normalise_key(a) for a in entity.aliases} else "keyword"
                    )
                    consider(
                        entity, phrase,
                        1.0 if match_type == "exact" else 0.94,
                        match_type,
                        key,
                    )

        # Fuzzy/phonetic word matches catch ASR confusion such as
        # "brav" -> Brave.  Only compare words of meaningful length so short
        # function words do not create candidates.
        words = [(m.group(0), m.start(), m.end()) for m in _WORD.finditer(normalised)]
        for entity in self._entities:
            phrases = [normalise_key(p) for p in entity.phrases() if len(normalise_key(p)) >= 4]
            if not phrases:
                continue
            for word, start, end in words:
                if len(word) < 4:
                    continue
                best: Optional[tuple[float, str, str]] = None
                for phrase in phrases:
                    ratio = difflib_ratio(word, phrase)
                    phonetic = 0.0
                    if _phonetic_key(word) == _phonetic_key(phrase):
                        phonetic = 0.78
                    score = max(ratio * 0.95, phonetic)
                    if best is None or score > best[0]:
                        best = (score, phrase, "phonetic" if phonetic >= ratio * 0.95 else "fuzzy")
                if best is not None and best[0] >= 0.80:
                    # Replace the whole word/phrase in the resolver, not the
                    # raw normalized span; keep the original surface form.
                    consider(entity, best[1], float(best[0]), best[2], word)

        # Token containment for distinctive multi-word names (e.g. "visual
        # studio code" contains "code"); exact phrases already handle most.
        if len(normalised.split()) > 1:
            for entity in self._entities:
                for phrase in entity.phrases():
                    key = normalise_key(phrase)
                    if len(key) < 6 or key in normalised:
                        continue
                    parts = key.split()
                    if len(parts) >= 2 and all(part in normalised.split() for part in parts):
                        consider(entity, phrase, 0.86, "keyword", phrase)

        result = sorted(
            candidates.values(),
            key=lambda m: (-m.score, -m.entity.installed, m.entity.key),
        )
        return result[:limit]

    def hotwords(
        self,
        text: str,
        *,
        limit: int = 40,
        boost_texts: Iterable[str] = (),
    ) -> list[str]:
        if boost_texts:
            boosted = self.boost_texts(boost_texts)
            matches = boosted.find(text, limit=max(limit, 20))
        else:
            matches = self.find(text, limit=limit)
        terms: list[str] = []
        seen: set[str] = set()
        for match in matches:
            entity = match.entity
            preferred = [entity.name, *entity.aliases]
            for term in preferred:
                key = normalise_key(term)
                if key and key not in seen and len(key) >= 2:
                    seen.add(key)
                    terms.append(term)
                if len(terms) >= limit:
                    return terms
        return terms

    def hotwords_string(self, text: str, **kwargs: Any) -> str:
        return ", ".join(self.hotwords(text, **kwargs))

    def prompt_context(
        self,
        text: str,
        *,
        limit: int = 30,
        boost_texts: Iterable[str] = (),
    ) -> str:
        terms = self.hotwords(text, limit=limit, boost_texts=boost_texts)
        if not terms:
            return ""
        listed = ", ".join(terms[:limit])
        return (
            "Known entities and technical terms from Jarvis's environment: "
            f"{listed}. Preserve product names, model numbers, code identifiers "
            "and technical terms; do not translate them into another language."
        )

    def with_entities(self, additions: Iterable[Entity | Mapping[str, Any]]) -> "SpeechEntityIndex":
        coerced = [_coerce_entity(a) for a in additions]
        return SpeechEntityIndex(_merge_entities(self._entities, coerced), boosts=self._boosts)


def difflib_ratio(a: str, b: str) -> float:
    import difflib

    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a, b).ratio()


def build_entity_index(
    *,
    apps: Optional[Sequence[Entity | Mapping[str, Any]]] = None,
    skills: Optional[Sequence[Entity | Mapping[str, Any]]] = None,
    devices: Optional[Sequence[Entity | Mapping[str, Any]]] = None,
    services: Optional[Sequence[Entity | Mapping[str, Any]]] = None,
    technical: Optional[Sequence[Entity | Mapping[str, Any]]] = None,
    conversation_texts: Iterable[str] = (),
    tool_names: Optional[Sequence[str]] = None,
    tool_descriptions: Optional[Mapping[str, str]] = None,
    extra_entities: Iterable[Entity | Mapping[str, Any]] = (),
    include_defaults: bool = True,
    app_dirs: Sequence[Path] = (
        Path("/usr/share/applications"),
        Path("/usr/local/share/applications"),
        Path.home() / ".local/share/applications",
    ),
    skill_dirs: Sequence[Path] = (
        Path("skills"),
        Path(".jarvis/skills"),
        Path(".agents/skills"),
    ),
    scan_apps: bool = True,
    scan_skills: bool = True,
) -> SpeechEntityIndex:
    """Build a dynamic entity index.

    ``None`` means "discover"; an empty sequence explicitly disables that
    source.  Passing explicit lists is useful for tests and for callers that
    already have a fresh catalog (avoid repeated filesystem scans).
    """
    entities: list[Entity] = []

    if apps is None:
        apps = list(_desktop_entries(app_dirs)) if scan_apps else []
    if skills is None:
        skills = list(_skill_entities(skill_dirs)) if scan_skills else []
    if devices is None:
        devices = []
    if services is None:
        services = []
    if technical is None:
        technical = []

    for source in (apps, skills, devices, services, technical):
        entities.extend(_coerce_entity(item) for item in source)

    if tool_names or tool_descriptions:
        tools: dict[str, Any] = {}
        if tool_names:
            for name in tool_names:
                tools[str(name)] = None
        if tool_descriptions:
            for name, description in tool_descriptions.items():
                tools[str(name)] = {"description": str(description)}
        entities.extend(_tool_entities(tools))

    if include_defaults:
        entities.extend(_seed_entities())

    entities.extend(_coerce_entity(item) for item in extra_entities)
    index = SpeechEntityIndex(entities)
    if conversation_texts:
        index = index.boost_texts(conversation_texts)
    return index