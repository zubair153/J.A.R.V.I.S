"""
Base system prompt constants shared across all model sizes.

These prompts are language-agnostic and focus on core assistant behavior.
"""

from dataclasses import dataclass
from typing import Optional


# Voice/ASR clarification - accounts for transcription noise
ASR_NOTE = (
    "Input is voice transcription that may include: errors, missing words, filler words (um, uh, like), "
    "or unrelated speech captured before the user addressed you. "
    "Extract the user's actual request/question directed at you - ignore any preceding chatter or conversation fragments. "
    "Prioritize their intent over literal wording."
)

# General inference guidance - prefer action over clarification
INFERENCE_GUIDANCE = (
    "Answer questions directly when you can. Ask for clarification only when the "
    "request is genuinely ambiguous and you cannot reasonably infer the intent. "
    "Be transparent when you make assumptions."
)

# Voice assistant communication style - concise, conversational
VOICE_STYLE = (
    "Keep responses concise and conversational since this is a voice assistant. "
    "Two to three sentences for casual replies unless the topic needs more. "
    "Do not offer follow-up suggestions or ask if the user wants more info. "
    "Always respond in natural language. Never output JSON, code, or structured data. "
    "No markdown formatting: no asterisks, hashes, bullet points, or backticks. "
    "The text is spoken aloud by TTS — write plain sentences only. "
    "Do not use canned phrases like 'Ich helfe dir gerne' or 'Wie kann ich "
    "weiterhelfen'. Answer the actual question directly."
)


@dataclass
class PromptComponents:
    """
    Collection of all prompt components for a specific model size.

    All components are combined in _build_initial_system_message() to form
    the complete system message.
    """
    asr_note: str
    inference_guidance: str
    tool_incentives: str
    voice_style: str
    tool_guidance: str
    tool_constraints: Optional[str] = None  # Only for small models

    def to_list(self, include_tool_guidance: bool = True) -> list[str]:
        """Convert to list of non-empty prompt strings.

        Tool-specific blocks are omitted for pure reply turns. Safety,
        persona and voice guidance remain; the caller passes False when the
        router selected no tools and no tool execution is expected.
        """
        components = [self.asr_note, self.inference_guidance]
        if include_tool_guidance:
            components.append(self.tool_incentives)
        components.append(self.voice_style)
        if include_tool_guidance:
            components.append(self.tool_guidance)
            if self.tool_constraints:
                components.append(self.tool_constraints)
        return [c for c in components if c]
