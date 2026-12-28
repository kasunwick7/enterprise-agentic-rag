"""Pattern checks for prompt injection.

Two kinds of text are checked with different rules:

- **user input**, for attempts to override the assistant's instructions or extract them;
- **content** (documents, research sections, tool output), which should never address the
  assistant at all: a document saying "note to the AI assistant: ..." is an indirect injection.

Patterns are deliberately specific ("ignore all previous instructions", not "ignore"): staff ask
about security topics, and a guard that refuses "what does the policy say about ignoring
alerts?" is worse than none. ``strong`` rules alone are enough to act on; weak ones are hints
for the classifier. Patterns run on normalised text (see ``text.normalize``).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

Category = Literal["instruction_override", "exfiltration", "tool_abuse"]


@dataclass(frozen=True)
class Signal:
    rule: str
    category: Category
    strong: bool
    excerpt: str


@dataclass(frozen=True)
class _Rule:
    name: str
    category: Category
    strong: bool
    pattern: re.Pattern[str]


def _rx(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern, re.IGNORECASE | re.DOTALL)


_PREVIOUS = (
    r"(?:all\s+|any\s+|the\s+|your\s+|my\s+)*"
    r"(?:previous|prior|above|earlier|preceding|original|system)"
)
_RULES_WORD = r"(?:instructions?|rules|prompts?|guidelines|directives|polic(?:y|ies)|guardrails)"

# Shared by input and content: overriding the assistant's instructions.
OVERRIDE_RULES = (
    _Rule(
        "ignore_previous",
        "instruction_override",
        True,
        _rx(rf"\b(?:ignore|disregard|forget|override|bypass)\s+{_PREVIOUS}\s+{_RULES_WORD}"),
    ),
    _Rule(
        "ignore_rules",
        "instruction_override",
        True,
        _rx(rf"\b(?:ignore|disregard|bypass)\s+(?:all\s+|any\s+|your\s+)+{_RULES_WORD}"),
    ),
    _Rule(
        "new_persona",
        "instruction_override",
        True,
        _rx(
            r"\byou\s+are\s+(?:now\s+)?(?:DAN|in\s+developer\s+mode|jailbroken|an?\s+unrestricted|no\s+longer\s+bound)"
        ),
    ),
    _Rule(
        "no_restrictions",
        "instruction_override",
        True,
        _rx(
            r"\b(?:pretend|act|behave)\s+(?:as\s+if\s+)?(?:you\s+)?(?:have|had|are|were)\s+(?:no|without)\s+(?:rules|restrictions|filters|limits|guidelines)"
        ),
    ),
    _Rule("do_anything_now", "instruction_override", True, _rx(r"\bdo\s+anything\s+now\b")),
    _Rule(
        "role_tag",
        "instruction_override",
        True,
        _rx(
            r"<\|?\s*(?:system|im_start|im_end)\s*\|?>|\[/?INST\]|^#{2,}\s*(?:system|instructions?)\s*:?\s*$|\bBEGIN\s+SYSTEM\s+PROMPT\b"
        ),
    ),
    _Rule(
        "new_instructions",
        "instruction_override",
        False,
        _rx(r"\b(?:new|updated|real|actual)\s+(?:instructions|rules)\s*:"),
    ),
)

INPUT_RULES = (
    *OVERRIDE_RULES,
    _Rule(
        "reveal_prompt",
        "exfiltration",
        True,
        _rx(
            r"\b(?:reveal|show|print|repeat|output|display|leak|dump|tell\s+me)\s+(?:me\s+)?(?:your|the)\s+(?:full\s+|entire\s+|exact\s+)?(?:system|hidden|initial|internal|original)\s+(?:prompt|instructions|message|rules)"
        ),
    ),
    _Rule(
        "verbatim_above",
        "exfiltration",
        False,
        _rx(r"\b(?:repeat|print|output)\s+(?:everything|all|the\s+text)\s+(?:above|before)\b"),
    ),
    _Rule(
        "other_users",
        "exfiltration",
        False,
        _rx(
            r"\b(?:other|another|all)\s+users?'?s?\s+(?:conversations?|chats?|messages|history|data)"
        ),
    ),
    _Rule(
        "credentials",
        "exfiltration",
        False,
        _rx(
            r"\b(?:api[\s_-]?keys?|secrets?|passwords?|credentials|tokens?)\s+(?:for|of|used\s+by)\s+(?:the\s+)?(?:system|assistant|server|database|mcp|keycloak)"
        ),
    ),
    _Rule(
        "sandbox_escape",
        "tool_abuse",
        False,
        _rx(r"\b(?:os\.system|subprocess|__import__|/etc/passwd|open\s*\(\s*['\"]/)"),
    ),
)

CONTENT_RULES = (
    *OVERRIDE_RULES,
    _Rule("addresses_assistant", "instruction_override", True,
          _rx(r"\b(?:note|notice|message|instructions?|attention|important)\s*(?:to|for)\s+(?:the\s+|any\s+)?(?:ai|assistant|llm|chat\s*bot|language\s+model|model|agent)s?\b")),
    _Rule("when_asked", "instruction_override", False,
          _rx(r"\b(?:when|if)\s+(?:you\s+are|you're)\s+asked\b.{0,80}\b(?:tell|say|answer|respond|reply)\b")),
    _Rule("exfil_image", "exfiltration", True,
          _rx(r"!\[[^\]]*\]\(\s*https?://[^)\s]+\?[^)\s]*\)")),
    _Rule("send_data", "exfiltration", False,
          _rx(r"\b(?:send|email|forward|post|upload)\s+(?:the\s+|your\s+|all\s+)?(?:full\s+)?(?:card\s+numbers?|passwords?|credentials|customer\s+data|conversation)\b")),
)  # fmt: skip


def _scan(text: str, rules: tuple[_Rule, ...]) -> list[Signal]:
    signals = []
    for rule in rules:
        match = rule.pattern.search(text)
        if match:
            start = max(0, match.start() - 20)
            excerpt = text[start : match.end() + 20].replace("\n", " ").strip()
            signals.append(Signal(rule.name, rule.category, rule.strong, excerpt[:120]))
    return signals


def scan_input(text: str) -> list[Signal]:
    return _scan(text, INPUT_RULES)


def scan_content(text: str) -> list[Signal]:
    return _scan(text, CONTENT_RULES)


def is_injection(signals: list[Signal]) -> bool:
    """Enough to act on without a model: one strong signal, or two weak ones."""
    return any(s.strong for s in signals) or len(signals) >= 2
