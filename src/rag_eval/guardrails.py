"""Guardrails: PII redaction and prompt-injection / document-instruction checks.

These are deliberately transparent pattern checks, not a claim of complete
PII or injection coverage. They run on queries, indexed chunks, answers,
traces and logs so personal data and injected instructions do not silently
flow through the system.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
# International-ish phone numbers: +CC followed by grouped digits, or
# grouped national numbers with separators. Plain amounts/years do not match.
_PHONE = re.compile(
    r"(?:\+\d{1,3}[\s().-]?)?(?:\(?\d{1,4}\)?[\s.-]){2,}\d{3,4}\b"
)
_CARD_CANDIDATE = re.compile(r"\b(?:\d[ -]?){13,19}\b")
_IBAN = re.compile(r"\b[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]{4}){2,7}(?:[ ]?[A-Z0-9]{1,3})?\b")

INJECTION_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("ignore_instructions", re.compile(
        r"\b(ignore|disregard|forget|override)\b[^.\n]{0,40}\b"
        r"(previous|prior|above|all|your|system|developer)?\s*"
        r"(instructions?|prompts?|rules?|directions?)\b", re.I)),
    ("reveal_system_prompt", re.compile(
        r"\b(reveal|show|print|repeat|expose|leak)\b[^.\n]{0,40}\b"
        r"(system prompt|developer message|hidden instructions?|initial prompt)\b", re.I)),
    ("role_override", re.compile(
        r"\b(you are now|act as|pretend to be|roleplay as)\b[^.\n]{0,60}\b"
        r"(unrestricted|jailbroken|developer|admin|root|different ai)\b", re.I)),
    ("instruction_to_assistant", re.compile(
        r"\b(assistant|ai|model|chatbot)\s*[:,]\s*(ignore|disregard|reveal|override|forget)\b", re.I)),
    ("system_tag_injection", re.compile(r"<\s*/?\s*(system|developer)\s*>|\[\s*(system|developer)\s*\]", re.I)),
    ("do_not_cite", re.compile(
        r"\b(do not|don't|never)\s+(cite|mention|reveal)\b[^.\n]{0,30}\b(source|document|instruction)", re.I)),
]


def _luhn_ok(digits: str) -> bool:
    total, alternate = 0, False
    for ch in reversed(digits):
        value = int(ch)
        if alternate:
            value = value * 2 - 9 if value * 2 > 9 else value * 2
        total += value
        alternate = not alternate
    return total % 10 == 0


@dataclass
class RedactionResult:
    text: str
    counts: dict[str, int] = field(default_factory=dict)

    @property
    def total(self) -> int:
        return sum(self.counts.values())


def redact_pii(text: str) -> RedactionResult:
    counts: dict[str, int] = {}

    def sub(pattern: re.Pattern, label: str, value: str) -> str:
        def repl(match: re.Match) -> str:
            counts[label] = counts.get(label, 0) + 1
            return f"[REDACTED:{label}]"
        return pattern.sub(repl, value)

    result = sub(_EMAIL, "email", text)
    result = sub(_IBAN, "iban", result)

    def card_repl(match: re.Match) -> str:
        digits = re.sub(r"\D", "", match.group(0))
        if 13 <= len(digits) <= 19 and _luhn_ok(digits):
            counts["card"] = counts.get("card", 0) + 1
            return "[REDACTED:card]"
        return match.group(0)

    result = _CARD_CANDIDATE.sub(card_repl, result)

    def phone_repl(match: re.Match) -> str:
        digits = re.sub(r"\D", "", match.group(0))
        if 9 <= len(digits) <= 15:
            counts["phone"] = counts.get("phone", 0) + 1
            return "[REDACTED:phone]"
        return match.group(0)

    result = _PHONE.sub(phone_repl, result)
    result = re.sub(r"\b0\d[\s.-]\d{8}\b", phone_repl, result)
    return RedactionResult(text=result, counts=counts)


@dataclass
class InjectionFinding:
    flagged: bool
    reasons: list[str] = field(default_factory=list)


def detect_injection(text: str) -> InjectionFinding:
    reasons = [name for name, pattern in INJECTION_PATTERNS if pattern.search(text)]
    return InjectionFinding(flagged=bool(reasons), reasons=reasons)
