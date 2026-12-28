"""Find and mask personal and payment data.

Masked on the way **in** (before the message is stored in the checkpoint, sent to a model
provider or written to a trace: PCI DSS forbids keeping full card numbers) and on the way **out**
(the answer never shows one, whatever the documents or tools contained).

- card numbers: 13 to 19 digits, optionally grouped by spaces or dashes, that pass the Luhn
  check (so order ids and phone numbers are not mistaken for cards); the last four are kept;
- Sri Lankan NIC numbers: old (9 digits + V/X) and new (12 digits starting with the birth year);
- IBANs, and account numbers introduced as such ("account no. 0012345678").
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

PiiKind = Literal["card_number", "national_id", "iban", "account_number"]


@dataclass(frozen=True)
class PiiFinding:
    kind: PiiKind
    masked: str


_CARD = re.compile(r"(?<![\d-])(?:\d[ -]?){12,18}\d(?![\d-])")
_NIC = re.compile(r"(?<![\w-])(?:\d{9}[VvXx]|(?:19|20)\d{10})(?![\w-])")
_IBAN = re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,4})?\b")
_ACCOUNT = re.compile(
    r"(?P<label>\b(?:account|acct|a/c)\.?\s*(?:number|no\.?|num|#)?\s*[:#]?\s*)"
    r"(?P<number>\d[\d -]{6,18}\d)\b",
    re.IGNORECASE,
)


def luhn_ok(digits: str) -> bool:
    total, double = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if double:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
        double = not double
    return total % 10 == 0


def mask_pii(text: str) -> tuple[str, list[PiiFinding]]:
    findings: list[PiiFinding] = []

    def card(m: re.Match[str]) -> str:
        digits = re.sub(r"\D", "", m.group(0))
        if not 13 <= len(digits) <= 19 or not luhn_ok(digits):
            return m.group(0)
        masked = f"**** **** **** {digits[-4:]}"
        findings.append(PiiFinding("card_number", masked))
        return masked

    def nic(m: re.Match[str]) -> str:
        masked = "*" * (len(m.group(0)) - 3) + m.group(0)[-3:]
        findings.append(PiiFinding("national_id", masked))
        return masked

    def iban(m: re.Match[str]) -> str:
        compact = m.group(0).replace(" ", "")
        masked = f"{compact[:4]}{'*' * (len(compact) - 8)}{compact[-4:]}"
        findings.append(PiiFinding("iban", masked))
        return masked

    def account(m: re.Match[str]) -> str:
        digits = re.sub(r"\D", "", m.group("number"))
        masked = f"{'*' * (len(digits) - 4)}{digits[-4:]}"
        findings.append(PiiFinding("account_number", masked))
        return m.group("label") + masked

    text = _CARD.sub(card, text)
    text = _IBAN.sub(iban, text)
    text = _ACCOUNT.sub(account, text)
    text = _NIC.sub(nic, text)
    return text, findings
