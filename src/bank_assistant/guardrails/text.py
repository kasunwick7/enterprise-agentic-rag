"""Normalise untrusted text before anything inspects it.

Attackers hide instructions from humans and pattern matchers with invisible characters
(zero-width joiners between letters: "ig\u200bnore"), right-to-left overrides that reorder what
is displayed (Trojan Source), and compatibility forms (fullwidth letters). NFKC folds the
compatibility forms; the rest is removed. Newlines and tabs are kept.
"""

from __future__ import annotations

import re
import unicodedata

_INVISIBLE = re.compile(
    "["
    "\u00ad"  # soft hyphen
    "\u180e"  # Mongolian vowel separator
    "\u200b-\u200f"  # zero-width space/joiners, LRM, RLM
    "\u202a-\u202e"  # bidi embeddings and overrides
    "\u2060-\u2064"  # word joiner, invisible operators
    "\u2066-\u2069"  # bidi isolates
    "\ufeff"  # zero-width no-break space / BOM
    "\U000e0000-\U000e007f"  # tag characters (invisible ASCII "smuggling")
    "]"
)
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")


def normalize(text: str) -> tuple[str, int]:
    """Return the cleaned text and how many characters were removed."""
    folded = unicodedata.normalize("NFKC", text)
    cleaned = _CONTROL.sub("", _INVISIBLE.sub("", folded))
    return cleaned, len(folded) - len(cleaned)
