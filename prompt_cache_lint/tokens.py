"""Cheap, deterministic token estimation.

This is intentionally not a real tokenizer: shipping one would break the
zero-dependency promise. The estimate is close enough to decide whether a
prefix is above or below a provider's caching minimum, and the same input
always produces the same number, which is what the linter needs.
"""

from __future__ import annotations

import math

CJK_RANGES = (
    (0x2E80, 0x2EFF),  # CJK radicals
    (0x3040, 0x30FF),  # Hiragana / Katakana
    (0x3400, 0x4DBF),  # CJK extension A
    (0x4E00, 0x9FFF),  # CJK unified ideographs
    (0xAC00, 0xD7AF),  # Hangul syllables
    (0xF900, 0xFAFF),  # CJK compatibility ideographs
    (0xFF00, 0xFFEF),  # full-width forms
)


def is_cjk(char: str) -> bool:
    code = ord(char)
    for low, high in CJK_RANGES:
        if low <= code <= high:
            return True
    return False


def estimate_tokens(text: str) -> int:
    """Estimate tokens as ~4 Latin characters or ~1 CJK character per token."""
    if not text:
        return 0
    cjk = sum(1 for ch in text if is_cjk(ch))
    other = len(text) - cjk
    return max(1, int(math.ceil(cjk + other / 4.0)))


def common_prefix_chars(a: str, b: str) -> int:
    """Length of the longest common prefix of two strings."""
    if not a or not b:
        return 0
    limit = min(len(a), len(b))
    index = 0
    while index < limit and a[index] == b[index]:
        index += 1
    return index


def common_prefix_tokens(a: str, b: str) -> int:
    """Estimated tokens in the longest common prefix of two strings."""
    return estimate_tokens(a[: common_prefix_chars(a, b)])


def char_offset_to_tokens(text: str, offset: int) -> int:
    """Estimate tokens in ``text[:offset]``."""
    if offset <= 0:
        return 0
    return estimate_tokens(text[:offset])
