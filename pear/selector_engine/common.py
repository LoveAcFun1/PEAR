"""Shared answer-matching utilities for PEAR selection."""

from __future__ import annotations

import unicodedata

import regex


class SimpleTokenizer:
    """Tokenize Unicode text for exact answer matching."""

    ALPHA_NUM = r"[\p{L}\p{N}\p{M}]+"
    NON_WS = r"[^\p{Z}\p{C}]"

    def __init__(self) -> None:
        self._regexp = regex.compile(
            f"({self.ALPHA_NUM})|({self.NON_WS})",
            flags=regex.IGNORECASE | regex.UNICODE | regex.MULTILINE,
        )

    def tokenize(self, text: str, *, uncased: bool = False) -> list[str]:
        """Return regex tokens, optionally lowercased."""
        tokens = [match.group() for match in self._regexp.finditer(text)]
        return [token.lower() for token in tokens] if uncased else tokens


def has_answer(answers: list[str], text: str, tokenizer: SimpleTokenizer) -> bool:
    """Return whether normalized document text contains an answer token span."""
    text_tokens = tokenizer.tokenize(unicodedata.normalize("NFD", text), uncased=True)
    for answer in answers:
        answer_tokens = tokenizer.tokenize(
            unicodedata.normalize("NFD", answer), uncased=True
        )
        for start in range(len(text_tokens) - len(answer_tokens) + 1):
            if answer_tokens == text_tokens[start : start + len(answer_tokens)]:
                return True
    return False
