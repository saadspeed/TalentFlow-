"""Lightweight WER and CER evaluation metrics for Audio STT and Image OCR."""

from __future__ import annotations

import re
import unicodedata


def normalize_for_error_rate(text: str) -> str:
    """Normalize text for fair WER/CER comparison (case, whitespace, punctuation)."""
    cleaned = unicodedata.normalize("NFKC", text or "").casefold()
    cleaned = re.sub(r"[^\w\s]", " ", cleaned, flags=re.UNICODE)
    return " ".join(cleaned.split())


def _levenshtein(seq_a: list[str], seq_b: list[str]) -> int:
    if not seq_a:
        return len(seq_b)
    if not seq_b:
        return len(seq_a)

    prev = list(range(len(seq_b) + 1))
    for i, item_a in enumerate(seq_a, start=1):
        curr = [i]
        for j, item_b in enumerate(seq_b, start=1):
            cost = 0 if item_a == item_b else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def compute_wer(reference: str, hypothesis: str) -> float:
    """Compute Word Error Rate (WER >= 0.0; 0.0 is perfect)."""
    ref_words = normalize_for_error_rate(reference).split()
    hyp_words = normalize_for_error_rate(hypothesis).split()
    if not ref_words:
        return 0.0 if not hyp_words else 1.0
    return round(_levenshtein(ref_words, hyp_words) / len(ref_words), 4)


def compute_cer(reference: str, hypothesis: str) -> float:
    """Compute Character Error Rate (CER >= 0.0; 0.0 is perfect)."""
    ref_chars = list(normalize_for_error_rate(reference))
    hyp_chars = list(normalize_for_error_rate(hypothesis))
    if not ref_chars:
        return 0.0 if not hyp_chars else 1.0
    return round(_levenshtein(ref_chars, hyp_chars) / len(ref_chars), 4)
