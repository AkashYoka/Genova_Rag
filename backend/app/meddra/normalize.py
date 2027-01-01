"""Medical phrase normalization for search. Meaning is preserved."""

from __future__ import annotations

import re

ABBREVIATIONS = {
    "sob": "shortness of breath",
    "ha": "headache",
    "n/v": "nausea vomiting",
    "nv": "nausea vomiting",
    "mi": "myocardial infarction",
    "cp": "chest pain",
    "abd": "abdominal",
    "uri": "upper respiratory infection",
}

SPELLING = {
    "diarrhea": "diarrhoea",
    "edema": "oedema",
    "anemia": "anaemia",
    "dyspnea": "dyspnoea",
    "esophagus": "oesophagus",
}

STOP = {
    "the", "a", "an", "of", "and", "or", "to", "in", "on", "for", "with", "after",
    "before", "patient", "pt", "developed", "had", "has", "have", "was", "were",
    "reported", "reports", "complains", "complained", "since", "from",
}


def hyphen_fold(text: str) -> str:
    """Treat hyphenation and repeated whitespace as equivalent for matching."""
    value = text.replace("’", "'").casefold()
    value = re.sub(r"[\-–—_/]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def normalize_phrase(text: str) -> str:
    value = text.strip().lower()
    value = value.replace("’", "'")
    value = re.sub(r"[^a-z0-9\s/'+-]", " ", value)
    value = re.sub(r"\s+", " ", value).strip()
    if value in ABBREVIATIONS:
        value = ABBREVIATIONS[value]
    tokens = [SPELLING.get(tok, tok) for tok in value.split()]
    return " ".join(tokens)


def content_tokens(text: str) -> list[str]:
    return [tok for tok in normalize_phrase(text).split() if tok not in STOP]


def ngrams(tokens: list[str], max_n: int = 6) -> list[str]:
    grams: list[str] = []
    for size in range(min(max_n, len(tokens)), 0, -1):
        for i in range(0, len(tokens) - size + 1):
            grams.append(" ".join(tokens[i : i + size]))
    return grams
