"""
Text normalisation and feature extraction.

This module is the specification of the model's input: `web/trsent.js` re-implements it
line by line so the browser demo gives exactly the same scores (tests/test_parity.py checks it).
Keep both in sync.

Pipeline: NFC -> drop URLs -> Turkish-aware lowercase -> fold Turkish letters to ASCII ->
digits to "0" -> squeeze repeated characters -> tokens -> features.

Folding (ç->c, ğ->g, ı->i, ö->o, ş->s, ü->u) matters because many reviews are typed without
Turkish characters ("cok guzel"); the model should treat both spellings as the same word.
"""

from __future__ import annotations

import re
import unicodedata

URL = re.compile(r"https?://\S+|www\.\S+")
DIGITS = re.compile(r"[0-9]+")
REPEATS = re.compile(r"(.)\1{2,}", re.S)
FOLD = str.maketrans("çğıöşüâîû", "cgiosuaiu")
PUNCT_TOKENS = {"!", "?"}

CHAR_MIN, CHAR_MAX = 3, 5


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = URL.sub(" ", text)
    # Python's lower() maps "I" to "i" and "İ" to "i" + combining dot; Turkish needs ı and i.
    text = text.replace("I", "ı").replace("İ", "i").lower()
    text = text.translate(FOLD)
    text = DIGITS.sub("0", text)
    # Turkish has double letters (saat, dikkat) but never triples, so 3+ repeats are emphasis.
    return REPEATS.sub(r"\1", text)  # "çoooook" -> "cok", "!!!!" -> "!"


def tokenize(text: str) -> list[str]:
    """Runs of letters/digits are words; each emoji/symbol and each ! or ? is its own token."""
    tokens: list[str] = []
    word: list[str] = []
    for ch in normalize(text):
        if ch.isalnum():
            word.append(ch)
            continue
        if word:
            tokens.append("".join(word))
            word = []
        if ch in PUNCT_TOKENS or unicodedata.category(ch) == "So":
            tokens.append(ch)
    if word:
        tokens.append("".join(word))
    return tokens


def token_features(tokens: list[str]) -> list[tuple[str, int, int]]:
    """
    Features as (name, first token index, last token index), so a score can be traced back to words.

    w:<token>       unigram
    b:<t1> <t2>     bigram ("iyi degil" is negative even though "iyi" is positive)
    c:<ngram>       3-5 character n-grams of each word padded with spaces; these catch Turkish
                    suffixes such as negation (-me/-ma: "begenmedim") and typos.
    """
    out: list[tuple[str, int, int]] = []
    for i, tok in enumerate(tokens):
        out.append(("w:" + tok, i, i))
        if i + 1 < len(tokens):
            out.append(("b:" + tok + " " + tokens[i + 1], i, i + 1))
        if tok.isalnum():
            padded = " " + tok + " "
            for n in range(CHAR_MIN, CHAR_MAX + 1):
                for j in range(len(padded) - n + 1):
                    out.append(("c:" + padded[j : j + n], i, i))
    return out


def analyze(text: str) -> list[str]:
    """Feature names only; used as the scikit-learn analyzer (must be a module-level function to pickle)."""
    return [name for name, _, _ in token_features(tokenize(text))]
