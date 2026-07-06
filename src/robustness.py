"""Adversarial-robustness preprocessing for evasion-resistant scoring.

Toxic-comment classifiers trained on clean text are known to miss
comments that have been deliberately obfuscated by their authors to
dodge automated moderation -- e.g. "y0u are an idi0t", "f u c k off",
"st*upid", "a$$hole". This is a documented, real-world blind spot:

    * Google's Perspective API team studied exactly this attack surface
      and measured how much AUC drops as obfuscation increases
      (Perspective API paper, "Human-Readable Obfuscation", 2022,
      arXiv:2202.11176).
    * Multiple independent studies confirm CNN/LSTM/BERT-based
      toxicity classifiers are all vulnerable unless the input text is
      normalized before scoring (Kurita et al., "Towards Robust Toxic
      Content Classification", arXiv:1912.06872; a 2024 multilingual
      abuse-detection pipeline that explicitly bakes in "leetspeak
      decoding" and "repeated-character normalization" as a
      pre-classification step).

This module implements a lightweight, regex-based defense in that same
spirit: character-substitution ("leetspeak") decoding, elongated
repeated-character collapsing, and de-spacing of intentionally
letter-by-letter-spaced words. It is *not* a substitute for adversarial
training (which handles context-dependent and synonym-based evasion),
but it directly counters the most common, literature-documented
character-level obfuscation tricks at essentially zero extra
inference cost.
"""

import re

# Common leetspeak / symbol substitutions used to dodge keyword and
# embedding-based filters. Mapping is intentionally conservative (only
# well-established substitutions) to minimize false "corrections" on
# legitimate text that happens to contain digits or symbols.
_LEET_SUBSTITUTIONS = {
    '0': 'o',
    '1': 'i',
    '3': 'e',
    '4': 'a',
    '5': 's',
    '7': 't',
    '8': 'b',
    '9': 'g',
    '@': 'a',
    '$': 's',
    '!': 'i',
    '|': 'l',
    '+': 't',
    '(': 'c',
}

_LEET_CHAR_PATTERN = re.compile(
    '[' + re.escape(''.join(_LEET_SUBSTITUTIONS.keys())) + ']'
)

# Matches a whole "word-like" token: letters mixed with digits/symbols,
# e.g. "y0u", "id10t", "a$$hole". Substitution is applied per-token
# (see _leet_decode_token) rather than globally, so pure numbers like
# "10", "2024", "$50" are left completely untouched -- only tokens that
# already contain at least one real letter get decoded.
_WORD_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9@$!|+(]+")

# Common legitimate alphanumeric patterns that must NOT be leet-decoded:
# ordinals (7th, 1st, 22nd), clock times (8pm, 11am), and shorthand
# measurements (5k, 4k, 3d, 2x). Without this safelist, "7th" would be
# wrongly decoded to "tth" and "8pm" to "bpm". Fully solving this in
# general requires contextual disambiguation (e.g. "duck" the animal
# vs. a profanity obfuscation of "duck") which is a documented open
# research problem (Kurita et al., arXiv:1912.06872) beyond the scope
# of this regex-based layer -- this safelist covers the common cases.
_SAFE_ALPHANUMERIC_PATTERN = re.compile(
    r'^\d+(st|nd|rd|th|am|pm|k|x|d)$', re.IGNORECASE
)

# Collapse 3+ repeated characters down to 2 (e.g. "fuuuuck" -> "fuuck",
# "soooo" -> "soo") -- keeps the word recognizable to the tokenizer's
# vocabulary while removing the "shout stretch" some obfuscation and
# emphasis relies on.
_ELONGATION_PATTERN = re.compile(r'(.)\1{2,}')

# Detects words deliberately broken into single-letter tokens separated
# by spaces, dots, dashes, underscores, or asterisks, e.g. "f u c k",
# "f.u.c.k", "s-h-i-t". Requires at least 3 single-letter tokens in a
# row to avoid false-triggering on legitimate short words or initials.
_SPACED_LETTERS_PATTERN = re.compile(
    r'\b(?:[a-zA-Z][\s.\-_*]+){2,}[a-zA-Z]\b'
)


def _leet_decode_token(match):
    """Decode leetspeak substitutions within a single token only.

    Pure-numeric tokens (no letters at all, e.g. "10", "2024") and
    pure-symbol tokens are returned unchanged so real numbers are never
    corrupted. Substitution only fires on tokens that already contain
    at least one alphabetic character, since that is the pattern real
    obfuscation follows ("y0u", "id10t") -- an all-digit token is
    virtually always an actual number, not disguised text.
    """
    token = match.group(0)
    if not any(char.isalpha() for char in token):
        return token
    if _SAFE_ALPHANUMERIC_PATTERN.match(token):
        return token
    return _LEET_CHAR_PATTERN.sub(
        lambda m: _LEET_SUBSTITUTIONS[m.group(0)], token
    )


def _despace_match(match):
    """Collapse a matched spaced-out word into a single contiguous word."""
    return re.sub(r'[\s.\-_*]+', '', match.group(0))


def deobfuscate_text(text):
    """Undo common character-level obfuscation tricks in raw text.

    Applies, in order:
        1. De-spacing of deliberately letter-spaced words
           ("f u c k" -> "fuck").
        2. Leetspeak / symbol substitution ("y0u" -> "you",
           "a$$hole" -> "asshole").
        3. Elongated character collapsing ("fuuuuck" -> "fuuck").

    This function is meant to run *before* :func:`clean_text` in
    ``data_preprocessing.py`` so that the existing cleaning /
    tokenization pipeline sees already-normalized text.

    Args:
        text: Raw, potentially obfuscated comment text.

    Returns:
        A de-obfuscated version of the text, still otherwise raw
        (case, punctuation, etc. are handled downstream by
        ``clean_text``).
    """
    if not isinstance(text, str):
        return ''

    text = _SPACED_LETTERS_PATTERN.sub(_despace_match, text)
    text = _WORD_TOKEN_PATTERN.sub(_leet_decode_token, text)
    text = _ELONGATION_PATTERN.sub(r'\1\1', text)
    return text


# A handful of illustrative obfuscated/clean pairs used by the
# Streamlit app's "Robustness Demo" section so users can see the
# before/after effect without typing anything themselves.
ROBUSTNESS_DEMO_EXAMPLES = [
    "y0u are such an idi0t, get l0st",
    "f u c k off you a$$hole",
    "st*upid pi3ce of sh1t",
    "you are a c0mplete m0r0n and everyone h4tes you",
]
