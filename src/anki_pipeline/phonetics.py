"""ARPAbet -> IPA transcription backed by CMUdict.

CMUdict covers ~126k English words offline and for free, so the great majority
of headwords never need an LLM round-trip for their pronunciation. Words it
doesn't know (loanwords, slang, most multi-word phrases) fall back to the LLM
in the generate stage.

The output is a broad General American transcription without slashes — the
card template adds those.
"""

from __future__ import annotations

import functools
import re

# ARPAbet -> IPA. Vowels are keyed without their stress digit.
ARPABET_TO_IPA: dict[str, str] = {
    # Vowels
    "AA": "ɑ",
    "AE": "æ",
    "AH": "ʌ",  # -> 'ə' when unstressed; see _vowel_to_ipa
    "AO": "ɔ",
    "AW": "aʊ",
    "AY": "aɪ",
    "EH": "ɛ",
    "ER": "ɝ",  # -> 'ɚ' when unstressed
    "EY": "eɪ",
    "IH": "ɪ",
    "IY": "i",
    "OW": "oʊ",
    "OY": "ɔɪ",
    "UH": "ʊ",
    "UW": "u",
    # Consonants
    "B": "b",
    "CH": "tʃ",
    "D": "d",
    "DH": "ð",
    "F": "f",
    "G": "ɡ",
    "HH": "h",
    "JH": "dʒ",
    "K": "k",
    "L": "l",
    "M": "m",
    "N": "n",
    "NG": "ŋ",
    "P": "p",
    # Learner dictionaries write General American rhotic /r/ rather than [ɹ].
    "R": "r",
    "S": "s",
    "SH": "ʃ",
    "T": "t",
    "TH": "θ",
    "V": "v",
    "W": "w",
    "Y": "j",
    "Z": "z",
    "ZH": "ʒ",
}

VOWELS = {
    "AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER",
    "EY", "IH", "IY", "OW", "OY", "UH", "UW",
}

PRIMARY_STRESS = "ˈ"
SECONDARY_STRESS = "ˌ"

# Consonant clusters that can legally begin an English syllable. Used to decide
# where a stress mark goes: the mark belongs before the syllable *onset*, so
# "instruct" is /ɪnˈstrʌkt/ (onset "str") but "serendipity" is
# /ˌsɛrənˈdɪpɪti/ (onset just "d" — "nd" cannot start a syllable).
_ONSET_CLUSTERS: frozenset[tuple[str, ...]] = frozenset(
    [
        # Stop / fricative + liquid
        ("P", "L"), ("P", "R"), ("B", "L"), ("B", "R"),
        ("T", "R"), ("D", "R"), ("K", "L"), ("K", "R"),
        ("G", "L"), ("G", "R"), ("F", "L"), ("F", "R"),
        ("TH", "R"), ("SH", "R"), ("V", "R"),
        # + glide
        ("T", "W"), ("D", "W"), ("K", "W"), ("G", "W"),
        ("TH", "W"), ("HH", "W"), ("S", "W"),
        # s + consonant
        ("S", "P"), ("S", "T"), ("S", "K"),
        ("S", "L"), ("S", "M"), ("S", "N"), ("S", "F"),
        # consonant + /j/
        ("P", "Y"), ("B", "Y"), ("T", "Y"), ("D", "Y"), ("K", "Y"),
        ("G", "Y"), ("F", "Y"), ("V", "Y"), ("M", "Y"), ("N", "Y"),
        ("HH", "Y"), ("L", "Y"), ("S", "Y"), ("TH", "Y"), ("Z", "Y"),
        # Three-consonant onsets
        ("S", "P", "L"), ("S", "P", "R"), ("S", "T", "R"),
        ("S", "K", "R"), ("S", "K", "W"), ("S", "P", "Y"),
        ("S", "K", "Y"), ("S", "T", "Y"), ("S", "M", "Y"),
    ]
)

_STRESS_DIGIT = re.compile(r"\d$")


@functools.lru_cache(maxsize=1)
def _dictionary() -> dict[str, list[list[str]]]:
    """Load CMUdict once, lazily — importing it costs ~100ms and ~40MB."""
    import cmudict

    return cmudict.dict()


def _split_stress(phone: str) -> tuple[str, int]:
    """'AH0' -> ('AH', 0); 'K' -> ('K', 0)."""
    match = _STRESS_DIGIT.search(phone)
    if match:
        return phone[: match.start()], int(match.group())
    return phone, 0


def _vowel_to_ipa(symbol: str, stress: int) -> str:
    # AH and ER reduce to schwa / r-coloured schwa when unstressed.
    if symbol == "AH":
        return "ʌ" if stress else "ə"
    if symbol == "ER":
        return "ɝ" if stress else "ɚ"
    return ARPABET_TO_IPA[symbol]


def _onset_start(symbols: list[str], vowel_index: int) -> int:
    """Index at which the stressed syllable's onset begins."""
    # Walk back over the consonants preceding the vowel.
    run_start = vowel_index
    while run_start > 0 and symbols[run_start - 1] not in VOWELS:
        run_start -= 1

    run = symbols[run_start:vowel_index]
    if not run:
        return vowel_index
    # Word-initial: the whole run is necessarily the onset.
    if run_start == 0:
        return run_start
    # Otherwise take the longest suffix that is a legal onset; the rest is the
    # previous syllable's coda.
    for size in range(min(3, len(run)), 1, -1):
        if tuple(run[-size:]) in _ONSET_CLUSTERS:
            return vowel_index - size
    return vowel_index - 1


def phones_to_ipa(phones: list[str]) -> str:
    """Convert one CMUdict pronunciation to IPA with stress marks."""
    split = [_split_stress(p) for p in phones]
    symbols = [s for s, _ in split]

    marks: dict[int, str] = {}
    for i, (symbol, stress) in enumerate(split):
        if symbol in VOWELS and stress in (1, 2):
            position = _onset_start(symbols, i)
            # A primary mark already placed here wins over a secondary one.
            mark = PRIMARY_STRESS if stress == 1 else SECONDARY_STRESS
            if marks.get(position) != PRIMARY_STRESS:
                marks[position] = mark

    out: list[str] = []
    for i, (symbol, stress) in enumerate(split):
        if i in marks:
            out.append(marks[i])
        if symbol in VOWELS:
            out.append(_vowel_to_ipa(symbol, stress))
        else:
            out.append(ARPABET_TO_IPA.get(symbol, ""))
    return "".join(out)


def to_ipa(word: str) -> str | None:
    """Transcribe a headword, or return None if CMUdict doesn't know it.

    For multi-word phrases every token must resolve — a partial transcription
    would be worse than none, since the learner can't tell which part is
    missing.
    """
    tokens = word.lower().split()
    if not tokens:
        return None

    parts: list[str] = []
    for token in tokens:
        # Strip punctuation CMUdict wouldn't carry, but keep internal
        # apostrophes and hyphens — "don't" and "well-being" are real entries.
        token = token.strip(".,;:!?\"'()[]")
        pronunciations = _dictionary().get(token)
        if not pronunciations:
            return None
        parts.append(phones_to_ipa(pronunciations[0]))

    return " ".join(parts)
