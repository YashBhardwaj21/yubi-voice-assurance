"""Indic-safe Unicode normalizer, offset mapper, and Decimal Indian currency/rate parser."""

from __future__ import annotations

import re
import unicodedata
from decimal import Decimal, InvalidOperation
from typing import Literal

from pydantic import Field

from src.domain.entities import DomainModel

_EVASION_CHARS: frozenset[str] = frozenset(
    {
        "\u00ad",  # SOFT HYPHEN
        "\u200b",  # ZERO WIDTH SPACE
        "\u200e",  # LEFT-TO-RIGHT MARK
        "\u200f",  # RIGHT-TO-LEFT MARK
        "\u202a",  # LRE
        "\u202b",  # RLE
        "\u202c",  # PDF
        "\u202d",  # LRO
        "\u202e",  # RLO
        "\u2066",  # LRI
        "\u2067",  # RLI
        "\u2068",  # FSI
        "\u2069",  # PDI
        "\ufeff",  # BOM / ZWNBSP
    }
)
_INDIC_JOINERS: frozenset[str] = frozenset({"\u200c", "\u200d"})


def _is_indic_char(ch: str) -> bool:
    code = ord(ch)
    return 0x0900 <= code <= 0x0DFF


class NormalizedText(DomainModel):
    original: str
    normalized: str
    norm_to_orig_start: tuple[int, ...]
    norm_to_orig_end: tuple[int, ...]

    def resolve_orig_span(self, norm_start: int, norm_end: int) -> tuple[int, int]:
        if norm_start < 0 or norm_end < norm_start or norm_end > len(self.normalized):
            raise ValueError("normalized span out of bounds")
        if norm_start == norm_end:
            if not self.normalized:
                return (0, 0)
            if norm_start == len(self.normalized):
                end_pos = self.norm_to_orig_end[-1]
                return (end_pos, end_pos)
            pos = self.norm_to_orig_start[norm_start]
            return (pos, pos)
        return (self.norm_to_orig_start[norm_start], self.norm_to_orig_end[norm_end - 1])


def normalize_text(text: str) -> NormalizedText:
    """Normalize text with NFKC, strip evasion chars, and preserve Indic ZWJ/ZWNJ."""
    out_chars: list[str] = []
    starts: list[int] = []
    ends: list[int] = []
    n = len(text)

    for idx, ch in enumerate(text):
        if ch in _EVASION_CHARS:
            continue
        if ch in _INDIC_JOINERS:
            prev_indic = idx > 0 and _is_indic_char(text[idx - 1])
            next_indic = idx + 1 < n and _is_indic_char(text[idx + 1])
            if not (prev_indic or next_indic):
                continue
            out_chars.append(ch)
            starts.append(idx)
            ends.append(idx + 1)
            continue

        folded = unicodedata.normalize("NFKC", ch)
        for fch in folded:
            out_chars.append(fch)
            starts.append(idx)
            ends.append(idx + 1)

    return NormalizedText(
        original=text,
        normalized="".join(out_chars),
        norm_to_orig_start=tuple(starts),
        norm_to_orig_end=tuple(ends),
    )


class ParsedAmount(DomainModel):
    value: Decimal
    currency: str | None = None
    orig_start: int = Field(ge=0)
    orig_end: int = Field(ge=0)
    raw_text: str
    unit: str = "INR"


class ParsedRate(DomainModel):
    rate_percent: Decimal
    period: Literal["per_month", "per_annum", "unknown"]
    orig_start: int = Field(ge=0)
    orig_end: int = Field(ge=0)
    raw_text: str


_DECOY_CONTEXT_RE = re.compile(
    r"(?:loan\s*id|ref(?:erence)?(?:\s*no\.?|\s*id)?|account(?:\s*no\.?)?|"
    r"a/c|acct|utr|txn|policy\s*id|id\s*[:#-]|#)\s*$",
    re.IGNORECASE,
)

_NUMERIC_AMOUNT_RE = re.compile(
    r"(?P<prefix>₹|rs\.?|inr)?\s*"
    r"(?P<num>[0-9]{1,3}(?:,[0-9]{2,3})*(?:\.[0-9]{1,8})?|[0-9]+(?:\.[0-9]{1,8})?)"
    r"\s*(?P<scale>crores?|cr\b|lakhs?|lacs?|l\b|thousands?|haza+r|k\b)?",
    re.IGNORECASE,
)

_SCALE_FACTORS: dict[str, Decimal] = {
    "cr": Decimal("10000000"),
    "crore": Decimal("10000000"),
    "crores": Decimal("10000000"),
    "l": Decimal("100000"),
    "lac": Decimal("100000"),
    "lacs": Decimal("100000"),
    "lakh": Decimal("100000"),
    "lakhs": Decimal("100000"),
    "k": Decimal("1000"),
    "thousand": Decimal("1000"),
    "thousands": Decimal("1000"),
    "hazar": Decimal("1000"),
    "hazaar": Decimal("1000"),
}

_NUMBER_WORDS: dict[str, Decimal] = {
    "zero": Decimal("0"),
    "shunya": Decimal("0"),
    "one": Decimal("1"),
    "ek": Decimal("1"),
    "two": Decimal("2"),
    "do": Decimal("2"),
    "three": Decimal("3"),
    "teen": Decimal("3"),
    "four": Decimal("4"),
    "char": Decimal("4"),
    "five": Decimal("5"),
    "paanch": Decimal("5"),
    "panch": Decimal("5"),
    "six": Decimal("6"),
    "chhe": Decimal("6"),
    "che": Decimal("6"),
    "seven": Decimal("7"),
    "saat": Decimal("7"),
    "eight": Decimal("8"),
    "aath": Decimal("8"),
    "nine": Decimal("9"),
    "nau": Decimal("9"),
    "ten": Decimal("10"),
    "das": Decimal("10"),
    "eleven": Decimal("11"),
    "gyarah": Decimal("11"),
    "twelve": Decimal("12"),
    "barah": Decimal("12"),
    "thirteen": Decimal("13"),
    "terah": Decimal("13"),
    "fourteen": Decimal("14"),
    "chaudah": Decimal("14"),
    "fifteen": Decimal("15"),
    "pandra": Decimal("15"),
    "pandrah": Decimal("15"),
    "sixteen": Decimal("16"),
    "solah": Decimal("16"),
    "seventeen": Decimal("17"),
    "satrah": Decimal("17"),
    "eighteen": Decimal("18"),
    "atharah": Decimal("18"),
    "nineteen": Decimal("19"),
    "unnis": Decimal("19"),
    "twenty": Decimal("20"),
    "bees": Decimal("20"),
    "pachis": Decimal("25"),
    "pachees": Decimal("25"),
    "thirty": Decimal("30"),
    "tees": Decimal("30"),
    "forty": Decimal("40"),
    "chalis": Decimal("40"),
    "fifty": Decimal("50"),
    "pachas": Decimal("50"),
    "sixty": Decimal("60"),
    "saath": Decimal("60"),
    "seventy": Decimal("70"),
    "sattar": Decimal("70"),
    "eighty": Decimal("80"),
    "assi": Decimal("80"),
    "ninety": Decimal("90"),
    "nabbe": Decimal("90"),
}

_SPOKEN_MULTIPLIERS: dict[str, Decimal] = {
    "crore": Decimal("10000000"),
    "crores": Decimal("10000000"),
    "lakh": Decimal("100000"),
    "lakhs": Decimal("100000"),
    "lac": Decimal("100000"),
    "lacs": Decimal("100000"),
    "thousand": Decimal("1000"),
    "thousands": Decimal("1000"),
    "hazaar": Decimal("1000"),
    "hazar": Decimal("1000"),
    "hundred": Decimal("100"),
    "sau": Decimal("100"),
}

_FRACTION_PREFIXES: dict[str, Decimal] = {
    "sawa": Decimal("0.25"),
    "saade": Decimal("0.5"),
    "sade": Decimal("0.5"),
    "paune": Decimal("-0.25"),
}

_STANDALONE_FRACTIONS: dict[str, Decimal] = {
    "dedh": Decimal("1.5"),
    "dhai": Decimal("2.5"),
    "adhai": Decimal("2.5"),
}

_SPOKEN_TOKEN_RE = re.compile(r"[a-z]+(?:-[a-z]+)?", re.IGNORECASE)


def _is_spoken_vocab(tok: str) -> bool:
    low = tok.lower()
    if low in _NUMBER_WORDS or low in _SPOKEN_MULTIPLIERS:
        return True
    if low in _FRACTION_PREFIXES or low in _STANDALONE_FRACTIONS:
        return True
    if "-" in low:
        parts = low.split("-")
        return len(parts) == 2 and all(p in _NUMBER_WORDS for p in parts)
    return False


def _parse_spoken_tokens(tokens: list[str]) -> Decimal | None:
    if not tokens:
        return None
    has_multiplier = any(t.lower() in _SPOKEN_MULTIPLIERS for t in tokens)
    if not has_multiplier:
        return None

    total = Decimal("0")
    current = Decimal("0")
    pending_fraction = Decimal("0")

    for tok in tokens:
        low = tok.lower()
        if low in _FRACTION_PREFIXES:
            pending_fraction = _FRACTION_PREFIXES[low]
        elif low in _STANDALONE_FRACTIONS:
            current += _STANDALONE_FRACTIONS[low]
        elif low in _NUMBER_WORDS:
            current += _NUMBER_WORDS[low]
        elif "-" in low:
            p1, p2 = low.split("-", 1)
            if p1 in _NUMBER_WORDS and p2 in _NUMBER_WORDS:
                current += _NUMBER_WORDS[p1] + _NUMBER_WORDS[p2]
            else:
                return None
        elif low in _SPOKEN_MULTIPLIERS:
            mult = _SPOKEN_MULTIPLIERS[low]
            if current == Decimal("0") and pending_fraction == Decimal("0"):
                current = Decimal("1")
            base = current + pending_fraction
            pending_fraction = Decimal("0")
            if mult >= Decimal("1000"):
                total += base * mult
                current = Decimal("0")
            else:
                current = base * mult
        else:
            return None

    return total + current + pending_fraction


def extract_monetary_amounts(text: str) -> list[ParsedAmount]:
    """Extract numeric and spoken Indian monetary expressions as exact Decimals."""
    norm = normalize_text(text)
    s = norm.normalized
    results: list[ParsedAmount] = []
    occupied: list[tuple[int, int]] = []

    for match in _NUMERIC_AMOUNT_RE.finditer(s):
        prefix = match.group("prefix")
        num_str = match.group("num")
        scale = match.group("scale")

        # Require either currency prefix or scale suffix; skip bare numbers and decoys
        if not prefix and not scale:
            continue

        # Skip percentage values like 18%
        after = s[match.end() : match.end() + 2]
        if after.startswith("%"):
            continue

        # Check decoy context immediately before the match
        context_before = s[max(0, match.start() - 24) : match.start()]
        if not prefix and _DECOY_CONTEXT_RE.search(context_before):
            continue
        if prefix and not scale and _DECOY_CONTEXT_RE.search(context_before):
            continue

        clean_num = num_str.replace(",", "")
        try:
            val = Decimal(clean_num)
        except InvalidOperation:
            continue

        if scale:
            factor = _SCALE_FACTORS.get(scale.lower())
            if factor is None:
                continue
            val = val * factor

        m_start = match.start()
        if prefix is None:
            m_start = match.start("num")
        orig_start, orig_end = norm.resolve_orig_span(m_start, match.end())
        occupied.append((m_start, match.end()))
        results.append(
            ParsedAmount(
                value=val.normalize() if val == val.to_integral_value() else val,
                currency="INR" if prefix or scale else None,
                orig_start=orig_start,
                orig_end=orig_end,
                raw_text=norm.original[orig_start:orig_end],
            )
        )

    # Spoken English / Hinglish phrases
    token_matches = list(_SPOKEN_TOKEN_RE.finditer(s))
    i = 0
    while i < len(token_matches):
        m = token_matches[i]
        if any(s_idx <= m.start() < e_idx for s_idx, e_idx in occupied):
            i += 1
            continue
        if not _is_spoken_vocab(m.group(0)):
            i += 1
            continue

        j = i
        phrase_tokens: list[str] = []
        while j < len(token_matches):
            cur = token_matches[j]
            if j > i:
                gap = s[token_matches[j - 1].end() : cur.start()]
                if not re.fullmatch(r"\s*(?:and\s+)?", gap, re.IGNORECASE):
                    break
            if not _is_spoken_vocab(cur.group(0)):
                break
            phrase_tokens.append(cur.group(0))
            j += 1

        parsed_val = _parse_spoken_tokens(phrase_tokens)
        if parsed_val is not None and parsed_val > Decimal("0"):
            p_start = token_matches[i].start()
            p_end = token_matches[j - 1].end()
            orig_start, orig_end = norm.resolve_orig_span(p_start, p_end)
            results.append(
                ParsedAmount(
                    value=parsed_val,
                    currency="INR",
                    orig_start=orig_start,
                    orig_end=orig_end,
                    raw_text=norm.original[orig_start:orig_end],
                )
            )
        i = max(j, i + 1)

    results.sort(key=lambda item: item.orig_start)
    return results


_RATE_RE = re.compile(
    r"(?P<rate>[0-9]{1,3}(?:\.[0-9]{1,6})?)\s*%"
    r"(?:\s*(?P<period>per\s+month|/mo\b|monthly|p\.m\.|"
    r"per\s+annum|p\.a\.|/yr\b|annually|annual|yearly))?",
    re.IGNORECASE,
)


def extract_rates(text: str) -> list[ParsedRate]:
    """Extract percentage interest/yield rates with explicit period classification."""
    norm = normalize_text(text)
    rates: list[ParsedRate] = []
    for match in _RATE_RE.finditer(norm.normalized):
        rate_str = match.group("rate")
        try:
            rate_val = Decimal(rate_str)
        except InvalidOperation:
            continue
        period_raw = (match.group("period") or "").lower()
        if any(k in period_raw for k in ("month", "/mo", "p.m.")):
            period: Literal["per_month", "per_annum", "unknown"] = "per_month"
        elif any(k in period_raw for k in ("annu", "p.a.", "/yr", "year")):
            period = "per_annum"
        else:
            period = "unknown"
        orig_start, orig_end = norm.resolve_orig_span(match.start(), match.end())
        rates.append(
            ParsedRate(
                rate_percent=rate_val,
                period=period,
                orig_start=orig_start,
                orig_end=orig_end,
                raw_text=norm.original[orig_start:orig_end],
            )
        )
    return rates
