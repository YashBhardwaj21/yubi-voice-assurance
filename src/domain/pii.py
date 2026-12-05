"""Pure contextual PII detection, 2-turn split-PII detection, and redaction."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from typing import Literal

from pydantic import Field

from src.domain.entities import DomainModel
from src.domain.enums import Speaker
from src.domain.normalizer import normalize_text

PiiEntityType = Literal[
    "PAN",
    "OTP",
    "BANK_ACCOUNT",
    "CARD_CVV",
    "PHONE",
    "EMAIL",
    "NATIONAL_ID_CONTEXTUAL",
]

_MAX_SCAN_CHARS = 8_192

_VERHOEFF_D: tuple[tuple[int, ...], ...] = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)

_VERHOEFF_P: tuple[tuple[int, ...], ...] = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)


def verhoeff_check(digits: str) -> bool:
    """Validate a 12-digit string using the Verhoeff checksum."""
    if len(digits) != 12 or not digits.isdigit():
        return False
    c = 0
    for idx, ch in enumerate(reversed(digits)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[idx % 8][int(ch)]]
    return c == 0


def luhn_check(digits: str) -> bool:
    """Validate a payment-card digit string using the Luhn checksum."""
    if not (13 <= len(digits) <= 19) or not digits.isdigit():
        return False
    total = 0
    for idx, ch in enumerate(reversed(digits)):
        d = int(ch)
        if idx % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


class PiiFinding(DomainModel):
    entity_type: PiiEntityType
    orig_start: int = Field(ge=0)
    orig_end: int = Field(ge=0)
    norm_start: int = Field(ge=0)
    norm_end: int = Field(ge=0)
    canonical_value: str
    speaker: Speaker
    turn_index: int = Field(ge=0)


_PAN_RE = re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9.-]{1,253}\.[A-Za-z]{2,24}\b")
_CARD_RE = re.compile(r"\b[0-9]{4}(?:[\s-]?[0-9]{4}){2,3}(?:[\s-]?[0-9]{1,3})?\b")
_CVV_RE = re.compile(r"\b(?:cvv|cvc)\s*(?:is|:|=)?\s*([0-9]{3,4})\b", re.IGNORECASE)
_NATIONAL_ID_RE = re.compile(r"\b[2-9][0-9]{3}[\s-]?[0-9]{4}[\s-]?[0-9]{4}\b")
_BANK_ACCT_RE = re.compile(r"\b[0-9]{9,18}\b")
_OTP_NUMERIC_RE = re.compile(r"\b[0-9]{4,8}\b")
_PHONE_IN_RE = re.compile(r"(?<!\d)(?:\+?91[\s-]?)?[6-9][0-9]{9}(?!\d)")

_IDENTITY_CONTEXT_RE = re.compile(
    r"\b(?:aadhaar|aadhar|uid|kyc|ekyc|v-cip|national\s*id|identity\s*(?:number|no|id))\b",
    re.IGNORECASE,
)
_BANK_CONTEXT_RE = re.compile(
    r"\b(?:account|acct|a/c|ifsc|bank|khata)\b",
    re.IGNORECASE,
)
_OTP_CONTEXT_RE = re.compile(
    r"\b(?:otp|one[\s-]?time|passcode|verification\s*code|security\s*code|pin)\b",
    re.IGNORECASE,
)
_PHONE_CONTEXT_RE = re.compile(
    r"\b(?:phone|mobile|mob|tel|contact|whatsapp|call\s*(?:me|at|on)?)\b",
    re.IGNORECASE,
)

_SPOKEN_DIGITS: dict[str, str] = {
    "zero": "0",
    "oh": "0",
    "shunya": "0",
    "one": "1",
    "ek": "1",
    "two": "2",
    "do": "2",
    "three": "3",
    "teen": "3",
    "four": "4",
    "char": "4",
    "five": "5",
    "paanch": "5",
    "panch": "5",
    "six": "6",
    "chhe": "6",
    "che": "6",
    "seven": "7",
    "saat": "7",
    "eight": "8",
    "aath": "8",
    "nine": "9",
    "nau": "9",
}
_WORD_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)


def _overlaps(start: int, end: int, occupied: list[tuple[int, int]]) -> bool:
    return any(not (end <= s or start >= e) for s, e in occupied)


def _has_context(
    text: str, start: int, end: int, pattern: re.Pattern[str], window: int = 48
) -> bool:
    left = text[max(0, start - window) : start]
    right = text[end : min(len(text), end + window)]
    return bool(pattern.search(left) or pattern.search(right))


def _detect_spoken_otp(
    norm_str: str,
    norm_to_orig: Callable[[int, int], tuple[int, int]],
    speaker: Speaker,
    turn_index: int,
    occupied: list[tuple[int, int]],
) -> list[PiiFinding]:
    findings: list[PiiFinding] = []
    if not _OTP_CONTEXT_RE.search(norm_str):
        return findings

    tokens = list(_WORD_RE.finditer(norm_str))
    i = 0
    while i < len(tokens):
        tok_low = tokens[i].group(0).lower()
        if tok_low not in _SPOKEN_DIGITS and not tok_low.isdigit():
            i += 1
            continue
        j = i
        digits: list[str] = []
        while j < len(tokens):
            cur_low = tokens[j].group(0).lower()
            if cur_low in _SPOKEN_DIGITS:
                digits.append(_SPOKEN_DIGITS[cur_low])
            elif cur_low.isdigit():
                digits.append(cur_low)
            else:
                break
            j += 1
        joined = "".join(digits)
        if 4 <= len(joined) <= 8:
            n_start = tokens[i].start()
            n_end = tokens[j - 1].end()
            if not _overlaps(n_start, n_end, occupied) and _has_context(
                norm_str, n_start, n_end, _OTP_CONTEXT_RE, window=64
            ):
                orig_start, orig_end = norm_to_orig(n_start, n_end)
                occupied.append((n_start, n_end))
                findings.append(
                    PiiFinding(
                        entity_type="OTP",
                        orig_start=orig_start,
                        orig_end=orig_end,
                        norm_start=n_start,
                        norm_end=n_end,
                        canonical_value=joined,
                        speaker=speaker,
                        turn_index=turn_index,
                    )
                )
        i = max(j, i + 1)
    return findings


def detect_pii_in_text(
    text: str,
    *,
    speaker: Speaker = Speaker.CUSTOMER,
    turn_index: int = 0,
) -> list[PiiFinding]:
    """Detect contextual PII entities in a single turn with exact original offsets."""
    bounded = text[:_MAX_SCAN_CHARS]
    norm = normalize_text(bounded)
    s = norm.normalized
    findings: list[PiiFinding] = []
    occupied: list[tuple[int, int]] = []

    def _add(entity_type: PiiEntityType, n_start: int, n_end: int, canonical: str) -> None:
        orig_start, orig_end = norm.resolve_orig_span(n_start, n_end)
        occupied.append((n_start, n_end))
        findings.append(
            PiiFinding(
                entity_type=entity_type,
                orig_start=orig_start,
                orig_end=orig_end,
                norm_start=n_start,
                norm_end=n_end,
                canonical_value=canonical,
                speaker=speaker,
                turn_index=turn_index,
            )
        )

    for m in _EMAIL_RE.finditer(s):
        if not _overlaps(m.start(), m.end(), occupied):
            _add("EMAIL", m.start(), m.end(), m.group(0).lower())

    for m in _PAN_RE.finditer(s):
        if not _overlaps(m.start(), m.end(), occupied):
            _add("PAN", m.start(), m.end(), m.group(0).upper())

    for m in _CARD_RE.finditer(s):
        digits = re.sub(r"[\s-]", "", m.group(0))
        if luhn_check(digits) and not _overlaps(m.start(), m.end(), occupied):
            _add("CARD_CVV", m.start(), m.end(), digits)

    for m in _CVV_RE.finditer(s):
        c_start, c_end = m.start(1), m.end(1)
        if not _overlaps(c_start, c_end, occupied):
            _add("CARD_CVV", c_start, c_end, m.group(1))

    for m in _NATIONAL_ID_RE.finditer(s):
        digits = re.sub(r"[\s-]", "", m.group(0))
        if (
            verhoeff_check(digits)
            and _has_context(s, m.start(), m.end(), _IDENTITY_CONTEXT_RE)
            and not _overlaps(m.start(), m.end(), occupied)
        ):
            _add("NATIONAL_ID_CONTEXTUAL", m.start(), m.end(), digits)

    for m in _PHONE_IN_RE.finditer(s):
        digits = re.sub(r"[\s+-]", "", m.group(0))
        if _has_context(s, m.start(), m.end(), _PHONE_CONTEXT_RE, window=24) and not _overlaps(
            m.start(), m.end(), occupied
        ):
            _add("PHONE", m.start(), m.end(), digits)

    for m in _BANK_ACCT_RE.finditer(s):
        if _has_context(s, m.start(), m.end(), _BANK_CONTEXT_RE) and not _overlaps(
            m.start(), m.end(), occupied
        ):
            _add("BANK_ACCOUNT", m.start(), m.end(), m.group(0))

    findings.extend(
        _detect_spoken_otp(s, norm.resolve_orig_span, speaker, turn_index, occupied)
    )

    for m in _OTP_NUMERIC_RE.finditer(s):
        if _has_context(s, m.start(), m.end(), _OTP_CONTEXT_RE) and not _overlaps(
            m.start(), m.end(), occupied
        ):
            _add("OTP", m.start(), m.end(), m.group(0))

    for m in _PHONE_IN_RE.finditer(s):
        digits = re.sub(r"[\s+-]", "", m.group(0))
        if not _overlaps(m.start(), m.end(), occupied):
            _add("PHONE", m.start(), m.end(), digits)

    findings.sort(key=lambda f: f.orig_start)
    return findings


def detect_pii_in_turns(turns: Sequence[tuple[int, Speaker, str]]) -> list[PiiFinding]:
    """Detect PII per turn and across a 2-turn sliding window per speaker."""
    all_findings: list[PiiFinding] = []
    seen_keys: set[tuple[int, int, int, str]] = set()

    def _record(f: PiiFinding) -> None:
        key = (f.turn_index, f.orig_start, f.orig_end, f.entity_type)
        if key not in seen_keys:
            seen_keys.add(key)
            all_findings.append(f)

    for turn_idx, speaker, text in turns:
        for f in detect_pii_in_text(text, speaker=speaker, turn_index=turn_idx):
            _record(f)

    # 2-turn sliding window per speaker (never join unrelated speakers)
    last_by_speaker: dict[Speaker, tuple[int, str]] = {}
    for turn_idx, speaker, text in turns:
        if speaker in last_by_speaker:
            prev_idx, prev_text = last_by_speaker[speaker]
            sep = " "
            combined = f"{prev_text}{sep}{text}"
            split_offset = len(prev_text) + len(sep)
            for f in detect_pii_in_text(combined, speaker=speaker, turn_index=prev_idx):
                if f.orig_start < len(prev_text) and f.orig_end > split_offset:
                    _record(
                        PiiFinding(
                            entity_type=f.entity_type,
                            orig_start=f.orig_start,
                            orig_end=len(prev_text),
                            norm_start=f.norm_start,
                            norm_end=f.norm_end,
                            canonical_value=f.canonical_value,
                            speaker=speaker,
                            turn_index=prev_idx,
                        )
                    )
                    _record(
                        PiiFinding(
                            entity_type=f.entity_type,
                            orig_start=0,
                            orig_end=f.orig_end - split_offset,
                            norm_start=0,
                            norm_end=max(1, f.orig_end - split_offset),
                            canonical_value=f.canonical_value,
                            speaker=speaker,
                            turn_index=turn_idx,
                        )
                    )
        last_by_speaker[speaker] = (turn_idx, text)

    all_findings.sort(key=lambda f: (f.turn_index, f.orig_start))
    return all_findings


def redact_text(
    text: str,
    findings: Sequence[PiiFinding],
    tokenizer: Callable[[str, str], str],
    *,
    turn_index: int | None = None,
) -> str:
    """Replace detected PII spans with deterministic [<CLASS>_REDACTED:<token>] markers."""
    relevant = [
        f for f in findings if turn_index is None or f.turn_index == turn_index
    ]
    if not relevant:
        return text

    ordered = sorted(relevant, key=lambda f: f.orig_start)
    chunks: list[str] = []
    cursor = 0
    for f in ordered:
        if f.orig_start < cursor or f.orig_end > len(text):
            continue
        chunks.append(text[cursor : f.orig_start])
        token = tokenizer(f.entity_type, f.canonical_value)
        chunks.append(f"[{f.entity_type}_REDACTED:{token}]")
        cursor = f.orig_end
    chunks.append(text[cursor:])
    return "".join(chunks)
