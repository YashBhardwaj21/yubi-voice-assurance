from __future__ import annotations

import ast
import time
from decimal import Decimal
from pathlib import Path

from hypothesis import given, settings
from hypothesis import strategies as st
from src.domain.enums import Speaker
from src.domain.normalizer import (
    extract_monetary_amounts,
    extract_rates,
    normalize_text,
)
from src.domain.pii import (
    _VERHOEFF_D,
    _VERHOEFF_P,
    detect_pii_in_text,
    detect_pii_in_turns,
    redact_text,
    verhoeff_check,
)


def _make_verhoeff_12(prefix11: str) -> str:
    """Programmatically compute a Verhoeff-valid 12-digit test string."""
    inv = (0, 4, 3, 2, 1, 5, 6, 7, 8, 9)
    c = 0
    for idx, ch in enumerate(reversed(prefix11)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[(idx + 1) % 8][int(ch)]]
    return prefix11 + str(inv[c])


def _make_luhn_16(prefix15: str) -> str:
    """Programmatically compute a Luhn-valid 16-digit test string."""
    total = 0
    for idx, ch in enumerate(reversed(prefix15)):
        d = int(ch)
        if idx % 2 == 0:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    check = (10 - (total % 10)) % 10
    return prefix15 + str(check)


def test_indic_joiners_preserved_and_evasion_stripped_with_offsets() -> None:
    indic = "क्ष\u200dत्रिय और \u200cनमस्ते"
    norm_indic = normalize_text(indic)
    assert "\u200d" in norm_indic.normalized
    assert "\u200c" in norm_indic.normalized

    evasive = "P\u200bA\u202eN \uff11\uff12\uff13\uff14\u200c"
    norm_evasive = normalize_text(evasive)
    assert norm_evasive.normalized == "PAN 1234"
    orig_s, orig_e = norm_evasive.resolve_orig_span(4, 8)
    assert evasive[orig_s:orig_e] == "\uff11\uff12\uff13\uff14"


def test_indian_monetary_and_rate_parsing_decimal_exact() -> None:
    fixtures = [
        ("Pay ₹1,25,000 today", Decimal("125000")),
        ("Amount is Rs. 14,999.60", Decimal("14999.60")),
        ("Settlement of 1.25L approved", Decimal("125000")),
        ("Portfolio 1.25 Cr", Decimal("12500000")),
        ("Sanctioned 2.5 lakh", Decimal("250000")),
        ("Fee is 50k", Decimal("50000")),
        ("Pay one lakh twenty-five thousand", Decimal("125000")),
        ("Sir ek lakh pachis hazaar bharna hai", Decimal("125000")),
        ("Total sawa do lakh hai", Decimal("225000")),
        ("Bas pandra hazaar jama karo", Decimal("15000")),
    ]
    for text, expected in fixtures:
        amounts = extract_monetary_amounts(text)
        assert len(amounts) == 1, f"Expected 1 amount for {text!r}, got {amounts}"
        assert isinstance(amounts[0].value, Decimal)
        assert amounts[0].value == expected
        assert text[amounts[0].orig_start : amounts[0].orig_end] == amounts[0].raw_text

    # Decoy loan ID must not contaminate monetary extraction
    decoy = extract_monetary_amounts("Loan ID 987654321 has EMI ₹15,000")
    assert [a.value for a in decoy] == [Decimal("15000")]

    rates_mo = extract_rates("Interest is 1.5% per month")
    assert len(rates_mo) == 1
    assert rates_mo[0].rate_percent == Decimal("1.5")
    assert rates_mo[0].period == "per_month"

    rates_pa = extract_rates("Yield is 18% p.a.")
    assert len(rates_pa) == 1
    assert rates_pa[0].rate_percent == Decimal("18")
    assert rates_pa[0].period == "per_annum"


def test_pii_detection_all_classes_and_redaction() -> None:
    synthetic_nid = _make_verhoeff_12("23456789012")
    assert verhoeff_check(synthetic_nid)
    synthetic_card = _make_luhn_16("411111111111111")

    text = (
        f"My PAN is A\u200bBCDE1234F, email user@example.com, "
        f"phone 9876543210, A/C 123456789012, "
        f"card {synthetic_card}, Aadhaar {synthetic_nid}, "
        f"and Hinglish OTP char nau do saat."
    )
    findings = detect_pii_in_text(text, speaker=Speaker.CUSTOMER, turn_index=0)
    found_types = {f.entity_type for f in findings}
    assert {
        "PAN",
        "EMAIL",
        "PHONE",
        "BANK_ACCOUNT",
        "CARD_CVV",
        "NATIONAL_ID_CONTEXTUAL",
        "OTP",
    }.issubset(found_types)

    redacted = redact_text(
        text,
        findings,
        tokenizer=lambda cls, val: f"tok_{cls.lower()}_{len(val)}",
    )
    assert "ABCDE1234F" not in redacted
    assert "user@example.com" not in redacted
    assert "9876543210" not in redacted
    assert synthetic_nid not in redacted
    assert synthetic_card not in redacted
    assert "[PAN_REDACTED:tok_pan_" in redacted
    assert "[OTP_REDACTED:tok_otp_" in redacted


def test_two_turn_split_otp_same_speaker_vs_different_speaker() -> None:
    same_speaker_turns = [
        (0, Speaker.CUSTOMER, "My OTP is 45"),
        (1, Speaker.CUSTOMER, "6789 please check"),
    ]
    findings = detect_pii_in_turns(same_speaker_turns)
    assert any(f.entity_type == "OTP" and f.canonical_value == "456789" for f in findings)

    diff_speaker_turns = [
        (0, Speaker.CUSTOMER, "My OTP is 45"),
        (1, Speaker.AGENT, "6789 please check"),
    ]
    diff_findings = detect_pii_in_turns(diff_speaker_turns)
    assert not any(f.entity_type == "OTP" and f.canonical_value == "456789" for f in diff_findings)


def test_redos_latency_under_50ms() -> None:
    adversarial = ("A/C " + "9" * 400 + " OTP " + "char " * 200)[:2000]
    t0 = time.perf_counter()
    _ = normalize_text(adversarial)
    _ = extract_monetary_amounts(adversarial)
    _ = detect_pii_in_text(adversarial)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 50.0, f"Adversarial 2000-char scan took {elapsed_ms:.2f} ms"


@given(st.text(max_size=300))
@settings(max_examples=100, deadline=None)
def test_hypothesis_normalizer_and_pii_never_crash_and_bounds_hold(text: str) -> None:
    norm = normalize_text(text)
    s, e = norm.resolve_orig_span(0, len(norm.normalized))
    assert 0 <= s <= e <= len(text)
    for f in detect_pii_in_text(text):
        assert 0 <= f.orig_start <= f.orig_end <= len(text)
        assert 0 <= f.norm_start <= f.norm_end <= len(norm.normalized)
    for amt in extract_monetary_amounts(text):
        assert 0 <= amt.orig_start <= amt.orig_end <= len(text)
        assert isinstance(amt.value, Decimal)


def test_ring1_import_firewall_for_normalizer_and_pii() -> None:
    forbidden_roots = {
        "fastapi",
        "starlette",
        "uvicorn",
        "sqlite3",
        "sqlalchemy",
        "yaml",
        "sklearn",
        "numpy",
        "scipy",
        "prometheus_client",
        "os",
        "httpx",
        "cryptography",
    }
    forbidden_prefixes = ("src.application", "src.adapters", "src.bootstrap")
    domain_dir = Path(__file__).resolve().parents[2] / "src" / "domain"

    for mod in ("normalizer.py", "pii.py"):
        py_file = domain_dir / mod
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in forbidden_roots
                    assert not alias.name.startswith(forbidden_prefixes)
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                assert top not in forbidden_roots
                assert not node.module.startswith(forbidden_prefixes)
