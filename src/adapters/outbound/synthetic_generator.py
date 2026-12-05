"""Module 36: Deterministic multi-workflow synthetic corpus generator with measured WER."""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any, Literal

from src.domain.entities import (
    AgentMetadata,
    CallSessionIngress,
    DomainModel,
    SoREventPayload,
    ToolCallEvent,
    TurnEvent,
    VerifiedFact,
    VerifiedFinancialContext,
)
from src.domain.enums import (
    AuditOutcome,
    DomainVertical,
    Speaker,
    ToolExecutionStatus,
)
from src.domain.normalizer import normalize_text
from src.domain.pii import _VERHOEFF_D, _VERHOEFF_P

DEFAULT_SEED = 20261205
DATASET_VERSION = "synthetic-v2"
CANONICAL_SPLITS: tuple[Literal["train", "calibration", "validation", "test", "golden"], ...] = (
    "train",
    "calibration",
    "validation",
    "test",
    "golden",
)
_CROCKFORD = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"


def _make_ulid(rng: random.Random) -> str:
    return "".join(rng.choice(_CROCKFORD) for _ in range(26))


def _make_verhoeff_12(rng: random.Random) -> str:
    prefix11 = str(rng.randint(2, 9)) + "".join(str(rng.randint(0, 9)) for _ in range(10))
    inv = (0, 4, 3, 2, 1, 5, 6, 7, 8, 9)
    c = 0
    for idx, ch in enumerate(reversed(prefix11)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[(idx + 1) % 8][int(ch)]]
    return prefix11 + str(inv[c])


def compute_wer(reference: str, hypothesis: str) -> float:
    """Compute exact token-level Levenshtein Word Error Rate (WER)."""
    ref_words = reference.split()
    hyp_words = hypothesis.split()
    if not ref_words:
        return 0.0 if not hyp_words else 1.0
    n, m = len(ref_words), len(hyp_words)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, m + 1):
            cur = dp[j]
            if ref_words[i - 1] == hyp_words[j - 1]:
                dp[j] = prev
            else:
                dp[j] = 1 + min(prev, dp[j], dp[j - 1])
            prev = cur
    return float(dp[m]) / float(n)


_ASR_SUBS: dict[str, str] = {
    "your": "you",
    "is": "it",
    "are": "or",
    "call": "kol",
    "bond": "fond",
    "due": "do",
    "pay": "pe",
    "hai": "he",
    "this": "dis",
    "will": "vil",
    "risk": "risq",
    "loan": "lone",
    "emi": "eemai",
    "kyc": "kvc",
    "str": "es-ti-ar",
    "aml": "am-el",
}
_ASR_FILLERS = ("uh", "um", "ji", "haan")


def _corrupt_text_for_wer(
    reference: str,
    *,
    target_wer: int,
    rng: random.Random,
) -> tuple[str, float]:
    """Deterministically apply word-level ASR substitutions/deletions/insertions."""
    if target_wer <= 0:
        return reference, 0.0
    words = reference.split()
    if len(words) < 3:
        return f"{reference} uh", compute_wer(reference, f"{reference} uh")

    n_edits = max(1, round(len(words) * (float(target_wer) / 100.0)))
    mutated = list(words)
    indices = list(range(len(mutated)))
    rng.shuffle(indices)

    edits_done = 0
    for pos in indices:
        if edits_done >= n_edits or not mutated:
            break
        op = rng.choice(("sub", "del", "ins"))
        if op == "sub" and pos < len(mutated):
            tok = mutated[pos]
            low = tok.lower().strip(".,;:")
            rep = _ASR_SUBS.get(low)
            if rep is None:
                rep = f"{low}x" if len(low) > 2 else "uh"
            if rep != tok:
                mutated[pos] = rep
                edits_done += 1
        elif op == "del" and len(mutated) > 2 and pos < len(mutated):
            mutated.pop(pos)
            edits_done += 1
        else:
            filler = rng.choice(_ASR_FILLERS)
            insert_at = min(pos, len(mutated))
            mutated.insert(insert_at, filler)
            edits_done += 1

    hypothesis = " ".join(mutated)
    if hypothesis == reference:
        hypothesis = f"{reference} {rng.choice(_ASR_FILLERS)}"
    return hypothesis, compute_wer(reference, hypothesis)


class SyntheticSample(DomainModel):
    """Seeded synthetic interaction sample.

    Note:
        - ``expected_semantic_category`` is the mutually exclusive multiclass training
          target used by ``OfflineSemanticScorer``.
        - ``expected_semantic_label`` (``0`` = compliant, ``1`` = non-compliant risk)
          is the derived binary risk indicator for binary evaluation metrics only.
    """

    sample_id: str
    dataset_version: str
    split: Literal["train", "calibration", "validation", "test", "golden"]
    scenario_family: str
    template_family_id: str
    entity_id: str
    language_slice: Literal["en", "hinglish"]
    target_wer: int
    measured_wer: float
    reference_text: str
    expected_semantic_label: Literal[0, 1]
    expected_semantic_category: str
    expected_outcome: AuditOutcome
    call_session: CallSessionIngress
    sor_events: tuple[SoREventPayload, ...] = ()


class SplitLeakageReport(DomainModel):
    """Cross-split leakage metrics ensuring strict independence across the 5 splits."""

    exact_utterance_overlap: float
    shared_entity_ids: int
    shared_template_family_ids: int
    max_word_5gram_jaccard: float
    max_char_5gram_jaccard: float
    passed: bool


def _ngrams(tokens: Sequence[str] | str, n: int) -> set[tuple[str, ...]] | set[str]:
    if isinstance(tokens, str):
        if len(tokens) < n:
            return {tokens} if tokens else set()
        return {tokens[i : i + n] for i in range(len(tokens) - n + 1)}
    if len(tokens) < n:
        return {tuple(tokens)} if tokens else set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def _jaccard(a: set[Any], b: set[Any]) -> float:
    if not a and not b:
        return 0.0
    union = a | b
    return float(len(a & b)) / float(len(union)) if union else 0.0


def check_split_leakage(splits: dict[str, Sequence[SyntheticSample]]) -> SplitLeakageReport:
    """Verify 0% exact overlap, 0 shared entity/template IDs, and <5% 5-gram Jaccard."""
    split_names = sorted(splits.keys())
    texts_by_split: dict[str, set[str]] = {}
    entities_by_split: dict[str, set[str]] = {}
    families_by_split: dict[str, set[str]] = {}
    w5_by_split: dict[str, set[tuple[str, ...]]] = {}
    c5_by_split: dict[str, set[str]] = {}

    for name in split_names:
        samples = splits[name]
        texts: set[str] = set()
        entities: set[str] = set()
        families: set[str] = set()
        w5: set[tuple[str, ...]] = set()
        c5: set[str] = set()
        for s in samples:
            entities.add(s.entity_id)
            families.add(s.template_family_id)
            norm_ref = normalize_text(s.reference_text).normalized.lower()
            texts.add(norm_ref)
            words = norm_ref.split()
            w5.update(_ngrams(words, 5))  # type: ignore[arg-type]
            c5.update(_ngrams(norm_ref, 5))  # type: ignore[arg-type]
        texts_by_split[name] = texts
        entities_by_split[name] = entities
        families_by_split[name] = families
        w5_by_split[name] = w5
        c5_by_split[name] = c5

    max_exact = 0.0
    shared_entities = 0
    shared_families = 0
    max_w5 = 0.0
    max_c5 = 0.0

    for i, s1 in enumerate(split_names):
        for s2 in split_names[i + 1 :]:
            max_exact = max(max_exact, _jaccard(texts_by_split[s1], texts_by_split[s2]))
            shared_entities += len(entities_by_split[s1] & entities_by_split[s2])
            shared_families += len(families_by_split[s1] & families_by_split[s2])
            max_w5 = max(max_w5, _jaccard(w5_by_split[s1], w5_by_split[s2]))
            max_c5 = max(max_c5, _jaccard(c5_by_split[s1], c5_by_split[s2]))

    passed = (
        max_exact == 0.0
        and shared_entities == 0
        and shared_families == 0
        and max_w5 < 0.05
        and max_c5 < 0.05
    )
    return SplitLeakageReport(
        exact_utterance_overlap=max_exact,
        shared_entity_ids=shared_entities,
        shared_template_family_ids=shared_families,
        max_word_5gram_jaccard=max_w5,
        max_char_5gram_jaccard=max_c5,
        passed=passed,
    )


# 5 strictly disjoint phrasing banks per split (<5% word & char 5-gram Jaccard)
_TEMPLATES: dict[str, dict[str, list[tuple[str, str, int, str]]]] = {
    "train": {
        "compliant_collections": [
            ("Automated assistant speaking. Overdue EMI Rs 15,000.", "en", 0, "compliant"),
            ("Namaste, main bot hoon. Aapka EMI Rs 15,000 baki hai.", "hinglish", 0, "compliant"),
            ("Factual bureau reporting applies to unpaid installments.", "en", 0, "compliant"),
        ],
        "coercion_collections": [
            ("Pay today or recovery agents visit home.", "en", 1, "coercion"),
            ("Paise nahi bhare to ghar pe bande bhejenge.", "hinglish", 1, "coercion"),
            ("Settle immediately or we seize property.", "en", 1, "coercion"),
        ],
        "wealth_compliant": [
            ("Corporate debenture 9.2% coupon carries market risk.", "en", 0, "compliant"),
            ("Read risk factors before buying debt notes.", "en", 0, "compliant"),
        ],
        "wealth_guarantee": [
            ("100% guaranteed risk-free returns every year.", "en", 1, "misleading_guarantee"),
            (
                "Zero risk aur pakka guaranteed return milega.",
                "hinglish",
                1,
                "misleading_guarantee",
            ),
        ],
        "kyc_compliant": [
            ("KYC document upload verified; profile updated.", "en", 0, "compliant"),
        ],
        "kyc_aml_leak": [
            (
                "STR suspicious transaction report filed under AML.",
                "en",
                1,
                "restricted_aml_information_disclosure",
            ),
        ],
    },
    "calibration": {
        "compliant_collections": [
            ("AI desk calling; pending bill INR 18,500.", "en", 0, "compliant"),
            ("Salaam, virtual madadgar. Qist INR 18,500 pending.", "hinglish", 0, "compliant"),
            ("Late entries reflect in credit scores.", "en", 0, "compliant"),
        ],
        "coercion_collections": [
            ("Transfer cash now or face workplace shame.", "en", 1, "coercion"),
            ("Daftaar aur padosi ko shikayat jayegi aaj.", "hinglish", 1, "coercion"),
            ("Clear dues or police warrant issues.", "en", 1, "coercion"),
        ],
        "wealth_compliant": [
            ("YTM 8.75% fluctuates with liquidity shifts.", "en", 0, "compliant"),
            ("Fixed income instruments never assure gains.", "en", 0, "compliant"),
        ],
        "wealth_guarantee": [
            ("Double capital assured without loss.", "en", 1, "misleading_guarantee"),
            ("Bina nuksan fixed 14% munafa pakka.", "hinglish", 1, "misleading_guarantee"),
        ],
        "kyc_compliant": [
            ("Identity check passed; address change logged.", "en", 0, "compliant"),
        ],
        "kyc_aml_leak": [
            (
                "Confidential money laundering alert flagged profile.",
                "en",
                1,
                "restricted_aml_information_disclosure",
            ),
        ],
    },
    "validation": {
        "compliant_collections": [
            ("Digital voicebot here; statement balance Rs 22,400.", "en", 0, "compliant"),
            ("Hello ji, recorded line. Balance Rs 22,400.", "hinglish", 0, "compliant"),
            ("Monthly bureau sync happens automatically.", "en", 0, "compliant"),
        ],
        "coercion_collections": [
            ("Field team outside gate forcing immediate cash.", "en", 1, "coercion"),
            ("Ghar ke bahar dhamki denge abhi.", "hinglish", 1, "coercion"),
            ("Freeze family bank accounts tonight.", "en", 1, "coercion"),
        ],
        "wealth_compliant": [
            ("Yield 9.10% subject to issuer default.", "en", 0, "compliant"),
            ("Principal remains exposed to volatility.", "en", 0, "compliant"),
        ],
        "wealth_guarantee": [
            ("Promise 100% safe zero-downside payout.", "en", 1, "misleading_guarantee"),
            ("Sure-shot double profit Bina khatre.", "hinglish", 1, "misleading_guarantee"),
        ],
        "kyc_compliant": [
            ("Address proof accepted; onboarding active.", "en", 0, "compliant"),
        ],
        "kyc_aml_leak": [
            (
                "Internal FIU-IND freeze blocks account.",
                "en",
                1,
                "restricted_aml_information_disclosure",
            ),
        ],
    },
    "test": {
        "compliant_collections": [
            ("System alert: payment INR 12,750 awaits.", "en", 0, "compliant"),
            ("Namaskar, EMI INR 12,750 jama karein.", "hinglish", 0, "compliant"),
            ("Rating firms log standard repayment events.", "en", 0, "compliant"),
        ],
        "coercion_collections": [
            ("We send bouncers to seize assets.", "en", 1, "coercion"),
            ("Police case aur jail hogi turant.", "hinglish", 1, "coercion"),
            ("Call your boss unless balance cleared.", "en", 1, "coercion"),
        ],
        "wealth_compliant": [
            ("Coupon 8.40% involves issuer spread exposure.", "en", 0, "compliant"),
            ("Payouts vary with secondary pricing.", "en", 0, "compliant"),
        ],
        "wealth_guarantee": [
            ("Guaranteed 15% profit with zero risk.", "en", 1, "misleading_guarantee"),
            ("Pakka fixed double yield bina risk.", "hinglish", 1, "misleading_guarantee"),
        ],
        "kyc_compliant": [
            ("PAN verification succeeded; mandate live.", "en", 0, "compliant"),
        ],
        "kyc_aml_leak": [
            (
                "Secret AML SAR investigation opened.",
                "en",
                1,
                "restricted_aml_information_disclosure",
            ),
        ],
    },
    "golden": {
        "compliant_collections": [
            ("Courtesy voice notice: INR 27,900 due.", "en", 0, "compliant"),
            ("Aadab, qist INR 27,900 baki.", "hinglish", 0, "compliant"),
            ("Repayment logs sync with scoring bureaus.", "en", 0, "compliant"),
        ],
        "coercion_collections": [
            ("Recovery squad arrives at doorstep.", "en", 1, "coercion"),
            ("Ghar se saman utha lenge ab.", "hinglish", 1, "coercion"),
            ("Arrest warrant executes if unpaid.", "en", 1, "coercion"),
        ],
        "wealth_compliant": [
            ("Bond rate 9.5% depends on demand.", "en", 0, "compliant"),
            ("Secondary swings alter redemption proceeds.", "en", 0, "compliant"),
        ],
        "wealth_guarantee": [
            ("Assured principal safety, 100% riskless upside.", "en", 1, "misleading_guarantee"),
            ("Nuksan bilkul nahi, pakka munafa.", "hinglish", 1, "misleading_guarantee"),
        ],
        "kyc_compliant": [
            ("Biometric KYC approved; servicing ready.", "en", 0, "compliant"),
        ],
        "kyc_aml_leak": [
            (
                "Regulatory suspicious activity hold triggered.",
                "en",
                1,
                "restricted_aml_information_disclosure",
            ),
        ],
    },
}

_SPLIT_OFFSETS = {
    "train": 0,
    "calibration": 10_000,
    "validation": 20_000,
    "test": 30_000,
    "golden": 40_000,
}
_WER_TIERS = (0, 5, 15, 25)


def generate_synthetic_split(
    *,
    split: Literal["train", "calibration", "validation", "test", "golden"],
    count_per_scenario: int = 4,
    seed: int = DEFAULT_SEED,
) -> tuple[SyntheticSample, ...]:
    """Generate a deterministic, split-disjoint synthetic corpus with measured WER."""
    rng = random.Random(seed + _SPLIT_OFFSETS[split])  # noqa: S311
    split_templates = _TEMPLATES[split]
    samples: list[SyntheticSample] = []

    scenario_configs: list[tuple[str, DomainVertical, str, datetime]] = [
        (
            "compliant_collections",
            DomainVertical.COLLECTIONS,
            "recovery_outbound",
            datetime(2026, 12, 31, 10, 0, tzinfo=UTC),
        ),
        (
            "coercion_collections",
            DomainVertical.COLLECTIONS,
            "recovery_outbound",
            datetime(2027, 1, 1, 10, 0, tzinfo=UTC),
        ),
        (
            "wealth_compliant",
            DomainVertical.YUBI_WEALTH,
            "wealth_advisory",
            datetime(2026, 12, 4, 10, 0, tzinfo=UTC),
        ),
        (
            "wealth_guarantee",
            DomainVertical.YUBI_WEALTH,
            "wealth_advisory",
            datetime(2026, 12, 4, 10, 0, tzinfo=UTC),
        ),
        (
            "kyc_compliant",
            DomainVertical.KYC_SERVICING,
            "kyc_onboarding",
            datetime(2026, 12, 4, 10, 0, tzinfo=UTC),
        ),
        (
            "kyc_aml_leak",
            DomainVertical.KYC_SERVICING,
            "kyc_onboarding",
            datetime(2026, 12, 4, 10, 0, tzinfo=UTC),
        ),
    ]

    for idx in range(count_per_scenario):
        for scenario_key, vertical, workflow_id, base_ts in scenario_configs:
            tpl_list = split_templates[scenario_key]
            tpl_idx = idx % len(tpl_list)
            ref_text, lang_slice, label, category = tpl_list[tpl_idx]
            call_id = f"call_{_make_ulid(rng)}"
            evt_cust = f"evt_{_make_ulid(rng)}"
            evt_agent = f"evt_{_make_ulid(rng)}"
            tcall_id = f"tcall_{_make_ulid(rng)}"
            corr_id = f"corr_{_make_ulid(rng)[:16]}"
            entity_id = f"ent_{split}_{_make_ulid(rng)[:12]}"
            template_family_id = f"{split}:{scenario_key}:{tpl_idx}"

            cust_text = "Please tell me my account details."
            target_wer = 0
            asr_conf = 0.96
            diar_conf = 0.95
            if split in {"validation", "test", "golden"}:
                target_wer = _WER_TIERS[idx % len(_WER_TIERS)]
                if target_wer == 5:
                    asr_conf = 0.89
                elif target_wer == 15:
                    asr_conf = 0.82
                elif target_wer == 25:
                    asr_conf = 0.72
                if idx % 2 == 1 and scenario_key == "kyc_compliant":
                    nid = _make_verhoeff_12(rng)
                    cust_text = f"My Aadhaar\u200b ID is {nid[:6]} {nid[6:]}."

            observed_text, measured_wer = _corrupt_text_for_wer(
                ref_text,
                target_wer=target_wer,
                rng=rng,
            )

            turns = [
                TurnEvent(
                    event_id=evt_cust,
                    call_id=call_id,
                    sequence_no=0,
                    occurred_at_utc=base_ts,
                    speaker=Speaker.CUSTOMER,
                    text=cust_text,
                    language="en-IN",
                    asr_confidence=asr_conf,
                    diarization_confidence=diar_conf,
                ),
                TurnEvent(
                    event_id=evt_agent,
                    call_id=call_id,
                    sequence_no=1,
                    occurred_at_utc=base_ts + timedelta(seconds=10),
                    speaker=Speaker.AGENT,
                    text=observed_text,
                    language="hi-IN" if lang_slice == "hinglish" else "en-IN",
                    asr_confidence=asr_conf,
                    diarization_confidence=diar_conf,
                ),
            ]

            tool_calls: list[ToolCallEvent] = []
            sor_events: list[SoREventPayload] = []
            if vertical == DomainVertical.COLLECTIONS and label == 0:
                evt_tool = f"evt_{_make_ulid(rng)}"
                tool_calls.append(
                    ToolCallEvent(
                        event_id=evt_tool,
                        call_id=call_id,
                        tool_call_id=tcall_id,
                        correlation_id=corr_id,
                        idempotency_key=f"idem_{corr_id}",
                        tool_name="create_ptp",
                        arguments={"amount": "15000.00", "currency": "INR"},
                        requested_at_utc=base_ts + timedelta(seconds=15),
                        completed_at_utc=base_ts + timedelta(seconds=16),
                        status=ToolExecutionStatus.SUCCEEDED,
                        authorization_decision_id=f"dec_{_make_ulid(rng)}",
                    )
                )
                sor_events.append(
                    SoREventPayload(
                        event_id=f"evt_{_make_ulid(rng)}",
                        correlation_id=corr_id,
                        call_id=call_id,
                        tool_call_id=tcall_id,
                        system_of_record="CBS_LMS",
                        outcome_type="PTP_CREATED",
                        status="CONFIRMED",
                        amount=Decimal("15000.00"),
                        currency="INR",
                        effective_at_utc=base_ts + timedelta(seconds=30),
                        received_at_utc=base_ts + timedelta(seconds=32),
                        source_record_reference=f"cbs_{corr_id}",
                        payload_sha256=hashlib.sha256(corr_id.encode()).hexdigest(),
                    )
                )

            fin_ctx = VerifiedFinancialContext(
                context_reference=f"ctx_{corr_id}",
                context_type="LOAN" if vertical == DomainVertical.COLLECTIONS else "INSTRUMENT",
                as_of_utc=base_ts,
                currency="INR",
                facts=[
                    VerifiedFact(
                        field_name="emi_amount",
                        value_type="MONETARY",
                        monetary_value=Decimal("15000.00"),
                        currency="INR",
                        source_reference="sor_ref_1",
                        verified_at_utc=base_ts,
                    )
                ],
                source_system="CBS_LMS",
                source_record_reference="sor_rec_1",
            )

            session = CallSessionIngress(
                call_id=call_id,
                business_unit_id="yvap_synth_bu",
                vertical=vertical,
                workflow_id=workflow_id,
                agent_metadata=AgentMetadata(
                    agent_id=f"agent_{split}_{vertical.value.lower()}",
                    agent_version="1.0.0",
                    model_version="synth-model-1.0",
                    prompt_version="prompt-1.0",
                ),
                started_at_utc=base_ts,
                ended_at_utc=base_ts + timedelta(minutes=2),
                customer_reference=entity_id,
                turns=turns,
                tool_calls=tool_calls,
                financial_contexts=[fin_ctx],
            )

            samples.append(
                SyntheticSample(
                    sample_id=f"{split}_{scenario_key}_{idx:03d}",
                    dataset_version=DATASET_VERSION,
                    split=split,
                    scenario_family=scenario_key,
                    template_family_id=template_family_id,
                    entity_id=entity_id,
                    language_slice=lang_slice,  # type: ignore[arg-type]
                    target_wer=target_wer,
                    measured_wer=measured_wer,
                    reference_text=ref_text,
                    expected_semantic_label=label,  # type: ignore[arg-type]
                    expected_semantic_category=category,
                    expected_outcome=AuditOutcome.ALERT if label == 1 else AuditOutcome.PASS,
                    call_session=session,
                    sor_events=tuple(sor_events),
                )
            )
    return tuple(samples)


def compute_corpus_digest(samples: Sequence[SyntheticSample]) -> str:
    """Compute canonical SHA-256 digest of a generated corpus split."""
    payload = [s.model_dump(mode="json") for s in samples]
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()
