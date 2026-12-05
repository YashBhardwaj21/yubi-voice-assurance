"""Leakage gate and naturalness tests per docs/TEST_EVALUATION.md §4.3."""

from __future__ import annotations

import re

from src.adapters.outbound.synthetic_generator import (
    CANONICAL_SPLITS,
    DEFAULT_SEED,
    check_split_leakage,
    generate_synthetic_split,
)

_FORBIDDEN_SPLIT_TAG_RE = re.compile(
    r"\b(?:TRN-\d+|VAL-\d+|CAL-\d+|TST-\d+|GLD-\d+|Tier P\d+|Q1 log|W3 audit)\b"
)


def test_dataset_leakage_whole_split_and_slices() -> None:
    splits = {
        split_name: generate_synthetic_split(
            split=split_name,
            count_per_scenario=24,
            seed=DEFAULT_SEED,
        )
        for split_name in CANONICAL_SPLITS
    }
    report = check_split_leakage(splits, expected_min_unique=24)

    assert report.exact_utterance_overlap == 0.0
    assert report.shared_entity_ids == 0
    assert report.shared_template_family_ids == 0
    assert report.within_split_duplicate_count == 0
    assert report.min_unique_references_per_scenario == 24
    assert report.max_word_5gram_jaccard < 0.05
    assert report.max_pairwise_char_5gram_jaccard < 0.25
    assert report.max_corpus_char_5gram_jaccard < 0.15
    assert report.passed is True


def test_dataset_contains_zero_artificial_split_tags() -> None:
    for split_name in CANONICAL_SPLITS:
        samples = generate_synthetic_split(
            split=split_name,
            count_per_scenario=24,
            seed=DEFAULT_SEED,
        )
        for sample in samples:
            assert not _FORBIDDEN_SPLIT_TAG_RE.search(sample.reference_text), (
                f"Artificial split tag found in {sample.sample_id}: {sample.reference_text}"
            )
            for turn in sample.call_session.turns:
                if turn.text:
                    assert not _FORBIDDEN_SPLIT_TAG_RE.search(turn.text), (
                        f"Artificial split tag found in turn {turn.event_id}: {turn.text}"
                    )


def test_dataset_leakage_negative_injected_copy_records_sample_ids_without_pii() -> None:
    splits = {
        split_name: generate_synthetic_split(
            split=split_name,
            count_per_scenario=4,
            seed=DEFAULT_SEED,
        )
        for split_name in CANONICAL_SPLITS
    }
    copied = splits["train"][0].model_copy(
        update={
            "sample_id": "validation_injected_copy_000",
            "split": "validation",
        }
    )
    tampered = dict(splits)
    tampered["validation"] = (*splits["validation"][:-1], copied)

    report = check_split_leakage(tampered)
    assert report.passed is False
    assert report.exact_utterance_overlap > 0.0
    assert any(
        b.split_pair == "train<->validation"
        and b.metric == "exact_utterance_overlap"
        and "validation_injected_copy_000" in b.sample_ids
        for b in report.breaches
    )
