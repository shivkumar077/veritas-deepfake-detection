"""
Unit tests for the Mamdani fuzzy-rule-based risk scoring engine (`src/fuzzy/risk_engine.py`).
"""

from __future__ import annotations

import math

import pytest

from src.fuzzy.risk_engine import (
    evaluate_fuzzy_risk,
    fuzzify_consistency,
    fuzzify_mean_probability,
    variability_to_consistency,
)


def test_membership_functions_bounds() -> None:
    low_mu = fuzzify_mean_probability(0.1)
    assert low_mu["Low"] == 1.0
    assert low_mu["Medium"] == 0.0
    assert low_mu["High"] == 0.0

    mid_mu = fuzzify_mean_probability(0.5)
    assert mid_mu["Medium"] == 1.0

    high_mu = fuzzify_mean_probability(0.9)
    assert high_mu["High"] == 1.0
    assert high_mu["Low"] == 0.0

    c_high = fuzzify_consistency(0.95)
    assert c_high["High"] == 1.0
    c_low = fuzzify_consistency(0.1)
    assert c_low["Low"] == 1.0


def test_variability_to_consistency_mapping() -> None:
    assert variability_to_consistency(0.0) == 1.0
    assert variability_to_consistency(0.5) == 0.0
    assert variability_to_consistency(0.25) == 0.5


def test_consistent_low_probabilities_produce_low_risk() -> None:
    res = evaluate_fuzzy_risk([0.10, 0.12, 0.11, 0.09, 0.13])
    assert 0.0 <= res.risk_score < 35.0
    assert res.risk_category == "LOW"
    assert res.consistency_score > 0.9
    assert any(r.rule_id == "R1" for r in res.active_rules)


def test_consistent_high_probabilities_produce_high_risk() -> None:
    res = evaluate_fuzzy_risk([0.88, 0.91, 0.90, 0.87, 0.92])
    assert 65.0 <= res.risk_score <= 100.0
    assert res.risk_category == "HIGH"
    assert res.consistency_score > 0.9
    assert any(r.rule_id == "R7" for r in res.active_rules)


def test_intermediate_probabilities_produce_moderate_risk() -> None:
    res = evaluate_fuzzy_risk([0.48, 0.52, 0.50, 0.49, 0.51])
    assert 35.0 <= res.risk_score < 65.0
    assert res.risk_category == "MODERATE"


def test_strong_frame_disagreement_reduces_confidence() -> None:
    # Both have high mean (~0.50-0.80), but extreme disagreement [0.0, 1.0, 0.0, 1.0]
    # gives std=0.5 -> consistency=0.0, which triggers moderate/uncertain risk rather than extreme.
    disagree = evaluate_fuzzy_risk([0.05, 0.95, 0.05, 0.95])
    assert disagree.consistency_score < 0.2
    assert disagree.risk_category == "MODERATE"
    assert 35.0 <= disagree.risk_score <= 65.0

    # High mean with high disagreement vs high mean with zero disagreement:
    # high disagreement must yield a lower risk score than consistent high fake predictions.
    high_consistent = evaluate_fuzzy_risk([0.80, 0.80, 0.80, 0.80, 0.80])
    high_disagree = evaluate_fuzzy_risk([0.20, 0.95, 0.95, 0.95, 0.95])
    assert high_disagree.risk_score < high_consistent.risk_score


def test_single_frame_and_identical_probabilities_edge_cases() -> None:
    single = evaluate_fuzzy_risk([0.85])
    assert single.frame_count == 1
    assert single.std_fake_probability == 0.0
    assert single.consistency_score == 1.0
    assert single.risk_category == "HIGH"

    identical = evaluate_fuzzy_risk([0.2, 0.2, 0.2, 0.2, 0.2])
    assert identical.std_fake_probability == 0.0
    assert identical.consistency_score == 1.0
    assert identical.risk_category == "LOW"


@pytest.mark.parametrize(
    "bad_input",
    [
        [],
        None,
        [-0.01, 0.5],
        [0.5, 1.01],
        [float("nan"), 0.5],
        [float("inf"), 0.5],
        [float("-inf"), 0.5],
    ],
)
def test_invalid_inputs_raise_value_error(bad_input) -> None:
    with pytest.raises(ValueError):
        evaluate_fuzzy_risk(bad_input)
