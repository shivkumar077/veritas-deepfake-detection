"""
Explainable Mamdani Fuzzy-Rule-Based Risk Scoring Engine for VERITAS.

This module is completely independent of Streamlit and TensorFlow.
It converts two video-level signals from frame-level MobileNetV2 predictions:
  1. Mean FAKE probability in [0, 1]
  2. Prediction variability (std dev across sampled frames, max 0.5 for [0, 1])
     transformed into prediction consistency:
         consistency = clip(1.0 - (std_fake_prob / 0.5), 0.0, 1.0)

Into:
  - Fuzzy Risk Score in [0, 100] (via Mamdani min-max inference + centroid defuzzification)
  - Risk Category: LOW (<35), MODERATE (35..65), or HIGH (>=65)
  - Dominant rule activations and human-readable explanation

IMPORTANT:
The fuzzy risk score is an experimental interpretability indicator combining
mean model score and inter-frame agreement. It is NOT a calibrated probability
or a scientifically validated forensic certainty measure.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

MAX_PROB_STD: float = 0.5  # Maximum possible standard deviation for values in [0, 1]


@dataclass(frozen=True)
class FuzzyRuleActivation:
    """One evaluated Mamdani fuzzy rule and its firing strength."""

    rule_id: str
    description: str
    antecedent_prob: str
    antecedent_consistency: str
    consequent_risk: str
    strength: float


@dataclass(frozen=True)
class FuzzyRiskResult:
    """Structured output of the Mamdani fuzzy risk scoring engine."""

    risk_score: float
    risk_category: str
    mean_fake_probability: float
    std_fake_probability: float
    consistency_score: float
    frame_count: int
    prob_memberships: dict[str, float]
    consistency_memberships: dict[str, float]
    active_rules: list[FuzzyRuleActivation]
    explanation: str


def _trapmf(x: np.ndarray | float, a: float, b: float, c: float, d: float) -> np.ndarray | float:
    """Trapezoidal membership function."""
    x_arr = np.asarray(x, dtype=np.float64)
    left = np.where(b > a, (x_arr - a) / max(b - a, 1e-12), np.where(x_arr >= a, 1.0, 0.0))
    right = np.where(d > c, (d - x_arr) / max(d - c, 1e-12), np.where(x_arr <= d, 1.0, 0.0))
    y = np.maximum(0.0, np.minimum(np.minimum(left, 1.0), right))
    return float(y) if np.ndim(x) == 0 else y


def _trimf(x: np.ndarray | float, a: float, b: float, c: float) -> np.ndarray | float:
    """Triangular membership function."""
    return _trapmf(x, a, b, b, c)


def fuzzify_mean_probability(mean_prob: float) -> dict[str, float]:
    """Compute membership degrees for Mean FAKE Probability in [0, 1]."""
    return {
        "Low": round(float(_trapmf(mean_prob, 0.0, 0.0, 0.25, 0.45)), 6),
        "Medium": round(float(_trimf(mean_prob, 0.30, 0.50, 0.70)), 6),
        "High": round(float(_trapmf(mean_prob, 0.55, 0.75, 1.0, 1.0)), 6),
    }


def fuzzify_consistency(consistency: float) -> dict[str, float]:
    """Compute membership degrees for Prediction Consistency in [0, 1]."""
    return {
        "Low": round(float(_trapmf(consistency, 0.0, 0.0, 0.25, 0.45)), 6),
        "Medium": round(float(_trimf(consistency, 0.30, 0.55, 0.75)), 6),
        "High": round(float(_trapmf(consistency, 0.60, 0.80, 1.0, 1.0)), 6),
    }


def _output_membership_curves(universe: np.ndarray) -> dict[str, np.ndarray]:
    """Output fuzzy sets over Risk Score universe [0, 100]."""
    return {
        "Low": np.asarray(_trapmf(universe, 0.0, 0.0, 20.0, 40.0), dtype=np.float64),
        "Moderate": np.asarray(_trimf(universe, 30.0, 50.0, 70.0), dtype=np.float64),
        "High": np.asarray(_trapmf(universe, 60.0, 80.0, 100.0, 100.0), dtype=np.float64),
    }


# Complete, transparent 3x3 Mamdani rule table:
# (rule_id, prob_term, consistency_term, risk_term, plain_english_reason)
FUZZY_RULE_BASE: tuple[tuple[str, str, str, str, str], ...] = (
    ("R1", "Low", "High", "Low", "Consistent low FAKE scores across frames -> LOW risk."),
    ("R2", "Low", "Medium", "Low", "Low mean FAKE score with moderate consistency -> LOW risk."),
    ("R3", "Low", "Low", "Moderate", "Low mean FAKE score, but high frame disagreement reduces confidence -> MODERATE risk."),
    ("R4", "Medium", "High", "Moderate", "Consistent borderline FAKE scores -> MODERATE risk."),
    ("R5", "Medium", "Medium", "Moderate", "Borderline FAKE scores with moderate variance -> MODERATE risk."),
    ("R6", "Medium", "Low", "Moderate", "Uncertain borderline scores with strong frame disagreement -> MODERATE risk."),
    ("R7", "High", "High", "High", "Consistent high FAKE scores across frames -> HIGH risk."),
    ("R8", "High", "Medium", "High", "High mean FAKE score with moderate consistency -> HIGH risk."),
    ("R9", "High", "Low", "Moderate", "High mean FAKE score, but strong frame disagreement tempers confidence -> MODERATE risk."),
)


def validate_frame_probabilities(frame_probabilities: list[float] | np.ndarray) -> np.ndarray:
    """Validate frame probabilities list/array and return clean 1D float64 array."""
    if frame_probabilities is None:
        raise ValueError("Frame probabilities cannot be None.")

    arr = np.asarray(frame_probabilities, dtype=np.float64).ravel()
    if arr.size == 0:
        raise ValueError("Cannot compute fuzzy risk score from an empty probability list.")

    if not np.all(np.isfinite(arr)):
        raise ValueError("Frame probabilities contain NaN or infinite values.")

    if np.any((arr < 0.0) | (arr > 1.0)):
        raise ValueError("All frame probabilities must be within [0.0, 1.0].")

    return arr


def variability_to_consistency(std_prob: float) -> float:
    """
    Transform prediction standard deviation in [0, 0.5] into consistency in [0, 1].
    Lower variability -> higher consistency.
    """
    if not math.isfinite(std_prob) or std_prob < 0.0:
        raise ValueError(f"Standard deviation must be finite and >= 0, got {std_prob}.")
    return float(np.clip(1.0 - (std_prob / MAX_PROB_STD), 0.0, 1.0))


def _categorize_risk(score: float) -> str:
    if score < 35.0:
        return "LOW"
    if score < 65.0:
        return "MODERATE"
    return "HIGH"


def evaluate_fuzzy_risk_from_stats(
    mean_fake_prob: float,
    std_fake_prob: float,
    frame_count: int = 1,
) -> FuzzyRiskResult:
    """
    Run Mamdani fuzzy inference directly from validated `mean` and `std` values.
    """
    if not math.isfinite(mean_fake_prob) or not (0.0 <= mean_fake_prob <= 1.0):
        raise ValueError(f"mean_fake_prob must be in [0, 1], got {mean_fake_prob}.")
    if not math.isfinite(std_fake_prob) or std_fake_prob < 0.0:
        raise ValueError(f"std_fake_prob must be finite and >= 0, got {std_fake_prob}.")

    consistency = variability_to_consistency(std_fake_prob)
    prob_mu = fuzzify_mean_probability(mean_fake_prob)
    cons_mu = fuzzify_consistency(consistency)

    universe = np.linspace(0.0, 100.0, 201, dtype=np.float64)
    out_curves = _output_membership_curves(universe)
    aggregated = np.zeros_like(universe)

    activations: list[FuzzyRuleActivation] = []
    for rule_id, p_term, c_term, r_term, desc in FUZZY_RULE_BASE:
        strength = min(prob_mu[p_term], cons_mu[c_term])
        if strength > 0.0:
            clipped = np.minimum(strength, out_curves[r_term])
            aggregated = np.maximum(aggregated, clipped)
            activations.append(
                FuzzyRuleActivation(
                    rule_id=rule_id,
                    description=desc,
                    antecedent_prob=p_term,
                    antecedent_consistency=c_term,
                    consequent_risk=r_term,
                    strength=round(float(strength), 4),
                )
            )

    activations.sort(key=lambda r: r.strength, reverse=True)

    area = float(np.sum(aggregated))
    if area <= 1e-12:
        risk_score = 50.0
    else:
        risk_score = float(np.sum(universe * aggregated) / area)
    risk_score = round(float(np.clip(risk_score, 0.0, 100.0)), 2)
    category = _categorize_risk(risk_score)

    if frame_count == 1:
        consistency_note = "Only 1 frame was sampled, so inter-frame variability is 0.000 (consistency = 1.00)."
    elif std_fake_prob == 0.0:
        consistency_note = "All sampled frames produced identical scores (consistency = 1.00)."
    else:
        consistency_note = (
            f"Frame score variability (std = {std_fake_prob:.3f}) gives a "
            f"consistency score of {consistency:.2f} / 1.00."
        )

    dominant = activations[0].description if activations else "No strong rule fired; defaulted to moderate midpoint."
    explanation = (
        f"Fuzzy Risk {category} ({risk_score:.1f}/100) from mean FAKE score "
        f"{mean_fake_prob * 100:.1f}% and {consistency_note} "
        f"Dominant rule: {dominant}"
    )

    return FuzzyRiskResult(
        risk_score=risk_score,
        risk_category=category,
        mean_fake_probability=round(float(mean_fake_prob), 6),
        std_fake_probability=round(float(std_fake_prob), 6),
        consistency_score=round(float(consistency), 4),
        frame_count=int(frame_count),
        prob_memberships=prob_mu,
        consistency_memberships=cons_mu,
        active_rules=activations,
        explanation=explanation,
    )


def evaluate_fuzzy_risk(frame_probabilities: list[float] | np.ndarray) -> FuzzyRiskResult:
    """
    Validate per-frame FAKE probabilities and run Mamdani fuzzy risk scoring.
    """
    arr = validate_frame_probabilities(frame_probabilities)
    mean_prob = float(np.mean(arr))
    std_prob = float(np.std(arr)) if arr.size > 1 else 0.0
    return evaluate_fuzzy_risk_from_stats(
        mean_fake_prob=mean_prob,
        std_fake_prob=std_prob,
        frame_count=int(arr.size),
    )
