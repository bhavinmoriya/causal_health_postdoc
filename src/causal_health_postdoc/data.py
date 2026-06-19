from __future__ import annotations

import numpy as np
import polars as pl


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def simulate_cohort(
    n: int,
    seed: int,
    confounding_strength: float,
    treatment_effect: float,
    selection_bias: float,
    target_shift: float = 0.0,
) -> pl.DataFrame:
    """Create a multimodal observational cohort with known treatment effect."""
    rng = np.random.default_rng(seed)

    age = rng.normal(58 + 4 * target_shift, 12, n).clip(18, 90)
    sex = rng.binomial(1, 0.48 + 0.04 * np.tanh(target_shift), n)
    biomarker = rng.normal(0.35 * target_shift, 1.0, n)
    imaging_score = rng.normal(0.25 * biomarker + 0.15 * target_shift, 1.0, n)
    text_risk = rng.normal(0.3 * biomarker + 0.2 * imaging_score, 1.0, n)
    latent_severity = rng.normal(0.02 * (age - 58) + biomarker + 0.7 * imaging_score, 1.0, n)

    propensity_logit = (
        -0.4
        + confounding_strength * latent_severity
        + 0.015 * (age - 58)
        + 0.25 * sex
        + 0.2 * text_risk
    )
    propensity = sigmoid(propensity_logit).clip(0.02, 0.98)
    treatment = rng.binomial(1, propensity, n)

    outcome_logit = (
        -1.1
        + treatment_effect * treatment
        + 1.2 * latent_severity
        + 0.018 * (age - 58)
        + 0.2 * sex
        + 0.3 * biomarker
        + 0.2 * text_risk
    )
    outcome_prob = sigmoid(outcome_logit)
    outcome = rng.binomial(1, outcome_prob, n)

    selection_prob = sigmoid(
        1.4 - selection_bias * outcome + 0.35 * treatment - 0.25 * latent_severity
    )
    selected = rng.binomial(1, selection_prob, n)

    return pl.DataFrame(
        {
            "age": age,
            "sex": sex,
            "biomarker": biomarker,
            "imaging_score": imaging_score,
            "text_risk": text_risk,
            "latent_severity": latent_severity,
            "propensity_true": propensity,
            "treated": treatment,
            "outcome": outcome,
            "selected": selected,
        }
    )


def observed_sample(cohort: pl.DataFrame) -> pl.DataFrame:
    return cohort.filter(pl.col("selected") == 1).drop("selected")
