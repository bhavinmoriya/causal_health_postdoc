from __future__ import annotations

import polars as pl

from causal_health_postdoc.causal import (
    CausalGraph,
    bootstrap_ate,
    estimate_propensity,
    ipw_ate,
    naive_risk_difference,
)
from causal_health_postdoc.data import observed_sample, simulate_cohort
from causal_health_postdoc.diagnostics import (
    distribution_shift,
    overlap_summary,
    standardized_mean_differences,
)


def run_experiment(
    n: int = 2500,
    seed: int = 7,
    confounding_strength: float = 0.9,
    treatment_effect: float = -0.45,
    selection_bias: float = 0.55,
    target_shift: float = 0.6,
    n_bootstrap: int = 120,
) -> dict[str, object]:
    source = simulate_cohort(
        n=n,
        seed=seed,
        confounding_strength=confounding_strength,
        treatment_effect=treatment_effect,
        selection_bias=selection_bias,
    )
    observed = observed_sample(source)
    target = simulate_cohort(
        n=max(500, n // 2),
        seed=seed + 10_000,
        confounding_strength=confounding_strength,
        treatment_effect=treatment_effect,
        selection_bias=selection_bias,
        target_shift=target_shift,
    )

    propensity = estimate_propensity(observed)
    naive = naive_risk_difference(observed)
    adjusted = ipw_ate(observed, propensity)
    uncertainty = bootstrap_ate(observed, n_bootstrap=n_bootstrap, seed=seed + 99)
    smd = standardized_mean_differences(observed)
    shift = distribution_shift(observed, observed_sample(target))
    overlap = overlap_summary(propensity)
    graph = CausalGraph()

    summary = pl.DataFrame(
        {
            "metric": [
                "observed_patients",
                "treatment_rate",
                "outcome_rate",
                "naive_risk_difference",
                "ipw_ate",
                "bootstrap_mean",
                "bootstrap_95_lower",
                "bootstrap_95_upper",
            ],
            "value": [
                float(observed.height),
                observed["treated"].mean(),
                observed["outcome"].mean(),
                naive,
                adjusted,
                uncertainty["mean"],
                uncertainty["lower"],
                uncertainty["upper"],
            ],
        }
    )

    return {
        "source": source,
        "observed": observed.with_columns(pl.Series("propensity_estimated", propensity)),
        "summary": summary,
        "smd": smd,
        "shift": shift,
        "overlap": overlap,
        "uncertainty": uncertainty,
        "graph": graph,
        "adjustment": graph.adjustment_statement(),
    }
