from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


CONFOUNDERS = ["age", "sex", "biomarker", "imaging_score", "text_risk"]


@dataclass(frozen=True)
class CausalGraph:
    treatment: str = "treated"
    outcome: str = "outcome"
    confounders: tuple[str, ...] = tuple(CONFOUNDERS)
    latent_warning: str = "latent_severity is hidden in real data; multimodal proxies reduce but do not remove risk."

    def adjustment_statement(self) -> str:
        covariates = ", ".join(self.confounders)
        return f"Back-door adjustment set from expert DAG: {covariates}."


def _feature_matrix(df: pl.DataFrame, columns: list[str]) -> np.ndarray:
    return df.select(columns).to_numpy()


def estimate_propensity(df: pl.DataFrame, confounders: list[str] | None = None) -> np.ndarray:
    confounders = confounders or CONFOUNDERS
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, class_weight="balanced", random_state=0),
    )
    x = _feature_matrix(df, confounders)
    treatment = df["treated"].to_numpy()
    model.fit(x, treatment)
    return model.predict_proba(x)[:, 1].clip(0.03, 0.97)


def ipw_ate(df: pl.DataFrame, propensity: np.ndarray | None = None) -> float:
    treatment = df["treated"].to_numpy()
    outcome = df["outcome"].to_numpy()
    ps = propensity if propensity is not None else estimate_propensity(df)
    treated_mean = np.mean(treatment * outcome / ps)
    control_mean = np.mean((1 - treatment) * outcome / (1 - ps))
    return float(treated_mean - control_mean)


def naive_risk_difference(df: pl.DataFrame) -> float:
    grouped = df.group_by("treated").agg(pl.col("outcome").mean().alias("risk"))
    risks = dict(zip(grouped["treated"].to_list(), grouped["risk"].to_list(), strict=False))
    return float(risks.get(1, np.nan) - risks.get(0, np.nan))


def bootstrap_ate(df: pl.DataFrame, n_bootstrap: int, seed: int) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    estimates: list[float] = []
    n = df.height

    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, n)
        sample = df[idx]
        if sample["treated"].n_unique() < 2 or sample["outcome"].n_unique() < 2:
            continue
        estimates.append(ipw_ate(sample))

    values = np.asarray(estimates)
    if values.size == 0:
        return {"mean": float("nan"), "lower": float("nan"), "upper": float("nan"), "sd": float("nan")}

    return {
        "mean": float(values.mean()),
        "lower": float(np.quantile(values, 0.025)),
        "upper": float(np.quantile(values, 0.975)),
        "sd": float(values.std(ddof=1)) if values.size > 1 else 0.0,
    }
