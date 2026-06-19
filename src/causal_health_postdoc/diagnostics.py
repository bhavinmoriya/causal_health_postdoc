from __future__ import annotations

import numpy as np
import polars as pl

from causal_health_postdoc.causal import CONFOUNDERS


def standardized_mean_differences(df: pl.DataFrame) -> pl.DataFrame:
    rows = []
    treated = df.filter(pl.col("treated") == 1)
    control = df.filter(pl.col("treated") == 0)

    for col in CONFOUNDERS:
        mt = treated[col].mean()
        mc = control[col].mean()
        vt = treated[col].var() or 0.0
        vc = control[col].var() or 0.0
        pooled = np.sqrt((vt + vc) / 2)
        smd = 0.0 if pooled == 0 else (mt - mc) / pooled
        rows.append({"feature": col, "smd": float(smd), "abs_smd": float(abs(smd))})

    return pl.DataFrame(rows).sort("abs_smd", descending=True)


def distribution_shift(train: pl.DataFrame, target: pl.DataFrame) -> pl.DataFrame:
    rows = []
    for col in CONFOUNDERS:
        train_mean = train[col].mean()
        target_mean = target[col].mean()
        train_sd = train[col].std() or 1.0
        rows.append(
            {
                "feature": col,
                "train_mean": float(train_mean),
                "target_mean": float(target_mean),
                "standardized_shift": float((target_mean - train_mean) / train_sd),
            }
        )
    return pl.DataFrame(rows).with_columns(
        pl.col("standardized_shift").abs().alias("abs_shift")
    ).sort("abs_shift", descending=True)


def overlap_summary(propensity: np.ndarray) -> dict[str, float]:
    return {
        "min": float(np.min(propensity)),
        "p05": float(np.quantile(propensity, 0.05)),
        "median": float(np.median(propensity)),
        "p95": float(np.quantile(propensity, 0.95)),
        "max": float(np.max(propensity)),
    }
