# Causal Health Postdoc Demo

This project is a compact portfolio piece for the Causal AI for Health. It demonstrates causal inference, uncertainty quantification, expert knowledge, multimodal biomedical covariates, selection bias, and distribution shift in a reproducible Gradio app.

The app simulates an observational biomedical cohort with clinical, biomarker, imaging, and text-derived risk signals. It estimates the causal effect of a treatment using inverse-propensity weighting, reports bootstrap uncertainty intervals, and flags when a target deployment cohort differs from the training cohort.

## Why it fits the position

- Causal discovery and inference: explicit treatment, outcome, confounding, and a DAG-inspired adjustment set.
- Bayesian/probabilistic mindset: bootstrap posterior-style uncertainty over the average treatment effect.
- Expert knowledge integration: confounder set is encoded in a small causal graph object rather than learned blindly.
- Multimodal biomedical data: tabular clinical features, biomarkers, imaging score, and text risk proxy.
- Robustness themes: selection bias and distribution shift diagnostics are surfaced in the interface.

## Quickstart

```bash
uv sync --extra dev
uv run causal-health-demo
```

Open the local Gradio URL printed by the command.

Run tests:

```bash
uv run pytest
```

## Project Layout

```text
app/gradio_app.py                  # Gradio interface
src/causal_health_postdoc/         # Simulation, estimators, diagnostics
tests/                             # Lightweight regression tests
```

## Notes

The synthetic setup is intentionally transparent. It is not medical advice and does not use real patient data. Its purpose is to communicate research taste and engineering fluency for a postdoc application.

---

The app is a Causal AI for Health demo aimed at the postdoc position’s themes.

  It does this:

  1. Simulates biomedical patient data
      - age, sex
      - biomarker score
      - imaging score
      - text-derived risk score
      - treatment assignment
      - binary health outcome
  2. Creates realistic causal problems
      - confounding: sicker patients are more or less likely to receive treatment
      - selection bias: observed patients may not represent the full population
      - distribution shift: deployment cohort differs from training cohort
  3. Estimates treatment effect
      - compares a naive treated-vs-control outcome difference
      - estimates an adjusted causal effect using inverse propensity weighting
      - shows how adjustment changes the conclusion
  4. Quantifies uncertainty
      - uses bootstrap resampling
      - reports a 95% uncertainty interval for the estimated treatment effect
  5. Shows diagnostics
      - covariate imbalance between treated and untreated groups
      - propensity score overlap
      - how much the target/deployment population differs from the observed cohort

  In short: it demonstrates that you understand causal inference under confounding, uncertainty, bias, and dataset shift in a
  biomedical setting, with a usable Gradio interface and a clean Python/Polars implementation.
