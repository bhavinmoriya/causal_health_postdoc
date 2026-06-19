from causal_health_postdoc.analysis import run_experiment


def test_run_experiment_returns_expected_tables():
    result = run_experiment(n=700, n_bootstrap=10, seed=3)

    assert result["observed"].height > 100
    assert set(result["summary"].columns) == {"metric", "value"}
    assert result["smd"].height == 5
    assert result["shift"].height == 5
    assert "Back-door adjustment" in result["adjustment"]


def test_adjusted_estimate_is_finite():
    result = run_experiment(n=700, n_bootstrap=10, seed=9)
    value = result["summary"].filter(result["summary"]["metric"] == "ipw_ate")["value"][0]

    assert -1.0 < value < 1.0
