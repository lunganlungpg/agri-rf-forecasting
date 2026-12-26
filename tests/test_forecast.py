"""Tests for the Random Forest forecaster.

The rule they guard: a forecast may only use the past. If a feature ever
peeks at the year it predicts, the model looks brilliant and is useless.
"""

import numpy as np
import pandas as pd
import pytest

from agrirf.agri_rf_data import resolve_data_path
from agrirf.agri_rf_forecast import (
    FEATURE_COLS,
    evaluate_forecast,
    load_and_preprocess,
    rolling_forecast,
    run_pipeline,
)


@pytest.fixture(scope="module")
def raw():
    return pd.read_csv(resolve_data_path()).sort_values("year").reset_index(drop=True)


@pytest.fixture(scope="module")
def features():
    return load_and_preprocess(resolve_data_path())


def test_lags_come_from_earlier_years(raw, features):
    by_year = raw.set_index("year")["yield_kg_ha"]
    for _, row in features.iterrows():
        assert row["yield_lag1"] == by_year[row["year"] - 1]
        assert row["yield_lag2"] == by_year[row["year"] - 2]


def test_feature_frame_is_complete(features):
    assert not features[FEATURE_COLS].isna().any().any()
    assert features["year"].is_monotonic_increasing


def test_metrics_on_a_perfect_forecast():
    y = pd.Series([1000.0, 2000.0, 3000.0])
    m = evaluate_forecast(y, y.to_numpy())
    assert m["RMSE"] == 0 and m["MAPE (%)"] == 0 and m["R2"] == 1


def test_pipeline_runs_and_reports(capsys):
    res = run_pipeline()
    assert len(res["fold_metrics"]) == 5
    assert np.isclose(res["importances"].sum(), 1.0)
    assert list(res["importances"].index.sort_values()) == sorted(FEATURE_COLS)
    assert "Fold 5" in capsys.readouterr().out


def test_forecasts_do_not_change_when_the_future_changes(features):
    """Every forecast must be the same if all later seasons are different."""
    full = rolling_forecast(features)
    changed = features.copy()
    changed.loc[changed["year"] > 2010, "yield_kg_ha"] *= 3
    other = rolling_forecast(changed)
    until = full["year"] <= 2010
    assert np.allclose(full.loc[until, ["forecast", "lower", "upper"]],
                       other.loc[until, ["forecast", "lower", "upper"]])


def test_forecast_beats_last_year_and_the_forest_without_trend(features):
    rmse = lambda r, column: evaluate_forecast(r["actual"], r[column])["RMSE"]
    ahead, level = rolling_forecast(features), rolling_forecast(features, trend=False)
    assert rmse(ahead, "forecast") < 0.7 * rmse(level, "forecast")
    assert rmse(ahead, "forecast") < 0.5 * rmse(ahead, "last_year")
    assert (ahead["lower"] < ahead["upper"]).all()
    with pytest.raises(ValueError, match="seasons"):
        rolling_forecast(features.head(10))


def test_lags_with_a_missing_year_and_other_gaps(raw, tmp_path):
    raw = raw.assign(note=np.nan)  # a column the model does not need
    raw[raw["year"] != 2005].to_csv(tmp_path / "gap.csv", index=False)
    df = load_and_preprocess(tmp_path / "gap.csv").set_index("year")
    assert set(df.index) == set(range(1992, 2025)) - {2005, 2006, 2007}
    by_year = raw.set_index("year")["yield_kg_ha"]
    assert df.loc[2008, "yield_lag1"] == by_year[2007]
    pd.concat([raw, raw.tail(1)]).to_csv(tmp_path / "twice.csv", index=False)
    with pytest.raises(ValueError, match="twice"):
        load_and_preprocess(tmp_path / "twice.csv")
