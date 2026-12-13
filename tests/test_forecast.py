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
