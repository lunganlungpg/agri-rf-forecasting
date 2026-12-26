"""
agri_rf_forecast.py
-------------------
Practical demonstration of Random Forest Regressor for agricultural yield forecasting
using lagged time-series features and climatic variables.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

try:  # imported as part of the installed ``agrirf`` package
    from .agri_rf_data import resolve_data_path
except ImportError:  # run directly as ``python python/agri_rf_forecast.py``
    from agri_rf_data import resolve_data_path

#: Predictors used by the forecasting model (lags + weather + crop vigour).
FEATURE_COLS = [
    "yield_lag1",
    "yield_lag2",
    "rainfall_mm",
    "temp_mean_c",
    "solar_rad_mj",
    "ndvi_peak",
    "soil_moisture_pct",
    "rainfall_ma2",
    "temp_ma2",
]
TARGET_COL = "yield_kg_ha"


def load_and_preprocess(filepath: str) -> pd.DataFrame:
    """Load agricultural time series and engineer lagged/rolling features.

    ``filepath`` may be a local path or a URL (anything ``pandas.read_csv`` accepts).
    The CSV needs ``year``, ``yield_kg_ha``, ``rainfall_mm`` and ``temp_mean_c``
    plus the predictor columns listed in :data:`FEATURE_COLS`.
    """
    df = pd.read_csv(filepath)
    if df["year"].duplicated().any():
        raise ValueError(
            "Some years occur twice. The lags need one row per year; "
            "run each site or variety on its own, or average them first."
        )
    # One row for every year: with a gap in the record, the row above is not last year
    years = range(int(df["year"].min()), int(df["year"].max()) + 1)
    df = df.set_index("year").reindex(years).rename_axis("year").reset_index()

    # 1. Autoregressive lags (Yield from previous years)
    df["yield_lag1"] = df["yield_kg_ha"].shift(1)
    df["yield_lag2"] = df["yield_kg_ha"].shift(2)

    # 2. Moving average of climatic variables (2-year moving window)
    df["rainfall_ma2"] = df["rainfall_mm"].rolling(window=2).mean()
    df["temp_ma2"] = df["temp_mean_c"].rolling(window=2).mean()

    # Drop the rows without lags or predictors. Gaps in other columns do not matter.
    needed = [c for c in FEATURE_COLS + [TARGET_COL] if c in df]
    return df.dropna(subset=needed).reset_index(drop=True)


def rolling_forecast(
    df: pd.DataFrame, feature_cols=None, first_train: int = 12, coverage: float = 0.8,
    trend: bool = True,
) -> pd.DataFrame:
    """Predict every season with a forest that has seen only the seasons before it.

    A forest reproduces its own training data almost perfectly, so the fit to known
    years says nothing about the next one. Here each year is predicted by a model
    trained on the earlier years, starting after ``first_train`` of them.

    A forest also cannot predict above the highest yield it has seen, so with rising
    yields every forecast is too low. With ``trend=True`` a straight line is fitted to
    the earlier years and the forest predicts the deviation from it.

    Returns one row per predicted year: ``actual``, ``forecast``, ``lower`` and
    ``upper`` (from the out-of-bag errors of the training years, for the given
    ``coverage``), and ``last_year``, the yield of the season before, as the simplest
    rival. Weather and NDVI are those of the predicted season itself, so this is an
    estimate shortly before harvest.
    """
    feature_cols = list(feature_cols or FEATURE_COLS)
    if len(df) <= first_train:
        raise ValueError(f"Need more than {first_train} seasons with lags, got {len(df)}")
    tail = 100 * (1 - coverage) / 2
    rows = []
    for i in range(first_train, len(df)):
        past, now = df.iloc[:i], df.iloc[[i]]
        line = np.polyfit(past["year"], past[TARGET_COL], 1) if trend else [0.0]
        deviation = past[TARGET_COL].to_numpy() - np.polyval(line, past["year"])
        rf = RandomForestRegressor(
            n_estimators=200, max_depth=6, oob_score=True, random_state=42
        ).fit(past[feature_cols], deviation)
        forecast = np.polyval(line, now["year"].iloc[0]) + rf.predict(now[feature_cols])[0]
        errors = deviation - rf.oob_prediction_
        low, high = np.percentile(errors, [tail, 100 - tail])
        rows.append({
            "year": int(now["year"].iloc[0]),
            "actual": now[TARGET_COL].iloc[0],
            "forecast": forecast,
            "lower": forecast + low,
            "upper": forecast + high,
            "last_year": now["yield_lag1"].iloc[0],
        })
    return pd.DataFrame(rows)


def evaluate_forecast(y_true, y_pred) -> dict:
    """Calculate standard statistical metrics used in crop forecasting."""
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    r2 = r2_score(y_true, y_pred)
    return {"RMSE": rmse, "MAE": mae, "MAPE (%)": mape, "R2": r2}


def run_pipeline(data_path: str | None = None) -> dict:
    """Cross-validate a Random Forest forecaster and print the results.

    Parameters
    ----------
    data_path:
        CSV to use. Defaults to the bundled sample dataset (see
        ``agri_rf_data.resolve_data_path``).

    Returns
    -------
    dict
        ``{"fold_metrics": [...], "model": RandomForestRegressor,
        "importances": pandas.Series, "rolling": DataFrame}`` so the results can be
        reused in code. ``rolling`` is the output of :func:`rolling_forecast`.
    """
    df = load_and_preprocess(resolve_data_path(data_path))

    # Define predictor features and target variable
    feature_cols = FEATURE_COLS
    target_col = TARGET_COL

    X = df[feature_cols]
    y = df[target_col]

    # TimeSeriesSplit cross-validation to prevent future-data leakage
    tscv = TimeSeriesSplit(n_splits=5)
    fold = 1
    fold_metrics = []

    print("=" * 65)
    print("Random Forest Agricultural Forecasting - Time Series Evaluation")
    print("=" * 65)

    for train_idx, test_idx in tscv.split(X):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        rf = RandomForestRegressor(
            n_estimators=100,
            max_depth=5,
            min_samples_split=2,
            random_state=42,
        )
        rf.fit(X_train, y_train)
        preds = rf.predict(X_test)

        m = evaluate_forecast(y_test, preds)
        fold_metrics.append(m)
        print(f"Fold {fold} | Test Years: {df.loc[test_idx, 'year'].values} | RMSE: {m['RMSE']:.2f} kg/ha | MAPE: {m['MAPE (%)']:.2f}%")
        fold += 1

    # One season ahead, each time with all earlier seasons
    ahead = rolling_forecast(df)
    print("\n" + "=" * 65)
    print(f"One season ahead, {len(ahead)} forecasts:")
    print("=" * 65)
    for label, column in (("Random Forest + trend", "forecast"), ("Yield of last season", "last_year")):
        m = evaluate_forecast(ahead["actual"], ahead[column])
        print(f"  - {label:<22}: RMSE {m['RMSE']:.0f} kg/ha, MAPE {m['MAPE (%)']:.1f}%, R2 {m['R2']:.2f}")

    # Fit final model on all data for feature importance
    final_rf = RandomForestRegressor(n_estimators=150, max_depth=5, random_state=42)
    final_rf.fit(X, y)

    importances = pd.Series(final_rf.feature_importances_, index=feature_cols).sort_values(ascending=False)

    print("\n" + "=" * 65)
    print("Relative Feature Importance (Mean Decrease in Impurity):")
    print("=" * 65)
    for feat, imp in importances.items():
        print(f"  - {feat:<20}: {imp:.4f}")

    return {
        "fold_metrics": fold_metrics,
        "model": final_rf,
        "importances": importances,
        "rolling": ahead,
    }


if __name__ == "__main__":
    run_pipeline()
