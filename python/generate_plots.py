"""
generate_plots.py
-----------------
Generates publication-quality static visualization figures for agricultural
yield forecasting using Random Forest regression.
"""

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import PartialDependenceDisplay

# Works both inside the installed ``agrirf`` package and as a plain script
# run from the repository (``python python/<script>.py``).
try:
    from .agri_rf_data import resolve_data_path, resolve_output_dir
    from .agri_rf_forecast import evaluate_forecast, load_and_preprocess, rolling_forecast
except ImportError:  # no parent package -> running as a standalone script
    from agri_rf_data import resolve_data_path, resolve_output_dir
    from agri_rf_forecast import evaluate_forecast, load_and_preprocess, rolling_forecast


def create_plots(data_path=None, output_dir=None):
    """Write the four 300 DPI PNG figures and return the output folder.

    ``data_path`` defaults to the sample dataset; ``output_dir`` defaults to the
    repo's ``plots/`` folder (or ``./plots`` when installed with pip).
    """
    plots_dir = resolve_output_dir(output_dir)

    # Load data and add the same lag / moving-average features as the pipeline
    df = load_and_preprocess(resolve_data_path(data_path))

    features = [
        "yield_lag1", "yield_lag2", "rainfall_mm", "temp_max_c",
        "temp_mean_c", "heat_stress_days", "solar_rad_mj",
        "ndvi_peak", "soil_moisture_pct", "rainfall_ma2", "temp_ma2"
    ]
    target = "yield_kg_ha"

    X = df[features].astype(float)
    y = df[target].astype(float)

    # Train Random Forest Regressor
    rf = RandomForestRegressor(n_estimators=200, max_depth=6, random_state=42)
    rf.fit(X, y)

    # Forecasts of each season from the seasons before it. The fit of the forest to
    # the years it was trained on looks far better and means nothing for the next year.
    ahead = rolling_forecast(df)
    m = evaluate_forecast(ahead["actual"], ahead["forecast"])
    simple = evaluate_forecast(ahead["actual"], ahead["last_year"])
    inside = ahead["actual"].between(ahead["lower"], ahead["upper"]).mean()

    # Plot 1: Forecast Trajectory & Prediction Interval
    plt.figure(figsize=(10, 5), dpi=300)
    plt.plot(df["year"], y, marker="o", color="#065f46", linewidth=2.2, label="Observed yield", zorder=3)
    plt.plot(ahead["year"], ahead["forecast"], marker="s", color="#0284c7", linewidth=2, linestyle="--",
             label="Forecast from earlier seasons", zorder=4)
    plt.fill_between(ahead["year"], ahead["lower"], ahead["upper"], color="#38bdf8", alpha=0.25,
                     label="80% prediction interval")

    plt.title("Crop Yield, One Season Ahead: Observed vs. Random Forest with Trend", fontsize=12, fontweight="bold", pad=12)
    plt.xlabel("Cropping Season (Year)", fontsize=10, fontweight="bold")
    plt.ylabel("Crop Yield (kg/ha)", fontsize=10, fontweight="bold")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(frameon=True, facecolor="white", edgecolor="#cbd5e1", loc="upper left")

    # Metrics annotation box
    metrics_text = (
        f"{len(ahead)} forecasts:\nRMSE: {m['RMSE']:.0f} kg/ha\nMAPE: {m['MAPE (%)']:.1f}%\n"
        f"R²: {m['R2']:.2f}\nin interval: {inside:.0%}\n\nlast year's yield:\nRMSE: {simple['RMSE']:.0f} kg/ha"
    )
    plt.annotate(metrics_text, xy=(0.80, 0.06), xycoords="axes fraction",
                 bbox=dict(boxstyle="round,pad=0.6", facecolor="#f8fafc", edgecolor="#94a3b8"),
                 fontsize=9, family="monospace")

    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "forecast_trajectory.png"))
    plt.close()

    # Plot 2: Relative Feature Importance
    importances = pd.Series(rf.feature_importances_, index=features).sort_values(ascending=True)

    plt.figure(figsize=(9, 5), dpi=300)
    colors = plt.cm.viridis(np.linspace(0.2, 0.85, len(importances)))
    bars = plt.barh(importances.index, importances.values, color=colors, edgecolor="#0f172a", height=0.65)
    plt.title("Relative Variable Importance in Agricultural Yield Prediction", fontsize=12, fontweight="bold", pad=12)
    plt.xlabel("Mean Decrease in Impurity (Gini Importance)", fontsize=10, fontweight="bold")
    plt.grid(axis="x", linestyle=":", alpha=0.6)

    for bar in bars:
        val = bar.get_width()
        plt.text(val + 0.005, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", fontsize=8, color="#0f172a")

    plt.xlim(0, max(importances.values) * 1.15)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "feature_importance.png"))
    plt.close()

    # Plot 3: Partial Dependence Plots for Critical Weather Variables
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), dpi=300)
    PartialDependenceDisplay.from_estimator(
        rf, X, features=["rainfall_mm", "heat_stress_days"],
        ax=axes, line_kw={"color": "#047857", "linewidth": 2.5}
    )
    axes[0].set_title("Partial Dependence: Seasonal Rainfall", fontsize=10, fontweight="bold")
    axes[0].set_xlabel("Seasonal Rainfall (mm)", fontsize=9)
    axes[0].set_ylabel("Partial Dependence (Yield kg/ha)", fontsize=9)
    axes[0].grid(True, linestyle=":", alpha=0.6)

    axes[1].set_title("Partial Dependence: Heat Stress Days (>35°C)", fontsize=10, fontweight="bold")
    axes[1].set_xlabel("Heat Stress Days at Anthesis", fontsize=9)
    axes[1].set_ylabel("Partial Dependence (Yield kg/ha)", fontsize=9)
    axes[1].grid(True, linestyle=":", alpha=0.6)

    plt.suptitle("Non-linear Agricultural Weather Responses Captured by Random Forest", fontsize=11, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "partial_dependence.png"), bbox_inches="tight")
    plt.close()

    # Plot 4: Residuals Diagnostic
    residuals = ahead["actual"] - ahead["forecast"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2), dpi=300)

    ax1.scatter(ahead["forecast"], residuals, color="#0284c7", edgecolor="#0f172a", s=40, alpha=0.85)
    ax1.axhline(0, color="#dc2626", linestyle="--", linewidth=1.5)
    ax1.set_title("Forecast Error vs. Forecast", fontsize=10, fontweight="bold")
    ax1.set_xlabel("Forecast Yield (kg/ha)", fontsize=9)
    ax1.set_ylabel("Observed - Forecast (kg/ha)", fontsize=9)
    ax1.grid(True, linestyle=":", alpha=0.6)

    ax2.hist(residuals, bins=10, color="#10b981", edgecolor="#064e3b", alpha=0.85)
    ax2.axvline(0, color="#dc2626", linestyle="--", linewidth=1.5)
    ax2.set_title("Distribution of Forecast Errors", fontsize=10, fontweight="bold")
    ax2.set_xlabel("Prediction Error (kg/ha)", fontsize=9)
    ax2.set_ylabel("Frequency", fontsize=9)
    ax2.grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "residuals_diagnostic.png"))
    plt.close()

    print(f"Successfully generated 4 static plots in: {plots_dir}")
    return plots_dir


if __name__ == "__main__":
    create_plots()
