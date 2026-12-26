# 🌾 Random Forest for Agricultural Time-Series Forecasting

[![Python 3.8+](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![R 4.0+](https://img.shields.io/badge/R-%3E%3D4.0-276DC3.svg)](https://www.r-project.org/)
[![Plotly Interactive](https://img.shields.io/badge/Plotly-Interactive%20Dashboard-3F4F75.svg)](plots/interactive_dashboard.html)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE.md)
[![GitHub Package](https://img.shields.io/badge/ghcr.io-agri--rf--forecasting-2496ED.svg?logo=docker&logoColor=white)](https://github.com/lunganlungpg/agri-rf-forecasting/pkgs/container/agri-rf-forecasting)
[![Algorithm Visualiser](https://img.shields.io/badge/Algorithm%20Visualiser-live-0b7a55.svg)](https://lunganlungpg.github.io/agri-rf-forecasting/)

A research-grade repository implementing **Random Forest (RF)** regression for agricultural yield and time-series forecasting. Includes end-to-end pipelines in both **Python and R**, publication-ready visualizations, interactive **Plotly** HTML dashboards, and an interactive tutorial notebook.

---

## 📈 Visual Highlights & Model Diagnostics

### 1. Yield Forecast One Season Ahead
Each season is predicted by a forest that has seen only the seasons before it. Rainfall, temperature and NDVI are those of the season itself, so this is an estimate shortly before harvest.

![Forecast Trajectory](plots/forecast_trajectory.png)

| 21 forecasts, 2004 to 2024 | RMSE (kg/ha) | MAPE | R² |
| :-- | --: | --: | --: |
| Random forest on the deviation from the trend | 84 | 2.3 % | 0.86 |
| Random forest on the yield itself | 149 | 4.8 % | 0.56 |
| Yield of last season | 206 | 5.5 % | 0.17 |

A forest cannot predict above the highest yield it has seen, so with rising yields it is always too low. Taking out a straight line first solves most of this. The 80 % interval held 67 % of the yields, so it is too narrow for so short a record. The fit to the training years would show an R² of 0.99, which says nothing about the next season.

### 2. Relative Variable Importance (Mean Decrease in Impurity)
![Variable Importance](plots/feature_importance.png)

### 3. Non-linear Crop-Weather Response (Partial Dependence Plots)
![Partial Dependence](plots/partial_dependence.png)

### 4. Forecast Errors
![Residual Diagnostics](plots/residuals_diagnostic.png)

---

## 🧮 Random Forest Algorithm Visualiser

### [▶ Open the visualiser](https://lunganlungpg.github.io/agri-rf-forecasting/)

Watch the forest being built on the repository's yield series, step by step, in your browser:

- **Grow one tree**: a CART regression tree on a bootstrap sample, one split at a time (largest SSE reduction first), shown as a partition of the feature plane and as a tree diagram, with in-bag vs out-of-bag error.
- **Build the forest**: trees are added one by one; the out-of-bag fit, the test-period forecast with a 10–90% band across trees, OOB and test RMSE against the number of trees, and impurity-based feature importance all update live.
- **Reactive controls**: feature set (same lag and moving-average features as the Python pipeline), number of trees, `max_depth`, `max_features`, `min_samples_leaf`, and the train/test split year.

It also shows a key limitation: a random forest cannot forecast above the highest yield in its training data. Tree splits match scikit-learn's `DecisionTreeRegressor`. Source: [`docs/index.html`](docs/index.html) (single self-contained file; open it locally or via GitHub Pages).

---

## 🌐 Interactive Dashboards (Plotly HTML)

Explore the models interactively in any web browser:

1. **[Interactive Multi-Panel Dashboard](plots/interactive_dashboard.html)**:
   - Dynamic yield trajectory with hover tooltips and zoom capabilities.
   - Interactive variable importance ranking.
   - Residual error inspection per cropping season.
   - Interactive agro-climatic correlation matrix heatmap.
2. **[Interactive 3D Response Surface](plots/interactive_3d_surface.html)**:
   - Rotatable 3D surface mapping predicted crop yield against seasonal rainfall and heat stress days (>35°C).

---

## 📁 Repository Structure

```text
├── data/
│   └── sample_yield_weather.csv      # 35-year dataset (yield, rainfall, temps, heat stress, NDVI, moisture)
├── notebooks/
│   └── agri_rf_walkthrough.ipynb     # Step-by-step interactive tutorial notebook
├── plots/
│   ├── forecast_trajectory.png       # Publication-ready forecast vs actual plot
│   ├── feature_importance.png        # Ranked feature importance chart
│   ├── partial_dependence.png        # Non-linear weather response curves
│   ├── residuals_diagnostic.png      # Residuals vs fitted and error distribution
│   ├── interactive_dashboard.html    # Standalone interactive Plotly dashboard
│   └── interactive_3d_surface.html   # Rotatable 3D response surface
├── docs/
│   └── index.html                    # Interactive algorithm visualiser (GitHub Pages)
├── python/
│   ├── __init__.py                   # Public API of the `agrirf` Python package
│   ├── cli.py                        # `agri-rf` command-line tool
│   ├── agri_rf_data.py               # Locates sample data / output folders
│   ├── agri_rf_forecast.py           # Core forecasting pipeline with TimeSeriesSplit
│   ├── generate_plots.py             # Script to regenerate static 300 DPI figures
│   └── generate_interactive_plots.py # Script to rebuild interactive Plotly HTMLs
├── R/
│   └── agri_rf_forecast.R            # R package `agrirf` (also runnable as a script)
├── man/                              # R help pages (generated by roxygen2)
├── DESCRIPTION, NAMESPACE            # R package metadata
├── pyproject.toml                    # Python package `agrirf` (source in python/)
├── Dockerfile                        # Container image published to ghcr.io
├── .github/workflows/                # Builds & publishes the packages
├── requirements.txt                  # Python dependencies (scikit-learn, plotly, matplotlib, etc.)
└── README.md
```

---

## 📦 Install as a Package

The code is published three ways, so you can use it without cloning the repo.

| Language | Install | Use |
| :-- | :-- | :-- |
| **Python** (≥3.8) | `pip install "git+https://github.com/lunganlungpg/agri-rf-forecasting.git"` | `import agrirf` or `agri-rf --help` |
| **R** (≥4.0) | `remotes::install_github("lunganlungpg/agri-rf-forecasting")` | `library(agrirf)` |
| **Docker** (Python + R) | `docker pull ghcr.io/lunganlungpg/agri-rf-forecasting:latest` | `docker run --rm ghcr.io/lunganlungpg/agri-rf-forecasting` |

### Python API

```python
import agrirf

df = agrirf.load_sample_data()                   # 35-season sample dataset
result = agrirf.run_pipeline()                   # or run_pipeline("my_farm.csv")
result["importances"]                            # pandas Series, ranked
agrirf.create_plots(output_dir="figures")        # 300 DPI PNGs
agrirf.build_interactive_dashboard(output_dir="figures")  # Plotly HTML
```

Command line equivalents: `agri-rf forecast [--data FILE]`, `agri-rf plots --out DIR`, `agri-rf interactive --out DIR`.

### R API

```r
library(agrirf)
df    <- rf_load_sample_data()          # sample dataset (local copy or GitHub)
model <- rf_fit_forecast(df, ntree = 200, mtry = 3)
rf_run_pipeline()                       # prints model summary + %IncMSE ranking
```

### Docker image (GitHub Packages)

```bash
# Python pipeline (default command)
docker run --rm ghcr.io/lunganlungpg/agri-rf-forecasting
# R pipeline
docker run --rm ghcr.io/lunganlungpg/agri-rf-forecasting Rscript -e 'agrirf::rf_run_pipeline()'
# Write figures to ./out on your machine
docker run --rm -v "$PWD/out:/opt/agri-rf/plots" ghcr.io/lunganlungpg/agri-rf-forecasting agri-rf plots
```

The image is rebuilt and pushed by [`.github/workflows/publish-packages.yml`](.github/workflows/publish-packages.yml) on every push to `main` (tag `latest`) and on `vX.Y.Z` tags.

> When installed with pip or `install_github`, the sample CSV is read from `./data/` if it exists, otherwise downloaded from this repository. Pass your own file to use your data.

---

## 🚀 Quickstart

### 1. Python Environment Setup
```bash
git clone https://github.com/lunganlungpg/agri-rf-forecasting.git
cd agri-rf-forecasting
pip install -r requirements.txt
```

### 2. Run the Core Forecasting Pipeline
```bash
python python/agri_rf_forecast.py
```

### 3. Generate All Plots & Dashboards
```bash
# Generate static 300 DPI PNG figures
python python/generate_plots.py

# Generate interactive HTML dashboards
python python/generate_interactive_plots.py
```

### 4. Run the R Pipeline
```bash
Rscript R/agri_rf_forecast.R
```

---

## 📊 Dataset Fields (`sample_yield_weather.csv`)
- `year`: Cropping season (1990–2024).
- `yield_kg_ha`: Final harvested crop yield ($kg/ha$).
- `rainfall_mm`: Total seasonal precipitation ($mm$).
- `temp_max_c`: Average daily maximum temperature during grain-filling ($^\circ C$).
- `temp_mean_c`: Mean seasonal temperature ($^\circ C$).
- `heat_stress_days`: Frequency of extreme heat days ($>35^\circ C$) during anthesis.
- `solar_rad_mj`: Average solar irradiance ($MJ/m^2/day$).
- `ndvi_peak`: Peak Normalized Difference Vegetation Index.
- `soil_moisture_pct`: Average topsoil volumetric moisture percentage.

---

## 📄 License
Released under the [MIT License](LICENSE.md).
