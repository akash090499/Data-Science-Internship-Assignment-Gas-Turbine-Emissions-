# Data-Science-Gas Turbine CO & NOx Emission Soft Sensor
Gas turbines (GT) are a major source of emissions and energy consumption in the oil and gas industry so using data science,  machine learning and AI to estimate emission rates such as NOx and CO in real time and develop a Machine learning soft sensor.
A machine learning soft sensor that estimates **CO** and **NOx** emissions from gas turbine process and ambient parameters. Designed as a backup estimation tool when physical gas analyzers are faulty or undergoing maintenance.

## Project Objectives
- Explore time-series sensor data, detect operational anomalies, and analyze variable correlations.
- Build and validate separate regression models for CO and NOx using a **chronological 70/15/15 split** (no random shuffling).
- Interpret key emission drivers using **Permutation Importance** (including grouped permutation for correlated variables) and **SHAP**.
- Provide an **interactive What-If tool** with threshold alerts and training-range warnings for operators.

## Dataset
- **Inputs (9 features):** `AT`, `AP`, `AH`, `AFDP`, `GTEP`, `TIT`, `TAT`, `CDP`, `TEY`
- **Targets (2 outputs):** `CO`, `NOX` (mg/m³)
- **Records:** `[e.g., 36,733]` hourly records spanning `[Start Date]` to `[End Date]`
- **Source:** `[Add dataset source link or mention name]`

## Methodology
1. **Data Cleaning & Exploratory Data Analysis:** Verified timestamps, checked duplicate/missing values, inspected IQR outliers (retaining real plant transients), and analyzed correlation heatmaps and time-series trends.
2. **Time-Based Splitting & Modelling:** First 70% training, next 15% validation, final 15% testing to prevent autocorrelation data leakage.
3. **Modeling:** Compared a baseline **Linear Regression** model against **Random Forest Regressor** inside Scikit-learn `Pipeline` objects with median imputation.
4. **Interpretability:** Evaluated feature contributions with `permutation_importance`, grouped permutation (for correlated parameters like `TIT`, `TAT`, and `TEY`), and `shap.TreeExplainer`.
5. **What-If Tool:** Built an `ipywidgets` interface with configurable emission limits (defaults: `CO = 10 mg/m³`, `NOX = 80 mg/m³`) and out-of-range input warnings.

## Model Performance (Test Set)

| Target | Selected Model | MAE (mg/m³) | RMSE (mg/m³) | R² |
|---|---|---|---|---|
| **CO** | Random Forest | `[0.7021444534626767]` | `[1.243198987217682]` | `[0.6125198481978034]` |
| **NOx** | Random Forest | `[9.799685450090744]` | `[11.49962303445335]` | `[-0.8835824081221177]` |

## Key Engineering Insights
- **Physical Sense:** Higher `TIT` (turbine inlet temperature) favors thermal NOx formation, while low-load/low-temperature conditions increase incomplete combustion and CO emissions.

## Tech Stack
- **Language:** Python 3
- **Data & Plotting:** `pandas`, `numpy`, `matplotlib`, `seaborn`
- **Machine Learning:** `scikit-learn`, `joblib`
- **Explainability & UI:** `shap`, `ipywidgets`

## How to Run
1. Clone this repository:
   ```bash
   git clone [https://github.com/your-username/your-repo-name.git](https://github.com/your-username/your-repo-name.git)
   cd your-repo-name
