# Corporate Credit Rating Prediction

A machine learning pipeline that predicts corporate credit ratings (AAA → CCC/CC/C/D)
from company financial ratios and macro-economic conditions, with built-in
macro stress testing to model how ratings shift under different economic scenarios.

## What it does

The notebook covers the full workflow end-to-end:

1. **Data loading & merging** — reads the corporate ratings dataset, auto-detects the
   date column, and joins firm-level financials with year-based macro indicators.

2. **Feature engineering** (`credit_rating_merged.csv → credit_features.csv`)
   - Ordinal encoding of the rating target (AAA=0 … D=9) to preserve rank order
   - Outlier handling via winsorization (1st–99th percentile)
   - Imputation of missing macro values for 2005 & 2009
   - 25 core financial ratios (liquidity, profitability, leverage, efficiency, cash flow)
   - Derived signals: an Altman Z-score proxy, liquidity stress, margin compression,
     cash conversion, debt-service and capital-efficiency proxies
   - Macro features: HY/IG credit spreads, VIX, unemployment, oil price, spread differential
   - Firm × macro interaction terms (e.g. leverage × HY spread, ROA × VIX)
   - Sector dummy variables and RobustScaler normalization

3. **Model training & evaluation** (`credit_features.csv → credit_model_results.xlsx`)
   - Logistic Regression baseline vs. a tuned **XGBoost** classifier with
     inverse-frequency class weighting for imbalance
   - Metrics tailored to ordinal ratings: exact accuracy, **adjacent (±1 notch) accuracy**,
     mean notch error, weighted F1, plus 5-fold stratified cross-validation
   - Confusion matrix heatmaps and **SHAP** explainability to surface the top rating drivers

4. **Macro stress testing** — freezes company financials and shifts the macro
   environment across scenarios (calm, moderate stress, 2008-like, COVID-like) to
   quantify downgrades, upgrades, and BBB→junk "fallen angel" risk.

5. **Interactive dashboard** — a Streamlit app for exploring stress-test scenarios visually.

## Tech stack

`pandas` · `numpy` · `scikit-learn` · `xgboost` · `shap` · `matplotlib` · `seaborn` · `streamlit`

## Outputs

- `credit_features.csv` — model-ready feature matrix
- `credit_model_results.xlsx` — metrics, predictions, SHAP importances, CV scores, stress-test results
- `confusion_matrix.png`, `shap_importance.png`
