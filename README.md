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
