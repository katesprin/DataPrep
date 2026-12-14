# Airbnb Pricing in Broward County: Data Preparation and XGBoost (Python)

**Cleaning, feature engineering, leak-free preprocessing and an explained XGBoost model for 16,387 priced Airbnb listings around Fort Lauderdale**

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-data%20prep-150458?logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-CV%20%26%20tuning-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-gradient%20boosting-1f77b4)
![SHAP](https://img.shields.io/badge/SHAP-explainability-FF0D57)

What sets the nightly price of an Airbnb in South Florida, and how well can it be predicted? This project joins Inside Airbnb's summary and detailed listings files, engineers features (bathrooms parsed from text, shared-bath and monthly-rental flags), splits the data **before** any capping or imputation so nothing leaks from the test set, tunes XGBoost with cross-validation, and explains the model with SHAP.

📓 **[Notebook](notebooks/STA6714-Final_Project-DataPrep.ipynb)** · 🌐 **[Notebook with all outputs (HTML)](reports/STA6714-Final_Project-DataPrep.html)**

> Final project for STA 6714: Data Preparation. A companion R analysis of an earlier snapshot (December 2024) is in [ProjectAirbnb](https://github.com/katesprin/ProjectAirbnb).

---

## Key findings

| Question | Answer |
|---|---|
| **How well can price be predicted?** | Tuned XGBoost explains **80%** of the variance in log price on a held-out test set, with a **median error of 16%**. That compares with 61% and 24% for linear regression, and 42% for predicting the median. |
| **What drives price?** | **Size** (guests accommodated, bedrooms, bathrooms) and **location** (longitude: listings closer to the beach cost more). Minimum stay and recent booking activity come next; host features add little. |
| **Does room type matter?** | Yes: entire homes and hotel rooms are priced far above private and shared rooms (ANOVA and Kruskal–Wallis, *p* < 0.001). |
| **Do superhosts charge more?** | Somewhat: median **$252 vs $214** a night (Welch *t*-test on log price, *p* < 0.001), but superhost status adds little once size and location are in the model. |

<p align="center">
  <img src="figures/shap_importance.png" width="48%" alt="Mean absolute SHAP value by feature">
  <img src="figures/predicted_vs_actual.png" width="48%" alt="Predicted vs actual price on the test set">
</p>

## Data

[Inside Airbnb](https://insideairbnb.com/get-the-data/) for Broward County, Florida, scraped 23–26 September 2026. Both files are included in [`data/`](data/).

| File | Contents |
|---|---|
| `listings.csv` (summary) | 17,630 listings × 19 columns |
| `listings_detailed.csv.gz` | 17,630 listings × 90 columns |

| | |
|---|---|
| Listings with a price | 16,387 |
| Median nightly price | $229 |
| Room type mix | 84.2% entire home · 14.0% private room · 1.3% hotel · 0.5% shared |

Several host fields in the detailed file (response time and rate, acceptance rate, instant booking) and the numeric `bathrooms` column are empty in this release. The bathroom count is recovered from the `bathrooms_text` field instead.

## Methods

**Exploration and cleaning**
- Missing-value audit; listings with no price (the target) removed, empty columns dropped
- Outlier review: price is extremely skewed (up to $100k a night), so the model predicts `log(1 + price)` with prices capped at the 0.5th and 99.5th percentiles
- Hypothesis tests: ANOVA and Kruskal–Wallis (room type), Welch *t*-test (superhost), Spearman correlation (review score)

**Feature engineering**
- Bathrooms parsed from text ("1.5 baths", "1 shared bath"), plus a shared-bath flag
- Flags for monthly rentals (minimum stay of 30+ nights) and listings with no reviews yet
- Room type one-hot encoded; multicollinearity checked with variance inflation factors (all below 6)

**Leak-free preprocessing**
- 80/20 train/test split stratified by room type, done first
- Price caps and imputation values (medians) learned on the training set only, then applied to the test set

**Modelling**
- Baselines: training-set median and linear regression
- XGBoost tuned by 5-fold cross-validated grid search **on the training set only** (24 combinations of depth, learning rate, trees and minimum child weight)
- The test set is scored once, at the end
- SHAP values for feature importance and direction of effects

## Results

Test set (3,278 listings):

| Model | RMSE (log price) | R² (log price) | MAE | Median abs. % error |
|---|---|---|---|---|
| Baseline (train median) | 0.663 | 0.00 | $151 | 42% |
| Linear regression | 0.413 | 0.61 | $100 | 24% |
| **XGBoost (tuned)** | **0.299** | **0.80** | **$70** | **16%** |

Cross-validated RMSE on the training set was 0.321, close to the test RMSE, so the model is not overfit. Dollar errors are measured against capped prices.

<p align="center">
  <img src="figures/shap_summary.png" width="55%" alt="SHAP summary plot">
</p>
<p align="center">
  <img src="figures/price_by_group.png" width="96%" alt="Price by room type and superhost status">
</p>

## Repository structure

```
.
├── notebooks/
│   └── STA6714-Final_Project-DataPrep.ipynb   # cleaning, EDA, tests, feature engineering, XGBoost, SHAP
├── reports/
│   └── STA6714-Final_Project-DataPrep.html    # executed notebook with all outputs
├── figures/                                   # figures exported from the notebook
├── data/
│   ├── listings.csv                           # summary file, Sept 2026
│   └── listings_detailed.csv.gz               # detailed file, Sept 2026
├── requirements.txt
└── README.md
```

## Reproducing the analysis

```bash
pip install -r requirements.txt
cd notebooks
jupyter nbconvert --to notebook --execute STA6714-Final_Project-DataPrep.ipynb
```

The grid search takes a few minutes on a laptop. Random seed 42 is used for the split, cross-validation folds and the model.

## Limitations

- One snapshot (September 2026); Airbnb prices vary by season.
- Listed price is not the price paid: discounts, cleaning fees and taxes are not included.
- Several host-behaviour fields are empty in this release and could not be used.
- Location enters only as latitude and longitude; distance to the beach or to attractions would likely improve the model.

## Author

**Kate Nikitina**

## License

Inside Airbnb data is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
