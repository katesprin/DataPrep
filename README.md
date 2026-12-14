# Airbnb Pricing in Broward County: Data Preparation and XGBoost (Python)

**Cleaning, feature engineering, hypothesis tests and an explained XGBoost model for 17,167 Fort Lauderdale-area Airbnb listings**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-data%20prep-150458?logo=pandas&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-gradient%20boosting-1f77b4)
![SHAP](https://img.shields.io/badge/SHAP-explainability-FF0D57)

This is the Python follow-up to [ProjectAirbnb](https://github.com/katesprin/ProjectAirbnb), which modelled raw nightly price in R. Here the summary listings are joined with host and property details (guests, bedrooms, bathrooms, superhost status, response time), price outliers are capped and log-transformed, missing values are imputed without leaking information from the test set, and a tuned XGBoost model is explained with SHAP.

📓 **[Notebook](notebooks/STA6714-Final_Project-DataPrep.ipynb)** · 🌐 **[Notebook with all outputs (HTML)](reports/STA6714-Final_Project-DataPrep.html)**

> Final project for STA 6714: Data Preparation.

---

## Key findings

| Question | Answer |
|---|---|
| **Does price differ by room type?** | Yes (one-way ANOVA on log price, F = 31.8, *p* < 0.001). Entire homes are the most expensive. |
| **Do superhosts charge different prices?** | Slightly (*t*-test on log price, *p* = 0.04). |
| **Does host response time matter?** | No significant difference across response-time groups (ANOVA, *p* = 0.09). |
| **What drives the model's predictions?** | Listing size (guests accommodated, bathrooms) and location (longitude, latitude) dominate. Host behaviour and room type add little once size and location are known. |

<p align="center">
  <img src="figures/log_price_distribution.png" width="48%" alt="Distribution of log-transformed price">
  <img src="figures/shap_importance.png" width="48%" alt="Mean absolute SHAP value by feature">
</p>

## Data

[Inside Airbnb](https://insideairbnb.com/get-the-data/) for Broward County, Florida (snapshot of 25 December 2024):

| File | Contents | In this repo |
|---|---|---|
| `listings.csv` (summary) | 17,167 listings × 18 columns | ✅ [`data/listings.csv`](data/listings.csv) |
| `listings.csv.gz` (detailed) | 17,167 listings × 75 columns | ❌ download from Inside Airbnb |

Six columns from the detailed file are joined on `id`: `host_response_time`, `host_response_rate`, `host_is_superhost`, `accommodates`, `bathrooms`, `bedrooms`. After dropping listings with no price or no bedrooms, **14,690** listings remain.

## Methods

**Cleaning and exploration**
- Missing-value audit (table and heatmap); fully empty columns (`neighbourhood_group`, `license`) removed
- Outlier review with boxplots; price capped at the 0.1st and 99.9th percentiles, then log-transformed
- Hypothesis tests: ANOVA (room type, response time) and *t*-test (superhost)

**Feature engineering**
- Response rate parsed from text to a proportion, response time encoded ordinally, room type one-hot encoded
- Multicollinearity checked with a correlation heatmap and variance inflation factors; redundant review and price columns dropped

**Modelling**
- 80/20 train/test split stratified by room type (85% of listings are entire homes)
- Imputation of response time (mode), response rate and bathrooms (mean) by room type, done after splitting
- XGBoost regressor with a 72-combination grid over depth, learning rate, number of trees and subsampling
- SHAP values for global importance and direction of effects

<p align="center">
  <img src="figures/shap_summary.png" width="60%" alt="SHAP summary plot">
</p>

## Repository structure

```
.
├── notebooks/
│   └── STA6714-Final_Project-DataPrep.ipynb   # cleaning, EDA, tests, feature engineering, XGBoost, SHAP
├── reports/
│   └── STA6714-Final_Project-DataPrep.html    # executed notebook with all outputs
├── figures/                                   # key figures exported from the notebook
├── data/
│   └── listings.csv                           # Inside Airbnb summary file, Broward County, Dec 2024
├── requirements.txt
└── README.md
```

## Reproducing the analysis

```bash
pip install -r requirements.txt
```

1. Download the detailed `listings.csv.gz` for Broward County from [Inside Airbnb](https://insideairbnb.com/get-the-data/) and unzip it.
2. Update the two file paths in the *Import Data* cell to point at the summary and detailed files.
3. Run all cells. Random seed 42 is used for the split and the model.

## Limitations

- A single Christmas-Day snapshot, so prices reflect peak season.
- Listings with no price or no bedroom count are dropped, which removes about 14% of the data.
- Location enters the model only as raw latitude and longitude; distance to the beach or neighbourhood-level features would likely help.

## Author

**Kate Nikitina**

## License

Inside Airbnb data is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
