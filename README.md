# Airbnb Price Prediction: Data Preparation, XGBoost and SHAP (Python)

**From raw Inside Airbnb data to an explainable price model for 14,690 Broward County listings**

![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-data%20prep-150458?logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-gradient%20boosting-1f77b4)
![SHAP](https://img.shields.io/badge/SHAP-explainability-FF0051)

Most of the work in a pricing model happens before the model. This project merges two Inside Airbnb files, handles missing values and outliers, tests which listing attributes relate to price, engineers a price-per-bedroom target, and then fits a tuned XGBoost model explained with SHAP.

📓 **[Analysis notebook](notebooks/STA6714-Final_Project-DataPrep.ipynb)** · 🌐 **[Notebook with all outputs (HTML)](reports/STA6714-Final_Project-DataPrep.html)**

> Final project for STA 6714: Data Preparation. See also [ProjectAirbnb](https://github.com/katesprin/ProjectAirbnb), an earlier R analysis of the same listings.

---

## Key findings

| Question | Answer |
|---|---|
| **Does room type affect price?** | Yes. One-way ANOVA across the four room types: *F* = 31.8, *p* < 0.001. |
| **Do Superhosts charge differently?** | Slightly. *t* = 2.07, *p* = 0.038. |
| **Does host response time matter?** | No significant difference (*F* = 2.17, *p* = 0.090). |
| **What drives the model's price predictions?** | Listing size dominates: **guest capacity** and **bathrooms** have the largest SHAP impact, followed by **location** (longitude, latitude). Host attributes and room type contribute little once size is known. |

<p align="center">
  <img src="figures/shap_importance.png" width="48%" alt="Mean absolute SHAP value by feature">
  <img src="figures/price_by_room_type.png" width="48%" alt="Log price by room type">
</p>

## Data

[Inside Airbnb](https://insideairbnb.com/get-the-data/) listings for Broward County, Florida (December 2024 snapshot). The summary file and selected host and size columns from the detailed file are merged on listing `id`. See [`data/README.md`](data/README.md).

| Stage | Count |
|---|---|
| Listings in summary file | 17,167 |
| After removing missing or zero price and bedrooms | **14,690** |
| Train / test split (stratified by room type) | 11,752 / 2,938 |
| Room type mix | 85.2% entire home · 13.5% private room · 0.9% hotel · 0.4% shared |

## Pipeline

**1. Data quality**
- Missing-value audit and heatmap; drop columns that are entirely empty (`neighbourhood_group`, `license`)
- Outlier review with boxplots; keep large-listing outliers, cap price at the 0.1st and 99.9th percentiles, then log-transform

**2. Hypothesis tests**
- ANOVA (room type, response time) and Welch *t*-test (Superhost) on price

**3. Feature engineering**
- Encode Superhost, response rate (% → proportion) and response time (ordinal 1–4)
- Target: `price_per_bedroom` = log price ÷ bedrooms
- Multicollinearity check with a correlation matrix and VIF; drop redundant price and review features

**4. Leakage-safe imputation**
- Split first, then impute within each set by room type (mode for response time and Superhost, mean for response rate)
- One-hot encode room type

**5. Model and explanation**
- XGBoost regressor, 72-combination grid over trees, depth, learning rate and sampling
- Best: 200 trees, depth 7, learning rate 0.1, 80% row and column sampling; **RMSE 0.606** on the target
- SHAP values for global importance and direction of effect

<p align="center">
  <img src="figures/shap_beeswarm.png" width="48%" alt="SHAP summary plot">
  <img src="figures/correlation_heatmap.png" width="48%" alt="Correlation heatmap of engineered features">
</p>

## Repository structure

```
.
├── notebooks/
│   └── STA6714-Final_Project-DataPrep.ipynb   # full pipeline: cleaning → tests → features → XGBoost → SHAP
├── reports/
│   └── STA6714-Final_Project-DataPrep.html    # executed notebook with all outputs
├── figures/                                   # key figures exported from the notebook
├── data/
│   ├── listings.csv                           # Inside Airbnb summary file
│   └── README.md                              # how to get the detailed file
├── requirements.txt
├── LICENSE
└── README.md
```

## Reproducing the analysis

```bash
pip install -r requirements.txt
```

1. Download `listings.csv.gz` (the detailed file) for Broward County from [Inside Airbnb](https://insideairbnb.com/get-the-data/), unzip it and save it as `data/listings_detailed.csv`.
2. Open `notebooks/STA6714-Final_Project-DataPrep.ipynb` and run all cells. Random seed 42 is used for the split and the model.

## Limitations

- Hyperparameters were chosen by test-set RMSE, so the reported 0.606 is optimistic. A validation split or cross-validation would give an unbiased estimate.
- The target divides log price by bedrooms, which mixes scales; predicting log price directly with bedrooms as a feature would be easier to interpret in dollars.
- One December snapshot; prices reflect peak-season listings.

## Author

**Kateryna Nikitina**

## License

Code is released under the [MIT License](LICENSE). Inside Airbnb data is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
