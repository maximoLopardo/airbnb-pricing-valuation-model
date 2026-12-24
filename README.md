# Barcelona Airbnb Pricing & Valuation Model (FCE-UBA)

![Python](https://img.shields.io/badge/Python-3.10%2B-1B365D?style=flat-square&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML%20Pipeline-2C5282?style=flat-square&logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Gradient%20Boosting-3B6EA5?style=flat-square)
![Econometrics](https://img.shields.io/badge/Models-OLS%20%7C%20LASSO%20%7C%20RF%20%7C%20XGB-0F766E?style=flat-square)
![Metric](https://img.shields.io/badge/Target-log(Price%20%E2%82%AC)-1B365D?style=flat-square)

An end-to-end econometric and machine learning regression pipeline built to estimate nightly rental prices (€) and identify structural pricing drivers across **19,410 Barcelona Airbnb listings**. Developed as the final regression project for *Introduction to Data Science* (University of Buenos Aires — FCE).

> **Project Scope:** Full lifecycle from raw scrape ingestion and domain-driven outlier filtering to leak-free scikit-learn pipelines comparing traditional econometric models (**OLS**, **LASSO**) against non-linear tree ensembles (**Random Forest**, **XGBoost**), complemented by NLP/amenities feature engineering, Partial Dependence Plots (PDPs), and segmented error diagnostics.

---

## 1. Business Problem

Setting optimal nightly rates in short-term rental markets requires balancing property capacity, neighborhood premiums, host reputation, and local stay regulations. Using Inside Airbnb's Barcelona dataset, this project builds a pricing valuation engine capable of:

- **Benchmarking fair nightly rates** for hosts and property managers based on structural and geographic attributes.
- **Quantifying marginal price drivers** (semi-elasticities) via log-linear econometrics alongside non-linear tree interactions.
- **Auditing model reliability across price tiers** (Budget, Mid-Range, Luxury) and room typologies to identify where automated pricing works best and where manual review is needed.

**Target Variable:** $\ln(\text{price})$ in EUR per night (reducing raw target skewness from `16.45` to `0.32`), evaluated in both log-scale and back-transformed EUR (**RMSE** and **MAE**).

---

## 2. Dataset & Data Cleaning Pipeline

| Stage | Records | Key Details |
| :--- | :---: | :--- |
| **Raw Inside Airbnb Scrape** *(Sep 14, 2025)* | 19,410 × 79 cols | 43 numeric, 36 categorical/text variables |
| **Valid Price Filter** | 15,276 | Removed 4,134 inactive listings with null price (21.3%); raw range €9–€10,000 |
| **Outlier & Domain Filtering** | **14,982** | Removed 294 extreme listings (1.9%): `price > P99 (€1,133)`, `minimum_nights > P99 (60)`, `bedrooms > 10` |
| **Train / Test Split** *(80% / 20%, seed=13)* | 11,985 / 2,997 | 19 base features (17 numeric/binary + 2 categorical → 90 features post-OHE) |

**Impact of Outlier Treatment:** Removing the top 1.9% extreme records cut price standard deviation by **62.4%** (€364.0 → €136.8) and uncovered true underlying linear relationships—correlation with `price` jumped from `0.36` to **`0.62`** for `accommodates`, and from `-0.15` to **`-0.41`** for `minimum_nights`.

**Leakage Prevention:** All preprocessing (`SimpleImputer` with median/mode, `OneHotEncoder`, and `StandardScaler` for LASSO) is encapsulated inside scikit-learn `Pipeline` / `ColumnTransformer` objects fit strictly on training folds.

---

## 3. Modeling Strategy & Test Set Results

We benchmarked linear econometric baselines against tuned tree-based models (`RandomizedSearchCV`, 60 fits per tree family) and tested a bonus feature set adding 20 engineered features from `amenities` (count + 7 binary flags) and listing text (`name` & `description` length + 10 positioning keywords like *luxury*, *sea view*, *terrace*, *cozy*).

| Model | Key Configuration | Test RMSE (log) | Test MAE (log) | Test RMSE (€) | Test MAE (€) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **OLS (Log-Linear)** | Leak-free `Pipeline` (19 base features / 90 post-OHE) | 0.4383 | 0.3361 | €89.2 | €50.9 |
| **LASSO (`LassoCV`)** | 5-Fold CV ($\alpha = 0.000496$); pruned 37/90 features (all redundant neighborhoods) | 0.4404 | 0.3379 | €89.3 | €51.1 |
| **Random Forest** | Tuned: `n_estimators=300`, `max_depth=None`, `max_features=0.3` *(3-Fold CV: €82.6 RMSE)* | 0.3313 | 0.2362 | €71.8 | €37.4 |
| **XGBoost** *(Selected)* | Tuned: `n_estimators=300`, `lr=0.1`, `max_depth=7`, `subsample=0.7` *(3-Fold CV: €78.1 RMSE)* | **0.3184** | **0.2282** | **€68.0** | **€36.0** |
| **XGBoost + Bonus** | Added 8 amenities features + 12 NLP/keyword features (39 base features) | 0.3199 | 0.2286 | €68.6 | €35.9 |

![Model Performance Comparison](images/model_comparison_airbnb.png)

**Why XGBoost Wins:**
- **23.8% RMSE reduction** (€89.2 → €68.0) and **29.3% MAE reduction** (€50.9 → €36.0) versus OLS, consistently confirmed under 3-fold cross-validation (€78.1 vs €82.6 RMSE against Random Forest).
- Sequential gradient boosting captures complex non-linear interactions (`room_type × neighbourhood × accommodates × minimum_nights`) that additive linear models miss.
- **Feature Engineering Finding:** Adding 20 amenities and NLP keyword features produced neutral net performance (€36.0 → €35.9 MAE, €68.0 → €68.6 RMSE), confirming that structured attributes already encode most luxury and positioning signals—justifying the simpler 19-feature XGBoost model for production parsimony.

---

## 4. Pricing Drivers & Segmented Error Diagnostics

![Pricing Drivers and Error Diagnostics](images/pricing_drivers_and_errors.png)

### Key Economic Drivers
- **Room Typology & Capacity:** In the log-linear OLS baseline, `Hotel room` (+45.8%) and `Entire home/apt` (+35.9%) command strong premiums while `Shared room` carries a steep discount (-72.2%). Each additional guest capacity (`accommodates`) increases price by ~12.2%, with PDPs showing diminishing marginal returns beyond 8 guests.
- **Short-Term vs. Regulatory Mid-Term Split:** `minimum_nights` ranks among the top predictors in both Random Forest (15.1% importance) and XGBoost, reflecting Barcelona's strict short-term rental regulation where 30+ night listings operate at significantly lower daily rates.
- **Geographic Premiums & Multicollinearity:** Premium coastal and central neighborhoods (`Pedralbes`, `Diagonal Mar`, `Vila Olímpica`, `Dreta de l'Eixample`) drive major price lifts. LASSO automatically zeroed out 37 statistically redundant peripheral neighborhoods while keeping all core numeric predictors.

### Error Diagnostics by Price Segment (XGBoost Test Set, $n = 2,997$)

| Price Tier | Listings ($n$) | Mean Bias (Pred − Real) | MAE (€) | Mean % Error | Diagnostic Takeaway |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Budget (`< €80`)** | 939 | +€9.3 | **€13.9** | +21.5% | Lowest absolute error; slight upward bias on small base prices |
| **Mid-Range (`€80–€200`)** | 1,216 | +€5.5 | **€28.1** | **+5.0%** | Most accurate relative segment; high data density & stable pricing |
| **Luxury (`> €200`)** | 842 | **-€49.1** | €71.9 | -12.5% | Systematic underprediction driven by unobserved luxury attributes (views, design) |

---

## 5. Repository Structure

```text
airbnb-pricing-valuation-model/
├── README.md
├── requirements.txt
├── .gitignore
├── images/
│   ├── model_comparison_airbnb.png
│   └── pricing_drivers_and_errors.png
└── notebooks/
    └── 01_barcelona_airbnb_pricing_pipeline.ipynb
```

---

## 6. How to Run

1. Clone the repository and install dependencies:
   ```bash
   git clone [https://github.com/maximoLopardo/airbnb-pricing-valuation-model.git](https://github.com/maximoLopardo/airbnb-pricing-valuation-model.git)
   cd airbnb-pricing-valuation-model
   pip install -r requirements.txt
   ```
2. Download the Barcelona `listings.csv` dataset from [Inside Airbnb](https://insideairbnb.com/get-the-data/) (September 2025 snapshot) and place it in a local `data/` directory.
3. Update the dataset path at the top of `notebooks/01_barcelona_airbnb_pricing_pipeline.ipynb` and run all cells sequentially.

---

## 7. Future Improvements

- **Duan's Smearing / Log Back-Transformation Bias Correction:** Since $E[Y|X] = \exp(\hat{y}_{\log}) \cdot E[\exp(\varepsilon)]$, directly applying `np.exp()` to log-scale predictions systematically underestimates mean EUR prices (visible in the `-€8.65` overall mean bias); incorporating a smearing estimator or training a Gamma/Tweedie objective would calibrate expected revenue predictions.
- **Spatial Feature Engineering:** Engineer distance-to-landmark features (e.g., Sagrada Família, Plaça Catalunya, beachfront) from `latitude` and `longitude` to capture intra-neighborhood price heterogeneity (such as in *Dreta de l'Eixample*).
- **Nested Cross-Validation & Quantile Regression:** Estimate prediction intervals (10th–90th percentiles) to give hosts dynamic pricing bands rather than point estimates.
