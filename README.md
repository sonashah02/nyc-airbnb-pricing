# NYC Airbnb Pricing Model

A linear regression model that estimates nightly prices for New York City Airbnb listings, built to help new hosts set a fair starting price based on location and listing type.

Completed as a two-part course project for ADSP 31014 Statistical Models for Data Science (University of Chicago, MS in Applied Data Science).

## Business Problem

New Airbnb hosts often don't know what to charge. This project asks: **given a listing's location, room type and basic features, what nightly price is typical?** The model could power a suggested starting price when a host creates a listing.

## Data

[New York City Airbnb Open Data](https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data) (Kaggle): 48,895 listings and 16 columns, a snapshot as of July 2019. Columns include borough, neighborhood, coordinates, room type, price, minimum nights, reviews, host listing count and availability.

## Approach

### Part 1: Cleaning and Exploratory Analysis

- Profiled every column: distributions, missing values, unique counts and anomalies.
- Removed invalid and extreme prices ($0 listings, and listings at or above $1,000, the top 0.6%) and minimum stays over 365 nights. That left **48,572 listings**.
- Traced about 10,000 missing review values to listings with zero reviews, and filled `reviews_per_month` with 0 instead of dropping those rows.
- Flagged anomalies, including a $10,000 private room with a 100-night minimum (likely a monthly rent entered as a nightly price) and a single host with 327 listings.

### Part 2: Regression Modeling

- **Transformation:** price is heavily right-skewed, so the model predicts `log(price)`. With the same features, this raises R² from 0.40 to 0.58.
- **Feature engineering:**
  - **Distance to Midtown:** computed from latitude and longitude. Raw latitude has a curved relationship with price that peaks at Midtown, and distance turns it into a linear one (r = −0.42).
  - **Bedroom counts:** parsed from listing titles with regular expressions, such as "2BR" or "3 bedroom."
  - **Keyword flags:** "luxury," "loft," "studio," "cozy" and "room," which stand in for the size and quality information the data lacks.
- **Feature selection:** used a correlation heat map to drop overlapping predictors, and excluded review counts, which are likely an outcome of price and are unavailable for new hosts.
- **Model selection:** compared four nested models on R², adjusted R² and AIC.
- **Diagnostics:** residual plots, a Q-Q plot, VIF and cluster-robust standard errors grouped by host.

## Results

| Model | Parameters | R² | AIC |
|---|---|---|---|
| M1: room type + borough | 6 | 0.483 | 66,110 |
| M2: + log distance to Midtown | 7 | 0.518 | 62,733 |
| M3: + bedrooms, minimum nights, availability | 11 | 0.558 | 58,455 |
| **M4: + listing-title keywords (final)** | **16** | **0.583** | **55,699** |

The final model explains **58% of the variation in log price**, with a **median prediction error of about 25%**.

Key price drivers, holding other features fixed:

- **Room type:** private rooms are about 51% cheaper than entire homes, and shared rooms about 67% cheaper.
- **Borough:** compared to Manhattan, Brooklyn is about 12% cheaper, and Queens, Staten Island and the Bronx are 20–26% cheaper.
- **Bedrooms:** each additional bedroom adds about 21%.
- **Distance:** doubling the distance from Midtown lowers price by about 14%.
- **Listing titles:** "luxury" (+25%) and "loft" (+21%) go with higher prices, and "studio" (−20%) with lower ones.

## Limitations

- The data has no size, amenity or quality information, so the model **underpredicts high-end listings**. Predictions rarely exceed about $500.
- Residuals are correlated within hosts. For example, one company's listings average 62% above prediction. Host-clustered standard errors are 1.5–2× larger, though nearly all coefficients remain significant.
- Keyword flags and bedroom counts parsed from titles are approximate.
- The data is a 2019 snapshot, before later changes in NYC short-term rental rules.

## Repository Structure

```
nyc-airbnb-pricing/
├── README.md
├── requirements.txt
├── data/                          # place AB_NYC_2019.csv here (not tracked)
├── notebooks/
│   ├── 01_eda_and_cleaning.ipynb  # Part 1: profiling, cleaning, EDA
│   └── 02_regression_model.ipynb  # Part 2: features, modeling, diagnostics
└── reports/
    ├── part1_eda_report.pdf
    └── part2_modeling_report.pdf
```

## How to Run

1. Clone the repo and install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Download `AB_NYC_2019.csv` from [Kaggle](https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data) and place it in `data/`.
3. Run the notebooks in order from the `notebooks/` folder.

## Tools

Python, pandas, NumPy, matplotlib, statsmodels

## Author

Sona Shah, MS in Applied Data Science, University of Chicago
