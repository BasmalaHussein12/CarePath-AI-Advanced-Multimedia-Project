# Data Preprocessing & Feature Engineering (Member 2)

## Files
- `feature_engineering.py`: loads IPAQ, OSQ and DASS-21, keeps visit 2, merges on `id`.
- `preprocessing.py`: drops missing values, fits and applies the StandardScaler.
- `scaler.pkl`: fitted StandardScaler.
- `../Data/processed/lifestyle_features.csv`: final data (original, unscaled values).

## Features (keep this order)
| Column | Source | Unit |
|---|---|---|
| `sleep_hours` | OSQ `6a_hours_sleep` | hours per night |
| `activity_met_min_week` | IPAQ `total_met` | MET-min/week |
| `stress_score` | DASS-21 `stress_score` | 0-21 (not multiplied by 2) |

## Sample
98 participants at visit 2, 3 dropped for missing values, final N = 95.

## Run (from the project root)
    python ml/feature_engineering.py

## Usage (from a script inside `ml/`)
    import pandas as pd
    from preprocessing import FEATURES, transform

    df = pd.read_csv("../Data/processed/lifestyle_features.csv")  # run from ml/
    X = transform(df)  # do not include `id` in training

## Limitation
Visit 2 is shared by both groups, but it is not a true baseline for both.
