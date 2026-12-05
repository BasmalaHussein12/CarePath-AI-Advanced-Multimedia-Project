
from pathlib import Path

import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler


# =========================
# Paths and Configuration
# =========================

ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_FILE = ROOT_DIR / "Data" / "processed" / "lifestyle_features.csv"

SCALER_FILE = Path(__file__).resolve().parent / "scaler.pkl"

FEATURES = [
    "sleep_hours",
    "activity_met_min_week",
    "stress_score",
]


# =========================
# Load Dataset
# =========================

def load_data(path=DATA_FILE):
    """
    Load the extracted lifestyle features.
    """

    if not Path(path).exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}"
        )

    df = pd.read_csv(path)

    required_columns = ["id"] + FEATURES

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns in dataset: {missing_columns}"
        )

    return df


# =========================
# Fit and Save Scaler
# =========================

def fit_scaler(df, save_path=SCALER_FILE):
    """
    Fit StandardScaler on the reference dataset
    and save it for future predictions.
    """

    X = df[FEATURES].copy()

    X = X.apply(pd.to_numeric, errors="coerce")

    if X.isna().any().any():
        raise ValueError(
            "Dataset contains missing or non-numeric feature values."
        )

    scaler = StandardScaler()

    scaler.fit(X)

    joblib.dump(scaler, save_path)

    print(f"Scaler saved successfully at: {save_path}")

    return scaler


# =========================
# Load Existing Scaler
# =========================

def load_scaler(path=SCALER_FILE):
    """
    Load the previously fitted scaler.
    """

    if not Path(path).exists():
        raise FileNotFoundError(
            "Scaler not found. Fit the scaler first."
        )

    return joblib.load(path)


# =========================
# Transform Features
# =========================

def transform(data, scaler=None):
    """
    Scale features using the saved StandardScaler.

    Accepts:
    - A pandas DataFrame
    - A 2D array with columns in FEATURES order
    """

    if isinstance(data, pd.DataFrame):

        missing_columns = [
            col for col in FEATURES
            if col not in data.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing features: {missing_columns}"
            )

        X = data[FEATURES].copy()

    else:
        X = pd.DataFrame(data, columns=FEATURES)

    X = X.apply(pd.to_numeric, errors="coerce")

    if X.isna().any().any():
        raise ValueError(
            "Input contains missing or non-numeric values."
        )

    if scaler is None:
        scaler = load_scaler()

    return scaler.transform(X)


# =========================
# Main Execution
# =========================

if __name__ == "__main__":

    df = load_data()

    scaler = fit_scaler(df)

    X_scaled = transform(df, scaler)

    print("\nPreprocessing completed successfully!")

    print("Original shape:", df[FEATURES].shape)

    print("Scaled shape:", X_scaled.shape)

    print("\nFirst 5 scaled rows:")
    print(X_scaled[:5])
