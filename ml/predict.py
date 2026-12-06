
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


# ==========================================
# PATHS
# ==========================================

ML_DIR = Path(__file__).resolve().parent
MODEL_DIR = ML_DIR / "models"

SCALER_PATH = ML_DIR / "scaler.pkl"
MODEL_PATH = MODEL_DIR / "kmeans_model.pkl"


# ==========================================
# FEATURES
# Keep this order fixed!
# ==========================================

FEATURES = [
    "sleep_hours",
    "activity_met_min_week",
    "stress_score"
]


# ==========================================
# PREDICTION FUNCTION
# ==========================================

def predict_cluster(user_data):

    # 1. Validate input type
    if not isinstance(user_data, dict):
        raise TypeError("Input must be a dictionary.")

    # 2. Check required features
    missing_features = [
        feature for feature in FEATURES
        if feature not in user_data
    ]

    if missing_features:
        raise ValueError(
            f"Missing features: {missing_features}"
        )

    # 3. Convert input into a DataFrame
    try:
        input_df = pd.DataFrame(
            [[user_data[feature] for feature in FEATURES]],
            columns=FEATURES
        )

        input_df = input_df.astype(float)

    except (ValueError, TypeError):
        raise ValueError(
            "All feature values must be numeric."
        )

    # 4. Check for invalid numerical values
    if not np.isfinite(input_df.to_numpy()).all():
        raise ValueError(
            "Feature values must be finite numbers."
        )

    # 5. Load saved scaler and model
    if not SCALER_PATH.exists():
        raise FileNotFoundError(
            f"Scaler not found: {SCALER_PATH}"
        )

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    scaler = joblib.load(SCALER_PATH)
    model = joblib.load(MODEL_PATH)

    # 6. Scale using the previously fitted scaler
    scaled_data = scaler.transform(input_df)

    # 7. Predict cluster
    prediction = model.predict(scaled_data)

    # 8. Return result
    return {
        "cluster": int(prediction[0])
    }


# ==========================================
# TEST
# ==========================================

if __name__ == "__main__":

    sample_user = {
        "sleep_hours": 7.0,
        "activity_met_min_week": 2500.0,
        "stress_score": 6.0
    }

    result = predict_cluster(sample_user)

    print("Prediction completed successfully!")
    print("Input:", sample_user)
    print("Result:", result)
