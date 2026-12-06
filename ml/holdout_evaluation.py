
from pathlib import Path

import joblib
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score


# =====================================
# Configuration
# =====================================

ML_DIR = Path(__file__).resolve().parent
MODEL_DIR = ML_DIR / "models"

DATA_FILE = (
    ML_DIR.parent
    / "Data"
    / "processed"
    / "lifestyle_features.csv"
)

OUTPUT_FILE = MODEL_DIR / "holdout_predictions.csv"
METRICS_FILE = MODEL_DIR / "holdout_metrics.csv"

FEATURES = [
    "sleep_hours",
    "activity_met_min_week",
    "stress_score"
]

K = 2
TEST_SIZE = 0.20
RANDOM_STATE = 42


# =====================================
# Load Data
# =====================================

def load_dataset():

    df = pd.read_csv(DATA_FILE)

    required_columns = ["id"] + FEATURES

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    if df[FEATURES].isna().any().any():
        raise ValueError(
            "Dataset contains missing feature values."
        )

    return df


# =====================================
# Train-Test Split
# =====================================

def split_data(df):

    train_df, test_df = train_test_split(
        df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE
    )

    return train_df.copy(), test_df.copy()


# =====================================
# Train Scaler on Training Data Only
# =====================================

def scale_data(train_df, test_df):

    scaler = StandardScaler()

    X_train = scaler.fit_transform(
        train_df[FEATURES]
    )

    X_test = scaler.transform(
        test_df[FEATURES]
    )

    return scaler, X_train, X_test


# =====================================
# Train K-Means
# =====================================

def train_model(X_train):

    model = KMeans(
        n_clusters=K,
        random_state=RANDOM_STATE,
        n_init=10
    )

    train_labels = model.fit_predict(X_train)

    return model, train_labels


# =====================================
# Evaluate Model
# =====================================

def evaluate_model(
    model,
    X_train,
    X_test,
    train_labels,
    test_df
):

    test_labels = model.predict(X_test)

    train_score = silhouette_score(
        X_train,
        train_labels
    )

    test_cluster_counts = (
        pd.Series(test_labels)
        .value_counts()
        .sort_index()
    )

    # Silhouette on the held-out subset is only
    # calculable if both clusters have at least
    # two assigned samples.

    if (
        len(test_cluster_counts) > 1
        and test_cluster_counts.min() >= 2
    ):

        test_score = silhouette_score(
            X_test,
            test_labels
        )

    else:
        test_score = None

    predictions = test_df[["id"]].copy()

    predictions["predicted_cluster"] = test_labels

    metrics = {
        "training_participants": len(X_train),
        "testing_participants": len(X_test),
        "train_silhouette": train_score,
        "test_silhouette": test_score,
        "test_cluster_0": int(
            test_cluster_counts.get(0, 0)
        ),
        "test_cluster_1": int(
            test_cluster_counts.get(1, 0)
        )
    }

    return predictions, metrics


# =====================================
# Save Results
# =====================================

def save_results(
    scaler,
    predictions,
    metrics
):

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    predictions.to_csv(
        OUTPUT_FILE,
        index=False
    )

    pd.DataFrame([metrics]).to_csv(
        METRICS_FILE,
        index=False
    )

    # Save the scaler fitted on training data
    # separately for the holdout experiment.

    joblib.dump(
        scaler,
        MODEL_DIR / "holdout_scaler.pkl"
    )


# =====================================
# Main
# =====================================

def main():

    df = load_dataset()

    train_df, test_df = split_data(df)

    print("Dataset loaded successfully!")

    print("Total participants:", len(df))
    print("Training participants:", len(train_df))
    print("Testing participants:", len(test_df))

    scaler, X_train, X_test = scale_data(
        train_df,
        test_df
    )

    model, train_labels = train_model(X_train)

    predictions, metrics = evaluate_model(
        model,
        X_train,
        X_test,
        train_labels,
        test_df
    )

    save_results(
        scaler,
        predictions,
        metrics
    )

    print("\n========== HOLDOUT EVALUATION ==========")

    for key, value in metrics.items():
        print(f"{key}: {value}")

    print("\nTest cluster distribution:")
    print(
        predictions["predicted_cluster"]
        .value_counts()
        .sort_index()
    )

    print("\nResults saved successfully!")


if __name__ == "__main__":
    main()
