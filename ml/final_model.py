
from pathlib import Path

import joblib
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


# --------------------------------------------------
# Paths and configuration
# --------------------------------------------------

ML_DIR = Path(__file__).resolve().parent
PROJECT_DIR = ML_DIR.parent
DATA_FILE = PROJECT_DIR / "Data" / "processed" / "lifestyle_features.csv"
MODEL_DIR = ML_DIR / "models"

FEATURES = [
    "sleep_hours",
    "activity_met_min_week",
    "stress_score"
]

N_CLUSTERS = 2
RANDOM_STATE = 42


# --------------------------------------------------
# Load and validate data
# --------------------------------------------------

def load_data():
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")

    df = pd.read_csv(DATA_FILE)

    missing_columns = [
        column for column in FEATURES
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required features: {missing_columns}"
        )

    for column in FEATURES:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    if df[FEATURES].isnull().any().any():
        raise ValueError(
            "Missing or non-numeric values found in model features."
        )

    print("Dataset loaded successfully!")
    print(f"Participants: {len(df)}")

    return df


# --------------------------------------------------
# Train final model on all participants
# --------------------------------------------------

def train_final_model(df):

    X = df[FEATURES]

    # Fit scaler on the complete reference dataset
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Train final KMeans model
    model = KMeans(
        n_clusters=N_CLUSTERS,
        random_state=RANDOM_STATE,
        n_init=10
    )

    cluster_labels = model.fit_predict(X_scaled)

    score = silhouette_score(X_scaled, cluster_labels)

    # Save artifacts
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(scaler, ML_DIR / "scaler.pkl")
    joblib.dump(model, MODEL_DIR / "kmeans_model.pkl")

    # Save participant assignments
    results = pd.DataFrame()

    if "id" in df.columns:
        results["id"] = df["id"]

    results["cluster"] = cluster_labels

    results.to_csv(
        MODEL_DIR / "final_participants_clusters.csv",
        index=False
    )

    # Save cluster profiles using original feature values
    profile_data = df[FEATURES].copy()
    profile_data["cluster"] = cluster_labels

    profiles = profile_data.groupby("cluster").agg(
        ["count", "mean", "median"]
    )

    profiles.to_csv(
        MODEL_DIR / "final_cluster_profiles.csv"
    )

    # Save final model metric
    metrics = pd.DataFrame([{
        "participants": len(df),
        "n_clusters": N_CLUSTERS,
        "silhouette_score": score,
        "random_state": RANDOM_STATE
    }])

    metrics.to_csv(
        MODEL_DIR / "final_model_metrics.csv",
        index=False
    )

    print("\n========== FINAL MODEL ==========")
    print(f"Participants used: {len(df)}")
    print(f"Number of clusters: {N_CLUSTERS}")
    print(f"Silhouette Score: {score:.4f}")

    print("\nCluster distribution:")
    print(pd.Series(cluster_labels).value_counts().sort_index())

    print("\nSaved files:")
    print("ml/scaler.pkl")
    print("ml/models/kmeans_model.pkl")
    print("ml/models/final_participants_clusters.csv")
    print("ml/models/final_cluster_profiles.csv")
    print("ml/models/final_model_metrics.csv")

    return model, scaler


# --------------------------------------------------
# Main
# --------------------------------------------------

if __name__ == "__main__":
    data = load_data()
    train_final_model(data)
