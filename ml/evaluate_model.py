
from pathlib import Path

import joblib
import pandas as pd

from preprocessing import load_data, load_scaler, transform, FEATURES


# =========================
# Paths
# =========================

ML_DIR = Path(__file__).resolve().parent

MODEL_FILE = ML_DIR / "models" / "kmeans_model.pkl"

OUTPUT_FILE = ML_DIR / "models" / "cluster_profiles.csv"


# =========================
# Load Model and Data
# =========================

def load_model():

    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_FILE}"
        )

    return joblib.load(MODEL_FILE)


# =========================
# Generate Cluster Labels
# =========================

def assign_clusters(df, model):

    scaler = load_scaler()

    X_scaled = transform(df, scaler)

    labels = model.predict(X_scaled)

    clustered_df = df.copy()

    clustered_df["cluster"] = labels

    return clustered_df


# =========================
# Analyze Cluster Profiles
# =========================

def analyze_clusters(clustered_df):

    total_participants = len(clustered_df)

    profiles = []

    for cluster_id in sorted(clustered_df["cluster"].unique()):

        cluster_data = clustered_df[
            clustered_df["cluster"] == cluster_id
        ]

        profile = {
            "cluster": cluster_id,
            "participants": len(cluster_data),
            "percentage": (
                len(cluster_data) / total_participants
            ) * 100
        }

        for feature in FEATURES:

            profile[f"{feature}_mean"] = (
                cluster_data[feature].mean()
            )

            profile[f"{feature}_median"] = (
                cluster_data[feature].median()
            )

        profiles.append(profile)

    return pd.DataFrame(profiles)


# =========================
# Save and Display Results
# =========================

def save_results(profiles):

    profiles.to_csv(OUTPUT_FILE, index=False)

    print("\nCluster profiles saved successfully!")
    print(OUTPUT_FILE)


def main():

    df = load_data()

    model = load_model()

    clustered_df = assign_clusters(df, model)

    profiles = analyze_clusters(clustered_df)

    print("\n========== CLUSTER PROFILES ==========\n")

    print(
        profiles.round(2).to_string(index=False)
    )

    save_results(profiles)


if __name__ == "__main__":
    main()
