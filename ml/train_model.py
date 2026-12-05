
from pathlib import Path

import joblib
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from preprocessing import load_data, load_scaler, transform, FEATURES


# =========================
# Paths
# =========================

ML_DIR = Path(__file__).resolve().parent

MODEL_DIR = ML_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

MODEL_FILE = MODEL_DIR / "kmeans_model.pkl"
RESULTS_FILE = MODEL_DIR / "clustering_results.csv"


# =========================
# Configuration
# =========================

K_VALUES = [2, 3, 4]

RANDOM_STATE = 42


# =========================
# Load and Prepare Data
# =========================

def prepare_data():

    df = load_data()

    scaler = load_scaler()

    X_scaled = transform(df, scaler)

    return df, X_scaled


# =========================
# Train and Evaluate Models
# =========================

def train_models(X_scaled):

    results = []
    trained_models = {}

    for k in K_VALUES:

        print(f"\nTraining K-Means with K={k}...")

        model = KMeans(
            n_clusters=k,
            random_state=RANDOM_STATE,
            n_init=10
        )

        labels = model.fit_predict(X_scaled)

        score = silhouette_score(
            X_scaled,
            labels
        )

        cluster_sizes = pd.Series(labels).value_counts().sort_index()

        results.append({
            "k": k,
            "silhouette_score": score,
            "inertia": model.inertia_,
            "cluster_sizes": cluster_sizes.to_dict()
        })

        trained_models[k] = model

        print(f"Silhouette Score: {score:.4f}")
        print(f"Cluster sizes: {cluster_sizes.to_dict()}")

    return results, trained_models


# =========================
# Select Best Model
# =========================

def select_best_model(results, trained_models):

    best_result = max(
        results,
        key=lambda item: item["silhouette_score"]
    )

    best_k = best_result["k"]

    best_model = trained_models[best_k]

    print("\nBest K:", best_k)
    print(
        "Best Silhouette Score:",
        round(best_result["silhouette_score"], 4)
    )

    return best_k, best_model


# =========================
# Save Results and Model
# =========================

def save_outputs(df, results, best_k, best_model):

    results_df = pd.DataFrame([
        {
            "k": result["k"],
            "silhouette_score": result["silhouette_score"],
            "inertia": result["inertia"],
            "cluster_sizes": str(result["cluster_sizes"])
        }
        for result in results
    ])

    results_df.to_csv(RESULTS_FILE, index=False)

    joblib.dump(best_model, MODEL_FILE)

    clustered_df = df.copy()

    clustered_df["cluster"] = best_model.labels_

    clustered_df.to_csv(
        MODEL_DIR / "participants_clusters.csv",
        index=False
    )

    print("\nFiles saved successfully:")
    print("Model:", MODEL_FILE)
    print("Results:", RESULTS_FILE)
    print("Participants clusters:", MODEL_DIR / "participants_clusters.csv")


# =========================
# Main
# =========================

def main():

    df, X_scaled = prepare_data()

    print("Dataset loaded successfully!")
    print("Number of participants:", len(df))
    print("Features:", FEATURES)

    results, trained_models = train_models(X_scaled)

    best_k, best_model = select_best_model(
        results,
        trained_models
    )

    save_outputs(
        df,
        results,
        best_k,
        best_model
    )


if __name__ == "__main__":
    main()
