
from pathlib import Path

import pandas as pd

from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score,
    adjusted_rand_score
)

from preprocessing import load_data, load_scaler, transform


# =====================================
# Configuration
# =====================================

ML_DIR = Path(__file__).resolve().parent

MODEL_DIR = ML_DIR / "models"

OUTPUT_FILE = MODEL_DIR / "stability_results.csv"

K = 2

RANDOM_STATES = [0, 10, 21, 42, 50, 100, 123, 2026]


# =====================================
# Load and Prepare Data
# =====================================

def prepare_data():

    df = load_data()

    scaler = load_scaler()

    X_scaled = transform(df, scaler)

    return df, X_scaled


# =====================================
# Stability Analysis
# =====================================

def analyze_stability(X_scaled):

    results = []

    all_labels = []

    for random_state in RANDOM_STATES:

        model = KMeans(
            n_clusters=K,
            random_state=random_state,
            n_init=10
        )

        labels = model.fit_predict(X_scaled)

        score = silhouette_score(
            X_scaled,
            labels
        )

        all_labels.append(labels)

        results.append({
            "random_state": random_state,
            "silhouette_score": score,
            "inertia": model.inertia_
        })

        print(
            f"Random State: {random_state} | "
            f"Silhouette: {score:.4f}"
        )

    return results, all_labels


# =====================================
# Compare Cluster Assignments
# =====================================

def compare_assignments(all_labels):

    comparisons = []

    for i in range(len(all_labels)):

        for j in range(i + 1, len(all_labels)):

            ari = adjusted_rand_score(
                all_labels[i],
                all_labels[j]
            )

            comparisons.append(ari)

    return comparisons


# =====================================
# Main
# =====================================

def main():

    df, X_scaled = prepare_data()

    print("Dataset size:", len(df))
    print("Testing K-Means stability...")
    print("K =", K)

    results, all_labels = analyze_stability(X_scaled)

    comparisons = compare_assignments(all_labels)

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\n========== STABILITY RESULTS ==========")

    print(results_df.round(4).to_string(index=False))

    print("\nAverage Silhouette Score:",
          round(results_df["silhouette_score"].mean(), 4))

    print("Silhouette Standard Deviation:",
          round(results_df["silhouette_score"].std(), 4))

    print("Average Adjusted Rand Index:",
          round(sum(comparisons) / len(comparisons), 4))

    print("\nResults saved at:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
