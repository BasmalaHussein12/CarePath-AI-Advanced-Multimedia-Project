
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from preprocessing import load_data, FEATURES


# =========================
# Paths
# =========================

ML_DIR = Path(__file__).resolve().parent
MODEL_DIR = ML_DIR / "models"

CLUSTERS_FILE = MODEL_DIR / "participants_clusters.csv"

OUTPUT_DIR = MODEL_DIR / "visualizations"
OUTPUT_DIR.mkdir(exist_ok=True)


# =========================
# Load Clustered Data
# =========================

def load_clustered_data():

    if not CLUSTERS_FILE.exists():
        raise FileNotFoundError(
            "Run train_model.py first."
        )

    return pd.read_csv(CLUSTERS_FILE)


# =========================
# Cluster Distribution
# =========================

def plot_cluster_distribution(df):

    plt.figure(figsize=(7, 5))

    sns.countplot(
        data=df,
        x="cluster"
    )

    plt.title("Participants Distribution Across Clusters")
    plt.xlabel("Cluster")
    plt.ylabel("Number of Participants")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "cluster_distribution.png",
        dpi=300
    )

    plt.show()


# =========================
# Feature Distributions
# =========================

def plot_feature_distributions(df):

    for feature in FEATURES:

        plt.figure(figsize=(8, 5))

        sns.boxplot(
            data=df,
            x="cluster",
            y=feature
        )

        plt.title(f"{feature} Distribution Across Clusters")
        plt.xlabel("Cluster")
        plt.ylabel(feature)

        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR / f"{feature}_distribution.png",
            dpi=300
        )

        plt.show()


# =========================
# Pairwise Relationships
# =========================

def plot_pairwise_relationships(df):

    sns.pairplot(
        df,
        vars=FEATURES,
        hue="cluster",
        diag_kind="hist"
    )

    plt.savefig(
        OUTPUT_DIR / "pairwise_relationships.png",
        dpi=300
    )

    plt.show()


# =========================
# Main
# =========================

def main():

    df = load_clustered_data()

    print("Creating cluster visualizations...")

    plot_cluster_distribution(df)

    plot_feature_distributions(df)

    plot_pairwise_relationships(df)

    print("\nVisualizations saved successfully!")
    print("Output folder:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
