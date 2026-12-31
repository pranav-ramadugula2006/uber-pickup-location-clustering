
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import time
from pathlib import Path

from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score


PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_DIR / "data"
RESULTS_DIR = PROJECT_DIR / "results"
VISUALIZATIONS_DIR = PROJECT_DIR / "visualizations"

df = pd.read_csv(DATA_DIR / "uber_clustering_sample.csv")

df_sample = df.sample(n=20000, random_state=42).reset_index(drop=True)

X = df_sample[["X_km", "Y_km"]].values

print("Common Dataset Shape:", X.shape)

print("\nRunning K-Means...")

start = time.time()

kmeans = KMeans(
    n_clusters=2,
    random_state=42,
    n_init=10
)

kmeans_labels = kmeans.fit_predict(X)

kmeans_time = time.time() - start

print("K-Means Clusters:", len(set(kmeans_labels)))
print("K-Means Execution Time:", round(kmeans_time, 2), "seconds")

print("\nRunning DBSCAN...")

start = time.time()

dbscan = DBSCAN(
    eps=1.3,
    min_samples=10,
    algorithm="kd_tree",
    n_jobs=1
)

dbscan_labels = dbscan.fit_predict(X)

dbscan_time = time.time() - start

dbscan_clusters = len(set(dbscan_labels) - {-1})

noise_count = np.sum(dbscan_labels == -1)
noise_percentage = (noise_count / len(X)) * 100

print("DBSCAN Clusters:", dbscan_clusters)
print("Noise Points:", noise_count)
print("Noise Percentage:", round(noise_percentage, 2), "%")
print("DBSCAN Execution Time:", round(dbscan_time, 2), "seconds")

non_noise_indices = np.where(dbscan_labels != -1)[0]

rng = np.random.RandomState(42)

evaluation_indices = rng.choice(
    non_noise_indices,
    size=min(5000, len(non_noise_indices)),
    replace=False
)

X_eval = X[evaluation_indices]

kmeans_eval_labels = kmeans_labels[evaluation_indices]
dbscan_eval_labels = dbscan_labels[evaluation_indices]

kmeans_eval_clusters = len(np.unique(kmeans_eval_labels))
dbscan_eval_clusters = len(np.unique(dbscan_eval_labels))

print("\nCOMMON EVALUATION SET")
print("Evaluation observations:", len(X_eval))
print("K-Means Evaluation Clusters:", kmeans_eval_clusters)
print("DBSCAN Evaluation Clusters:", dbscan_eval_clusters)

if (
    2 <= kmeans_eval_clusters < len(X_eval)
    and 2 <= dbscan_eval_clusters < len(X_eval)
):

    kmeans_score = silhouette_score(
        X_eval,
        kmeans_eval_labels
    )

    dbscan_score = silhouette_score(
        X_eval,
        dbscan_eval_labels
    )

    print("K-Means Silhouette Score:", round(kmeans_score, 4))
    print("DBSCAN Silhouette Score:", round(dbscan_score, 4))

else:
    kmeans_score = None
    dbscan_score = None
    print("Silhouette score could not be calculated.")

comparison = pd.DataFrame({
    "Metric": [
        "Dataset Size",
        "Number of Clusters",
        "Noise Points",
        "Evaluation Set",
        "Silhouette Score",
        "Execution Time (seconds)"
    ],
    "K-Means": [
        len(X),
        len(np.unique(kmeans_labels)),
        0,
        len(X_eval),
        kmeans_score,
        round(kmeans_time, 2)
    ],
    "DBSCAN": [
        len(X),
        dbscan_clusters,
        noise_count,
        len(X_eval),
        dbscan_score,
        round(dbscan_time, 2)
    ]
})

print("\nFINAL COMPARISON")
print(comparison.to_string(index=False))

results = df_sample.copy()

results["KMeans_Cluster"] = kmeans_labels
results["DBSCAN_Cluster"] = dbscan_labels

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
VISUALIZATIONS_DIR.mkdir(parents=True, exist_ok=True)

results.to_csv(
    RESULTS_DIR / "fair_clustering_results.csv",
    index=False
)

comparison.to_csv(
    RESULTS_DIR / "clustering_comparison.csv",
    index=False
)

fig, axes = plt.subplots(1, 2, figsize=(15, 6))

axes[0].scatter(
    X[:, 0],
    X[:, 1],
    c=kmeans_labels,
    cmap="viridis",
    s=3
)

axes[0].set_title("K-Means Clustering (K=2)")
axes[0].set_xlabel("X (km)")
axes[0].set_ylabel("Y (km)")

axes[1].scatter(
    X[:, 0],
    X[:, 1],
    c=dbscan_labels,
    cmap="viridis",
    s=3
)

axes[1].set_title("DBSCAN Clustering (eps=1.3)")
axes[1].set_xlabel("X (km)")
axes[1].set_ylabel("Y (km)")

plt.tight_layout()

plt.savefig(
    VISUALIZATIONS_DIR / "fair_clustering_comparison.png",
    dpi=300
)

plt.show()

print("\nFair comparison completed successfully!")
print("Results saved successfully!")