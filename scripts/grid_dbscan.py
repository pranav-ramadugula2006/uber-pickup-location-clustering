
import pandas as pd
from pathlib import Path
from sklearn.cluster import DBSCAN

# Project folder paths
PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_DIR / "data"
RESULTS_DIR = PROJECT_DIR / "results"

# Load grid dataset
df = pd.read_csv(DATA_DIR / "uber_grid_data.csv")

X = df[["X_km", "Y_km"]].values
weights = df["pickup_count"].values

eps_values = [0.1, 0.2, 0.3, 0.5, 0.7]

results = []

for eps in eps_values:

    model = DBSCAN(
        eps=eps,
        min_samples=10,
        algorithm="kd_tree",
        n_jobs=1
    )

    labels = model.fit_predict(X, sample_weight=weights)

    temp = pd.DataFrame({
        "Cluster": labels,
        "Pickup_Count": weights
    })

    cluster_counts = temp.groupby("Cluster")["Pickup_Count"].sum()

    clusters = cluster_counts.drop(index=-1, errors="ignore")

    noise_records = cluster_counts.get(-1, 0)

    largest_cluster_percentage = (
        clusters.max() / weights.sum() * 100
        if len(clusters) else 0
    )

    results.append({
        "Epsilon": eps,
        "Number of Clusters": len(clusters),
        "Noise Records": noise_records,
        "Noise Percentage": round(
            noise_records / weights.sum() * 100, 4
        ),
        "Largest Cluster Percentage": round(
            largest_cluster_percentage, 2
        )
    })

    print(
        f"eps={eps} | "
        f"Clusters={len(clusters)} | "
        f"Noise={noise_records} | "
        f"Largest cluster={largest_cluster_percentage:.2f}%"
    )

comparison = pd.DataFrame(results)

comparison.to_csv(
    RESULTS_DIR / "grid_dbscan_tuning_results.csv",
    index=False
)

print("\nFINAL COMPARISON")
print(comparison.to_string(index=False))
