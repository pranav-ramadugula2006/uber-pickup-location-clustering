
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.cluster import DBSCAN

project_dir = Path(__file__).resolve().parent.parent

data_dir = project_dir / "data"
results_dir = project_dir / "results"
visualizations_dir = project_dir / "visualizations"

df = pd.read_csv(data_dir / "uber_grid_data.csv")

X = df[["X_km", "Y_km"]].values
weights = df["pickup_count"].values

eps = 1.3
min_samples = 10

if eps is None or min_samples is None:
    raise ValueError("Set the verified eps and min_samples values first.")

dbscan = DBSCAN(
    eps=eps,
    min_samples=min_samples,
    algorithm="kd_tree",
    n_jobs=1
)

labels = dbscan.fit_predict(X, sample_weight=weights)

df["DBSCAN_Cluster"] = labels

cluster_counts = (
    df.groupby("DBSCAN_Cluster")
    .agg(
        Grid_Cells=("pickup_count", "size"),
        Pickup_Records=("pickup_count", "sum")
    )
)

n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
n_noise = (labels == -1).sum()

noise_records = df.loc[
    df["DBSCAN_Cluster"] == -1,
    "pickup_count"
].sum()

print("\nWeighted DBSCAN Cluster Distribution:")
print(cluster_counts)

print("\nNumber of Clusters:", n_clusters)
print("Number of Noise Cells:", n_noise)
print("Number of Noise Records:", noise_records)

print("Noise Percentage:", round(
    (noise_records / weights.sum()) * 100, 4
), "%")

results_dir.mkdir(parents=True, exist_ok=True)
visualizations_dir.mkdir(parents=True, exist_ok=True)

df.to_csv(
    results_dir / "uber_grid_dbscan_results.csv",
    index=False
)

print("\nWeighted DBSCAN Clustering Completed Successfully!")
print("Results saved as:", results_dir / "uber_grid_dbscan_results.csv")

plt.figure(figsize=(12, 8))

plt.scatter(
    df["X_km"],
    df["Y_km"],
    c=labels,
    cmap="viridis",
    s=5
)

plt.title("Weighted DBSCAN on All Uber Pickup Records")
plt.xlabel("X (km)")
plt.ylabel("Y (km)")

plt.tight_layout()

plt.savefig(
    visualizations_dir / "uber_grid_dbscan.png",
    dpi=300
)

plt.show()

print("\nVisualization saved successfully!")
