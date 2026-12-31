
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import time
import os
from pathlib import Path

from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors

# Get the main project directory
project_dir = Path(__file__).resolve().parent.parent

# Define project folders
data_dir = project_dir / "data"
results_dir = project_dir / "results"
visualization_dir = project_dir / "visualizations"

# Read clustering sample
df = pd.read_csv(data_dir / "uber_clustering_sample.csv")

X = df[["X_km", "Y_km"]].to_numpy(dtype=np.float64)

print("Dataset Shape:", X.shape)

print("\nBuilding sparse distance graph...")

start = time.time()

neighbors = NearestNeighbors(
    radius=1.3,
    algorithm="ball_tree",
    n_jobs=1
)

neighbors.fit(X)

graph = neighbors.radius_neighbors_graph(
    X,
    mode="distance"
)

graph_time = time.time() - start

print("Graph construction completed.")
print("Graph non-zero entries:", graph.nnz)
print("Graph construction time:", round(graph_time, 2), "seconds")

print("\nRunning optimized DBSCAN...")

start = time.time()

dbscan = DBSCAN(
    eps=1.3,
    min_samples=10,
    metric="precomputed",
    n_jobs=1
)

labels = dbscan.fit_predict(graph)

dbscan_time = time.time() - start

df["DBSCAN_Cluster"] = labels

cluster_counts = pd.Series(labels).value_counts().sort_index()

number_of_clusters = len(set(labels) - {-1})
noise_count = np.sum(labels == -1)
noise_percentage = (noise_count / len(labels)) * 100

print("\nDBSCAN Cluster Distribution:")
print(cluster_counts)

print("\nNumber of Clusters:", number_of_clusters)
print("Noise Points:", noise_count)
print("Noise Percentage:", round(noise_percentage, 2), "%")
print("DBSCAN Execution Time:", round(dbscan_time, 2), "seconds")

# Save results inside results folder
df.to_csv(
    results_dir / "uber_dbscan_100k_results.csv",
    index=False
)

print("\nResults saved as uber_dbscan_100k_results.csv")

plt.figure(figsize=(10, 7))

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=labels,
    cmap="viridis",
    s=2
)

plt.title("DBSCAN Clustering - 100,000 Observations")
plt.xlabel("X (km)")
plt.ylabel("Y (km)")

plt.tight_layout()

# Save graph inside visualizations folder
plt.savefig(
    visualization_dir / "dbscan_100k_optimized.png",
    dpi=300
)

plt.show()

print("\nOptimized DBSCAN completed successfully!")
