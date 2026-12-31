
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score
from pathlib import Path

# Get the main project directory
project_dir = Path(__file__).resolve().parent.parent

# Define project folders
data_dir = project_dir / "data"
results_dir = project_dir / "results"
visualization_dir = project_dir / "visualizations"

# Read clustering sample
df = pd.read_csv(data_dir / "uber_clustering_sample.csv")

print("Original Dataset Shape:", df.shape)

df = df.sample(n=20000, random_state=42).copy()

X = df[["X_km", "Y_km"]].values

print("Dataset Shape:", X.shape)

dbscan = DBSCAN(
    eps=1.3,
    min_samples=10,
    algorithm="kd_tree",
    n_jobs=1
)

labels = dbscan.fit_predict(X)

df["Cluster"] = labels

print("\nDBSCAN Cluster Distribution:")
print(df["Cluster"].value_counts().sort_index())

n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
n_noise = np.sum(labels == -1)

print("\nNumber of Clusters:", n_clusters)
print("Number of Noise Points:", n_noise)

print("Noise Percentage:", round(
    (n_noise / len(labels)) * 100, 2
), "%")

non_noise = labels != -1

if len(set(labels[non_noise])) >= 2:

    score = silhouette_score(
        X[non_noise],
        labels[non_noise],
        sample_size=min(3000, non_noise.sum()),
        random_state=42
    )

    print("\nSilhouette Score:", score)

else:
    print("\nSilhouette Score cannot be calculated.")

plt.figure(figsize=(10, 7))

plt.scatter(
    df["X_km"],
    df["Y_km"],
    c=df["Cluster"],
    cmap="viridis",
    s=4
)

plt.title("DBSCAN Clustering of Uber Pickup Locations")
plt.xlabel("Longitude (km)")
plt.ylabel("Latitude (km)")
plt.colorbar(label="Cluster")

plt.savefig(
    visualization_dir / "dbscan_final_graph.png",
    dpi=300
)

plt.show()

df.to_csv(
    results_dir / "uber_dbscan_results.csv",
    index=False
)

print("\nDBSCAN Clustering Completed Successfully!")
print("Results saved as:", results_dir / "uber_dbscan_results.csv")
print("Graph saved as:", visualization_dir / "dbscan_final_graph.png")
