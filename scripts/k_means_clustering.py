
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Get the main project directory
project_dir = Path(__file__).resolve().parent.parent

# Define folders
data_dir = project_dir / "data"
results_dir = project_dir / "results"
visualization_dir = project_dir / "visualizations"

# Read clustering sample
df = pd.read_csv(data_dir / "uber_clustering_sample.csv")

X = df[['X_km', 'Y_km']]

print("Dataset Shape:", X.shape)

k = 2

print("\nOptimal Number of Clusters:", k)

kmeans = KMeans(
    n_clusters=k,
    random_state=42,
    n_init=10
)

df['Cluster'] = kmeans.fit_predict(X)

print("\nK-Means Model Trained Successfully!")

print("\nCluster Distribution:")

print(df['Cluster'].value_counts().sort_index())

score = silhouette_score(
    X,
    df['Cluster'],
    sample_size=5000,
    random_state=42
)

print("\nSilhouette Score:", score)

centers = kmeans.cluster_centers_

print("\nCluster Centers (km):")

print(centers)

plt.figure(figsize=(12, 8))

plt.scatter(
    df['X_km'],
    df['Y_km'],
    c=df['Cluster'],
    cmap='viridis',
    s=2,
    alpha=0.5
)

plt.scatter(
    centers[:, 0],
    centers[:, 1],
    marker='X',
    s=250,
    c='red',
    label='Cluster Centers'
)

plt.xlabel("Distance East-West (km)")
plt.ylabel("Distance North-South (km)")

plt.title("Uber Pickup Locations - K-Means Clustering")

plt.legend()

plt.savefig(
    visualization_dir / "kmeans_clusters.png"
)

plt.show()

df.to_csv(
    results_dir / "uber_kmeans_results.csv",
    index=False
)

print("\nK-Means Clustering Completed!")
print("Results saved in results/uber_kmeans_results.csv")
