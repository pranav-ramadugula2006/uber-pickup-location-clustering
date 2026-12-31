
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score
from pathlib import Path

# Get the main project directory
project_dir = Path(__file__).resolve().parent.parent
data_dir = project_dir / "data"

# Read clustering sample
df = pd.read_csv(data_dir / "uber_clustering_sample.csv")

df = df.sample(n=20000, random_state=42)

X = df[["X_km", "Y_km"]].values

eps_values = [0.5, 0.7, 0.9, 1.1, 1.3, 1.5]

for eps in eps_values:

    print("\nTesting EPS:", eps)

    model = DBSCAN(
        eps=eps,
        min_samples=10,
        algorithm="kd_tree",
        n_jobs=1
    )

    labels = model.fit_predict(X)

    clusters = len(set(labels)) - (1 if -1 in labels else 0)
    noise = (labels == -1).sum()

    print("Number of clusters:", clusters)
    print("Noise points:", noise)

    non_noise = labels != -1

    if len(set(labels[non_noise])) >= 2:
        score = silhouette_score(
            X[non_noise],
            labels[non_noise],
            sample_size=min(3000, non_noise.sum()),
            random_state=42
        )
        print("Silhouette Score:", score)
    else:
        print("Silhouette Score: Not available")
