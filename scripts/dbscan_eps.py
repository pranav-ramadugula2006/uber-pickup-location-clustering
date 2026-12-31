
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.neighbors import NearestNeighbors
from pathlib import Path

# Get the main project directory
project_dir = Path(__file__).resolve().parent.parent
data_dir = project_dir / "data"

# Read clustering sample
df = pd.read_csv(data_dir / "uber_clustering_sample.csv")

X = df[["X_km", "Y_km"]].values

neighbors = NearestNeighbors(n_neighbors=10)

neighbors.fit(X)

distances, indices = neighbors.kneighbors(X)

k_distances = np.sort(distances[:, -1])

plt.figure(figsize=(10, 6))

plt.plot(k_distances)

plt.title("K-Distance Graph for DBSCAN")

plt.xlabel("Points sorted by distance")

plt.ylabel("Distance to 10th nearest neighbour (km)")

plt.grid(True)

plt.show()
