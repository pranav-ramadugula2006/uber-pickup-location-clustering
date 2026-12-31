
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from pathlib import Path

# Get the main project directory
project_dir = Path(__file__).resolve().parent.parent

# Define project folders
data_dir = project_dir / "data"
visualization_dir = project_dir / "visualizations"

# Read clustering sample
df = pd.read_csv(data_dir / "uber_clustering_sample.csv")

X = df[['X_km', 'Y_km']]

print("Dataset Shape:", X.shape)

X_eval = X.sample(
    n=min(20000, len(X)),
    random_state=42
)

X_sil = X.sample(
    n=min(5000, len(X)),
    random_state=42
)

print("\nEvaluation Dataset:", X_eval.shape)
print("Silhouette Dataset:", X_sil.shape)

inertia_values = []
k_values = range(2, 11)

for k in k_values:

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    kmeans.fit(X_eval)

    inertia_values.append(kmeans.inertia_)

    print("K =", k,
          "Inertia =", kmeans.inertia_)


plt.figure(figsize=(9, 5))

plt.plot(
    list(k_values),
    inertia_values,
    marker='o'
)

plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")

plt.title("Elbow Method for Optimal K")

plt.xticks(list(k_values))
plt.grid(True)

plt.savefig(visualization_dir / "elbow_method.png")
plt.show()

silhouette_values = []

for k in k_values:

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = kmeans.fit_predict(X_sil)

    score = silhouette_score(
        X_sil,
        labels
    )

    silhouette_values.append(score)

    print("K =", k,
          "Silhouette Score =", score)


plt.figure(figsize=(9, 5))

plt.plot(
    list(k_values),
    silhouette_values,
    marker='o'
)

plt.xlabel("Number of Clusters (K)")
plt.ylabel("Silhouette Score")

plt.title("Silhouette Score for Different K Values")

plt.xticks(list(k_values))
plt.grid(True)

plt.savefig(visualization_dir / "silhouette_score.png")
plt.show()

best_index = np.argmax(silhouette_values)

best_k = list(k_values)[best_index]

print("\n================================")
print("BEST K BASED ON SILHOUETTE SCORE:", best_k)
print("BEST SILHOUETTE SCORE:",
      silhouette_values[best_index])
print("================================")
