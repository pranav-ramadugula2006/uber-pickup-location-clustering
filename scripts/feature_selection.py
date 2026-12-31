import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from pathlib import Path

# Get the main project directory
project_dir = Path(__file__).resolve().parent.parent
data_dir = project_dir / "data"

# Read cleaned dataset
df = pd.read_csv(data_dir / "uber_cleaned.csv")

print("Original Dataset Shape:", df.shape)

X = df[['Lat', 'Lon']]

print("\nSelected Features:")
print(X.head())

print("\nFeature Shape:", X.shape)

X_sample = X.sample(
    n=min(100000, len(X)),
    random_state=42
)

print("\nSample Dataset Shape:", X_sample.shape)

lat0 = X_sample['Lat'].mean()
lon0 = X_sample['Lon'].mean()

X_prepared = pd.DataFrame()

X_prepared['X_km'] = (
    (X_sample['Lon'] - lon0)
    * 111.32
    * np.cos(np.radians(lat0))
)

X_prepared['Y_km'] = (
    (X_sample['Lat'] - lat0)
    * 111.32
)

X_prepared['Lat'] = X_sample['Lat'].values
X_prepared['Lon'] = X_sample['Lon'].values

print("\nPrepared Dataset:")
print(X_prepared.head())

plt.figure(figsize=(10, 5))

plt.scatter(
    X_prepared['X_km'],
    X_prepared['Y_km'],
    s=1,
    alpha=0.3
)

plt.xlabel("Distance East-West (km)")
plt.ylabel("Distance North-South (km)")

plt.title("Prepared Uber Pickup Locations")

plt.show()

# Save clustering sample inside the data folder
output_path = data_dir / "uber_clustering_sample.csv"

X_prepared.to_csv(
    output_path,
    index=False
)

print("\nFeature Selection Completed!")
print("Saved as:", output_path)
