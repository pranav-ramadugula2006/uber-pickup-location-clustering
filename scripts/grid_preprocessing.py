
import pandas as pd
import numpy as np
from pathlib import Path

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"

# Reference coordinates
lat0 = 40.7
lon0 = -74.0

# Grid settings
grid_size = 0.1
chunk_size = 200000

partial_grids = []
processed_records = 0

# Process data in chunks
for chunk in pd.read_csv(
    DATA_DIR / "uber_cleaned.csv",
    usecols=["Lat", "Lon"],
    chunksize=chunk_size
):

    chunk = chunk.dropna(subset=["Lat", "Lon"])

    processed_records += len(chunk)

    # Convert latitude and longitude to approximate kilometre coordinates
    x = (
        (chunk["Lon"].to_numpy() - lon0)
        * 111.32
        * np.cos(np.radians(lat0))
    )

    y = (
        (chunk["Lat"].to_numpy() - lat0)
        * 111.32
    )

    # Assign grid coordinates
    gx = np.floor(x / grid_size).astype(np.int32)
    gy = np.floor(y / grid_size).astype(np.int32)

    temp = pd.DataFrame({
        "gx": gx,
        "gy": gy
    })

    # Count pickups in each grid cell
    counts = (
        temp.groupby(["gx", "gy"])
        .size()
        .reset_index(name="pickup_count")
    )

    partial_grids.append(counts)

    print("Processed records:", processed_records)

# Combine all partial grid results
grid_df = pd.concat(partial_grids, ignore_index=True)

# Aggregate duplicate grid cells
grid_df = (
    grid_df.groupby(["gx", "gy"], as_index=False)["pickup_count"]
    .sum()
)

# Calculate grid-cell centre coordinates
grid_df["X_km"] = (grid_df["gx"] + 0.5) * grid_size
grid_df["Y_km"] = (grid_df["gy"] + 0.5) * grid_size

# Save the final grid dataset
grid_df.to_csv(
    DATA_DIR / "uber_grid_data.csv",
    index=False
)

print("\nGrid preprocessing completed!")
print("Total pickup records processed:", processed_records)
print("Total grid cells:", len(grid_df))
print("Total pickups in grid:", grid_df["pickup_count"].sum())
