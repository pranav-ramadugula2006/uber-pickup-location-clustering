
import pandas as pd
import glob
from pathlib import Path
import os

# Get the main project directory
project_dir = Path(__file__).resolve().parent.parent

# Folder containing the six raw CSV files
folder_path = project_dir / "data"

# Find all Uber CSV files
files = glob.glob(
    str(folder_path / "uber-raw-data-*.csv")
)

# Read and combine all files
dataframes = []

for file in files:
    print("Reading:", file)

    df = pd.read_csv(file)
    dataframes.append(df)

# Combine datasets
uber_df = pd.concat(dataframes, ignore_index=True)

# Display information
print("\nCombined Dataset")
print(uber_df.head())

print("\nTotal Records:", len(uber_df))
print("Total Columns:", len(uber_df.columns))

# Save combined dataset inside data folder
output_path = folder_path / "uber_combined.csv"
uber_df.to_csv(output_path, index=False)

print("\nCombined dataset saved successfully!")
