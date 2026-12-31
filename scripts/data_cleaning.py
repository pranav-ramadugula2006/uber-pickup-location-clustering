
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Get the main project directory
project_dir = Path(__file__).resolve().parent.parent
data_dir = project_dir / "data"

# Read combined dataset
df = pd.read_csv(data_dir / "uber_combined.csv")

print("Original Dataset Shape:", df.shape)

print("\nFirst 5 Records:")
print(df.head())

print("\nDataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:")
print(df.duplicated().sum())

df.columns = df.columns.str.strip()

df = df.dropna()

print("\nShape After Removing Missing Values:")
print(df.shape)

df = df.drop_duplicates()

print("\nShape After Removing Duplicates:")
print(df.shape)

df['Date/Time'] = pd.to_datetime(
    df['Date/Time'],
    errors='coerce'
)

df = df.dropna(subset=['Date/Time'])

print("\nDate/Time Converted Successfully")

df['Lat'] = pd.to_numeric(
    df['Lat'],
    errors='coerce'
)

df['Lon'] = pd.to_numeric(
    df['Lon'],
    errors='coerce'
)

df = df.dropna(subset=['Lat', 'Lon'])

df = df[
    (df['Lat'] >= -90) &
    (df['Lat'] <= 90) &
    (df['Lon'] >= -180) &
    (df['Lon'] <= 180)
]

print("\nInvalid Coordinates Removed")

df = df[
    (df['Lat'] >= 40.4) &
    (df['Lat'] <= 41.0) &
    (df['Lon'] >= -74.3) &
    (df['Lon'] <= -73.6)
]

print("\nNYC Location Filtering Completed")

df['Hour'] = df['Date/Time'].dt.hour

df['Day'] = df['Date/Time'].dt.day

df['Month'] = df['Date/Time'].dt.month

df['DayOfWeek'] = df['Date/Time'].dt.day_name()

print("\nDate and Time Features Created")

print("\n========== FINAL DATASET ==========")

print("Final Shape:", df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:")
print(df.duplicated().sum())

print("\nFinal Dataset Preview:")
print(df.head())

plt.figure(figsize=(10, 7))

plt.scatter(
    df['Lon'],
    df['Lat'],
    s=0.5,
    alpha=0.3
)

plt.xlabel("Longitude")
plt.ylabel("Latitude")

plt.title("Uber Pickup Locations in New York City")

plt.show()

# Save cleaned dataset inside the data folder
df.to_csv(data_dir / "uber_cleaned.csv", index=False)

print("\nData Cleaning Completed Successfully!")

print("Saved File:", data_dir / "uber_cleaned.csv")
