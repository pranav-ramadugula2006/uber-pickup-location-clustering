
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Get the main project directory
project_dir = Path(__file__).resolve().parent.parent
data_dir = project_dir / "data"

# Read cleaned dataset
df = pd.read_csv(data_dir / "uber_cleaned.csv")

df['Date/Time'] = pd.to_datetime(df['Date/Time'])

print("Dataset Shape:", df.shape)
print(df.head())

# Sample 100000 records for faster visualization
sample = df.sample(n=min(100000, len(df)), random_state=42)

plt.figure(figsize=(10, 7))

plt.scatter(
    sample['Lon'],
    sample['Lat'],
    s=1,
    alpha=0.3
)

plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.title("Uber Pickup Locations in NYC")

plt.show()

hour_counts = df['Hour'].value_counts().sort_index()

plt.figure(figsize=(10, 5))

sns.barplot(
    x=hour_counts.index,
    y=hour_counts.values
)

plt.xlabel("Hour of the Day")
plt.ylabel("Number of Pickups")
plt.title("Uber Pickups by Hour")

plt.xticks(range(24))

plt.show()

day_order = [
    'Monday', 'Tuesday', 'Wednesday',
    'Thursday', 'Friday', 'Saturday',
    'Sunday'
]

day_counts = df['DayOfWeek'].value_counts().reindex(day_order)

plt.figure(figsize=(10, 5))

sns.barplot(
    x=day_counts.index,
    y=day_counts.values
)

plt.xlabel("Day of Week")
plt.ylabel("Number of Pickups")
plt.title("Uber Pickups by Day of Week")

plt.xticks(rotation=30)

plt.show()

month_counts = df['Month'].value_counts().sort_index()

plt.figure(figsize=(10, 5))

sns.barplot(
    x=month_counts.index,
    y=month_counts.values
)

plt.xlabel("Month")
plt.ylabel("Number of Pickups")
plt.title("Uber Pickups by Month")

plt.show()

plt.figure(figsize=(10, 7))

plt.hist2d(
    df['Lon'],
    df['Lat'],
    bins=100,
    cmap='hot'
)

plt.colorbar(label="Pickup Density")

plt.xlabel("Longitude")
plt.ylabel("Latitude")

plt.title("Uber Pickup Density Heatmap")

plt.show()

base_counts = df['Base'].value_counts()

plt.figure(figsize=(9, 5))

sns.barplot(
    x=base_counts.index,
    y=base_counts.values
)

plt.xlabel("Uber Base")
plt.ylabel("Number of Pickups")

plt.title("Uber Pickups by Base")

plt.show()

print("\n========== EDA SUMMARY ==========")

print("\nMost Popular Pickup Hour:")
print(hour_counts.idxmax())

print("\nLeast Popular Pickup Hour:")
print(hour_counts.idxmin())

print("\nBusiest Day:")
print(day_counts.idxmax())

print("\nBusiest Month:")
print(month_counts.idxmax())

print("\nMost Active Uber Base:")
print(base_counts.idxmax())

print("\nEDA Completed Successfully!")
