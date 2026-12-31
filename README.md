# Uber Pickup Location Clustering Analysis

## Project Overview

This project analyses Uber pickup location data to identify geographical patterns and high-demand pickup zones using unsupervised machine learning techniques.

The objective is to explore how clustering algorithms can group pickup locations, identify concentrated demand areas, and provide insights that could support location-based operational planning.

## Business Objectives

- Identify high-density Uber pickup areas.
- Discover geographical patterns in pickup demand.
- Compare different clustering approaches.
- Evaluate clustering performance using suitable metrics.
- Explore how clustering results can support operational and resource-allocation decisions.

## Dataset

The project uses the Uber pickup dataset containing trip pickup timestamps and geographical coordinates.
The dataset includes:

- Pickup date and time
- Latitude
- Longitude
- Base information

The original monthly datasets were combined, cleaned, and prepared before applying clustering algorithms.

The combined dataset contains approximately 4.53 million records.

After preprocessing, approximately 4.43 million valid records were retained.

### Dataset Source

The dataset was originally released by FiveThirtyEight following a Freedom of Information request to the NYC Taxi & Limousine Commission (TLC).

Source: [Uber Pickups in New York City – Kaggle](https://www.kaggle.com/datasets/fivethirtyeight/uber-pickups-in-new-york-city)

Original data repository: [FiveThirtyEight Uber TLC FOIL Response](https://github.com/fivethirtyeight/uber-tlc-foil-response)

The project uses the six monthly CSV files covering April to September 2014.

## Tools and Technologies

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- SciPy

## Methodology

### 1. Data Cleaning and Preprocessing

- Combined the monthly datasets.
- Checked and handled missing or invalid records.
- Removed duplicate and invalid geographical records.
- Prepared latitude and longitude values for clustering.
- Created cleaned and processed datasets.

### 2. Exploratory Data Analysis

- Examined pickup-location distributions.
- Analysed geographical concentration patterns.
- Prepared visualizations to understand pickup activity.

### 3. K-Means Clustering

Applied K-Means to group pickup locations into clusters.

The optimal number of clusters was explored using the Elbow Method and Silhouette Score.

The final K-Means model used two clusters and achieved a silhouette score of approximately 0.654.

### 4. DBSCAN Clustering

Applied DBSCAN to identify geographically dense pickup regions and detect noise points.

The clustering approach was evaluated using a representative sample of the dataset.

### 5. Grid-Based Weighted DBSCAN

Used spatial grid aggregation to reduce computational requirements when processing the large dataset.

Weighted DBSCAN was then applied to account for the number of pickups represented by each grid cell.

The final grid-based analysis produced:

- 54,144 spatial grid cells.
- 9 identified clusters.
- 89 noise cells.
- 101 pickup records represented by noise cells.

## Results and Evaluation

The project explores three clustering approaches:

- K-Means clustering.
- Conventional DBSCAN.
- Grid-based Weighted DBSCAN.

### K-Means Results

- Number of clusters: 2
- Silhouette Score: Approximately 0.654

### Conventional DBSCAN Results

- Number of clusters: 7
- Noise observations: 304
- Sample size: 20,000 observations.

### Weighted DBSCAN Results

- Grid cells processed: 54,144
- Number of clusters: 9
- Noise cells: 89
- Pickup records represented by noise cells: 101
- Noise percentage: Approximately 0.0023%

The results demonstrate how spatial aggregation and weighted clustering can be used to analyse large geographical datasets while reducing computational requirements.

## Project Structure

```text
ML_project/
│
├── data/
├── scripts/
├── results/
├── visualizations/
├── screenshots/
├── reports/
│
├── README.md
├── requirements.txt
└── .gitignore
```

## How to Run

1. Clone the repository.

2. Install the required Python libraries:

```bash
pip install -r requirements.txt
```

3. Download the six Uber pickup CSV files covering April to September 2014 from the dataset source and place them inside the `data/` directory.

4. Open a terminal in the main project directory.

5. Run the data preparation scripts in order:

```bash
python scripts/data_combine.py
python scripts/data_cleaning.py
python scripts/feature_selection.py
```

6. Run the exploratory analysis and clustering scripts:

```bash
python scripts/data_eda.py
python scripts/find_optimal_k.py
python scripts/k_means_clustering.py
python scripts/dbscan_clustering.py
```

7. Run the grid-based analysis:

```bash
python scripts/grid_preprocessing.py
python scripts/grid_dbscan.py
python scripts/dbscan_final.py
```

8. Run the fair comparison:

```bash
python scripts/fair_comparison.py
```

The `dbscan_eps.py`, `dbscan_tuning.py`, and `dbscan_100k_optimized.py` scripts contain additional DBSCAN exploration and experiments.

Generated result files are saved in the `results/` directory, and visualizations are saved in the `visualizations/` directory.

## Key Learning Outcomes

- Working with large-scale geographical datasets.
- Applying unsupervised machine learning algorithms.
- Understanding the strengths and limitations of K-Means and DBSCAN.
- Using spatial aggregation to improve computational efficiency.
- Comparing clustering techniques for real-world analytical problems.

## Limitations and Future Improvements

- Explore additional clustering algorithms such as HDBSCAN.
- Investigate more efficient approaches for processing large spatial datasets.
- Incorporate temporal patterns to understand how pickup demand changes over time.
- Explore more detailed evaluation of identified pickup zones.

## Author

**Sai Pranav**