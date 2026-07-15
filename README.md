# Wholesale Customer Segmentation — K-Means vs DBSCAN

Segments wholesale distribution clients into behavioral groups based on their annual spending
across six product categories (Fresh, Milk, Grocery, Frozen, Detergents/Paper, Delicassen), using
and comparing **K-Means** and **DBSCAN** clustering, then deploys the result as an interactive
Streamlit app.

## Dataset

`Wholesale_customers_data.csv` — 440 wholesale clients, 8 columns:

| Column | Description |
|---|---|
| `Channel` | 1 = Horeca (hotel/restaurant/cafe), 2 = Retail |
| `Region` | 1 = Lisbon, 2 = Oporto, 3 = Other Region |
| `Fresh`, `Milk`, `Grocery`, `Frozen`, `Detergents_Paper`, `Delicassen` | Annual spending (monetary units) per category |

Source: UCI Machine Learning Repository / Kaggle "Wholesale customers Data Set".

## Project Structure

```
.
├── kmeans_dbscan_wholesale_segmentation.ipynb   # Full analysis notebook
├── Wholesale_customers_data.csv                 # Raw dataset
├── app.py                                       # Streamlit deployment app
├── requirements.txt
├── README.md
└── models/
    └── wholesale_segmentation_model.joblib      # Single saved bundle (pipeline + model + labels)
```

## What's in the Notebook

1. **EDA** — structure, missing values, duplicates, statistics, distributions, outlier detection
   (IQR), and correlation analysis.
2. **Feature selection** — the six spending categories are used for clustering; `Channel` and
   `Region` are kept aside for profiling/validation, not used as clustering inputs.
3. **Preprocessing** — `log1p` transform to correct heavy right-skew, followed by
   `StandardScaler`.
4. **K-Means**, tuned with `GridSearchCV` (`k = 2..10`) using a custom Silhouette-based scorer.
5. **DBSCAN**, tuned with a custom grid search over `eps` and `min_samples`, scored with
   Silhouette Score, Davies-Bouldin Index, and Calinski-Harabasz Score.
6. **Model comparison** — metrics table and PCA-projected scatter plots for both models.
7. **Cluster profiling & labeling** — average spending per cluster, translated into
   business-friendly segment names.
8. **Deployment prep** — since scikit-learn's DBSCAN has no `.predict()` for new data, a
   `KNeighborsClassifier` surrogate is trained on DBSCAN's own cluster assignments so the app can
   score one new client at a time. Everything (log transform → scaler → surrogate classifier) is
   bundled into one `sklearn.Pipeline`.
9. Final bundle saved as **one** `.joblib` file: `models/wholesale_segmentation_model.joblib`,
   containing the pipeline, the cluster label mapping, and feature metadata.

## Running the Notebook

```bash
pip install -r requirements.txt
jupyter notebook kmeans_dbscan_wholesale_segmentation.ipynb
```

## Running the App

```bash
pip install -r requirements.txt
streamlit run app.py
```

Enter a client's spending in each category and click **Predict Segment** to see their labeled
cluster and a short explanation.

## Notes on Methodology

- **No data leakage:** clustering is unsupervised and uses the full feature set consistently; the
  deployment surrogate classifier is trained only on the labels DBSCAN itself produced from the
  same data — it does not introduce any external target or information not already used to fit
  DBSCAN.
- **Single artifact:** the saved `.joblib` file contains everything the app needs (preprocessing,
  model, label mapping) — no separate scaler or model files to keep in sync.
- **Why a surrogate classifier for DBSCAN:** DBSCAN is a batch clustering algorithm with no native
  way to classify a single new point after the fact. Training a fast classifier on its own output
  labels is the standard way to make a density-based clustering result servable in production.
