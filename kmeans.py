
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Generate Dataset
X, y = make_blobs(
    n_samples=300,
    centers=3,
    cluster_std=0.60,
    random_state=42
)

# Feature Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Create KMeans Model
kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

# Train Model and Predict Clusters
y_pred = kmeans.fit_predict(X_scaled)

# Model Evaluation
print("K-Means Clustering Results")
print("Number of Clusters:", kmeans.n_clusters)
print("Inertia:", kmeans.inertia_)
print("Silhouette Score:", silhouette_score(X_scaled, y_pred))

# Cluster Centers
print("\nCluster Centers:")
print(scaler.inverse_transform(kmeans.cluster_centers_))

# Visualization
plt.figure(figsize=(8, 5))

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=y_pred,
    cmap="viridis",
    s=40
)

plt.scatter(
    scaler.inverse_transform(kmeans.cluster_centers_)[:, 0],
    scaler.inverse_transform(kmeans.cluster_centers_)[:, 1],
    color="red",
    marker="X",
    s=200,
    label="Centroids"
)

plt.title("K-Means Clustering")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.show()
