"""
Phase 6: Clustering & PCA (Final Improved Version)
CS33002 - Applications Development Laboratory
California Housing Dataset
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pickle
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

print("=" * 60)
print("PHASE 6: CLUSTERING & PCA (FINAL)")
print("=" * 60)

# --------------------------------------------------
# Load processed data
# --------------------------------------------------

with open('models/processed_data.pkl', 'rb') as f:
    d = pickle.load(f)

X_train_s = d['X_train_scaled']
scaler = d['scaler']
feature_names = d['feature_names']

# --------------------------------------------------
# OUTLIER REMOVAL (Very Important Fix)
# --------------------------------------------------

print("\n--- Removing Extreme Outliers Before Clustering ---")

# Remove samples where any feature has |z| > 4
z_threshold = 4
mask = np.all(np.abs(X_train_s) < z_threshold, axis=1)
X_clean = X_train_s[mask]

print(f"Original training samples: {X_train_s.shape[0]}")
print(f"After outlier removal:     {X_clean.shape[0]}")
print(f"Removed samples:           {X_train_s.shape[0] - X_clean.shape[0]}")

# --------------------------------------------------
# 6.1 K-MEANS CLUSTERING
# --------------------------------------------------

print("\n--- K-Means Clustering ---")

k_values = [2, 3, 4, 5, 6]
best_k = None
best_score = -1
silhouette_scores = []
inertias = []

for k in k_values:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_clean)

    score = silhouette_score(X_clean, labels)
    silhouette_scores.append(score)
    inertias.append(kmeans.inertia_)

    print(f"k={k}: Silhouette = {score:.4f} | Inertia = {kmeans.inertia_:.2f}")

    if score > best_score:
        best_score = score
        best_k = k

print(f"\nBest k based on silhouette score: {best_k}")
print(f"Best silhouette score: {best_score:.4f}")

# Final model
kmeans_final = KMeans(n_clusters=best_k, random_state=42, n_init=10)
cluster_labels = kmeans_final.fit_predict(X_clean)

# --------------------------------------------------
# 6.2 CLUSTER ANALYSIS
# --------------------------------------------------

print("\n--- Cluster Size Distribution ---")
cluster_counts = pd.Series(cluster_labels).value_counts().sort_index()
for cluster_id, count in cluster_counts.items():
    print(f"Cluster {cluster_id}: {count} samples")

print("\n--- Cluster Centers (Original Feature Scale) ---")

centers_scaled = kmeans_final.cluster_centers_
centers_original = scaler.inverse_transform(centers_scaled)

centers_df = pd.DataFrame(centers_original, columns=feature_names)
print(centers_df.round(3))

# --------------------------------------------------
# 6.3 PCA FOR VISUALIZATION
# --------------------------------------------------

print("\n--- PCA Dimensionality Reduction ---")

pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_clean)

explained_var = pca.explained_variance_ratio_
total_explained = np.sum(explained_var)

print(f"Explained variance (PC1): {explained_var[0]:.4f}")
print(f"Explained variance (PC2): {explained_var[1]:.4f}")
print(f"Total explained variance (2 PCs): {total_explained:.4f}")

# --------------------------------------------------
# 6.4 PLOTS
# --------------------------------------------------

# PCA cluster visualization
plt.figure(figsize=(8, 6))
scatter = plt.scatter(
    X_pca[:, 0],
    X_pca[:, 1],
    c=cluster_labels,
    cmap='viridis',
    s=10,
    alpha=0.7
)
plt.title(f'K-Means Clusters (k={best_k}) — PCA Projection',
          fontsize=13, fontweight='bold')
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.colorbar(scatter, label='Cluster')
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('plots/kmeans_pca_clusters.png', dpi=150)
plt.close()
print("Saved: plots/kmeans_pca_clusters.png")

# Elbow plot
plt.figure(figsize=(7, 5))
plt.plot(k_values, inertias, marker='o')
plt.title('Elbow Method for Optimal k', fontsize=13, fontweight='bold')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Inertia')
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('plots/kmeans_elbow_plot.png', dpi=150)
plt.close()
print("Saved: plots/kmeans_elbow_plot.png")

# Silhouette plot
plt.figure(figsize=(7, 5))
plt.plot(k_values, silhouette_scores, marker='o')
plt.title('Silhouette Score vs k', fontsize=13, fontweight='bold')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Silhouette Score')
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('plots/kmeans_silhouette_plot.png', dpi=150)
plt.close()
print("Saved: plots/kmeans_silhouette_plot.png")

# --------------------------------------------------
# 6.5 Save Model & Results
# --------------------------------------------------

with open('models/kmeans_model.pkl', 'wb') as f:
    pickle.dump(kmeans_final, f)

clustering_results = {
    'best_k': best_k,
    'silhouette_score': best_score,
    'cluster_sizes': cluster_counts.to_dict(),
    'cluster_centers_original_scale': centers_df.to_dict(),
    'explained_variance_ratio': explained_var.tolist(),
    'total_explained_variance': float(total_explained)
}

with open('models/clustering_results.pkl', 'wb') as f:
    pickle.dump(clustering_results, f)

print("\nPhase 6 Complete!")