"""
Phase 1: Data Preprocessing & Exploratory Data Analysis
CS33002 - Applications Development Laboratory
California Housing Dataset
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pickle
import os

# ─────────────────────────────────────────
# 1. LOAD DATASET
# ─────────────────────────────────────────
print("=" * 60)
print("PHASE 1: DATA PREPROCESSING & EDA")
print("=" * 60)

try:
    data = fetch_california_housing()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target, name='MedHouseVal')
    print("Loaded real California Housing dataset.")
except Exception:
    print("Could not fetch from internet. Using pre-generated dataset.")
    with open('models/raw_data.pkl', 'rb') as f:
        raw = pickle.load(f)
    X = pd.DataFrame(raw['X'], columns=raw['feature_names'])
    y = pd.Series(raw['y'], name='MedHouseVal')

print(f"\nDataset shape: {X.shape}")
print(f"Features: {list(X.columns)}")
print(f"\nFirst 5 rows:\n{X.head()}")
print(f"\nBasic Statistics:\n{X.describe()}")
print(f"\nMissing Values:\n{X.isnull().sum()}")
print("\nNo missing values found - California Housing dataset is clean.")

# ─────────────────────────────────────────
# 2. FIXED TRAIN / VALIDATION / TEST SPLIT
# ─────────────────────────────────────────
# Step 1: split off 70% train, 30% temp
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=42
)
# Step 2: split temp equally into validation (15%) and test (15%)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42
)

print(f"\nData Split:")
print(f"  Training set:   {X_train.shape[0]} samples ({X_train.shape[0]/len(X)*100:.1f}%)")
print(f"  Validation set: {X_val.shape[0]}  samples ({X_val.shape[0]/len(X)*100:.1f}%)")
print(f"  Test set:       {X_test.shape[0]}  samples ({X_test.shape[0]/len(X)*100:.1f}%)")

# ─────────────────────────────────────────
# 3. FEATURE SCALING (fit on TRAIN only)
# ─────────────────────────────────────────
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled   = scaler.transform(X_val)
X_test_scaled  = scaler.transform(X_test)

print("\nFeature scaling applied using StandardScaler (fit on training set only).")

# ─────────────────────────────────────────
# 4. CLASSIFICATION LABELS (derived)
# ─────────────────────────────────────────
# Thresholds computed from TRAINING SET only
low_thresh  = y_train.quantile(0.33)
high_thresh = y_train.quantile(0.67)

def make_labels(y_series, low, high):
    labels = pd.cut(y_series,
                    bins=[-np.inf, low, high, np.inf],
                    labels=[0, 1, 2])
    return labels.astype(int)

y_train_cls = make_labels(y_train, low_thresh, high_thresh)
y_val_cls   = make_labels(y_val,   low_thresh, high_thresh)
y_test_cls  = make_labels(y_test,  low_thresh, high_thresh)

print(f"\nClassification thresholds (from training set):")
print(f"  Low  (class 0): MedHouseVal <= {low_thresh:.3f}")
print(f"  Med  (class 1): {low_thresh:.3f} < MedHouseVal <= {high_thresh:.3f}")
print(f"  High (class 2): MedHouseVal > {high_thresh:.3f}")
print(f"\nClass distribution in training set:\n{y_train_cls.value_counts().sort_index()}")

# ─────────────────────────────────────────
# 5. VISUALIZATIONS (training data only)
# ─────────────────────────────────────────
os.makedirs('plots', exist_ok=True)

# A) Histogram of MedInc
fig, ax = plt.subplots(figsize=(8, 5))
ax.hist(X_train['MedInc'], bins=40, color='steelblue', edgecolor='white', alpha=0.85)
ax.set_xlabel('Median Income (in $10,000s)', fontsize=12)
ax.set_ylabel('Frequency', fontsize=12)
ax.set_title('Distribution of Median Income (Training Set)', fontsize=14, fontweight='bold')
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('plots/histogram_medinc.png', dpi=150)
plt.close()
print("\nSaved: plots/histogram_medinc.png")

# B) Scatter plot: MedInc vs MedHouseVal
fig, ax = plt.subplots(figsize=(8, 5))
sc = ax.scatter(X_train['MedInc'], y_train, alpha=0.3, c=y_train,
                cmap='viridis', s=8)
plt.colorbar(sc, ax=ax, label='Median House Value ($100,000s)')
ax.set_xlabel('Median Income ($10,000s)', fontsize=12)
ax.set_ylabel('Median House Value ($100,000s)', fontsize=12)
ax.set_title('Median Income vs. Median House Value (Training Set)', fontsize=14, fontweight='bold')
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('plots/scatter_medinc_vs_value.png', dpi=150)
plt.close()
print("Saved: plots/scatter_medinc_vs_value.png")

# C) Correlation heatmap
train_df = X_train.copy()
train_df['MedHouseVal'] = y_train.values
corr = train_df.corr()

fig, ax = plt.subplots(figsize=(10, 8))
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdYlGn',
            center=0, ax=ax, linewidths=0.5,
            annot_kws={'size': 9})
ax.set_title('Feature Correlation Heatmap (Training Set)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('plots/correlation_heatmap.png', dpi=150)
plt.close()
print("Saved: plots/correlation_heatmap.png")

# D) Box plots of all features
fig, axes = plt.subplots(2, 4, figsize=(16, 8))
axes = axes.flatten()
for i, col in enumerate(X_train.columns):
    axes[i].boxplot(X_train[col], patch_artist=True,
                    boxprops=dict(facecolor='steelblue', alpha=0.7))
    axes[i].set_title(col, fontsize=11)
    axes[i].grid(axis='y', alpha=0.3)
plt.suptitle('Box Plots of All Features (Training Set)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('plots/boxplots_features.png', dpi=150)
plt.close()
print("Saved: plots/boxplots_features.png")

# ─────────────────────────────────────────
# 6. SAVE PROCESSED DATA
# ─────────────────────────────────────────
processed = {
    'X_train': X_train, 'X_val': X_val, 'X_test': X_test,
    'y_train': y_train, 'y_val': y_val, 'y_test': y_test,
    'X_train_scaled': X_train_scaled,
    'X_val_scaled':   X_val_scaled,
    'X_test_scaled':  X_test_scaled,
    'y_train_cls': y_train_cls,
    'y_val_cls':   y_val_cls,
    'y_test_cls':  y_test_cls,
    'scaler': scaler,
    'feature_names': list(X.columns),
    'low_thresh': low_thresh,
    'high_thresh': high_thresh,
}

os.makedirs('models', exist_ok=True)
with open('models/processed_data.pkl', 'wb') as f:
    pickle.dump(processed, f)

print("\nAll processed data saved to models/processed_data.pkl")
print("\nPhase 1 Complete!")
