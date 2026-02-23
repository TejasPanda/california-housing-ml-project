"""
Phase 2: Regression Analysis (Improved)
CS33002 - Applications Development Laboratory
California Housing Dataset
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pickle
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

print("=" * 60)
print("PHASE 2: REGRESSION ANALYSIS (IMPROVED)")
print("=" * 60)

# Load processed data
with open('models/processed_data.pkl', 'rb') as f:
    d = pickle.load(f)

X_train_s = d['X_train_scaled']
X_val_s   = d['X_val_scaled']
X_test_s  = d['X_test_scaled']
y_train   = d['y_train']
y_val     = d['y_val']
y_test    = d['y_test']
features  = d['feature_names']

# ─────────────────────────────────────────
# 2.1 SIMPLE LINEAR REGRESSION (MedInc only)
# ─────────────────────────────────────────
print("\n--- Simple Linear Regression (Feature: MedInc) ---")
medinc_idx = features.index('MedInc')

slr = LinearRegression()
slr.fit(X_train_s[:, [medinc_idx]], y_train)

slr_test_pred = slr.predict(X_test_s[:, [medinc_idx]])
slr_test_r2  = r2_score(y_test, slr_test_pred)
slr_test_mse = mean_squared_error(y_test, slr_test_pred)
slr_test_mae = mean_absolute_error(y_test, slr_test_pred)

print(f"Test R²:  {slr_test_r2:.4f}")
print(f"Test MSE: {slr_test_mse:.4f}")
print(f"Test MAE: {slr_test_mae:.4f}")

# ─────────────────────────────────────────
# 2.2 MULTIPLE LINEAR REGRESSION (Baseline)
# ─────────────────────────────────────────
print("\n--- Multiple Linear Regression (Baseline) ---")

mlr = LinearRegression()
mlr.fit(X_train_s, y_train)

mlr_test_pred = mlr.predict(X_test_s)
mlr_test_r2  = r2_score(y_test, mlr_test_pred)
mlr_test_mse = mean_squared_error(y_test, mlr_test_pred)
mlr_test_mae = mean_absolute_error(y_test, mlr_test_pred)

print(f"Test R²:  {mlr_test_r2:.4f}")
print(f"Test MSE: {mlr_test_mse:.4f}")
print(f"Test MAE: {mlr_test_mae:.4f}")

# ─────────────────────────────────────────
# 2.3 POLYNOMIAL RIDGE REGRESSION (Improved)
# ─────────────────────────────────────────
print("\n--- Polynomial Ridge Regression (Degree=2) ---")

poly = PolynomialFeatures(degree=2, include_bias=False)

X_train_poly = poly.fit_transform(X_train_s)
X_val_poly   = poly.transform(X_val_s)
X_test_poly  = poly.transform(X_test_s)

best_model = None
best_val_r2 = -np.inf
best_alpha = None

for alpha in [0.1, 1.0, 10.0, 50.0]:
    ridge = Ridge(alpha=alpha)
    ridge.fit(X_train_poly, y_train)

    val_pred = ridge.predict(X_val_poly)
    val_r2 = r2_score(y_val, val_pred)

    print(f"alpha={alpha}: Validation R² = {val_r2:.4f}")

    if val_r2 > best_val_r2:
        best_val_r2 = val_r2
        best_model = ridge
        best_alpha = alpha

print(f"\nBest alpha: {best_alpha}")
print(f"Best Validation R²: {best_val_r2:.4f}")

poly_test_pred = best_model.predict(X_test_poly)

poly_test_r2  = r2_score(y_test, poly_test_pred)
poly_test_mse = mean_squared_error(y_test, poly_test_pred)
poly_test_mae = mean_absolute_error(y_test, poly_test_pred)

print("\nPolynomial Ridge Test Performance:")
print(f"Test R²:  {poly_test_r2:.4f}")
print(f"Test MSE: {poly_test_mse:.4f}")
print(f"Test MAE: {poly_test_mae:.4f}")

# ─────────────────────────────────────────
# COMPARISON PLOT
# ─────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8,5))

models = ['Simple LR', 'MLR', 'Poly Ridge']
r2s = [slr_test_r2, mlr_test_r2, poly_test_r2]

ax.bar(models, r2s)
ax.set_ylim(0,1)
ax.set_ylabel("Test R²")
ax.set_title("Regression Model Comparison (Improved)")
plt.tight_layout()
plt.savefig('plots/regression_improved_comparison.png', dpi=150)
plt.close()

print("Saved: plots/regression_improved_comparison.png")

# Save best regression model
with open('models/poly_ridge_model.pkl', 'wb') as f:
    pickle.dump({
        'model': best_model,
        'poly': poly
    }, f)

print("\nPhase 2 Complete!")
