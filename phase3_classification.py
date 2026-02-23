"""
Phase 3: Classification Models
CS33002 - Applications Development Laboratory
California Housing Dataset
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             classification_report, ConfusionMatrixDisplay)

print("=" * 60)
print("PHASE 3: CLASSIFICATION MODELS")
print("=" * 60)

with open('models/processed_data.pkl', 'rb') as f:
    d = pickle.load(f)

X_train_s  = d['X_train_scaled']
X_val_s    = d['X_val_scaled']
X_test_s   = d['X_test_scaled']
y_train_c  = d['y_train_cls']
y_val_c    = d['y_val_cls']
y_test_c   = d['y_test_cls']
class_names = ['Low', 'Medium', 'High']

results = {}

# ─────────────────────────────────────────
# 3.1 LOGISTIC REGRESSION
# ─────────────────────────────────────────
print("\n--- Logistic Regression ---")
# Tune C on validation set
best_lr, best_lr_acc = None, 0
for C in [0.01, 0.1, 1.0, 10.0]:
    lr = LogisticRegression(C=C, max_iter=1000, random_state=42)
    lr.fit(X_train_s, y_train_c)
    acc = accuracy_score(y_val_c, lr.predict(X_val_s))
    print(f"  C={C:5}: Val Acc = {acc:.4f}")
    if acc > best_lr_acc:
        best_lr_acc = acc
        best_lr = lr

lr_test_pred = best_lr.predict(X_test_s)
lr_acc  = accuracy_score(y_test_c, lr_test_pred)
results['Logistic Regression'] = {'acc': lr_acc, 'pred': lr_test_pred}
print(f"\n  Best C={best_lr.C} | Test Accuracy: {lr_acc:.4f}")
print(f"\n  Classification Report (Test Set):")
print(classification_report(y_test_c, lr_test_pred, target_names=class_names))

# ─────────────────────────────────────────
# 3.2 DECISION TREE
# ─────────────────────────────────────────
print("\n--- Decision Tree Classifier ---")
best_dt, best_dt_acc = None, 0
for depth in [3, 5, 8, 10, None]:
    dt = DecisionTreeClassifier(max_depth=depth, random_state=42)
    dt.fit(X_train_s, y_train_c)
    acc = accuracy_score(y_val_c, dt.predict(X_val_s))
    print(f"  max_depth={str(depth):5}: Val Acc = {acc:.4f}")
    if acc > best_dt_acc:
        best_dt_acc = acc
        best_dt = dt

dt_test_pred = best_dt.predict(X_test_s)
dt_acc = accuracy_score(y_test_c, dt_test_pred)
results['Decision Tree'] = {'acc': dt_acc, 'pred': dt_test_pred}
print(f"\n  Best max_depth={best_dt.max_depth} | Test Accuracy: {dt_acc:.4f}")
print(f"\n  Classification Report (Test Set):")
print(classification_report(y_test_c, dt_test_pred, target_names=class_names))

# ─────────────────────────────────────────
# 3.3 RANDOM FOREST
# ─────────────────────────────────────────
print("\n--- Random Forest Classifier ---")
best_rf, best_rf_acc = None, 0
for n in [50, 100, 200]:
    rf = RandomForestClassifier(n_estimators=n, random_state=42, n_jobs=-1)
    rf.fit(X_train_s, y_train_c)
    acc = accuracy_score(y_val_c, rf.predict(X_val_s))
    print(f"  n_estimators={n:3}: Val Acc = {acc:.4f}")
    if acc > best_rf_acc:
        best_rf_acc = acc
        best_rf = rf

rf_test_pred = best_rf.predict(X_test_s)
rf_acc = accuracy_score(y_test_c, rf_test_pred)
results['Random Forest'] = {'acc': rf_acc, 'pred': rf_test_pred}
print(f"\n  Best n_estimators={best_rf.n_estimators} | Test Accuracy: {rf_acc:.4f}")
print(f"\n  Classification Report (Test Set):")
print(classification_report(y_test_c, rf_test_pred, target_names=class_names))

# ─────────────────────────────────────────
# PLOTS
# ─────────────────────────────────────────

# Confusion matrices for all three
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
model_data = [
    ('Logistic Regression', lr_test_pred, lr_acc),
    ('Decision Tree',       dt_test_pred, dt_acc),
    ('Random Forest',       rf_test_pred, rf_acc),
]
for ax, (name, pred, acc) in zip(axes, model_data):
    cm = confusion_matrix(y_test_c, pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=class_names)
    disp.plot(ax=ax, colorbar=False, cmap='Blues')
    ax.set_title(f'{name}\nTest Accuracy: {acc:.3f}', fontsize=12, fontweight='bold')

plt.suptitle('Confusion Matrices — Classification Models (Test Set)',
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('plots/classification_confusion_matrices.png', dpi=150)
plt.close()
print("\nSaved: plots/classification_confusion_matrices.png")

# Accuracy comparison bar chart
fig, ax = plt.subplots(figsize=(8, 5))
model_names = list(results.keys())
accs = [results[m]['acc'] for m in model_names]
bars = ax.bar(model_names, accs,
              color=['#4C72B0', '#DD8452', '#55A868'],
              edgecolor='gray', width=0.5)
ax.set_ylim(0, 1.05)
ax.set_ylabel('Accuracy', fontsize=12)
ax.set_title('Classification Models — Test Set Accuracy Comparison',
             fontsize=13, fontweight='bold')
for bar, acc in zip(bars, accs):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
            f'{acc:.3f}', ha='center', fontsize=12, fontweight='bold')
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('plots/classification_accuracy_comparison.png', dpi=150)
plt.close()
print("Saved: plots/classification_accuracy_comparison.png")

# Feature importance from Random Forest
fig, ax = plt.subplots(figsize=(9, 5))
importances = best_rf.feature_importances_
feat_names = d['feature_names']
sorted_idx = np.argsort(importances)[::-1]
ax.bar(range(len(feat_names)), importances[sorted_idx],
       color='steelblue', edgecolor='gray', alpha=0.85)
ax.set_xticks(range(len(feat_names)))
ax.set_xticklabels([feat_names[i] for i in sorted_idx], rotation=30, ha='right')
ax.set_ylabel('Importance', fontsize=12)
ax.set_title('Random Forest — Feature Importances', fontsize=13, fontweight='bold')
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('plots/rf_feature_importance.png', dpi=150)
plt.close()
print("Saved: plots/rf_feature_importance.png")

# Save models
with open('models/logistic_regression.pkl', 'wb') as f:
    pickle.dump(best_lr, f)
with open('models/decision_tree.pkl', 'wb') as f:
    pickle.dump(best_dt, f)
with open('models/random_forest.pkl', 'wb') as f:
    pickle.dump(best_rf, f)

cls_results = {
    'lr': {'acc': lr_acc, 'report': classification_report(y_test_c, lr_test_pred,
            target_names=class_names, output_dict=True)},
    'dt': {'acc': dt_acc, 'report': classification_report(y_test_c, dt_test_pred,
            target_names=class_names, output_dict=True)},
    'rf': {'acc': rf_acc, 'report': classification_report(y_test_c, rf_test_pred,
            target_names=class_names, output_dict=True)},
}
with open('models/classification_results.pkl', 'wb') as f:
    pickle.dump(cls_results, f)

print("\nPhase 3 Complete!")
