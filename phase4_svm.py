"""
Phase 4: Support Vector Machine
CS33002 - Applications Development Laboratory
California Housing Dataset
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pickle
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             classification_report, ConfusionMatrixDisplay)

print("=" * 60)
print("PHASE 4: SUPPORT VECTOR MACHINE")
print("=" * 60)

with open('models/processed_data.pkl', 'rb') as f:
    d = pickle.load(f)
with open('models/classification_results.pkl', 'rb') as f:
    cls_results = pickle.load(f)

X_train_s = d['X_train_scaled']
X_val_s   = d['X_val_scaled']
X_test_s  = d['X_test_scaled']
y_train_c = d['y_train_cls']
y_val_c   = d['y_val_cls']
y_test_c  = d['y_test_cls']
class_names = ['Low', 'Medium', 'High']

# ─────────────────────────────────────────
# HYPERPARAMETER TUNING ON VALIDATION SET
# ─────────────────────────────────────────
print("\n--- SVM Hyperparameter Tuning (Validation Set) ---")
best_svm, best_svm_acc = None, 0
best_params = {}

for kernel in ['linear', 'rbf']:
    for C in [0.1, 1.0, 10.0]:
        params = {'kernel': kernel, 'C': C, 'random_state': 42}
        if kernel == 'rbf':
            for gamma in ['scale', 'auto']:
                params['gamma'] = gamma
                svm = SVC(**params)
                svm.fit(X_train_s, y_train_c)
                acc = accuracy_score(y_val_c, svm.predict(X_val_s))
                print(f"  kernel={kernel}, C={C}, gamma={gamma}: Val Acc = {acc:.4f}")
                if acc > best_svm_acc:
                    best_svm_acc = acc
                    best_svm = svm
                    best_params = params.copy()
        else:
            svm = SVC(**params)
            svm.fit(X_train_s, y_train_c)
            acc = accuracy_score(y_val_c, svm.predict(X_val_s))
            print(f"  kernel={kernel}, C={C}:              Val Acc = {acc:.4f}")
            if acc > best_svm_acc:
                best_svm_acc = acc
                best_svm = svm
                best_params = params.copy()

print(f"\nBest SVM params: {best_params}")
print(f"Best Validation Accuracy: {best_svm_acc:.4f}")

# ─────────────────────────────────────────
# FINAL TEST EVALUATION
# ─────────────────────────────────────────
svm_test_pred = best_svm.predict(X_test_s)
svm_acc = accuracy_score(y_test_c, svm_test_pred)

print(f"\n--- Final SVM Test Results ---")
print(f"  Test Accuracy: {svm_acc:.4f}")
print(f"\n  Classification Report (Test Set):")
print(classification_report(y_test_c, svm_test_pred, target_names=class_names))

rf_acc = cls_results['rf']['acc']
print(f"\n--- Comparison: SVM vs Random Forest (Test Set) ---")
print(f"  SVM Test Accuracy:           {svm_acc:.4f}")
print(f"  Random Forest Test Accuracy: {rf_acc:.4f}")
winner = "SVM" if svm_acc > rf_acc else "Random Forest"
print(f"  Winner: {winner}")

# ─────────────────────────────────────────
# PLOTS
# ─────────────────────────────────────────

# Confusion matrix
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, (name, pred, acc) in zip(axes, [
    ('SVM', svm_test_pred, svm_acc),
    ('Random Forest', None, rf_acc)
]):
    if pred is None:
        ax.text(0.5, 0.5, f'Random Forest\nAcc: {rf_acc:.3f}',
                ha='center', va='center', fontsize=14,
                transform=ax.transAxes)
        ax.axis('off')
    else:
        cm = confusion_matrix(y_test_c, pred)
        disp = ConfusionMatrixDisplay(cm, display_labels=class_names)
        disp.plot(ax=ax, colorbar=False, cmap='Purples')
        ax.set_title(f'{name} — Confusion Matrix\nTest Accuracy: {acc:.3f}',
                     fontsize=12, fontweight='bold')

plt.suptitle('SVM Results (Test Set)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('plots/svm_confusion_matrix.png', dpi=150)
plt.close()
print("\nSaved: plots/svm_confusion_matrix.png")

# SVM vs RF comparison
fig, ax = plt.subplots(figsize=(7, 5))
model_names = ['SVM\n(Best Kernel)', 'Random Forest']
accs = [svm_acc, rf_acc]
colors = ['#9B59B6', '#55A868']
bars = ax.bar(model_names, accs, color=colors, edgecolor='gray', width=0.4)
ax.set_ylim(0, 1.1)
ax.set_ylabel('Test Accuracy', fontsize=12)
ax.set_title('SVM vs Random Forest\nTest Set Accuracy Comparison',
             fontsize=13, fontweight='bold')
for bar, acc in zip(bars, accs):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
            f'{acc:.3f}', ha='center', fontsize=13, fontweight='bold')
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('plots/svm_vs_rf_comparison.png', dpi=150)
plt.close()
print("Saved: plots/svm_vs_rf_comparison.png")

# Save model
with open('models/svm_model.pkl', 'wb') as f:
    pickle.dump(best_svm, f)

svm_results = {
    'acc': svm_acc, 'best_params': best_params,
    'report': classification_report(y_test_c, svm_test_pred,
               target_names=class_names, output_dict=True)
}
with open('models/svm_results.pkl', 'wb') as f:
    pickle.dump(svm_results, f)

print("\nPhase 4 Complete!")
