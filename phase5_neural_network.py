"""
Phase 5: Neural Network (Improved & Fixed)
CS33002 - Applications Development Laboratory
California Housing Dataset
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pickle
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

print("=" * 60)
print("PHASE 5: NEURAL NETWORK (IMPROVED)")
print("=" * 60)

# --------------------------------------------------
# Load Processed Data
# --------------------------------------------------

with open('models/processed_data.pkl', 'rb') as f:
    d = pickle.load(f)

X_train_s = d['X_train_scaled']
X_val_s   = d['X_val_scaled']
X_test_s  = d['X_test_scaled']
y_train_c = d['y_train_cls']
y_val_c   = d['y_val_cls']
y_test_c  = d['y_test_cls']

class_names = ['Low', 'Medium', 'High']

# --------------------------------------------------
# Hyperparameter Search (Architecture + Alpha)
# --------------------------------------------------

print("\n--- Neural Network Hyperparameter Search ---")

best_nn = None
best_nn_acc = 0
best_arch = None
best_alpha = None

architectures = [
    (64, 32),
    (128, 64),
    (128, 64, 32),
    (256, 128, 64),
]

alphas = [0.0001, 0.001]

for arch in architectures:
    for alpha in alphas:
        nn = MLPClassifier(
            hidden_layer_sizes=arch,
            activation='relu',
            solver='adam',
            alpha=alpha,
            batch_size=64,              # improved convergence
            learning_rate_init=0.001,
            max_iter=300,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=15,
            random_state=42,
            verbose=False
        )

        nn.fit(X_train_s, y_train_c)
        val_acc = accuracy_score(y_val_c, nn.predict(X_val_s))

        print(f"  arch={arch}, alpha={alpha}: Val Acc = {val_acc:.4f} | Iters: {nn.n_iter_}")

        if val_acc > best_nn_acc:
            best_nn_acc = val_acc
            best_nn = nn
            best_arch = arch
            best_alpha = alpha

print("\nBest Architecture:", best_arch)
print("Best Alpha:", best_alpha)
print("Best Validation Accuracy:", best_nn_acc)

# --------------------------------------------------
# Train Final Model (Using Best Hyperparameters)
# --------------------------------------------------

print("\n--- Training Final Neural Network ---")
print(f"Using best configuration → Architecture: {best_arch}, Alpha: {best_alpha}")

final_nn = MLPClassifier(
    hidden_layer_sizes=best_arch,
    activation='relu',
    solver='adam',
    alpha=best_alpha,
    batch_size=64,
    learning_rate_init=0.001,
    max_iter=300,
    early_stopping=True,
    validation_fraction=0.15,
    n_iter_no_change=15,
    random_state=42,
    verbose=False
)

final_nn.fit(X_train_s, y_train_c)

# --------------------------------------------------
# Test Evaluation
# --------------------------------------------------

nn_test_pred = final_nn.predict(X_test_s)
nn_acc = accuracy_score(y_test_c, nn_test_pred)

print(f"\nTest Accuracy: {nn_acc:.4f}")
print("\nClassification Report (Test Set):\n")
print(classification_report(y_test_c, nn_test_pred, target_names=class_names))

# --------------------------------------------------
# PLOTS
# --------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Training Loss
axes[0].plot(final_nn.loss_curve_, color='steelblue', linewidth=2, label='Training Loss')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Loss')
axes[0].set_title('Training Loss Curve')
axes[0].legend()
axes[0].grid(alpha=0.3)

# Validation Accuracy per Epoch
if hasattr(final_nn, 'validation_scores_'):
    axes[1].plot(final_nn.validation_scores_, color='green', linewidth=2, label='Validation Accuracy')
    axes[1].axhline(y=nn_acc, color='red', linestyle='--', linewidth=1.5,
                    label=f'Test Acc: {nn_acc:.3f}')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].set_title('Validation Accuracy per Epoch')
    axes[1].legend()
    axes[1].grid(alpha=0.3)
else:
    axes[1].bar(['Test Accuracy'], [nn_acc])
    axes[1].set_ylim(0, 1)
    axes[1].set_title('Neural Network Test Accuracy')

plt.tight_layout()
plt.savefig('plots/nn_training_curves.png', dpi=150)
plt.close()
print("Saved: plots/nn_training_curves.png")

# Confusion Matrix
fig, ax = plt.subplots(figsize=(7, 6))
cm = confusion_matrix(y_test_c, nn_test_pred)
disp = ConfusionMatrixDisplay(cm, display_labels=class_names)
disp.plot(ax=ax, colorbar=False, cmap='Greens')
ax.set_title(f'Neural Network Confusion Matrix\nTest Accuracy: {nn_acc:.3f}')
plt.tight_layout()
plt.savefig('plots/nn_confusion_matrix.png', dpi=150)
plt.close()
print("Saved: plots/nn_confusion_matrix.png")

# --------------------------------------------------
# Save Model & Results
# --------------------------------------------------

with open('models/neural_network.pkl', 'wb') as f:
    pickle.dump(final_nn, f)

nn_results = {
    'acc': nn_acc,
    'best_arch': best_arch,
    'best_alpha': best_alpha,
    'report': classification_report(
        y_test_c,
        nn_test_pred,
        target_names=class_names,
        output_dict=True
    )
}

with open('models/nn_results.pkl', 'wb') as f:
    pickle.dump(nn_results, f)

print("\nPhase 5 Complete!")