#!/usr/bin/env python3
"""
Master Runner — CS33002 California Housing ML Project
Runs all phases in sequence, then starts the Flask web app.
"""

import subprocess
import sys
import os

phases = [
    ('Phase 1: Data Preprocessing & EDA',   'phase1_eda.py'),
    ('Phase 2: Regression Analysis',        'phase2_regression.py'),
    ('Phase 3: Classification Models',      'phase3_classification.py'),
    ('Phase 4: Support Vector Machine',     'phase4_svm.py'),
    ('Phase 5: Neural Network',             'phase5_neural_network.py'),
    ('Phase 6: Clustering & PCA',           'phase6_clustering.py'),
]

print("=" * 65)
print("  CS33002 — California Housing ML Project")
print("  Master Runner")
print("=" * 65)

os.makedirs('models', exist_ok=True)
os.makedirs('plots',  exist_ok=True)

for name, script in phases:
    print(f"\n▶  Running {name}...")
    result = subprocess.run([sys.executable, script], capture_output=False)
    if result.returncode != 0:
        print(f"✗  {name} failed! Check output above.")
        sys.exit(1)
    print(f"✓  {name} complete.")

print("\n" + "=" * 65)
print("  All phases complete! Starting Flask web app on port 5000...")
print("  Open your browser: http://127.0.0.1:5000")
print("  Press Ctrl+C to stop.")
print("=" * 65)

subprocess.run([sys.executable, 'app.py'])
