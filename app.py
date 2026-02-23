"""
Phase 6: Flask Web Application
CS33002 - Applications Development Laboratory
California Housing Dataset — Real-time Prediction Demo
"""

from flask import Flask, request, jsonify, render_template
import pickle
import numpy as np
import os

app = Flask(__name__)

# ─── Load models and scaler ───
BASE = os.path.dirname(os.path.abspath(__file__))

def load_pkl(name):
    path = os.path.join(BASE, 'models', name)
    with open(path, 'rb') as f:
        return pickle.load(f)

scaler     = load_pkl('processed_data.pkl')['scaler']
mlr_model  = load_pkl('mlr_model.pkl')
rf_model   = load_pkl('random_forest.pkl')
svm_model  = load_pkl('svm_model.pkl')
nn_model   = load_pkl('neural_network.pkl')

FEATURE_NAMES = ['MedInc', 'HouseAge', 'AveRooms', 'AveBedrms',
                 'Population', 'AveOccup', 'Latitude', 'Longitude']
CLASS_LABELS = {0: 'Low Value', 1: 'Medium Value', 2: 'High Value'}
CLASS_COLORS = {0: '#e74c3c', 1: '#f39c12', 2: '#27ae60'}

@app.route('/')
def index():
    return render_template('index.html', features=FEATURE_NAMES)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        features_input = [float(data.get(f, 0)) for f in FEATURE_NAMES]
        arr = np.array(features_input).reshape(1, -1)
        arr_scaled = scaler.transform(arr)

        # Regression prediction
        reg_pred = float(mlr_model.predict(arr_scaled)[0])

        # Classification predictions
        rf_class  = int(rf_model.predict(arr_scaled)[0])
        rf_proba  = rf_model.predict_proba(arr_scaled)[0].tolist()
        svm_class = int(svm_model.predict(arr_scaled)[0])
        nn_class  = int(nn_model.predict(arr_scaled)[0])
        nn_proba  = nn_model.predict_proba(arr_scaled)[0].tolist()

        return jsonify({
            'status': 'success',
            'regression': {
                'predicted_value': round(reg_pred * 100000, 2),
                'model': 'Multiple Linear Regression',
            },
            'classification': {
                'random_forest': {
                    'class': rf_class,
                    'label': CLASS_LABELS[rf_class],
                    'color': CLASS_COLORS[rf_class],
                    'probabilities': [round(p, 3) for p in rf_proba],
                },
                'svm': {
                    'class': svm_class,
                    'label': CLASS_LABELS[svm_class],
                    'color': CLASS_COLORS[svm_class],
                },
                'neural_network': {
                    'class': nn_class,
                    'label': CLASS_LABELS[nn_class],
                    'color': CLASS_COLORS[nn_class],
                    'probabilities': [round(p, 3) for p in nn_proba],
                },
            }
        })
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 400

if __name__ == '__main__':
    app.run(port=5000)
