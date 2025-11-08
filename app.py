from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import numpy as np

app = Flask(__name__)
CORS(app)

# Load model
with open('mileage_model1.pkl', 'rb') as f:
    model = pickle.load(f)

@app.route('/predict', methods=['POST'])
def predict():
    """
    Expects JSON: { "displacement": 160 }
    Returns: { "predicted_mpg": 18.5 }
    """
    data = request.get_json()
    if data is None:
        return jsonify({'error': 'No input data provided'}), 400

    try:
        displacement = float(data.get('displacement', None))
    except (TypeError, ValueError):
        return jsonify({'error': 'Invalid displacement value'}), 400

    X = np.array([[displacement]])
    pred = model.predict(X)[0]
    return jsonify({'predicted_mpg': round(float(pred), 3)})

if __name__ == '__main__':
    app.run(debug=True)
