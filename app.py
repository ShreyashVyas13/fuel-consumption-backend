from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import numpy as np

app = Flask(__name__)

# ✅ Allow CORS for all routes and methods
CORS(app, resources={r"/*": {"origins": "*"}})

# ✅ Load the trained model
with open('mileage_model1.pkl', 'rb') as f:
    model = pickle.load(f)


# ✅ Root route (to avoid 404 on OPTIONS /)
@app.route("/", methods=["GET"])
def home():
    return jsonify({"message": "Fuel Consumption API is live 🚗"}), 200


# ✅ Prediction route
@app.route("/predict", methods=["POST", "OPTIONS"])
def predict():
    """
    Expects JSON: { "displacement": 160 }
    Returns: { "predicted_mpg": 18.5 }
    """
    # Handle OPTIONS preflight request (important for CORS)
    if request.method == "OPTIONS":
        return jsonify({"message": "Preflight OK"}), 200

    data = request.get_json()
    if data is None:
        return jsonify({'error': 'No input data provided'}), 400

    try:
        displacement = float(data.get('displacement', None))
    except (TypeError, ValueError):
        return jsonify({'error': 'Invalid displacement value'}), 400

    # ✅ Model prediction with non-negative safeguard
    X = np.array([[displacement]])
    pred = model.predict(X)[0]
    pred = max(pred, 0)  # prevent negative mileage
    return jsonify({'predicted_mpg': round(float(pred), 3)}), 200


if __name__ == '__main__':
    # ✅ host='0.0.0.0' allows external access (Render deployment)
    app.run(host='0.0.0.0', port=5000, debug=True)
