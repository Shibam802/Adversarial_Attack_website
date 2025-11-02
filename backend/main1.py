from flask import Flask, request, jsonify
from flask_cors import CORS
import random

app = Flask(__name__)
CORS(app)  # Allow requests from React frontend

# Health check endpoint
@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok'}), 200

# Mock predict endpoint
@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({'success': False, 'error': 'No image uploaded'}), 400

    # Here you would process the image and run your ML model
    # For demonstration, we return a random attack type and confidence
    attack_types = ['Clean', 'FGSM', 'PGD', 'BIM', 'AutoAttack', 'RandomNoise']
    prediction = random.choice(attack_types)
    confidence = round(random.uniform(0.7, 0.99), 2)

    return jsonify({
        'success': True,
        'prediction': prediction,
        'confidence': confidence
    })

# Optional: root route to verify server
@app.route('/', methods=['GET'])
def home():
    return jsonify({'message': 'Flask server is running'}), 200

if __name__ == "__main__":
    print("Starting Flask server on port 5000...")
    app.run(host='0.0.0.0', port=5000, debug=True)



