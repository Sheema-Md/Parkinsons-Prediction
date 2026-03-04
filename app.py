from flask import Flask, render_template, request, jsonify
import os
import json
import joblib
import numpy as np

app = Flask(__name__)

# -----------------------------
# Load Encoding Map
# -----------------------------
with open("encoding_map.json") as f:
    encoding_map = json.load(f)

# -----------------------------
# Load Metrics
# -----------------------------
with open("metrics.json") as f:
    metrics = json.load(f)

# -----------------------------
# Load Trained Models
# -----------------------------
models = {}
for file in os.listdir("models"):
    if file.endswith(".pkl"):
        name = file.replace(".pkl", "")
        models[name] = joblib.load(os.path.join("models", file))

print("✅ Models Loaded:", list(models.keys()))

# -----------------------------
# Encoding Function
# -----------------------------
def encode(data):
    return np.array([[ 
        int(data["age"]),
        encoding_map["Gender"][data["gender"]],
        encoding_map["Tremor"][data["tremor"]],
        encoding_map["Rigidity"][data["rigidity"]],
        encoding_map["Bradykinesia"][data["bradykinesia"]],
    ]])

# -----------------------------
# Routes
# -----------------------------
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/metrics")
def get_metrics():
    return jsonify(metrics)

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    x = encode(data)

    results = {}

    for name, model in models.items():
        pred = model.predict(x)[0]
        prob = model.predict_proba(x)[0][1]

        results[name] = {
            "prediction": "Parkinsons" if pred == 1 else "Healthy",
            "probability": round(float(prob), 4)
        }

    return jsonify(results)

# -----------------------------
if __name__ == "__main__":
    app.run(debug=True)
