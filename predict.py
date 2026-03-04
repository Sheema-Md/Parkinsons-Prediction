import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

# Load encoding map
with open("encoding_map.json") as f:
    encoding_map = json.load(f)

# Load dataset to compute accuracy
df = pd.read_csv("parkinsons_encoded.csv")
X = df.drop(["Patient_ID", "Diagnosis"], axis=1)
y = df["Diagnosis"]

# Load models
models = {}
for file in os.listdir("models"):
    if file.endswith(".pkl"):
        name = file.replace(".pkl", "")
        models[name] = joblib.load(os.path.join("models", file))

def encode(data):
    return np.array([[
        int(data["Age"]),
        encoding_map["Gender"][data["Gender"]],
        encoding_map["Tremor"][data["Tremor"]],
        encoding_map["Rigidity"][data["Rigidity"]],
        encoding_map["Bradykinesia"][data["Bradykinesia"]],
    ]])

def generate_html(results):
    html = """
    <html>
    <head>
        <title>Parkinson's Prediction Results</title>
        <style>
            body { font-family: Arial; margin: 40px; }
            table { border-collapse: collapse; }
            th, td { border: 1px solid #ccc; padding: 8px; }
            th { background: #f0f0f0; }
        </style>
    </head>
    <body>
    <h2>Prediction Results</h2>
    <table>
        <tr>
            <th>Model</th>
            <th>Prediction</th>
            <th>Probability</th>
            <th>Accuracy</th>
        </tr>
    """

    for name, res in results.items():
        html += f"""
        <tr>
            <td>{name}</td>
            <td>{res['prediction']}</td>
            <td>{res['probability']}</td>
            <td>{res['accuracy']}</td>
        </tr>
        """

    html += """
    </table>
    </body>
    </html>
    """

    with open("results.html", "w") as f:
        f.write(html)

def predict_patient(data):
    x = encode(data)
    results = {}

    for name, model in models.items():
        pred = model.predict(x)[0]
        prob = model.predict_proba(x)[0][1]

        # Calculate accuracy on full dataset
        dataset_preds = model.predict(X)
        acc = accuracy_score(y, dataset_preds)

        results[name] = {
            "prediction": "Parkinsons" if pred == 1 else "Healthy",
            "probability": round(float(prob), 4),
            "accuracy": round(float(acc), 4)
        }

    return results


if __name__ == "__main__":

    sample = {
        "Age": 72,
        "Gender": "Male",
        "Tremor": "Moderate",
        "Rigidity": "Moderate",
        "Bradykinesia": "Moderate"
    }

    results = predict_patient(sample)
    generate_html(results)

    print("✅ Results saved to results.html")
