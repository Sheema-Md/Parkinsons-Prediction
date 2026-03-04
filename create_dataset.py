import pandas as pd
import numpy as np
import json
import random

np.random.seed(42)

N = 30000

data = []

for i in range(N):

    age = np.random.randint(40, 90)   # Single number age
    gender = np.random.choice(["Male", "Female"])

    tremor = np.random.choice(
        ["None", "Slight", "Mild", "Moderate", "Severe"],
        p=[0.2, 0.2, 0.2, 0.25, 0.15]
    )

    rigidity = np.random.choice(
        ["None", "Slight", "Mild", "Moderate", "Severe"],
        p=[0.25, 0.2, 0.2, 0.2, 0.15]
    )

    bradykinesia = np.random.choice(
        ["None", "Slight", "Mild", "Moderate", "Severe"],
        p=[0.25, 0.2, 0.2, 0.2, 0.15]
    )

    # Convert severity to numeric score
    severity_map = {
        "None": 0,
        "Slight": 1,
        "Mild": 2,
        "Moderate": 3,
        "Severe": 4
    }

    score = (
        severity_map[tremor] +
        severity_map[rigidity] +
        severity_map[bradykinesia]
    )

    # Age effect
    if age > 65:
        score += 1

    if age > 75:
        score += 1

    # Gender slight effect
    if gender == "Male":
        score += 0.5

    # Add noise
    noise = np.random.normal(0, 1.5)
    score = score + noise

    # Probabilistic diagnosis
    probability = 1 / (1 + np.exp(-0.8 * (score - 5)))

    diagnosis = 1 if np.random.rand() < probability else 0

    data.append([
        i+1, age, gender, tremor, rigidity, bradykinesia, diagnosis
    ])

columns = [
    "Patient_ID", "Age", "Gender",
    "Tremor", "Rigidity", "Bradykinesia",
    "Diagnosis"
]

df = pd.DataFrame(data, columns=columns)

df.to_csv("parkinsons_strings.csv", index=False)

# Encoding
encoding_map = {
    "Gender": {"Male": 1, "Female": 0},
    "Tremor": severity_map,
    "Rigidity": severity_map,
    "Bradykinesia": severity_map
}

df_encoded = df.copy()

df_encoded["Gender"] = df_encoded["Gender"].map(encoding_map["Gender"])
df_encoded["Tremor"] = df_encoded["Tremor"].map(encoding_map["Tremor"])
df_encoded["Rigidity"] = df_encoded["Rigidity"].map(encoding_map["Rigidity"])
df_encoded["Bradykinesia"] = df_encoded["Bradykinesia"].map(encoding_map["Bradykinesia"])

df_encoded.to_csv("parkinsons_encoded.csv", index=False)

with open("encoding_map.json", "w") as f:
    json.dump(encoding_map, f, indent=4)

print("✅ Noisy dataset created successfully")
