import os
import json
import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    AdaBoostClassifier,
    ExtraTreesClassifier
)
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier

# --------------------------------------------------
# Create models folder
# --------------------------------------------------
os.makedirs("models", exist_ok=True)

print("Loading dataset...")
df = pd.read_csv("parkinsons_encoded.csv")

X = df.drop(["Patient_ID", "Diagnosis"], axis=1)
y = df["Diagnosis"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# --------------------------------------------------
# Define models
# --------------------------------------------------
models = {
    "Logistic_Regression": LogisticRegression(max_iter=1000),
    "Decision_Tree": DecisionTreeClassifier(),
    "Random_Forest": RandomForestClassifier(),
    "SVM": SVC(probability=True),
    "KNN": KNeighborsClassifier(),
    "Naive_Bayes": GaussianNB(),
    "Gradient_Boosting": GradientBoostingClassifier(),
    "AdaBoost": AdaBoostClassifier(),
    "Extra_Trees": ExtraTreesClassifier(),
    "Neural_Network": MLPClassifier(max_iter=500)
}

metrics = {}
conf_matrices = {}

# --------------------------------------------------
# Train Models
# --------------------------------------------------
for name, model in models.items():
    print(f"Training {name}...")

    model.fit(X_train, y_train)

    # Save model
    joblib.dump(model, f"models/{name}.pkl")

    preds = model.predict(X_test)

    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds)
    rec = recall_score(y_test, preds)
    f1 = f1_score(y_test, preds)

    metrics[name] = {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4)
    }

    cm = confusion_matrix(y_test, preds)
    conf_matrices[name] = cm.tolist()

# --------------------------------------------------
# Save metrics
# --------------------------------------------------
with open("metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

# Save confusion matrices
with open("confusion_matrices.json", "w") as f:
    json.dump(conf_matrices, f, indent=4)

# --------------------------------------------------
# Find Best Model (Based on F1 Score)
# --------------------------------------------------
best_model = max(metrics.items(), key=lambda x: x[1]["f1_score"])

print("\n🏆 BEST MODEL:")
print(best_model[0])
print(best_model[1])

print("\n✅ Training complete")
print("✅ Models saved in /models")
print("✅ metrics.json created")
print("✅ confusion_matrices.json created")
