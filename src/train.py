from pathlib import Path
import os
import sys

import mlflow
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from datapreprocessing.preprocess import Data

DATA_PATH = Path("data/Cancer_Data.csv")
RESULTS_PATH = Path("model_comparison.csv")
TRACKING_URI = "sqlite:///mlflow.db"
EXPERIMENT_NAME = "Cancer_Detection_Experiment"

# Load and separate features from the target.
data = pd.read_csv(DATA_PATH)
X = data.drop(["diagnosis", "id", "Unnamed: 32"], axis=1)
y = data["diagnosis"]

# Keep one fixed split so the models are evaluated on the same hold-out rows.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Fit preprocessing only on training data to avoid leakage into the test set.
preprocessor = Data().preprocess_data(X_train)
X_train_transformed = preprocessor.fit_transform(X_train)
X_test_transformed = preprocessor.transform(X_test)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42),
}

mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment(EXPERIMENT_NAME)

results = []
for name, model in models.items():
    with mlflow.start_run(run_name=name):
        model.fit(X_train_transformed, y_train)
        y_pred = model.predict(X_test_transformed)

        # Treat malignant (M) as the positive class for precision, recall and F1.
        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision_malignant": precision_score(
                y_test, y_pred, pos_label="M", zero_division=0
            ),
            "recall_malignant": recall_score(
                y_test, y_pred, pos_label="M", zero_division=0
            ),
            "f1_malignant": f1_score(
                y_test, y_pred, pos_label="M", zero_division=0
            ),
        }

        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(model, artifact_path="model")

        results.append({"model": name, **metrics})
        print(f"{name} logged to MLflow: {metrics}")

# Save a directly comparable table for the README / interview discussion.
comparison = pd.DataFrame(results).sort_values(
    by="recall_malignant", ascending=False
)
comparison.to_csv(RESULTS_PATH, index=False)

print("\nModel comparison (malignant class is positive):")
print(comparison.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
print(f"\nSaved comparison table to: {RESULTS_PATH}")
