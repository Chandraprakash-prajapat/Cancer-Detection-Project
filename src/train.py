from pathlib import Path
import os
import sys

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from datapreprocessing.preprocess import Data

DATA_PATH = Path("data/Cancer_Data.csv")
RESULTS_PATH = Path("model_comparison.csv")
TRACKING_URI = "sqlite:///mlflow.db"
EXPERIMENT_NAME = "Cancer_Detection_Experiment"

data = pd.read_csv(DATA_PATH)
X = data.drop(["diagnosis", "id", "Unnamed: 32"], axis=1)
# Match the API field names (for example, concave_points_mean).
X.columns = X.columns.str.replace(" ", "_", regex=False)
y = data["diagnosis"]

# All classifiers use the same stratified hold-out split.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

classifiers = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42),
}

mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment(EXPERIMENT_NAME)

results = []
for name, classifier in classifiers.items():
    # Log the preprocessing together with the estimator so the saved model
    # accepts the original 30 feature columns at prediction time.
    model = Pipeline(
        steps=[
            ("preprocessing", Data().preprocess_data(X_train)),
            ("classifier", classifier),
        ]
    )

    with mlflow.start_run(run_name=name):
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        # Treat malignant (M) as the positive class.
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
        # This pipeline contains pandas/sklearn preprocessing state that skops
        # cannot serialize in the current dependency set. cloudpickle supports it.
        # Only load MLflow artifacts produced by this trusted project/repository.
        mlflow.sklearn.log_model(
            model,
            artifact_path="model",
            serialization_format="cloudpickle",
        )
        results.append({"model": name, **metrics})
        print(f"{name} logged to MLflow: {metrics}")

comparison = pd.DataFrame(results).sort_values(
    by=["recall_malignant", "f1_malignant"], ascending=[False, False]
)
comparison.to_csv(RESULTS_PATH, index=False)

print("\nModel comparison (malignant class is positive):")
print(comparison.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
print(f"\nSaved comparison table to: {RESULTS_PATH}")
