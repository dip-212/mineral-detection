"""train_multi_model.py

Trains a small XGBoost classifier on the aggregated multi‑site dataset.
Two artefacts are saved:

* ``dataset/mineral_model.pkl``   – the trained XGBoost model.
* ``dataset/label_encoder.pkl``  – a ``LabelEncoder`` that maps the original
  integer labels to a contiguous range used by the model.
"""

import os
import joblib
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score
from xgboost import XGBClassifier


def train_multi_model(
    features_path: str = "dataset/all_features.npy",
    labels_path: str = "dataset/all_labels.npy",
    model_out: str = "dataset/mineral_model.pkl",
    encoder_out: str = "dataset/label_encoder.pkl",
) -> None:
    """Load data, train, evaluate and persist model & encoder.

    The function removes background (label ``0``) before training because it
    provides no useful signal.
    """
    # Load aggregated arrays.
    X = np.load(features_path)  # (N, 12)
    y = np.load(labels_path)    # (N,)

    # Filter out background class (0).
    mask = y > 0
    X_clean = X[mask]
    y_clean = y[mask]

    # Encode to a contiguous integer range (required for scikit‑learn).
    le = LabelEncoder()
    y_enc = le.fit_transform(y_clean)

    os.makedirs(os.path.dirname(model_out), exist_ok=True)
    joblib.dump(le, encoder_out)
    print(f"Label encoder saved to {encoder_out}")

    # Train / test split (80 % train, 20 % test) with stratification.
    X_train, X_test, y_train, y_test = train_test_split(
        X_clean,
        y_enc,
        test_size=0.2,
        random_state=42,
        stratify=y_enc,
    )

    # Simple hyper‑parameter grid.
    xgb = XGBClassifier(eval_metric="mlogloss", n_jobs=-1, random_state=42)
    param_grid = {"learning_rate": [0.1, 0.3], "n_estimators": [100, 200]}
    grid = GridSearchCV(xgb, param_grid, cv=2, scoring="accuracy")
    grid.fit(X_train, y_train)

    best_model = grid.best_estimator_
    joblib.dump(best_model, model_out)
    print(f"Best XGBoost model saved to {model_out}")

    # Evaluation on the held‑out test set.
    y_pred = best_model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Test Accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred))


if __name__ == "__main__":
    train_multi_model()
