"""report_multi.py

Generates a classification report, prints overall test accuracy, and saves a
confusion‑matrix PNG for the trained model.

Optionally, a single‑point prediction can be performed by delegating to the
``predict_point`` helper.
"""

import os
import joblib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score


def report_multi(
    features_path: str = "dataset/all_features.npy",
    labels_path: str = "dataset/all_labels.npy",
    model_path: str = "dataset/mineral_model.pkl",
    encoder_path: str = "dataset/label_encoder.pkl",
    out_dir: str = ".",
    point: tuple = None,  # (lat, lon) – optional single‑point prediction
    buffer_km: float = 1.0,
    start_date: str = "2023-01-01",
    end_date: str = "2023-12-31",
) -> None:
    """Load model and data, evaluate, and optionally run a point prediction.
    """
    # ---------------------------------------------------------------------
    # Load data and model artefacts.
    # ---------------------------------------------------------------------
    X = np.load(features_path)
    y = np.load(labels_path)
    model = joblib.load(model_path)
    le = joblib.load(encoder_path)

    # ---------------------------------------------------------------------
    # Filter out background (label 0) and map to the encoder's internal space.
    # ---------------------------------------------------------------------
    mask = y > 0
    X_clean = X[mask]
    y_clean = le.transform(y[mask])

    # ---------------------------------------------------------------------
    # Predict on the clean set and print metrics.
    # ---------------------------------------------------------------------
    y_pred = model.predict(X_clean)
    acc = accuracy_score(y_clean, y_pred)
    print(f"Overall Test Accuracy: {acc:.4f}")

    mapping = {
        1: "Iron Oxide",
        2: "Clay Oxide",
        3: "Carbonate",
        4: "Ferrous",
        5: "Hydrothermal",
        6: "Vegetation",
    }
    target_names = [mapping.get(int(c), f"Class_{c}") for c in le.classes_]
    print(classification_report(y_clean, y_pred, target_names=target_names))

    # ---------------------------------------------------------------------
    # Confusion matrix visualisation.
    # ---------------------------------------------------------------------
    cm = confusion_matrix(y_clean, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=target_names, yticklabels=target_names)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    os.makedirs(out_dir, exist_ok=True)
    cm_path = os.path.join(out_dir, "confusion_matrix.png")
    plt.savefig(cm_path)
    print(f"Confusion matrix saved to {cm_path}")

    # ---------------------------------------------------------------------
    # Optional single‑point prediction.
    # ---------------------------------------------------------------------
    if point is not None:
        lat, lon = point
        from predict_point import predict_mineral
        predict_mineral(lat, lon, buffer_km, start_date, end_date)


if __name__ == "__main__":
    # Default invocation prints the report for the whole test set.
    report_multi()
