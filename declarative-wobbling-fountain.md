# mineral detection Fountain Plan

> **Note:** The following code snippets are illustrative examples. You can adapt, refactor, or replace them with alternative implementations that achieve the same functional goals.

## Context

We need a lightweight mineral‑mapping pipeline that **trains on data from 10 known mine sites** (hard‑coded coordinates) and then **predicts minerals for any user‑provided single latitude/longitude point**. The goal is to stay as simple as the current repository while adding multi‑site training and a single‑point inference API.

---

## Design & Implementation Steps

1. **Configuration (`config_multi.py`)
   - Create a new Python file that contains a list `TRAIN_SITES` of dictionaries, each with keys:
     ```python
     {"lat": float, "lon": float, "buffer": float, "start_date": "YYYY-MM-DD", "end_date": "YYYY-MM-DD"}
     ```
   - Populate it with the 10 hard‑coded mine sites 
   - Export a helper `get_site(i)` to retrieve a site by index.

2. **Data Acquisition (`download_multi.py`)
   - Loop over `TRAIN_SITES` and invoke the existing GEE download logic. The full script for a single site is:

```python
import ee
import geemap
import config
import os

def download_site(lat, lon, buffer_km, start_date, end_date, out_path):
    print("Initializing Google Earth Engine...")
    ee.Initialize(project="mineral-detection-project")

    point = ee.Geometry.Point([lon, lat])
    region = point.buffer(buffer_km * 1000).bounds()

    collection = (
        ee.ImageCollection("COPERNUS/S2_SR_HARMONIZED")
        .filterBounds(region)
        .filterDate(start_date, end_date)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 5))
        .sort("CLOUDY_PIXEL_PERCENTAGE")
    )

    if collection.size().getInfo() == 0:
        raise RuntimeError("No clear images found for the given parameters.")

    image = collection.first().select(["B2","B3","B4","B8","B11","B12"])

    print(f"Downloading Sentinel‑2 image for ({lat}, {lon})...")
    geemap.ee_export_image(
        image,
        filename=out_path,
        scale=10,
        region=region,
        file_per_band=False,
    )
    print(f"Saved to {out_path}")

# Example usage inside download_multi.py:
for i, site in enumerate(TRAIN_SITES):
    out_file = f"dataset/site_{i}_satellite_image.tif"
    download_site(
        lat=site["lat"],
        lon=site["lon"],
        buffer_km=site["buffer"],
        start_date=site["start_date"],
        end_date=site["end_date"],
        out_path=out_file,
    )
```

   - Save each scene as `dataset/site_<i>_satellite_image.tif`.
   - Add a tiny CLI flag `--index N` for optional single‑site download (useful for debugging).

3. **Pre‑processing (`preprocess_multi.py`)
   - The full pre‑processing script (adapted from `preprocess.py`) is:

```python
import os
import numpy as np
import tifffile as tiff


def preprocess_site(input_tif: str, out_npy: str):
    """Read a Sentinel‑2 GeoTIFF, normalise bands, compute mineral indices, and save a 12‑channel feature cube.

    Parameters
    ----------
    input_tif: str
        Path to the downloaded GeoTIFF (6 bands).
    out_npy: str
        Destination path for the ``.npy`` feature array.
    """
    if not os.path.exists(input_tif):
        raise FileNotFoundError(f"{input_tif} not found")

    # 1. Load GeoTIFF (shape: H×W×6)
    data = tiff.imread(input_tif)
    # Ensure (H, W, 6) ordering – GEE exports as (Bands, H, W)
    if data.ndim == 3 and data.shape[0] == 6:
        data = data.transpose(1, 2, 0)

    # 2. Normalise to 0‑1 (Sentinel‑2 SR values are 0‑10000)
    data = data.astype(np.float32) / 10000.0

    # 3. Extract individual bands
    B2, B3, B4, B8, B11, B12 = [data[:, :, i] for i in range(6)]

    # 4. Compute indices (eps avoids division‑by‑zero)
    eps = 1e-6
    iron_oxide = B4 / (B2 + eps)
    clay_index = B11 / (B12 + eps)
    carbonate_index = B11 / (B4 + eps)
    ferrous_iron = B12 / (B8 + eps)
    hydrothermal = B11 / (B3 + eps)  # using B3 as a proxy for standard ratio
    ndvi = (B8 - B4) / (B8 + B4 + eps)

    # 5. Stack raw bands + indices → 12 channels
    features = np.stack([
        B2, B3, B4, B8, B11, B12,
        iron_oxide, clay_index, carbonate_index,
        ferrous_iron, hydrothermal, ndvi,
    ], axis=2)

    # 6. Save
    os.makedirs(os.path.dirname(out_npy), exist_ok=True)
    np.save(out_npy, features)
    print(f"Saved features to {out_npy} (shape {features.shape})")

# Example usage inside ``preprocess_multi.py``:
# for i, site in enumerate(TRAIN_SITES):
#     in_path = f"dataset/site_{i}_satellite_image.tif"
#     out_path = f"dataset/features_{i}.npy"
#     preprocess_site(in_path, out_path)
```

4. **Label Generation (`generate_labels_multi.py`)
   - The full label‑generation script (adapted from `genarate_labels.py`) is:

```python
import os
import numpy as np


def generate_labels(features_npy: str, out_npy: str):
    """Create a mineral label map from a 12‑channel feature cube.

    The logic follows the adaptive percentile thresholds used in the original
    repository, ensuring that each mineral class appears even on small sites.
    """
    if not os.path.exists(features_npy):
        raise FileNotFoundError(f"{features_npy} not found")

    features = np.load(features_npy)  # shape (H, W, 12)
    # Extract the six index channels (positions 6‑11)
    iron = features[:, :, 6]
    clay = features[:, :, 7]
    carb = features[:, :, 8]
    ferr = features[:, :, 9]
    hydr = features[:, :, 10]
    ndvi = features[:, :, 11]

    h, w = ndvi.shape
    labels = np.zeros((h, w), dtype=int)

    # Vegetation mask – treat very green pixels as class 6 (vegetation)
    labels[ndvi > 0.4] = 6

    # Mineral search area – exclude dense vegetation
    mineral_mask = ndvi < 0.5

    # Adaptive percentile thresholds (75th percentile of each index within the mask)
    def thresh(arr):
        return np.percentile(arr[mineral_mask], 75)

    t_iron = thresh(iron)
    t_clay = thresh(clay)
    t_carb = thresh(carb)
    t_ferr = thresh(ferr)
    t_hydr = thresh(hydr)

    # Assign minerals (priority order ensures a pixel gets only one label)
    labels[(mineral_mask) & (iron > t_iron)] = 1
    labels[(mineral_mask) & (clay > t_clay)] = 2
    labels[(mineral_mask) & (carb > t_carb)] = 3
    labels[(mineral_mask) & (ferr > t_ferr)] = 4
    labels[(mineral_mask) & (hydr > t_hydr)] = 5

    os.makedirs(os.path.dirname(out_npy), exist_ok=True)
    np.save(out_npy, labels)
    print(f"Saved labels to {out_npy} (unique classes: {np.unique(labels)})")

# Example usage inside ``generate_labels_multi.py``:
# for i in range(num_sites):
#     feats = f"dataset/features_{i}.npy"
#     lbls = f"dataset/labels_{i}.npy"
#     generate_labels(feats, lbls)
```

5. **Aggregating Training Data (`aggregate_data.py`)
   - The aggregation script combines all per‑site feature and label cubes into two huge arrays:

```python
import os
import numpy as np


def aggregate_data(num_sites: int, out_features: str = "dataset/all_features.npy", out_labels: str = "dataset/all_labels.npy"):
    """Load each site's ``features_i.npy`` and ``labels_i.npy`` and concatenate them.
    Returns the combined feature matrix (N×12) and label vector (N,).
    """
    feature_list = []
    label_list = []
    for i in range(num_sites):
        feat_path = f"dataset/features_{i}.npy"
        lbl_path = f"dataset/labels_{i}.npy"
        if not (os.path.exists(feat_path) and os.path.exists(lbl_path)):
            raise FileNotFoundError(f"Missing data for site {i}: {feat_path} or {lbl_path}")
        feats = np.load(feat_path)  # (H, W, 12)
        lbls = np.load(lbl_path)   # (H, W)
        # Flatten to (pixels, 12) and (pixels,)
        feature_list.append(feats.reshape(-1, feats.shape[2]))
        label_list.append(lbls.reshape(-1))
    all_features = np.concatenate(feature_list, axis=0)
    all_labels = np.concatenate(label_list, axis=0)

    os.makedirs(os.path.dirname(out_features), exist_ok=True)
    np.save(out_features, all_features)
    np.save(out_labels, all_labels)
    print(f"Aggregated {num_sites} sites -> features shape {all_features.shape}, labels shape {all_labels.shape}")

# Example usage inside ``aggregate_data.py``:
# aggregate_data(num_sites=10)
```

6. **Model Training (`train_multi_model.py`)
   - The training script loads the aggregated data, encodes labels, splits into train/test, runs a small hyper‑parameter search on XGBoost, and saves the best model:

```python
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
):
    # 1. Load aggregated arrays
    X = np.load(features_path)  # shape (N, 12)
    y = np.load(labels_path)    # shape (N,)

    # 2. Filter background (label == 0)
    mask = y > 0
    X_clean = X[mask]
    y_clean = y[mask]

    # 3. Encode to a contiguous range
    le = LabelEncoder()
    y_enc = le.fit_transform(y_clean)
    os.makedirs(os.path.dirname(model_out), exist_ok=True)
    joblib.dump(le, encoder_out)
    print(f"Label encoder saved to {encoder_out}")

    # 4. Train/test split (80/20, stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X_clean, y_enc, test_size=0.2, random_state=42, stratify=y_enc
    )

    # 5. XGBoost hyper‑parameter grid
    xgb = XGBClassifier(eval_metric="mlogloss", n_jobs=-1, random_state=42)
    param_grid = {"learning_rate": [0.1, 0.3], "n_estimators": [100, 200]}
    grid = GridSearchCV(xgb, param_grid, cv=2, scoring="accuracy")
    grid.fit(X_train, y_train)

    best_model = grid.best_estimator_
    joblib.dump(best_model, model_out)
    print(f"Best XGBoost model saved to {model_out}")

    # 6. Evaluate on held‑out test set
    y_pred = best_model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Test Accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred))

# Example usage inside ``train_multi_model.py``:
# train_multi_model()
```

7. **Single‑Point Prediction API (`predict_point.py`)
   - The point‑prediction script downloads a tiny buffered scene around the user’s coordinates, extracts a single feature vector, runs the trained XGBoost model, and prints the mineral name:

```python
import argparse
import os
import joblib
import numpy as np
import tifffile as tiff
import ee
import geemap

# Re‑use the download helper from ``download_multi.py`` (simplified for a single tile)
def download_tile(lat: float, lon: float, buffer_km: float, start_date: str, end_date: str, out_path: str):
    ee.Initialize(project="mineral-detection-project")
    point = ee.Geometry.Point([lon, lat])
    region = point.buffer(buffer_km * 1000).bounds()
    collection = (
        ee.ImageCollection("COPERNUS/S2_SR_HARMONIZED")
        .filterBounds(region)
        .filterDate(start_date, end_date)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 5))
        .sort("CLOUDY_PIXEL_PERCENTAGE")
    )
    if collection.size().getInfo() == 0:
        raise RuntimeError("No clear images found for the requested point.")
    image = collection.first().select(["B2","B3","B4","B8","B11","B12"]).clip(region)
    geemap.ee_export_image(
        image,
        filename=out_path,
        scale=10,
        region=region,
        file_per_band=False,
    )
    print(f"Tile saved to {out_path}")


def preprocess_tile(tif_path: str) -> np.ndarray:
    data = tiff.imread(tif_path)
    if data.ndim == 3 and data.shape[0] == 6:
        data = data.transpose(1, 2, 0)
    data = data.astype(np.float32) / 10000.0
    B2, B3, B4, B8, B11, B12 = [data[:, :, i] for i in range(6)]
    eps = 1e-6
    iron_oxide = B4 / (B2 + eps)
    clay_index = B11 / (B12 + eps)
    carbonate_index = B11 / (B4 + eps)
    ferrous_iron = B12 / (B8 + eps)
    hydrothermal = B11 / (B3 + eps)
    ndvi = (B8 - B4) / (B8 + B4 + eps)
    features = np.stack([
        B2, B3, B4, B8, B11, B12,
        iron_oxide, clay_index, carbonate_index,
        ferrous_iron, hydrothermal, ndvi,
    ], axis=2)
    # Collapse spatial dimensions – we only need a single pixel (e.g., centre of the tile)
    centre = features[features.shape[0] // 2, features.shape[1] // 2]
    return centre  # shape (12,)


def predict_mineral(lat: float, lon: float, buffer_km: float = 1.0, start_date: str = "2023-01-01", end_date: str = "2023-12-31"):
    tmp_tif = "dataset/tmp_point.tif"
    download_tile(lat, lon, buffer_km, start_date, end_date, tmp_tif)
    feature_vec = preprocess_tile(tmp_tif)  # (12,)
    # Load model & encoder
    model = joblib.load("dataset/mineral_model.pkl")
    le = joblib.load("dataset/label_encoder.pkl")
    pred_enc = model.predict(feature_vec.reshape(1, -1))[0]
    # Mapping mirrors the one used in ``report.py``
    mapping = {1: "Iron Oxide", 2: "Clay Oxide", 3: "Carbonate", 4: "Ferrous", 5: "Hydrothermal", 6: "Vegetation"}
    mineral_name = mapping.get(pred_enc, f"Class_{pred_enc}")
    print(f"Mineral prediction for ({lat}, {lon}): {mineral_name}")
    # Clean up temporary file
    if os.path.exists(tmp_tif):
        os.remove(tmp_tif)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict mineral at a single point using the trained model")
    parser.add_argument("--lat", type=float, required=True, help="Latitude of the target point")
    parser.add_argument("--lon", type=float, required=True, help="Longitude of the target point")
    parser.add_argument("--buffer", type=float, default=1.0, help="Buffer radius in km (default 1 km)")
    parser.add_argument("--start", default="2023-01-01", help="Start date for GEE search")
    parser.add_argument("--end", default="2023-12-31", help="End date for GEE search")
    args = parser.parse_args()
    predict_mineral(args.lat, args.lon, args.buffer, args.start, args.end)
```

The script can be invoked as:
```
python predict_point.py --lat -23.5 --lon -69.2
```

8. **Reporting (`report_multi.py`)
   - The reporting script reads the aggregated test set, evaluates the trained model, and produces a classification report, a confusion matrix PNG, and (optionally) a single‑pixel prediction map for a user‑provided coordinate:

```python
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
    point: tuple = None,  # (lat, lon) optional for single‑pixel map
    buffer_km: float = 1.0,
    start_date: str = "2023-01-01",
    end_date: str = "2023-12-31",
):
    # 1. Load data and model
    X = np.load(features_path)
    y = np.load(labels_path)
    model = joblib.load(model_path)
    le = joblib.load(encoder_path)

    # 2. Filter background (label == 0)
    mask = y > 0
    X_clean = X[mask]
    y_clean = le.transform(y[mask])

    # 3. Predict on the whole clean set
    y_pred = model.predict(X_clean)
    acc = accuracy_score(y_clean, y_pred)
    print(f"Overall Test Accuracy: {acc:.4f}")
    mapping = {1: "Iron Oxide", 2: "Clay Oxide", 3: "Carbonate", 4: "Ferrous", 5: "Hydrothermal", 6: "Vegetation"}
    target_names = [mapping.get(int(c), f"Class_{c}") for c in le.classes_]
    print(classification_report(y_clean, y_pred, target_names=target_names))

    # 4. Confusion matrix plot
    cm = confusion_matrix(y_clean, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=target_names, yticklabels=target_names)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    cm_path = os.path.join(out_dir, "confusion_matrix.png")
    plt.savefig(cm_path)
    print(f"Confusion matrix saved to {cm_path}")

    # 5. Optional single‑pixel map for a user point
    if point is not None:
        # Re‑use the same logic as ``predict_point.py`` to get a prediction for the point
        lat, lon = point
        from predict_point import predict_mineral  # Import the helper defined in predict_point.py
        predict_mineral(lat, lon, buffer_km, start_date, end_date)

if __name__ == "__main__":
    # Example run on the whole test set
    report_multi()
```


---

## Critical Files to Add / Modify

- **config_multi.py** – new, holds the list of 10 sites.
- **download_multi.py** – new, loops over sites.
- **preprocess_multi.py**, **generate_labels_multi.py** – thin wrappers around existing scripts.
- **aggregate_data.py** – new, merges per‑site NumPy files.
- **train_multi_model.py** – new, trains XGBoost on aggregated data.
- **predict_point.py** – new, user‑facing inference script.
- **report_multi.py** – updated version of `report.py` for the multi‑site model.
- Update **README.md** with usage examples for training and for point prediction.

---

## Verification Plan

1. **Unit‑test each step** manually:
   - Run `download_multi.py` → confirm 10 TIFF files exist.
   - Run `preprocess_multi.py` on one site → check `features_0.npy` shape `(H, W, 12)`.
   - Run `generate_labels_multi.py` → verify `labels_0.npy` contains non‑zero classes.
   - Run `aggregate_data.py` → ensure `all_features.npy` rows = sum of all site pixels (excluding background).
2. **Model training** – execute `train_multi_model.py`; record test accuracy and classification report. Confirm that the saved model can be loaded.
3. **Prediction sanity check** – pick a coordinate that belongs to one of the training sites, run `predict_point.py`, and compare the prediction with the label map of that site (should match).
4. **Full pipeline test** – run the sequence:
   ```bash
   python download_multi.py
   python preprocess_multi.py
   python generate_labels_multi.py
   python aggregate_data.py
   python train_multi_model.py
   python predict_point.py --lat <new_lat> --lon <new_lon>
   ```
   Verify that the final console output shows a mineral name and that `report_multi.py` produces a confusion matrix PNG.
5. **Documentation** – ensure README shows the exact command order and required Python version (>=3.9) and that the virtual‑env setup matches the original project's `requirements.txt`.

---

*End of plan*