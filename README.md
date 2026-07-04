# Mineral Detection – Multi‑Site Pipeline

A lightweight Python pipeline that trains on Sentinel‑2 imagery from ten hard‑coded
mining sites and provides a simple command‑line API to predict the dominant
mineral at any latitude/longitude coordinate.

---

## Directory layout

| File / Directory | Purpose |
|------------------|---------|
| `config_multi.py` | List of training sites (coordinates, buffer, date range). |
| `download_multi.py` | Downloads one GeoTIFF per site (or a single site with `--index`). |
| `preprocess_multi.py` | Converts each GeoTIFF into a 12‑channel feature cube (`features_i.npy`). |
| `generate_labels_multi.py` | Derives mineral class labels from the feature cubes (`labels_i.npy`). |
| `aggregate_data.py` | Merges all per‑site arrays into `all_features.npy` / `all_labels.npy`. |
| `train_multi_model.py` | Trains an XGBoost classifier; saves `mineral_model.pkl` and `label_encoder.pkl`. |
| `predict_point.py` | CLI for a single‑point prediction. |
| `report_multi.py` | Prints classification metrics, saves `confusion_matrix.png`, and can optionally run a point prediction. |
| `pipeline.py` | Convenience driver that runs the whole workflow (or selected steps). |
| `README.md` | This documentation. |

---

## Quick start (Python ≥ 3.9)

```bash
# 1️⃣  Clone the repository (skip if you already have the folder)
git clone <repo‑url> "mineral 3"
cd "mineral 3"

# 2️⃣  Create a virtual environment and install dependencies
python -m venv .venv
# PowerShell:
.\.venv\Scripts\Activate.ps1   # on Cmd: .\.venv\Scripts\activate.bat
# Bash (Git Bash, WSL, etc.):
source .venv/bin/activate
pip install -r requirements.txt

# 3️⃣  Authenticate to Google Earth Engine (once per machine or CI runner)
# Interactive login (most common for local development):
earthengine authenticate
earthengine initialize
# OR, for headless CI use a service‑account key:
#   $env:EE_PRIVATE_KEY_FILE = "C:\path\to\my‑gee‑key.json"
#   earthengine initialize

# 4️⃣  Run the full pipeline (this will download data, train a model, etc.)
python pipeline.py

# 🎉  After the run you will have:
#   - dataset/mineral_model.pkl            (trained model)
#   - dataset/label_encoder.pkl          (label encoder)
#   - dataset/confusion_matrix.png        (visual evaluation)
#   - dataset/all_features.npy / all_labels.npy (training data)
```

---

## Individual script usage

| Script | Description | Typical command |
|--------|-------------|----------------|
| `download_multi.py` | Download Sentinel‑2 GeoTIFFs for all sites (or one site). | `python download_multi.py`<br>`python download_multi.py --index 3` |
| `preprocess_multi.py` | Convert each GeoTIFF into a 12‑channel ``.npy`` feature cube. | `python preprocess_multi.py` |
| `generate_labels_multi.py` | Produce integer mineral labels from the feature cubes. | `python generate_labels_multi.py` |
| `aggregate_data.py` | Merge per‑site arrays into ``all_features.npy`` and ``all_labels.npy``. | `python aggregate_data.py` |
| `train_multi_model.py` | Train XGBoost on the aggregated data; saves model & encoder. | `python train_multi_model.py` |
| `predict_point.py` | Predict the mineral for a single latitude/longitude pair. | `python predict_point.py --lat -23.5 --lon -69.2` |
| `report_multi.py` | Print accuracy, classification report, and save a confusion‑matrix PNG. | `python report_multi.py` |
| `pipeline.py` | Convenience driver that runs the steps in order; can also do selective steps, prediction, or report. | `python pipeline.py --predict --lat -23.5 --lon -69.2` |

---

## Adding or modifying training sites

Edit **`config_multi.py`** – each dictionary must contain the keys
`lat`, `lon`, `buffer`, `start_date`, and `end_date`.  After changing the list,
re‑run the pipeline (or at least the steps after download) to incorporate the new data.

```python
# Example entry to add at the end of TRAIN_SITES
{"lat": 34.05, "lon": -118.25, "buffer": 5,
 "start_date": "2023-01-01", "end_date": "2023-12-31"}
```

---

## Notes & best practices

* **Earth Engine quota** – GEE limits the number of export requests per day. If you hit a quota error, wait a few hours or request a higher quota from the GEE console.
* **Disk usage** – The intermediate GeoTIFFs and ``.npy`` files can be several gigabytes. After training you may delete the raw ``site_*.tif`` files to reclaim space.
* **Model versioning** – Keep a copy of ``mineral_model.pkl`` alongside a commit hash or a timestamp if you plan to iterate on the model.
* **Extending the model** – XGBoost parameters are deliberately simple. Feel free to experiment with deeper trees, different objective functions, or even a neural‑network classifier.
* **Re‑producibility** – All random seeds are fixed (e.g., `random_state=42`) to ensure deterministic results across runs.

---

## License

This educational example is provided under the MIT License. Feel free to adapt,
extend, or redistribute it for research or teaching purposes.

---

*Happy mining!*