# nothing.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

---

## Quick‑start commands

| Task | Command |
|------|----------|
| Create a Python 3.9+ virtual environment | `python -m venv .venv` |
| Activate the venv (PowerShell) | `.\.venv\Scripts\Activate.ps1` |
| Install runtime dependencies | `pip install ` |
| Run the full pipeline (download → preprocess → label → aggregate → train) | `python pipeline.py` |
| Run a single step (e.g., only download) | `python pipeline.py --steps download` |
| Predict a mineral for a coordinate after a model exists | `python predict_point.py --lat <lat> --lon <lon>` |
| Generate a classification report and confusion‑matrix PNG | `python report_multi.py` |
| Run the pipeline and immediately get a point prediction | `python pipeline.py --predict --lat <lat> --lon <lon>` |
| Run the pipeline and generate the report | `python pipeline.py --report` |

---

## High‑level architecture

```
config_multi.py  →  TRAIN_SITES list
    │
    └─► download_multi.py
           ↓  (GeoTIFF per site under dataset/)
    └─► preprocess_multi.py
           ↓  (12‑channel feature cube *.npy per site)
    └─► generate_labels_multi.py
           ↓  (integer label map *.npy per site)
    └─► aggregate_data.py
           ↓  (all_features.npy, all_labels.npy)
    └─► train_multi_model.py
           ↓  (XGBoost model + label encoder saved in dataset/)
    └─► predict_point.py / report_multi.py (post‑pipeline utilities)
```

* **`config_multi.py`** – Central source of truth for the ten training sites. Editing this file is the primary way to add or remove sites.
* **`download_multi.py`** – Calls the Google Earth Engine (GEE) API, exporting one Sentinel‑2 scene per site. The script can be limited to a single site via `--index` for fast debugging.
* **`preprocess_multi.py`** – Normalises the raw bands, computes six derived mineral indices, and stacks them into a 12‑channel NumPy array (`features_i.npy`).
* **`generate_labels_multi.py`** – Implements a simple rule‑based labeling: vegetation (NDVI > 0.4) → class 6, otherwise the 75‑th percentile of each index determines the mineral class (1‑5). Background stays 0.
* **`aggregate_data.py`** – Flattens each site’s feature and label cubes, concatenates across sites, and writes two large matrices used for training.
* **`train_multi_model.py`** – Removes background, encodes the remaining integer labels, runs a small hyper‑parameter grid search, and persists the best XGBoost model (`mineral_model.pkl`) together with a `LabelEncoder` (`label_encoder.pkl`).
* **`predict_point.py`** – Downloads a tiny tile centred on a user‑supplied latitude/longitude, reuses the preprocessing logic to extract the centre pixel’s feature vector, loads the saved model/encoder and reports a human‑readable mineral name.
* **`report_multi.py`** – Loads the aggregated test set, evaluates the trained model (accuracy, classification report), visualises a confusion matrix (`confusion_matrix.png`), and can optionally delegate to `predict_point.py` for a single‑point prediction.

The **`pipeline.py`** driver wires the above steps together, exposing `--steps`, `--predict`, and `--report` flags for flexible execution.

---

## Important operational notes

* **Google Earth Engine authentication** – The first time you run any script that touches GEE you must run `earthengine authenticate` followed by `earthengine initialize`. For CI/CD you can set the environment variable `EE_PRIVATE_KEY_FILE` to point at a service‑account JSON key and then call `earthengine initialize`.
* **Disk usage** – Raw Sentinel‑2 GeoTIFFs (`site_<i>_satellite_image.tif`) can be several GB in total. After successful training you may safely delete the `dataset/*.tif` files to reclaim space; the derived `.npy` feature/label files are all that is needed for subsequent model training or inference.
* **Deterministic runs** – Random seeds are fixed (`random_state=42`) in the training script, guaranteeing reproducible test‑set metrics across runs.
* **Extending the dataset** – To add a new mining location, edit `config_multi.py` and append a dict with the required keys (`lat`, `lon`, `buffer`, `start_date`, `end_date`). Then re‑run the pipeline (or at least `download`, `preprocess`, `generate_labels`, `aggregate`, `train`).
* **Model versioning** – The trained model and encoder are written to `dataset/mineral_model.pkl` and `dataset/label_encoder.pkl`. Committing these artefacts together with a git tag or a timestamped copy is recommended when iterating on model architecture or hyper‑parameters.
* **No test suite** – The repository does not include unit tests. Validation is performed via the `report_multi.py` script, which prints accuracy and a confusion matrix. If you add new functionality, consider adding `pytest`‑style tests that import the public functions (e.g., `preprocess_site`, `generate_labels`).
* **Linting / formatting** – No lint configuration is bundled. You may run `black .` or `flake8` locally if desired; there are no project‑specific rules to enforce.

---

## Extending / customizing the pipeline

* **Alternative models** – Swap the `XGBClassifier` in `train_multi_model.py` for any scikit‑learn compatible estimator (e.g., `RandomForestClassifier`, `LogisticRegression`). Adjust the hyper‑parameter grid accordingly.
* **Additional indices** – The preprocessing step computes six mineral‑specific indices. Adding new indices only requires extending the `preprocess_site` function (and mirroring the same logic in `predict_point.py`).
* **Batch predictions** – For bulk inference you can script a loop that calls `predict_point.predict_mineral` for each coordinate pair, or reuse the trained model directly on a stack of feature vectors.
* **Visualization** – The confusion matrix generated by `report_multi.py` uses Seaborn’s default `Blues` palette. Replace the palette or save additional diagnostic plots (e.g., per‑class ROC curves) by editing the `report_multi` function.

---

## Development tips

* Keep the virtual environment directory (`.venv`) out of version control.
* When experimenting with a new site, use `python download_multi.py --index <i>` to fetch only that site’s imagery – it speeds up the edit‑test cycle.
* The `pipeline.py` script prints each invoked command, making it easy to see exactly which step failed if an exception bubbles up.
* If a GEE quota error occurs, wait a few hours or request a higher quota from the GEE console; the scripts do not implement automatic back‑off.

---

*Happy mining!*
