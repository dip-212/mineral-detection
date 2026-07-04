"""predict_point.py

Command line utility that predicts the dominant mineral for an arbitrary
latitude/longitude point using the trained XGBoost model.

The workflow is:

1. Download a tiny Sentinel‑2 tile centred on the supplied coordinate.
2. Extract a single 12‑dimensional feature vector (the centre pixel).
3. Load the persisted model and ``LabelEncoder``.
4. Predict the class and map it to a human‑readable mineral name.
"""

import argparse
import os
import joblib
import numpy as np
import tifffile as tiff
import ee
import geemap


def download_tile(
    lat: float,
    lon: float,
    buffer_km: float,
    start_date: str,
    end_date: str,
    out_path: str,
) -> None:
    """Export a small Sentinel‑2 scene centred on ``(lat, lon)``.

    The tile is saved as a single GeoTIFF (all six bands combined).
    """
    # 1. Define your Service Account credentials
    service_account = 'mineral-detection@mineral-detection.iam.gserviceaccount.com'
    json_key_path = r'D:\projects\mineral 3\mineral-detection-a92ecc01faef.json'
    
    # 2. Create the credentials object and initialize
    credentials = ee.ServiceAccountCredentials(service_account, json_key_path)
    ee.Initialize(credentials,project="mineral-detection")
    point = ee.Geometry.Point([lon, lat])
    region = point.buffer(buffer_km * 1000).bounds()
    collection = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(region)
        .filterDate(start_date, end_date)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 5))
        .sort("CLOUDY_PIXEL_PERCENTAGE")
    )
    if collection.size().getInfo() == 0:
        raise RuntimeError("No clear images found for the requested point.")
    image = (
        collection.first()
        .select(["B2", "B3", "B4", "B8", "B11", "B12"])
        .clip(region)
    )
    geemap.ee_export_image(
        image,
        filename=out_path,
        scale=10,
        region=region,
        file_per_band=False,
    )
    print(f"Tile saved to {out_path}")


def preprocess_tile(tif_path: str) -> np.ndarray:
    """Read a tile and return the centre pixel as a 12‑dimensional vector.

    The function mirrors the preprocessing logic used for training data.
    """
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
    features = np.stack(
        [
            B2,
            B3,
            B4,
            B8,
            B11,
            B12,
            iron_oxide,
            clay_index,
            carbonate_index,
            ferrous_iron,
            hydrothermal,
            ndvi,
        ],
        axis=2,
    )
    # Grab the centre pixel (approximation of the point).
    centre = features[features.shape[0] // 2, features.shape[1] // 2]
    return centre  # shape (12,)


def predict_mineral(
    lat: float,
    lon: float,
    buffer_km: float = 1.0,
    start_date: str = "2023-01-01",
    end_date: str = "2023-12-31",
) -> None:
    """Run the full prediction pipeline and print the mineral name.
    """
    tmp_tif = "dataset/tmp_point.tif"
    download_tile(lat, lon, buffer_km, start_date, end_date, tmp_tif)
    feature_vec = preprocess_tile(tmp_tif)  # (12,)
    model = joblib.load("dataset/mineral_model.pkl")
    le = joblib.load("dataset/label_encoder.pkl")
    pred_enc = model.predict(feature_vec.reshape(1, -1))[0]
    mapping = {
        1: "Iron Oxide",
        2: "Clay Oxide",
        3: "Carbonate",
        4: "Ferrous",
        5: "Hydrothermal",
        6: "Vegetation",
    }
    mineral_name = mapping.get(pred_enc, f"Class_{pred_enc}")
    print(f"Mineral prediction for ({lat}, {lon}): {mineral_name}")
    # Clean up the temporary file.
    if os.path.exists(tmp_tif):
        os.remove(tmp_tif)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict mineral at a single point using the trained model"
    )
    parser.add_argument("--lat", type=float, required=True, help="Latitude of the target point")
    parser.add_argument("--lon", type=float, required=True, help="Longitude of the target point")
    parser.add_argument(
        "--buffer",
        type=float,
        default=1.0,
        help="Buffer radius in km (default 1 km)",
    )
    parser.add_argument(
        "--start",
        default="2023-01-01",
        help="Start date for Earth Engine search",
    )
    parser.add_argument(
        "--end",
        default="2023-12-31",
        help="End date for Earth Engine search",
    )
    args = parser.parse_args()
    predict_mineral(args.lat, args.lon, args.buffer, args.start, args.end)


if __name__ == "__main__":
    main()
