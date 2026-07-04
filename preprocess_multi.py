"""preprocess_multi.py

Thin wrapper that reads each downloaded GeoTIFF (produced by ``download_multi.py``)
and computes a 12‑channel feature cube:

* 6 raw Sentinel‑2 surface‑reflectance bands (B2, B3, B4, B8, B11, B12)
* 6 derived mineral indices (iron oxide, clay, carbonate, ferrous, hydrothermal, NDVI)

The resulting ``.npy`` files are saved as ``dataset/features_<i>.npy``.
"""

import os
import numpy as np
import tifffile as tiff


def preprocess_site(input_tif: str, out_npy: str) -> None:
    """Read a Sentinel‑2 GeoTIFF, normalise, compute indices and save as ``.npy``.

    Parameters
    ----------
    input_tif : str
        Path to the downloaded GeoTIFF (expected 6 bands).
    out_npy : str
        Destination ``.npy`` file for the feature cube.
    """
    if not os.path.exists(input_tif):
        raise FileNotFoundError(f"{input_tif} not found")

    # Load GeoTIFF.  GEE exports as (bands, H, W); transpose to (H, W, bands).
    data = tiff.imread(input_tif)
    if data.ndim == 3 and data.shape[0] == 6:
        data = data.transpose(1, 2, 0)

    # Sentinel‑2 SR values are in the 0‑10000 range – normalise to 0‑1.
    data = data.astype(np.float32) / 10000.0

    # Split raw bands for readability.
    B2, B3, B4, B8, B11, B12 = [data[:, :, i] for i in range(6)]
    eps = 1e-6

    # Derived mineral indices (small epsilon avoids division‑by‑zero).
    iron_oxide = B4 / (B2 + eps)
    clay_index = B11 / (B12 + eps)
    carbonate_index = B11 / (B4 + eps)
    ferrous_iron = B12 / (B8 + eps)
    hydrothermal = B11 / (B3 + eps)
    ndvi = (B8 - B4) / (B8 + B4 + eps)

    # Stack raw bands + indices -> shape (H, W, 12).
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

    os.makedirs(os.path.dirname(out_npy), exist_ok=True)
    np.save(out_npy, features)
    print(f"Saved features to {out_npy} (shape {features.shape})")


def main() -> None:
    """Process *all* sites in a loop.  Intended for command‑line execution.
    """
    os.makedirs("dataset", exist_ok=True)
    for i in range(10):
        in_path = f"dataset/site_{i}_satellite_image.tif"
        out_path = f"dataset/features_{i}.npy"
        preprocess_site(in_path, out_path)


if __name__ == "__main__":
    main()
