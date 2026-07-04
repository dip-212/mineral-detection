"""generate_labels_multi.py

Creates integer mineral class labels from a 12‑channel feature cube.  The first six
channels are raw Sentinel‑2 bands; channels 6–12 are derived indices (iron,
clay, carbonate, ferrous, hydrothermal, NDVI).

The algorithm mirrors the original single‑site script:

1. Mask vegetation using ``NDVI > 0.4`` (class 6).
2. Within the non‑vegetation area, compute the 75th percentile of each index.
3. Assign mineral classes (1–5) based on which index exceeds its threshold.
4. Background pixels remain ``0``.
"""

import os
import numpy as np


def generate_labels(features_npy: str, out_npy: str) -> None:
    """Generate a label map from a feature cube.

    Parameters
    ----------
    features_npy : str
        Path to ``features_i.npy`` (shape ``H × W × 12``).
    out_npy : str
        Destination ``.npy`` for the integer label map.
    """
    if not os.path.exists(features_npy):
        raise FileNotFoundError(f"{features_npy} not found")

    # Load feature cube.
    features = np.load(features_npy)  # (H, W, 12)

    # Extract the six derived indices (positions 6–12).
    iron, clay, carb, ferr, hydr, ndvi = [features[:, :, idx] for idx in range(6, 12)]

    h, w = ndvi.shape
    labels = np.zeros((h, w), dtype=int)

    # 1. Vegetation mask – very green pixels become class 6.
    labels[ndvi > 0.4] = 6

    # 2. Exclude dense vegetation from mineral search.
    mineral_mask = ndvi < 0.5

    # Helper to compute the 75th percentile on the masked area.
    def perc(arr: np.ndarray) -> float:
        return np.percentile(arr[mineral_mask], 75)

    th_iron = perc(iron)
    th_clay = perc(clay)
    th_carb = perc(carb)
    th_ferr = perc(ferr)
    th_hydr = perc(hydr)

    # 3. Priority order ensures each pixel gets only one label.
    labels[(mineral_mask) & (iron > th_iron)] = 1
    labels[(mineral_mask) & (clay > th_clay)] = 2
    labels[(mineral_mask) & (carb > th_carb)] = 3
    labels[(mineral_mask) & (ferr > th_ferr)] = 4
    labels[(mineral_mask) & (hydr > th_hydr)] = 5

    os.makedirs(os.path.dirname(out_npy), exist_ok=True)
    np.save(out_npy, labels)
    print(
        f"Saved labels to {out_npy} (unique classes: {np.unique(labels)})"
    )


def main() -> None:
    """Process all ten sites in a loop (convenient for command‑line use)."""
    os.makedirs("dataset", exist_ok=True)
    for i in range(10):
        feats = f"dataset/features_{i}.npy"
        lbls = f"dataset/labels_{i}.npy"
        generate_labels(feats, lbls)


if __name__ == "__main__":
    main()
