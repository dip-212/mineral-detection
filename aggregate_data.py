"""aggregate_data.py

Combines per‑site ``features_i.npy`` and ``labels_i.npy`` into two large
arrays that are used for model training:

* ``all_features.npy`` – shape ``(N, 12)`` where ``N`` is the total number of
  non‑background pixels across all sites.
* ``all_labels.npy``   – shape ``(N,)`` containing the corresponding class
  integers.
"""

import os
import numpy as np


def aggregate_data(
    num_sites: int = 10,
    out_features: str = "dataset/all_features.npy",
    out_labels: str = "dataset/all_labels.npy",
) -> None:
    """Load each site's feature/label files, flatten, and concatenate.

    Parameters
    ----------
    num_sites : int, optional
        Number of training sites (default 10).
    out_features, out_labels : str, optional
        Destination ``.npy`` files.
    """
    feature_list = []
    label_list = []
    for i in range(num_sites):
        feat_path = f"dataset/features_{i}.npy"
        lbl_path = f"dataset/labels_{i}.npy"
        if not (os.path.exists(feat_path) and os.path.exists(lbl_path)):
            raise FileNotFoundError(
                f"Missing data for site {i}: {feat_path} or {lbl_path}"
            )
        feats = np.load(feat_path)  # (H, W, 12)
        lbls = np.load(lbl_path)    # (H, W)
        feature_list.append(feats.reshape(-1, feats.shape[2]))  # (pixels, 12)
        label_list.append(lbls.reshape(-1))                    # (pixels,)

    all_features = np.concatenate(feature_list, axis=0)
    all_labels = np.concatenate(label_list, axis=0)

    os.makedirs(os.path.dirname(out_features), exist_ok=True)
    np.save(out_features, all_features)
    np.save(out_labels, all_labels)
    print(
        f"Aggregated {num_sites} sites -> features shape {all_features.shape}, "
        f"labels shape {all_labels.shape}"
    )


if __name__ == "__main__":
    aggregate_data()
