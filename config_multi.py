"""Configuration for the multi‑site mineral detection pipeline.

This module defines a list ``TRAIN_SITES`` that holds ten hard‑coded mining
locations.  Each entry is a dictionary with the following keys:

* ``lat`` – latitude in decimal degrees
* ``lon`` – longitude in decimal degrees
* ``buffer`` – radius (km) used when querying Google Earth Engine
* ``start_date`` / ``end_date`` – ISO‑format dates for the image collection

A tiny helper ``get_site(i)`` returns the dictionary at index ``i``.
"""

# ---------------------------------------------------------------------------
# List of training sites – feel free to edit or extend this list.
# ---------------------------------------------------------------------------
TRAIN_SITES = [
    {"lat": -23.5, "lon": -69.2, "buffer": 5, "start_date": "2023-01-01", "end_date": "2023-12-31"},
    {"lat": -22.9, "lon": -68.9, "buffer": 5, "start_date": "2023-01-01", "end_date": "2023-12-31"},
    {"lat": -23.2, "lon": -69.0, "buffer": 5, "start_date": "2023-01-01", "end_date": "2023-12-31"},
    {"lat": -23.0, "lon": -69.3, "buffer": 5, "start_date": "2023-01-01", "end_date": "2023-12-31"},
    {"lat": -23.4, "lon": -69.1, "buffer": 5, "start_date": "2023-01-01", "end_date": "2023-12-31"},
    {"lat": -23.6, "lon": -69.4, "buffer": 5, "start_date": "2023-01-01", "end_date": "2023-12-31"},
    {"lat": -23.1, "lon": -68.8, "buffer": 5, "start_date": "2023-01-01", "end_date": "2023-12-31"},
    {"lat": -23.3, "lon": -69.5, "buffer": 5, "start_date": "2023-01-01", "end_date": "2023-12-31"},
    {"lat": -23.7, "lon": -69.0, "buffer": 5, "start_date": "2023-01-01", "end_date": "2023-12-31"},
    {"lat": -23.8, "lon": -68.7, "buffer": 5, "start_date": "2023-01-01", "end_date": "2023-12-31"},
]


def get_site(i: int):
    """Return the ``i``‑th site dictionary.

    Raises
    ------
    IndexError
        If ``i`` is outside the range of ``TRAIN_SITES``.
    """
    return TRAIN_SITES[i]
