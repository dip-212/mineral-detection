"""download_multi.py

Utility script that iterates over the ten sites defined in ``config_multi.py``
and downloads a single Sentinel‑2 scene per site using the Google Earth Engine
API.  The downloaded GeoTIFF files are stored under ``dataset/site_<i>_satellite_image.tif``.

A ``--index`` argument can be supplied to download **one** site only – handy for
quick debugging.
"""

import argparse
import os
from config_multi import TRAIN_SITES

import ee
import geemap


def download_site(
    lat: float,
    lon: float,
    buffer_km: float,
    start_date: str,
    end_date: str,
    out_path: str,
) -> None:
    """Download a Sentinel‑2 image for a single site.

    Parameters
    ----------
    lat, lon : float
        Geographic coordinates of the site.
    buffer_km : float
        Radius (km) around the point to request.
    start_date, end_date : str
        ISO‑format date range for the image collection.
    out_path : str
        Destination path for the exported GeoTIFF.
    """
    print("Initialising Google Earth Engine …")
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
        raise RuntimeError("No clear images found for the given parameters.")

    image = collection.first().select(["B2", "B3", "B4", "B8", "B11", "B12"]).clip(region)
    geemap.ee_export_image(
        image,
        filename=out_path,
        scale=10,
        region=region,
        file_per_band=False,
    )
    print(f"Saved to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download Sentinel‑2 images for all training sites.")
    parser.add_argument(
        "--index",
        type=int,
        help="If supplied, download only the site at this zero‑based index.",
    )
    args = parser.parse_args()

    os.makedirs("dataset", exist_ok=True)

    if args.index is not None:
        site = TRAIN_SITES[args.index]
        out_file = f"dataset/site_{args.index}_satellite_image.tif"
        download_site(
            lat=site["lat"],
            lon=site["lon"],
            buffer_km=site["buffer"],
            start_date=site["start_date"],
            end_date=site["end_date"],
            out_path=out_file,
        )
    else:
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


if __name__ == "__main__":
    main()
