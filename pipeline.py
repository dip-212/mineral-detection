"""pipeline.py

Driver that orchestrates the entire multi‑site mineral‑detection workflow.
It simply invokes the individual scripts in the correct order and optionally
adds post‑processing steps such as a single‑point prediction or a full report.

Typical usage examples::

    # Run the whole pipeline (download → preprocess → labels → aggregate → train)
    python pipeline.py

    # Run only the download step (useful for debugging)
    python pipeline.py --steps download

    # Run everything and then predict a point
    python pipeline.py --predict --lat -23.5 --lon -69.2

    # Run everything and generate the evaluation report
    python pipeline.py --report
"""

import argparse
import subprocess
import sys
import os

# Mapping of logical step names to the concrete script files.
STEP_SCRIPTS = {
    "download": "download_multi.py",
    "preprocess": "preprocess_multi.py",
    "labels": "generate_labels_multi.py",
    "aggregate": "aggregate_data.py",
    "train": "train_multi_model.py",
}


def run_script(script: str, extra_args: list[str] | None = None) -> None:
    """Execute a Python script with the current interpreter.

    Parameters
    ----------
    script : str
        Relative path to the script (e.g. ``download_multi.py``).
    extra_args : list[str] | None
        Additional command‑line arguments passed to the script.
    """
    cmd = [sys.executable, script]
    if extra_args:
        cmd.extend(extra_args)
    print(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    # Stream stdout/stderr so the user sees progress.
    sys.stdout.write(result.stdout)
    if result.stderr:
        sys.stderr.write(result.stderr)
    result.check_returncode()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the mineral detection pipeline")
    parser.add_argument(
        "--steps",
        nargs="+",
        choices=list(STEP_SCRIPTS.keys()),
        help="Execute only the listed steps (default: all steps).",
    )
    parser.add_argument(
        "--predict",
        action="store_true",
        help="After pipeline finishes, run a single‑point prediction.",
    )
    parser.add_argument("--lat", type=float, help="Latitude for prediction (required with --predict)")
    parser.add_argument("--lon", type=float, help="Longitude for prediction (required with --predict)")
    parser.add_argument(
        "--buffer",
        type=float,
        default=1.0,
        help="Buffer radius in km for the prediction tile (default 1.0).",
    )
    parser.add_argument(
        "--report",
        action="store_true",
        help="After pipeline finishes, generate the evaluation report.",
    )
    args = parser.parse_args()

    # -----------------------------------------------------------------
    # Determine which steps to run.
    # -----------------------------------------------------------------
    steps_to_run = args.steps if args.steps else list(STEP_SCRIPTS.keys())
    for step in steps_to_run:
        script = STEP_SCRIPTS[step]
        run_script(script)

    # -----------------------------------------------------------------
    # Optional post‑pipeline actions.
    # -----------------------------------------------------------------
    if args.predict:
        if args.lat is None or args.lon is None:
            parser.error("--lat and --lon are required when --predict is used")
        pred_args = [
            "--lat",
            str(args.lat),
            "--lon",
            str(args.lon),
            "--buffer",
            str(args.buffer),
        ]
        run_script("predict_point.py", pred_args)

    if args.report:
        run_script("report_multi.py")


if __name__ == "__main__":
    main()
