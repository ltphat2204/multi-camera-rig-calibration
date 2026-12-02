"""Run the Stage 08 pinned OpenCV calibration integration from a fresh process."""

import argparse
import json

from rig_calibration.pipeline import run_pipeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/stage08.yaml", help="repository-relative Stage 08 YAML")
    args = parser.parse_args()
    print(json.dumps(run_pipeline(args.config), indent=2))


if __name__ == "__main__":
    main()
