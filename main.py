"""Reconstruct camera poses and a sparse 3D point cloud from a few photos."""
import argparse
import logging
import os

import cv2
import numpy as np

from src.feature_extraction import load_matching_files, match_sift
from src.fundamental_matrix_estimation import verify_matches
from src.reconstruction import Reconstruction
from src.tracks import build_tracks
from utils.data_utils import load_calibration, load_images, save_json, save_ply, track_colors
from utils.logging_utils import setup_logging
from utils.visualization_utils import save_all

logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_path", default="data", help="folder with images/ and calibration.txt")
    parser.add_argument("--output_path", default="outputs", help="folder for the results")
    parser.add_argument("--num_images", type=int, default=5, help="use images 1.png to N.png")
    parser.add_argument("--matches", choices=("sift", "files"), default="sift",
                        help="detect and match SIFT features, or read matching_files/")
    parser.add_argument("--seed", type=int, default=0, help="random seed for RANSAC")
    return parser.parse_args()


def build_metrics(reconstruction, args):
    r = reconstruction
    # The first adjustment that includes every camera is where the last one settles in.
    stage = next(s for s in r.history if s["cameras"] == len(r.poses))
    final = r.camera_errors()
    return {
        "matches": args.matches,
        "seed": args.seed,
        "registered_images": [i + 1 for i in sorted(r.poses)],
        "points": int(r.has_point.sum()),
        "observations": int(r.active.sum()),
        "mean_error_px": r.mean_error(final),
        "last_camera_bundle_adjustment": {"before": stage["before"], "after": stage["after"]},
        "final": final,
        "history": r.history,
        "cameras": {i + 1: {"R": R.tolist(), "C": C.tolist()} for i, (R, C) in sorted(r.poses.items())},
    }


def print_summary(metrics):
    stage = metrics["last_camera_bundle_adjustment"]
    print("\nMean reprojection error (px)")
    print("camera   before BA   after BA   final   observations")
    for i, final in metrics["final"].items():
        print(f"{i:>6}   {stage['before'][i]['mean_px']:9.3f}   {stage['after'][i]['mean_px']:8.3f}"
              f"   {final['mean_px']:5.3f}   {final['observations']:12d}")
    print(f"\n{metrics['points']} points, {metrics['observations']} observations, "
          f"mean error {metrics['mean_error_px']:.3f} px")


def main():
    args = parse_args()
    setup_logging()
    rng = np.random.default_rng(args.seed)
    cv2.setRNGSeed(args.seed)

    images = load_images(os.path.join(args.data_path, "images"), args.num_images)
    K = load_calibration(os.path.join(args.data_path, "calibration.txt"))
    if args.matches == "sift":
        matches = match_sift(images)
    else:
        matches = load_matching_files(os.path.join(args.data_path, "matching_files"), len(images))

    pairs = verify_matches(matches, rng)
    tracks = build_tracks(pairs, len(images))
    logger.info("%d tracks, %d of them in three or more images",
                len(tracks), (tracks.visible.sum(axis=1) >= 3).sum())
    reconstruction = Reconstruction(K, tracks).run(pairs)

    os.makedirs(args.output_path, exist_ok=True)
    colors = track_colors(images, tracks)
    found = reconstruction.has_point
    save_ply(os.path.join(args.output_path, "point_cloud.ply"), reconstruction.X[found], colors[found])
    metrics = build_metrics(reconstruction, args)
    save_json(os.path.join(args.output_path, "metrics.json"), metrics)
    save_all(args.output_path, images, pairs, reconstruction, colors)
    print_summary(metrics)
    print(f"Results saved in {args.output_path}")


if __name__ == "__main__":
    main()
