"""Pairwise matches, from SIFT or from the supplied matching files.

Both sources return {(i, j): (pts_i, pts_j)} with zero-based image indices, i < j.
"""
import logging
import os
from collections import defaultdict
from itertools import combinations

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def match_sift(images, ratio=0.8, contrast_threshold=0.01):
    """Detect SIFT features and match every image pair.

    A match must pass Lowe's ratio test and be the nearest neighbour both ways.
    """
    sift = cv2.SIFT_create(contrastThreshold=contrast_threshold)
    features = []
    for n, image in enumerate(images, start=1):
        keypoints, desc = sift.detectAndCompute(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), None)
        if desc is None:
            keypoints, desc = [], np.zeros((0, 128), np.float32)
        # RootSIFT: compare descriptors with the Hellinger distance.
        desc = np.sqrt(desc / np.maximum(desc.sum(axis=1, keepdims=True), 1e-12))
        xy = np.array([k.pt for k in keypoints], dtype=float).reshape(-1, 2)
        logger.info("Image %d: %d SIFT features", n, len(xy))
        features.append((xy, desc.astype(np.float32)))

    matcher = cv2.BFMatcher(cv2.NORM_L2)
    matches = {}
    for i, j in combinations(range(len(images)), 2):
        (xy_i, desc_i), (xy_j, desc_j) = features[i], features[j]
        pairs = []
        if len(xy_i) >= 2 and len(xy_j) >= 2:
            reverse = {m.queryIdx: m.trainIdx for m in matcher.match(desc_j, desc_i)}
            pairs = [(m.queryIdx, m.trainIdx) for m, second in matcher.knnMatch(desc_i, desc_j, k=2)
                     if m.distance < ratio * second.distance
                     and reverse[m.trainIdx] == m.queryIdx]
        pairs = np.array(pairs, dtype=int).reshape(-1, 2)
        matches[i, j] = xy_i[pairs[:, 0]], xy_j[pairs[:, 1]]
    return matches


def load_matching_files(directory, num_images):
    """Read matching1.txt ... matching{N-1}.txt.

    Each row of matching{n}.txt holds: the number of images that see the feature
    (including n), R G B, x y in image n, then (image id, x, y) for the others.
    """
    pairs = defaultdict(set)
    for n in range(1, num_images):
        with open(os.path.join(directory, f"matching{n}.txt")) as f:
            next(f)  # "nFeatures: ..."
            for line in f:
                values = [float(v) for v in line.split()]
                if not values:
                    continue
                points = {n - 1: tuple(values[4:6])}
                for k in range(int(values[0]) - 1):
                    image_id, x, y = values[6 + 3 * k:9 + 3 * k]
                    if image_id <= num_images:
                        points[int(image_id) - 1] = (x, y)
                for i, j in combinations(sorted(points), 2):
                    pairs[i, j].add(points[i] + points[j])

    matches = {}
    for i, j in combinations(range(num_images), 2):
        rows = np.array(sorted(pairs[i, j]), dtype=float).reshape(-1, 4)
        matches[i, j] = rows[:, :2], rows[:, 2:]
    return matches
