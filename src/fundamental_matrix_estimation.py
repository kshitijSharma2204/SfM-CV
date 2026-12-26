"""Geometric verification of the matches in every image pair."""
import logging
from dataclasses import dataclass

import numpy as np

from src.estimation_utils import ransac_fundamental, sampson_distance

logger = logging.getLogger(__name__)


@dataclass
class VerifiedPair:
    F: np.ndarray
    pts1: np.ndarray
    pts2: np.ndarray


def one_to_one(pts1, pts2, cost):
    """Indices of the cheapest matches that use every keypoint at most once."""
    used1, used2, keep = set(), set(), []
    for k in np.argsort(cost, kind="stable"):
        a, b = tuple(pts1[k]), tuple(pts2[k])
        if a not in used1 and b not in used2:
            used1.add(a)
            used2.add(b)
            keep.append(k)
    return np.sort(np.array(keep, dtype=int))


def verify_matches(matches, rng, threshold=1.5, min_inliers=20):
    """Fit F to each pair and keep its inliers. Pairs with too few are dropped."""
    verified = {}
    for (i, j), (pts1, pts2) in matches.items():
        F, mask = ransac_fundamental(pts1, pts2, rng, threshold)
        inliers1, inliers2 = pts1[mask], pts2[mask]
        if F is not None:
            keep = one_to_one(inliers1, inliers2, sampson_distance(inliers1, inliers2, F))
            inliers1, inliers2 = inliers1[keep], inliers2[keep]
        accepted = len(inliers1) >= min_inliers
        logger.info("Images %d-%d: %d of %d matches verified%s", i + 1, j + 1,
                    len(inliers1), len(pts1), "" if accepted else " (pair dropped)")
        if accepted:
            verified[i, j] = VerifiedPair(F, inliers1, inliers2)
    return verified
