"""Relative pose of a second camera from the essential matrix."""
import numpy as np

from src.geometry import camera_coordinates
from src.triangulation import linear_triangulation


def extract_camera_poses(E):
    """The four (R, C) candidates for camera 2, with camera 1 at the origin."""
    U, _, Vt = np.linalg.svd(E)
    W = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    t = U[:, 2]
    poses = []
    for R in (U @ W @ Vt, U @ W.T @ Vt):
        R = R * np.sign(np.linalg.det(R))
        poses += [(R, -R.T @ t), (R, R.T @ t)]
    return poses


def disambiguate_camera_pose(K, poses, pts1, pts2):
    """Cheirality check: the candidate with most points in front of both cameras.

    Returns (R, C, X, mask of the points in front of both cameras).
    """
    best = None
    for R, C in poses:
        X = linear_triangulation(K, np.eye(3), np.zeros(3), R, C, pts1, pts2)
        in_front = (X[:, 2] > 0) & (camera_coordinates(R, C, X)[:, 2] > 0)
        if best is None or in_front.sum() > best[3].sum():
            best = R, C, X, in_front
    return best
