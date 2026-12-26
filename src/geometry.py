"""Projection helpers shared by every stage.

One convention is used everywhere: a camera is (R, C), where R rotates world
axes into camera axes and C is the camera *centre* in world coordinates, so

    x ~ K R (X - C)        and the usual translation is t = -R C.
"""
import numpy as np


def projection_matrix(K, R, C):
    return K @ R @ np.hstack((np.eye(3), -np.reshape(C, (3, 1))))


def camera_coordinates(R, C, X):
    """World points (N, 3) in the camera frame. Column 2 is the depth."""
    return (np.atleast_2d(X) - np.ravel(C)) @ R.T


def project(K, R, C, X):
    """Project world points (N, 3) to pixels (N, 2)."""
    x = camera_coordinates(R, C, X) @ K.T
    return x[:, :2] / x[:, 2:]


def reprojection_errors(K, R, C, X, pts):
    """Pixel distance between projected points and their observations."""
    return np.linalg.norm(project(K, R, C, X) - pts, axis=1)
