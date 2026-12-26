"""Camera pose from 2D-3D correspondences."""
import cv2
import numpy as np
from scipy.optimize import least_squares

from src.geometry import project


def pnp_ransac(K, pts_2d, pts_3d, threshold=4.0, iterations=5000):
    """Returns (R, C, inlier indices), or None if no pose is found."""
    if len(pts_3d) < 6:
        return None
    ok, rvec, tvec, inliers = cv2.solvePnPRansac(
        pts_3d.astype(float), pts_2d.astype(float), K, None, flags=cv2.SOLVEPNP_EPNP,
        reprojectionError=threshold, iterationsCount=iterations, confidence=0.9999)
    if not ok or inliers is None:
        return None
    R = cv2.Rodrigues(rvec)[0]
    return R, (-R.T @ tvec).ravel(), inliers.ravel()


def non_linear_pnp(K, pts_2d, pts_3d, R, C):
    """Minimize the reprojection error over the pose. Pass inliers only."""
    x0 = np.hstack((cv2.Rodrigues(R)[0].ravel(), np.ravel(C)))
    x = least_squares(pnp_residuals, x0, args=(K, pts_2d, pts_3d), x_scale="jac").x
    return cv2.Rodrigues(x[:3])[0], x[3:]


def pnp_residuals(params, K, pts_2d, pts_3d):
    R = cv2.Rodrigues(params[:3])[0]
    return (project(K, R, params[3:], pts_3d) - pts_2d).ravel()
