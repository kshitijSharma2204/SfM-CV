"""Joint refinement of camera poses and 3D points."""
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import csr_matrix


def bundle_adjustment(K, poses, X, camera_indices, point_indices, observations,
                      loss_scale=1.0, max_evaluations=60):
    """Minimize the reprojection error with a robust soft-L1 loss.

    poses is a list of (R, C). The first camera is held fixed, which pins down the
    position and orientation of the reconstruction. Overall scale stays free
    because it does not affect the error. Returns (poses, X).
    """
    x0 = np.hstack([np.hstack((cv2.Rodrigues(R)[0].ravel(), np.ravel(C))) for R, C in poses[1:]]
                   + [X.ravel()])
    args = (K, poses[0], len(poses), camera_indices, point_indices, observations)
    result = least_squares(residuals, x0, jac=jacobian, args=args, method="trf",
                           x_scale="jac", loss="soft_l1", f_scale=loss_scale,
                           ftol=1e-6, xtol=1e-8, max_nfev=max_evaluations)
    rotations, centers, X, _ = unpack(result.x, poses[0], len(poses))
    return list(zip(rotations, centers)), X


def unpack(params, fixed_pose, n_cameras):
    """Rotations, centres, points and dR/drvec (M, 3, 3, 3) from the parameters."""
    split = 6 * (n_cameras - 1)
    rotations, centers = [fixed_pose[0]], [np.ravel(fixed_pose[1])]
    derivatives = [np.zeros((3, 3, 3))]
    for camera in params[:split].reshape(-1, 6):
        R, dR = cv2.Rodrigues(camera[:3])
        rotations.append(R)
        centers.append(camera[3:])
        derivatives.append(dR.reshape(3, 3, 3))
    return np.array(rotations), np.array(centers), params[split:].reshape(-1, 3), np.array(derivatives)


def residuals(params, K, fixed_pose, n_cameras, camera_indices, point_indices, observations):
    R, C, X, _ = unpack(params, fixed_pose, n_cameras)
    offset = X[point_indices] - C[camera_indices]
    x = np.einsum("nij,nj->ni", K @ R[camera_indices], offset)
    return (x[:, :2] / x[:, 2:] - observations).ravel()


def jacobian(params, K, fixed_pose, n_cameras, camera_indices, point_indices, observations):
    """Analytic sparse Jacobian: each residual depends on one camera and one point."""
    R, C, X, dR = unpack(params, fixed_pose, n_cameras)
    n = len(observations)
    offset = X[point_indices] - C[camera_indices]
    KR = K @ R[camera_indices]
    x = np.einsum("nij,nj->ni", KR, offset)

    # d(pixel) / d(homogeneous image point)
    dpixel = np.zeros((n, 2, 3))
    dpixel[:, 0, 0] = dpixel[:, 1, 1] = 1 / x[:, 2]
    dpixel[:, :, 2] = -x[:, :2] / x[:, 2:] ** 2

    d_point = dpixel @ KR
    d_rotation = dpixel @ K @ np.einsum("nkij,nj->nik", dR[camera_indices], offset)
    blocks = np.concatenate((d_rotation, -d_point, d_point), axis=2)

    columns = np.hstack((6 * (camera_indices[:, None] - 1) + np.arange(6),
                         6 * (n_cameras - 1) + 3 * point_indices[:, None] + np.arange(3)))
    rows = np.broadcast_to(np.arange(2 * n).reshape(n, 2, 1), blocks.shape)
    columns = np.broadcast_to(columns[:, None, :], blocks.shape)
    free = columns >= 0  # the fixed camera has no parameters
    return csr_matrix((blocks[free], (rows[free], columns[free])), shape=(2 * n, len(params)))
