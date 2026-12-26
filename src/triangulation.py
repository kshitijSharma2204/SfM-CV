"""Triangulation of points seen by two or more cameras."""
import numpy as np

from src.geometry import projection_matrix


def triangulate_multiview(P, xy, visible):
    """Linear (DLT) triangulation.

    P is (M, 3, 4), xy (N, M, 2) and visible (N, M). Returns points (N, 3).
    """
    # Each view gives two rows, x P3 - P1 and y P3 - P2; hidden views give zeros.
    A = xy[..., None] * P[None, :, 2:3, :] - P[None, :, :2, :]
    A = A / np.linalg.norm(A, axis=-1, keepdims=True)
    A = (A * visible[..., None, None]).reshape(len(xy), -1, 4)
    X = np.linalg.svd(A, full_matrices=False)[2][:, -1]
    w = np.where(np.abs(X[:, 3:]) < 1e-12, 1e-12, X[:, 3:])
    return X[:, :3] / w


def linear_triangulation(K, R1, C1, R2, C2, pts1, pts2):
    P = np.stack((projection_matrix(K, R1, C1), projection_matrix(K, R2, C2)))
    xy = np.stack((pts1, pts2), axis=1)
    return triangulate_multiview(P, xy, np.ones(xy.shape[:2], dtype=bool))


def _residuals(P, X, xy, visible):
    x = np.einsum("mij,nj->nmi", P, np.column_stack((X, np.ones(len(X)))))
    residuals = (x[..., :2] / x[..., 2:] - xy) * visible[..., None]
    return residuals, x


def refine_points(P, X, xy, visible, iterations=10):
    """Minimize the reprojection error of every point (batched Levenberg-Marquardt)."""
    X = X.copy()
    damping = np.full(len(X), 1e-3)
    r, x = _residuals(P, X, xy, visible)
    cost = (r ** 2).sum((1, 2))
    for _ in range(iterations):
        z = x[..., 2, None, None]
        J = (P[None, :, :2, :3] - (x[..., :2] / x[..., 2:])[..., None] * P[None, :, 2:3, :3]) / z
        J = J * visible[..., None, None]
        H = np.einsum("nmki,nmkj->nij", J, J)
        g = np.einsum("nmki,nmk->ni", J, r)
        diagonal = np.einsum("nii->ni", H)
        H = H + np.einsum("ni,ij->nij", damping[:, None] * diagonal + 1e-12, np.eye(3))
        candidate = X - np.linalg.solve(H, g[..., None])[..., 0]
        r_new, x_new = _residuals(P, candidate, xy, visible)
        cost_new = (r_new ** 2).sum((1, 2))
        better = cost_new < cost
        X[better], r[better], x[better] = candidate[better], r_new[better], x_new[better]
        cost[better] = cost_new[better]
        damping = np.where(better, damping / 10, damping * 10)
    return X


def triangulation_angles(centers, X, visible):
    """Largest angle in degrees between the rays from each point to its cameras."""
    rays = centers[None] - X[:, None]
    rays /= np.maximum(np.linalg.norm(rays, axis=-1, keepdims=True), 1e-12)
    cosines = np.einsum("nai,nbi->nab", rays, rays)
    both = visible[:, :, None] & visible[:, None, :]
    cosines = np.where(both, cosines, 1.0).min(axis=(1, 2))
    return np.degrees(np.arccos(np.clip(cosines, -1, 1)))
