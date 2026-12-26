"""Fundamental matrix estimation: normalized 8-point algorithm inside RANSAC."""
import numpy as np


def to_homogeneous(pts):
    return np.column_stack((pts, np.ones(len(pts))))


def normalize_points(pts):
    """Move the centroid to the origin and the RMS distance from it to sqrt(2)."""
    mean = pts.mean(axis=0)
    rms = np.sqrt(np.mean(np.sum((pts - mean) ** 2, axis=1)))
    s = np.sqrt(2) / max(rms, 1e-12)
    T = np.array([[s, 0, -s * mean[0]], [0, s, -s * mean[1]], [0, 0, 1]])
    return to_homogeneous(pts) @ T.T, T


def _eight_point(x1, x2):
    """Rank-2 F for each set of normalized correspondences, (..., N, 3) -> (..., 3, 3)."""
    A = (x2[..., :, None] * x1[..., None, :]).reshape(*x1.shape[:-1], 9)
    _, vectors = np.linalg.eigh(np.swapaxes(A, -1, -2) @ A)
    F = vectors[..., 0].reshape(*x1.shape[:-2], 3, 3)
    U, S, Vt = np.linalg.svd(F)
    S[..., 2] = 0
    return (U * S[..., None, :]) @ Vt


def estimate_fundamental_matrix(pts1, pts2):
    """F with x2' F x1 = 0 from at least 8 matches, or None if there are too few."""
    if len(pts1) < 8:
        return None
    x1, T1 = normalize_points(pts1)
    x2, T2 = normalize_points(pts2)
    F = T2.T @ _eight_point(x1, x2) @ T1
    return F / np.linalg.norm(F)


def sampson_distance(pts1, pts2, F):
    """First-order distance in pixels to the epipolar constraint. F may be (..., 3, 3)."""
    x1, x2 = to_homogeneous(pts1), to_homogeneous(pts2)
    l2 = x1 @ np.swapaxes(F, -1, -2)
    l1 = x2 @ F
    numerator = np.abs(np.sum(x2 * l2, axis=-1))
    squared_norm = (l1[..., :2] ** 2).sum(-1) + (l2[..., :2] ** 2).sum(-1)
    return numerator / np.sqrt(np.maximum(squared_norm, 1e-24))


def ransac_fundamental(pts1, pts2, rng, threshold=1.5, max_iterations=10000,
                       confidence=0.999, batch_size=250):
    """Robustly fit F, then re-estimate it from all of its inliers.

    ``threshold`` is a Sampson distance in pixels. Returns (F, inlier mask), or
    (None, all-False mask) when no model is found.
    """
    n = len(pts1)
    best_F, best_mask = None, np.zeros(n, dtype=bool)
    if n < 8:
        return best_F, best_mask

    x1, T1 = normalize_points(pts1)
    x2, T2 = normalize_points(pts2)
    done, needed = 0, max_iterations
    while done < needed:
        samples = np.argpartition(rng.random((batch_size, n)), 7, axis=1)[:, :8]
        F = T2.T @ _eight_point(x1[samples], x2[samples]) @ T1
        masks = sampson_distance(pts1, pts2, F) < threshold
        best = masks.sum(axis=1).argmax()
        if masks[best].sum() > best_mask.sum():
            best_F, best_mask = F[best], masks[best]
            p_good_sample = best_mask.mean() ** 8
            if p_good_sample >= 1:
                break
            needed = min(max_iterations,
                         np.log(1 - confidence) / np.log1p(-p_good_sample))
        done += batch_size

    for _ in range(10):
        F = estimate_fundamental_matrix(pts1[best_mask], pts2[best_mask])
        if F is None:
            break
        mask = sampson_distance(pts1, pts2, F) < threshold
        if mask.sum() < best_mask.sum():
            break
        converged = np.array_equal(mask, best_mask)
        best_F, best_mask = F, mask
        if converged:
            break
    if best_F is None:
        return None, best_mask
    return best_F / np.linalg.norm(best_F), best_mask
