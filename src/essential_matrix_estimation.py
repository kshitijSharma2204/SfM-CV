import numpy as np


def compute_essential_matrix(K, F):
    """E = K' F K, with its singular values set to (1, 1, 0)."""
    U, _, Vt = np.linalg.svd(K.T @ F @ K)
    return U @ np.diag([1.0, 1.0, 0.0]) @ Vt
