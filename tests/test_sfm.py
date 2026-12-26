"""Checks against a synthetic scene whose cameras and points are known exactly."""
from itertools import combinations

import cv2
import numpy as np
import pytest

from src.bundle_adjustment import bundle_adjustment, jacobian, residuals
from src.camera_pose_estimation import disambiguate_camera_pose, extract_camera_poses
from src.essential_matrix_estimation import compute_essential_matrix
from src.estimation_utils import ransac_fundamental, sampson_distance
from src.feature_extraction import load_matching_files
from src.fundamental_matrix_estimation import VerifiedPair, verify_matches
from src.geometry import project, projection_matrix, reprojection_errors
from src.pnp_estimation import non_linear_pnp, pnp_ransac
from src.reconstruction import Reconstruction
from src.tracks import build_tracks
from src.triangulation import linear_triangulation, refine_points

K = np.array([[530.0, 0, 400], [0, 530, 300], [0, 0, 1]])


def rotation(*rvec):
    return cv2.Rodrigues(np.array(rvec, dtype=float))[0]


def rotation_error_deg(A, B):
    return np.degrees(np.arccos(np.clip((np.trace(A.T @ B) - 1) / 2, -1, 1)))


@pytest.fixture
def scene():
    """Five cameras that turn as they move, so using C as t gives large errors."""
    rng = np.random.default_rng(1)
    X = rng.uniform([-3, -2, 6], [3, 2, 11], (300, 3))
    poses = [(np.eye(3), np.zeros(3))]
    for n in range(1, 5):
        poses.append((rotation(0.02 * n, -0.08 * n, 0.01 * n), np.array([0.8 * n, 0.05 * n, 0.1 * n])))
    return X, poses, [project(K, R, C, X) for R, C in poses]


def test_projection_uses_camera_centre():
    R, C = rotation(0, np.pi / 2, 0), np.array([1.0, 2, 3])
    in_camera_frame = np.array([0.5, -0.25, 4])
    X = R.T @ in_camera_frame + C
    np.testing.assert_allclose(project(K, R, C, X)[0], [400 + 530 / 8, 300 - 530 / 16])


def test_sampson_distance_is_in_pixels():
    F = np.array([[0.0, 0, 0], [0, 0, -1], [0, 1, 0]])  # sideways motion: y1 = y2
    pts1, pts2 = np.array([[10.0, 50]]), np.array([[90.0, 52]])
    expected = 2 / np.sqrt(2)  # a 2 px gap, shared between the two images
    np.testing.assert_allclose(sampson_distance(pts1, pts2, F), expected)
    np.testing.assert_allclose(sampson_distance(pts1, pts2, 1000 * F), expected)


def test_ransac_rejects_outliers_and_recovers_pose(scene):
    _, poses, views = scene
    rng = np.random.default_rng(2)
    pts1 = views[0] + rng.normal(0, 0.3, views[0].shape)
    pts2 = views[2] + rng.normal(0, 0.3, views[2].shape)
    pts2[:90] = rng.uniform([0, 0], [800, 600], (90, 2))
    F, mask = ransac_fundamental(pts1, pts2, rng)
    assert mask[90:].mean() > 0.97
    assert mask[:90].mean() < 0.1

    candidates = extract_camera_poses(compute_essential_matrix(K, F))
    R, C, _, in_front = disambiguate_camera_pose(K, candidates, pts1[mask], pts2[mask])
    true_R, true_C = poses[2]
    assert in_front.mean() > 0.97
    assert rotation_error_deg(R, true_R) < 0.5
    assert C @ true_C / np.linalg.norm(true_C) > np.cos(np.radians(3))


def test_triangulation_is_exact_and_refinement_converges(scene):
    X, poses, views = scene
    np.testing.assert_allclose(
        linear_triangulation(K, *poses[0], *poses[3], views[0], views[3]), X, atol=1e-6)
    P = np.stack([projection_matrix(K, R, C) for R, C in poses])
    start = X + np.random.default_rng(3).normal(0, 0.05, X.shape)
    refined = refine_points(P, start, np.stack(views, axis=1), np.ones((len(X), 5), dtype=bool))
    np.testing.assert_allclose(refined, X, atol=1e-5)


def test_pnp_recovers_pose_and_reports_inliers(scene):
    X, poses, views = scene
    pts = views[4].copy()
    pts[:60] += 80
    R, C, inliers = pnp_ransac(K, pts, X)
    assert set(inliers) == set(range(60, 300))
    R, C = non_linear_pnp(K, pts[inliers], X[inliers], R, C)
    assert rotation_error_deg(R, poses[4][0]) < 1e-3
    np.testing.assert_allclose(C, poses[4][1], atol=1e-4)


def ba_problem(scene):
    X, poses, views = scene
    points, cameras = np.nonzero(np.ones((len(X), len(poses)), dtype=bool))
    return X, poses, cameras, points, np.stack(views, axis=1)[points, cameras]


def test_jacobian_matches_finite_differences(scene):
    X, poses, cameras, points, observations = ba_problem((scene[0][:4], scene[1], [v[:4] for v in scene[2]]))
    rvecs = [np.hstack((cv2.Rodrigues(R)[0].ravel(), C)) for R, C in poses[1:]]
    params = np.hstack(rvecs + [X.ravel()])
    args = (K, poses[0], len(poses), cameras, points, observations)
    step = 1e-6
    numeric = np.column_stack([
        (residuals(params + e, *args) - residuals(params - e, *args)) / (2 * step)
        for e in step * np.eye(len(params))])
    np.testing.assert_allclose(jacobian(params, *args).toarray(), numeric, atol=1e-3)


def test_bundle_adjustment_removes_perturbation_despite_outliers(scene):
    X, poses, cameras, points, observations = ba_problem(scene)
    rng = np.random.default_rng(4)
    bad = rng.random(len(observations)) < 0.02
    corrupted = observations + 40 * bad[:, None]
    start = [poses[0]] + [(rotation(*rng.normal(0, 0.01, 3)) @ R, C + rng.normal(0, 0.03, 3))
                          for R, C in poses[1:]]
    adjusted, X_new = bundle_adjustment(K, start, X + rng.normal(0, 0.03, X.shape),
                                        cameras, points, corrupted)
    np.testing.assert_array_equal(adjusted[0][0], poses[0][0])
    np.testing.assert_array_equal(adjusted[0][1], poses[0][1])
    good_points = ~np.isin(points, points[bad])
    for i, (R, C) in enumerate(adjusted):
        k = good_points & (cameras == i)
        assert reprojection_errors(K, R, C, X_new[points[k]], observations[k]).mean() < 0.1


def test_tracks_are_linked_and_conflicts_dropped():
    def pair(a, b):
        return VerifiedPair(np.eye(3), np.array(a, dtype=float), np.array(b, dtype=float))
    tracks = build_tracks({
        (0, 1): pair([[1, 1], [5, 5]], [[2, 2], [6, 6]]),
        (1, 2): pair([[2, 2], [6, 6]], [[3, 3], [7, 7]]),
        (0, 2): pair([[5, 5]], [[9, 9]]),  # contradicts 5 -> 6 -> 7
    }, 3)
    assert len(tracks) == 1
    np.testing.assert_array_equal(tracks.xy[0], [[1, 1], [2, 2], [3, 3]])


def test_matching_file_format(tmp_path):
    (tmp_path / "matching1.txt").write_text("nFeatures: 1\n3 9 9 9 1.5 2.5 2 3 4 3 5 6 \n")
    (tmp_path / "matching2.txt").write_text("nFeatures: 1\n2 9 9 9 3 4 3 5 6 \n")
    matches = load_matching_files(tmp_path, 3)
    assert {k: (a.tolist(), b.tolist()) for k, (a, b) in matches.items()} == {
        (0, 1): ([[1.5, 2.5]], [[3, 4]]),
        (0, 2): ([[1.5, 2.5]], [[5, 6]]),
        (1, 2): ([[3, 4]], [[5, 6]]),  # listed in both files, kept once
    }


def synthetic_matches(views, rng, outliers=40):
    noisy = [v + rng.normal(0, 0.3, v.shape) for v in views]
    matches = {}
    for i, j in combinations(range(len(views)), 2):
        junk = rng.uniform([0, 0], [800, 600], (2, outliers, 2))
        matches[i, j] = np.vstack((noisy[i], junk[0])), np.vstack((noisy[j], junk[1]))
    return matches


def test_full_reconstruction(scene):
    X, poses, views = scene
    rng = np.random.default_rng(5)
    pairs = verify_matches(synthetic_matches(views, rng), rng)
    r = Reconstruction(K, build_tracks(pairs, 5)).run(pairs)

    assert sorted(r.poses) == [0, 1, 2, 3, 4]
    assert r.has_point.sum() > 280
    assert all(s["mean_px"] < 0.6 for s in r.camera_errors().values())
    # Compare with the truth in the frame and at the scale of the first two cameras used.
    first, second = list(r.poses)[:2]
    R0, C0 = poses[first]
    scale = np.linalg.norm(poses[second][1] - C0)
    for i, (R, C) in r.poses.items():
        assert rotation_error_deg(R, poses[i][0] @ R0.T) < 0.3
        np.testing.assert_allclose(scale * C, R0 @ (poses[i][1] - C0), atol=0.05)


def test_unregistered_image_keeps_numbering(scene):
    """Image 3 has only junk matches: the others must keep their own numbers."""
    _, _, views = scene
    rng = np.random.default_rng(6)
    matches = synthetic_matches(views, rng)
    for key in matches:
        if 2 in key:
            matches[key] = tuple(rng.uniform([0, 0], [800, 600], (2, 100, 2)))
    pairs = verify_matches(matches, rng)
    r = Reconstruction(K, build_tracks(pairs, 5)).run(pairs)
    assert sorted(r.poses) == [0, 1, 3, 4]
    assert sorted(r.camera_errors()) == [1, 2, 4, 5]
