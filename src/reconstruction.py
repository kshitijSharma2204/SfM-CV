"""Incremental reconstruction: start from two views, then add one camera at a time."""
import logging

import numpy as np

from src.bundle_adjustment import bundle_adjustment
from src.camera_pose_estimation import disambiguate_camera_pose, extract_camera_poses
from src.essential_matrix_estimation import compute_essential_matrix
from src.geometry import camera_coordinates, projection_matrix, reprojection_errors
from src.pnp_estimation import non_linear_pnp, pnp_ransac
from src.triangulation import refine_points, triangulate_multiview, triangulation_angles

logger = logging.getLogger(__name__)


class Reconstruction:
    """Cameras and points estimated so far.

    poses   {image index: (R, C)}. Images that fail to register are simply absent.
    X       (T, 3), one point per track; only valid where has_point.
    active  (T, N), the observations that support a point. Outliers are switched off.
    """

    def __init__(self, K, tracks, max_error=3.0, min_angle=1.5, min_pnp_inliers=15):
        self.K = K
        self.tracks = tracks
        self.max_error = max_error
        self.min_angle = min_angle
        self.min_pnp_inliers = min_pnp_inliers
        self.poses = {}
        self.X = np.zeros((len(tracks), 3))
        self.has_point = np.zeros(len(tracks), dtype=bool)
        self.active = np.zeros_like(tracks.visible)
        self.history = []

    def run(self, pairs):
        """Register every image that can be registered. Returns self."""
        self.initialize(pairs)
        self.adjust()
        failed = set()
        while True:
            image = self.next_image(failed)
            if image is None:
                break
            if not self.register(image):
                failed.add(image)
                continue
            failed.clear()  # new points may make an earlier failure solvable
            self.triangulate()
            self.adjust()
        # Tracks rejected early may be good now that all the poses are accurate.
        for _ in range(2):
            self.triangulate()
            self.adjust()
        missing = sorted(set(range(self.tracks.visible.shape[1])) - set(self.poses))
        if missing:
            logger.warning("Images not registered: %s", [i + 1 for i in missing])
        return self

    def initialize(self, pairs):
        """Start from the pair with the most well-conditioned points."""
        best = None
        for (i, j), pair in pairs.items():
            poses = extract_camera_poses(compute_essential_matrix(self.K, pair.F))
            R, C, X, in_front = disambiguate_camera_pose(self.K, poses, pair.pts1, pair.pts2)
            angles = triangulation_angles(np.stack((np.zeros(3), C)), X,
                                          np.ones((len(X), 2), dtype=bool))
            good = (in_front & (angles > 2 * self.min_angle)
                    & (reprojection_errors(self.K, np.eye(3), np.zeros(3), X, pair.pts1) < self.max_error)
                    & (reprojection_errors(self.K, R, C, X, pair.pts2) < self.max_error))
            if best is None or good.sum() > best[0]:
                best = good.sum(), i, j, R, C
        if best is None or best[0] < 8:
            raise RuntimeError("No image pair is good enough to start a reconstruction")
        count, i, j, R, C = best
        logger.info("Starting from images %d and %d (%d good points)", i + 1, j + 1, count)
        self.poses = {i: (np.eye(3), np.zeros(3)), j: (R, C)}
        self.triangulate()

    def next_image(self, exclude):
        """The unregistered image that sees the most existing points."""
        counts = {i: int((self.has_point & self.tracks.visible[:, i]).sum())
                  for i in range(self.tracks.visible.shape[1])
                  if i not in self.poses and i not in exclude}
        return max(counts, key=counts.get) if counts else None

    def register(self, image):
        seen = np.flatnonzero(self.has_point & self.tracks.visible[:, image])
        pts_2d, pts_3d = self.tracks.xy[seen, image], self.X[seen]
        result = pnp_ransac(self.K, pts_2d, pts_3d)
        inliers = [] if result is None else result[2]
        if len(inliers) < self.min_pnp_inliers:
            logger.warning("Image %d: PnP failed (%d inliers of %d points)",
                           image + 1, len(inliers), len(seen))
            return False
        R, C, _ = result
        self.poses[image] = non_linear_pnp(self.K, pts_2d[inliers], pts_3d[inliers], R, C)
        self.active[seen[inliers], image] = True
        logger.info("Image %d: registered with %d inliers of %d points",
                    image + 1, len(inliers), len(seen))
        return True

    def triangulate(self):
        """Add points for tracks that have none. Existing points are not touched."""
        cameras = sorted(self.poses)
        P = np.stack([projection_matrix(self.K, *self.poses[i]) for i in cameras])
        visible = self.tracks.visible[:, cameras]
        new = np.flatnonzero(~self.has_point & (visible.sum(axis=1) >= 2))
        if len(new):
            xy = self.tracks.xy[new][:, cameras]
            X = triangulate_multiview(P, xy, visible[new])
            self.X[new] = refine_points(P, X, xy, visible[new])
            self.has_point[new] = True
            self.active[np.ix_(new, cameras)] = visible[new]
        self.filter()

    def filter(self):
        """Drop bad observations, then points left without enough support."""
        cameras = sorted(self.poses)
        for i in cameras:
            t = np.flatnonzero(self.has_point & self.tracks.visible[:, i])
            R, C = self.poses[i]
            depth = camera_coordinates(R, C, self.X[t])[:, 2]
            error = reprojection_errors(self.K, R, C, self.X[t], self.tracks.xy[t, i])
            self.active[t, i] = (depth > 0) & (error < self.max_error)
        centers = np.stack([self.poses[i][1] for i in cameras])
        angles = triangulation_angles(centers, self.X, self.active[:, cameras])
        # An angle above zero already implies at least two supporting cameras.
        self.has_point &= angles > self.min_angle
        self.active &= self.has_point[:, None]

    def adjust(self):
        """Bundle adjust, record the errors before and after, then filter."""
        cameras = list(self.poses)  # the first registered camera is held fixed
        points = np.flatnonzero(self.has_point)
        point_indices, camera_indices = np.nonzero(self.active[np.ix_(points, cameras)])
        observations = self.tracks.xy[points[point_indices], np.array(cameras)[camera_indices]]

        # Same observations on both sides, so the comparison is not helped by filtering.
        measured = self.active.copy()
        before = self.camera_errors(measured)
        poses, self.X[points] = bundle_adjustment(
            self.K, [self.poses[i] for i in cameras], self.X[points],
            camera_indices, point_indices, observations)
        self.poses = dict(zip(cameras, poses))
        self.fix_scale()
        after = self.camera_errors(measured)
        self.filter()

        self.history.append({
            "cameras": len(cameras), "points_adjusted": len(points),
            "points_after_filtering": int(self.has_point.sum()),
            "observations": len(observations), "before": before, "after": after})
        logger.info("Bundle adjustment: %d cameras, %d points, mean error %.2f -> %.2f px",
                    len(cameras), len(points), self.mean_error(before), self.mean_error(after))

    def fix_scale(self):
        """Scale is arbitrary, so make the first two cameras one unit apart."""
        origin, second = [C for _, C in list(self.poses.values())[:2]]
        scale = 1 / np.linalg.norm(second - origin)
        self.poses = {i: (R, origin + scale * (C - origin)) for i, (R, C) in self.poses.items()}
        self.X = origin + scale * (self.X - origin)

    def camera_errors(self, mask=None):
        """Reprojection error statistics in pixels, keyed by one-based image number."""
        mask = self.active if mask is None else mask
        stats = {}
        for i in sorted(self.poses):
            t = np.flatnonzero(mask[:, i])
            error = reprojection_errors(self.K, *self.poses[i], self.X[t], self.tracks.xy[t, i])
            stats[i + 1] = {"observations": len(t),
                            "mean_px": float(error.mean()) if len(t) else 0.0,
                            "median_px": float(np.median(error)) if len(t) else 0.0,
                            "max_px": float(error.max()) if len(t) else 0.0}
        return stats

    @staticmethod
    def mean_error(stats):
        total = sum(s["observations"] for s in stats.values())
        return sum(s["mean_px"] * s["observations"] for s in stats.values()) / max(total, 1)
