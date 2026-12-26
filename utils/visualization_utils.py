"""Figures for checking each stage. Image indices are zero-based, file names one-based."""
import os

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.geometry import project

COLORS = [tuple(int(255 * c) for c in plt.get_cmap("hsv")(h)[:3]) for h in np.linspace(0, 1, 24, endpoint=False)]


def spread_sample(pts, count):
    """Up to ``count`` indices spread evenly across the image from left to right."""
    order = np.argsort(pts[:, 0], kind="stable")
    return order[np.linspace(0, len(order) - 1, min(count, len(order))).astype(int)]


def to_pixel(point):
    return tuple(int(v) for v in np.clip(np.rint(point), -10**6, 10**6))


def draw_matches(image1, image2, pts1, pts2, path, count=120):
    canvas = cv2.hconcat([image1, image2])
    offset = np.array([image1.shape[1], 0])
    for n, k in enumerate(spread_sample(pts1, count)):
        color, a, b = COLORS[n % len(COLORS)], to_pixel(pts1[k]), to_pixel(pts2[k] + offset)
        cv2.line(canvas, a, b, color, 1, cv2.LINE_AA)
        cv2.circle(canvas, a, 3, color, -1, cv2.LINE_AA)
        cv2.circle(canvas, b, 3, color, -1, cv2.LINE_AA)
    cv2.imwrite(path, canvas)


def draw_epipolar_lines(image1, image2, pts1, pts2, F, path, count=20):
    """Each point should lie on the line of the same colour."""
    sample = spread_sample(pts1, count)
    panels = []
    for image, pts, others, which in ((image1, pts1, pts2, 2), (image2, pts2, pts1, 1)):
        image = image.copy()
        width = image.shape[1]
        lines = cv2.computeCorrespondEpilines(others[sample].reshape(-1, 1, 2), which, F)
        for n, (k, (a, b, c)) in enumerate(zip(sample, lines.reshape(-1, 3))):
            color = COLORS[n % len(COLORS)]
            if abs(b) > 1e-9:
                cv2.line(image, to_pixel((0, -c / b)), to_pixel((width, -(c + a * width) / b)),
                         color, 1, cv2.LINE_AA)
            cv2.circle(image, to_pixel(pts[k]), 4, color, -1, cv2.LINE_AA)
        panels.append(image)
    cv2.imwrite(path, cv2.hconcat(panels))


def draw_reprojections(image, pts, X, K, R, C, path, magnify=10):
    """Observations in green, with the error as a red line drawn ``magnify`` times too long."""
    canvas = image.copy()
    for observed, projected in zip(pts, project(K, R, C, X)):
        tip = observed + magnify * (projected - observed)
        cv2.line(canvas, to_pixel(observed), to_pixel(tip), (0, 0, 255), 1, cv2.LINE_AA)
        cv2.circle(canvas, to_pixel(observed), 2, (0, 255, 0), -1, cv2.LINE_AA)
    cv2.imwrite(path, canvas)


def plot_reconstruction(X, colors, poses, K, image_size, path):
    """The coloured points and the camera frustums, seen from above and at an angle."""
    # Cameras look along +Z with Y pointing down; plot Z as depth and -Y as up.
    def to_plot(P):
        P = np.atleast_2d(P)
        return P[:, 0], P[:, 2], -P[:, 1]

    centers = np.array([C for _, C in poses.values()])
    # Leave out the few distant background points, which would shrink everything else.
    distance = np.linalg.norm(X - np.median(X, axis=0), axis=1)
    shown = distance < 3 * np.median(distance)
    everything = np.vstack((X[shown], centers))
    size = 0.3 * np.median(distance)
    w, h = image_size
    corners = np.array([[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1]]) @ np.linalg.inv(K).T * size
    cmap = plt.get_cmap("tab10")

    fig = plt.figure(figsize=(14, 7))
    for panel, (elevation, azimuth, title) in enumerate(((28, -62, "Perspective"), (90, -90, "Top view")), 1):
        ax = fig.add_subplot(1, 2, panel, projection="3d")
        ax.set_proj_type("ortho" if elevation == 90 else "persp")
        ax.scatter(*to_plot(X[shown]), c=colors[shown] / 255, s=7, depthshade=False, linewidths=0)
        for n, (image, (R, C)) in enumerate(sorted(poses.items())):
            rim = corners @ R + C  # camera to world: R' x + C
            for a, b in zip(rim, np.roll(rim, -1, axis=0)):
                ax.plot(*to_plot([a, b]), color=cmap(n), lw=1.2)
                ax.plot(*to_plot([C, a]), color=cmap(n), lw=1.2)
            ax.plot([], [], color=cmap(n), label=f"Camera {image + 1}")
        ax.set_box_aspect([np.ptp(axis) for axis in to_plot(everything)], zoom=1.5)
        ax.view_init(elevation, azimuth)
        ax.set_title(title)
        ax.set_axis_off()
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(poses), frameon=False)
    fig.subplots_adjust(left=0, right=1, top=0.95, bottom=0.06, wspace=0)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def save_all(output_path, images, pairs, reconstruction, colors):
    for (i, j), pair in pairs.items():
        name = f"{i + 1}_{j + 1}.jpg"
        draw_matches(images[i], images[j], pair.pts1, pair.pts2,
                     os.path.join(output_path, f"feature_matches_{name}"))
        draw_epipolar_lines(images[i], images[j], pair.pts1, pair.pts2, pair.F,
                            os.path.join(output_path, f"epipolar_lines_{name}"))
    r = reconstruction
    for i, (R, C) in r.poses.items():
        t = np.flatnonzero(r.active[:, i])
        draw_reprojections(images[i], r.tracks.xy[t, i], r.X[t], r.K, R, C,
                           os.path.join(output_path, f"reprojection_errors_{i + 1}.jpg"))
    height, width = images[0].shape[:2]
    plot_reconstruction(r.X[r.has_point], colors[r.has_point], r.poses, r.K, (width, height),
                        os.path.join(output_path, "reconstruction.png"))
