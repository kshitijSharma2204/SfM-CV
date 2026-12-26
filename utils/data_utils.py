import json
import os

import cv2
import numpy as np


def load_images(directory, num_images):
    """Load 1.png ... N.png. A missing image is an error: skipping it would shift the rest."""
    images = []
    for n in range(1, num_images + 1):
        path = os.path.join(directory, f"{n}.png")
        image = cv2.imread(path)
        if image is None:
            raise FileNotFoundError(f"Could not read image {path}")
        images.append(image)
    return images


def load_calibration(path):
    K = np.loadtxt(path)
    if K.shape != (3, 3):
        raise ValueError(f"{path} should hold a 3x3 matrix, found shape {K.shape}")
    return K


def track_colors(images, tracks):
    """RGB colour of each track: the mean over the images that see it."""
    colors = np.zeros((len(tracks), 3))
    for i, image in enumerate(images):
        t = np.flatnonzero(tracks.visible[:, i])
        x, y = np.rint(tracks.xy[t, i]).astype(int).T
        h, w = image.shape[:2]
        colors[t] += image[np.clip(y, 0, h - 1), np.clip(x, 0, w - 1), ::-1]
    return (colors / tracks.visible.sum(axis=1, keepdims=True)).round().astype(np.uint8)


def save_ply(path, X, colors):
    """Write a coloured point cloud that MeshLab, CloudCompare or Blender can open."""
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\n"
                f"element vertex {len(X)}\n"
                "property float x\nproperty float y\nproperty float z\n"
                "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        for (x, y, z), (r, g, b) in zip(X, colors):
            f.write(f"{x:.6f} {y:.6f} {z:.6f} {r} {g} {b}\n")


def save_json(path, data):
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
        f.write("\n")
