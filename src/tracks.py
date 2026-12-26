"""Link verified pairwise matches into tracks across images."""
from collections import defaultdict
from dataclasses import dataclass

import numpy as np


@dataclass
class Tracks:
    """xy[t, i] is where image i sees track t; only valid where visible[t, i]."""
    xy: np.ndarray
    visible: np.ndarray

    def __len__(self):
        return len(self.xy)


def build_tracks(pairs, num_images):
    """Union-find over keypoints, which are identified by image and position.

    A track that reaches two different keypoints in one image contains a wrong
    match, so it is discarded.
    """
    parent = {}

    def find(node):
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for (i, j), pair in pairs.items():
        for p, q in zip(pair.pts1, pair.pts2):
            a, b = find((i, *p)), find((j, *q))
            if a != b:
                parent[b] = a

    groups = defaultdict(list)
    for node in list(parent):
        groups[find(node)].append(node)
    groups = [g for g in groups.values() if len({n[0] for n in g}) == len(g)]

    xy = np.zeros((len(groups), num_images, 2))
    visible = np.zeros((len(groups), num_images), dtype=bool)
    for t, group in enumerate(groups):
        for image, x, y in group:
            xy[t, image] = x, y
            visible[t, image] = True
    return Tracks(xy, visible)
