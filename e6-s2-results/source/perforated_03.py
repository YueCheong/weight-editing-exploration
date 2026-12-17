import numpy as np
from numpy.linalg import eigh
from scipy.spatial import cKDTree


def build(points):
    P = np.asarray(points, dtype=np.float64)
    center = P.mean(axis=0)
    D = P - center
    _, V = eigh(D.T.dot(D))
    axes = V[:, [2, 1]].copy()
    for j in range(2):
        if axes[np.argmax(np.abs(axes[:, j])), j] < 0:
            axes[:, j] *= -1
    normal_axis = V[:, 0]
    Q = D.dot(axes)
    counts = (7, 6)
    spans = np.maximum(Q.max(axis=0) - Q.min(axis=0), 1e-6)
    edges = [np.linspace(Q[:, j].min(), Q[:, j].min() + spans[j], counts[j] + 1)
             for j in range(2)]
    cells = np.column_stack([
        np.clip(np.searchsorted(edges[j], Q[:, j], side='right') - 1, 0, counts[j] - 1)
        for j in range(2)])
    tree = cKDTree(P)
    nearest = tree.query(P, k=2)[0][:, 1]
    t = max(0.25 * float(np.median(nearest)), 1e-5)
    halo = 0.06 * spans / np.asarray(counts, dtype=np.float64)

    W0 = np.zeros((64, 3), dtype=np.float64)
    b0 = np.zeros(64, dtype=np.float64)
    W1 = np.zeros((64, 64), dtype=np.float64)
    b1 = np.zeros(64, dtype=np.float64)
    W2 = np.zeros((1, 64), dtype=np.float64)
    b2 = np.ones(1, dtype=np.float64)
    W0[:3] = np.eye(3)
    b0[:3] = 1.0
    cursor = 3
    grid_ids = []
    absolute_edges = []
    for j in range(2):
        offsets = edges[j] + center.dot(axes[:, j])
        ids = np.arange(cursor, cursor + len(offsets))
        W0[ids] = axes[:, j]
        b0[ids] = -offsets
        grid_ids.append(ids)
        absolute_edges.append(offsets)
        cursor += len(offsets)

    patches = []
    for i in range(counts[0]):
        for j in range(counts[1]):
            ids = np.flatnonzero((cells[:, 0] == i) & (cells[:, 1] == j))
            if len(ids) == 0:
                continue
            group = P[ids]
            c = group.mean(axis=0)
            if len(group) < 24:
                neighborhood = P[tree.query(c, k=24)[1]]
            else:
                neighborhood = group
            R = neighborhood - neighborhood.mean(axis=0)
            _, local_axes = eigh(R.T.dot(R))
            n = local_axes[:, 0].copy()
            if n[np.argmax(np.abs(n))] < 0:
                n *= -1
            W0[cursor] = n
            b0[cursor] = -n.dot(c)
            patches.append((i, j, c, n, cursor))
            cursor += 1

    envelope_start = cursor
    heights = P.dot(normal_axis)
    W0[cursor] = -normal_axis
    b0[cursor] = heights.min()
    W0[cursor + 1] = normal_axis
    b0[cursor + 1] = -heights.max()
    cursor += 2
    remaining = 64 - cursor
    for k in range(remaining):
        angle = 2.0 * np.pi * k / remaining + np.pi / (2.0 * remaining)
        direction = axes[:, 0] * np.cos(angle) + axes[:, 1] * np.sin(angle)
        W0[cursor] = direction
        b0[cursor] = -np.max(P.dot(direction))
        cursor += 1

    for row, (i, j, c, n, plane_id) in enumerate(patches):
        linear = n / t + axes[:, 0] / halo[0] + axes[:, 1] / halo[1]
        W1[row, :3] = linear
        W1[row, plane_id] = -2.0 / t
        W1[row, grid_ids[0][i:i + 2]] -= 1.0 / halo[0]
        W1[row, grid_ids[1][j:j + 2]] -= 1.0 / halo[1]
        W1[row, envelope_start:64] = -1.0 / t
        b1[row] = (2.0 - n.dot(c) / t
                   - absolute_edges[0][i] / halo[0]
                   - absolute_edges[1][j] / halo[1]
                   - linear.sum())
        W2[0, row] = -1.0

    return {
        'layers.0.weight': W0.astype(np.float32),
        'layers.0.bias': b0.astype(np.float32),
        'layers.1.weight': W1.astype(np.float32),
        'layers.1.bias': b1.astype(np.float32),
        'layers.2.weight': W2.astype(np.float32),
        'layers.2.bias': b2.astype(np.float32)
    }
