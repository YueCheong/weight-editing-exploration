import numpy as np
from scipy.spatial import cKDTree


def build(points):
    p = np.asarray(points, dtype=np.float64)
    spacing = cKDTree(p).query(p, k=2)[0][:, 1]
    s = max(float(np.median(spacing)), 1e-4)
    delta = 0.5 * s

    centered = p - p.mean(axis=0)
    _, vectors = np.linalg.eigh(centered.T.dot(centered) / len(p))
    axes = vectors[:, ::-1].T.copy()
    for a in range(3):
        k = int(np.argmax(np.abs(axes[a])))
        if axes[a, k] < 0:
            axes[a] *= -1
    projections = p.dot(axes.T)

    cuts = []
    for a, bins in enumerate((7, 6, 3)):
        q = np.quantile(projections[:, a], np.linspace(0, 1, bins + 1))
        e = 0.8 * q + 0.2 * np.linspace(q[0], q[-1], bins + 1)
        e[0] -= 0.5 * s
        e[-1] += 0.5 * s
        cuts.append(e)

    W0 = np.zeros((64, 3))
    b0 = np.zeros(64)
    W1 = np.zeros((64, 64))
    b1 = np.zeros(64)
    W2 = np.zeros((1, 64))
    b2 = np.array([0.5])

    # These relays equal x + 1 everywhere in the query cube.
    W0[:3] = np.eye(3)
    b0[:3] = 1.0
    cursor = 3
    starts = []
    for a in range(3):
        starts.append(cursor)
        for edge in cuts[a]:
            W0[cursor] = axes[a]
            b0[cursor] = -edge
            cursor += 1

    iu = np.sum(projections[:, 0, None] >= cuts[0][None, 1:-1], axis=1)
    iv = np.sum(projections[:, 1, None] >= cuts[1][None, 1:-1], axis=1)
    row = 0
    for i in range(7):
        for j in range(6):
            mask = (iu == i) & (iv == j)
            cloud = p[mask]
            if len(cloud) == 0:
                continue
            center = cloud.mean(axis=0)
            offsets = cloud - center
            if len(cloud) >= 3:
                values, directions = np.linalg.eigh(
                    offsets.T.dot(offsets) / len(cloud))
                normal = directions[:, 0]
                scatter = np.sqrt(max(float(values[0]), 0.0))
            else:
                normal = axes[2].copy()
                scatter = np.sqrt(np.mean(offsets.dot(normal) ** 2))

            # Geometric slab half-thickness; no field residual is evaluated.
            h = 2.0 * (0.2 * s + 0.5 * scatter)
            plane_offset = float(normal.dot(center))
            W0[cursor] = normal
            b0[cursor] = -plane_offset
            W1[row, cursor] = -2.0 / h

            depth = projections[mask, 2]
            low = int(np.sum(cuts[2] <= depth.min() - 0.25 * s)) - 1
            high = int(np.sum(cuts[2] < depth.max() + 0.25 * s))
            low = max(0, min(3, low))
            high = max(0, min(3, high))
            intervals = ((i, i + 1), (j, j + 1), (low, high))

            linear = normal / h
            constant = 1.0 - plane_offset / h
            for a, interval in enumerate(intervals):
                left, right = interval
                W1[row, starts[a] + left] -= 1.0 / delta
                W1[row, starts[a] + right] -= 1.0 / delta
                linear = linear + axes[a] / delta
                constant -= cuts[a][left] / delta
            W1[row, :3] = linear
            b1[row] = constant - linear.sum()
            W2[0, row] = -1.0
            cursor += 1
            row += 1

    names = ('layers.0.weight', 'layers.0.bias',
             'layers.1.weight', 'layers.1.bias',
             'layers.2.weight', 'layers.2.bias')
    arrays = (W0, b0, W1, b1, W2, b2)
    return {name: array.astype(np.float32) for name, array in zip(names, arrays)}
