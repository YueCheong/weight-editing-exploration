import numpy as np
from scipy.spatial import cKDTree


def build(points):
    p = np.asarray(points, dtype=np.float64)
    if p.shape != (2048, 3) or not np.isfinite(p).all():
        raise ValueError('Expected finite (2048,3) points')
    tree = cKDTree(p)
    nn = tree.query(p, k=2)[0][:, 1]
    positive = nn[nn > 1e-10]
    spacing = float(np.median(positive)) if len(positive) else 0.005
    h = max(0.00075, 0.30 * spacing)
    taper = max(0.001, 0.50 * spacing)
    pad = 0.50 * spacing

    # Geometric PCA: global partition frame, not a neural regression.
    origin = p.mean(axis=0)
    centered = p - origin
    _, frame = np.linalg.eigh(centered.T.dot(centered))
    frame = frame[:, ::-1].copy()
    for k in range(3):
        if frame[np.argmax(np.abs(frame[:, k])), k] < 0:
            frame[:, k] *= -1
    q = centered.dot(frame)
    sizes = (6, 6, 4)
    edges = [np.linspace(q[:, k].min() - pad,
                         q[:, k].max() + pad, sizes[k] + 1)
             for k in range(3)]
    bins = np.empty((len(p), 3), dtype=np.int64)
    for k in range(3):
        bins[:, k] = np.clip(np.searchsorted(edges[k], q[:, k],
                                             side='right') - 1,
                              0, sizes[k] - 1)

    # One finite, count-based geometric partition pass.
    blocks = []
    for u in range(6):
        for v in range(6):
            ids = np.flatnonzero((bins[:, 0] == u) & (bins[:, 1] == v))
            if len(ids):
                blocks.append((u, v, ids))
    blocks.sort(key=lambda b: (-len(b[2]), b[0], b[1]))
    spare = 42 - len(blocks)
    leaves = []
    dz = edges[2][1] - edges[2][0]
    for u, v, ids in blocks:
        depth = float(np.median(q[ids, 2]))
        cut = int(np.floor((depth - edges[2][0]) / dz + 0.5))
        cut = max(1, min(3, cut))
        low = ids[q[ids, 2] < edges[2][cut]]
        high = ids[q[ids, 2] >= edges[2][cut]]
        if spare > 0 and len(low) >= 6 and len(high) >= 6:
            leaves.append((u, v, low))
            leaves.append((u, v, high))
            spare -= 1
        else:
            leaves.append((u, v, ids))

    w0 = np.zeros((64, 3), dtype=np.float64)
    b0 = np.zeros(64, dtype=np.float64)
    w1 = np.zeros((64, 64), dtype=np.float64)
    b1 = np.zeros(64, dtype=np.float64)
    w2 = np.zeros((1, 64), dtype=np.float64)
    b2 = np.ones(1, dtype=np.float64)

    # Exact affine carriers on [-0.6,0.6]^3.
    w0[:3] = np.eye(3)
    b0[:3] = 1.0
    grid_units = []
    cursor = 3
    for k in range(3):
        units = []
        axis = frame[:, k]
        offset = float(origin.dot(axis))
        for edge in edges[k]:
            w0[cursor] = axis
            b0[cursor] = -offset - edge
            units.append(cursor)
            cursor += 1
        grid_units.append(units)

    for j, (u, v, ids) in enumerate(leaves):
        cloud = p[ids]
        center = cloud.mean(axis=0)
        local = cloud - center
        if len(ids) < 6:
            neighbors = tree.query(center, k=16)[1]
            nearby = p[neighbors]
            local = nearby - nearby.mean(axis=0)
        # Geometric orthogonal plane estimate through the patch centroid.
        _, axes = np.linalg.eigh(local.T.dot(local))
        normal = axes[:, 0].copy()
        if normal[np.argmax(np.abs(normal))] < 0:
            normal *= -1
        ni = cursor
        cursor += 1
        w0[ni] = normal
        b0[ni] = -float(normal.dot(center))

        zlo = int(bins[ids, 2].min())
        zhi = int(bins[ids, 2].max()) + 1
        bounds = ((u, u + 1), (v, v + 1), (zlo, zhi))
        row = w1[j]
        row[ni] = -2.0 / h
        affine = normal / h
        constant = 2.0 + b0[ni] / h
        for k, (lo, hi) in enumerate(bounds):
            il = grid_units[k][lo]
            ih = grid_units[k][hi]
            row[il] -= 1.0 / taper
            row[ih] -= 1.0 / taper
            # -ReLU(-a)/taper = -ReLU(a)/taper + a/taper.
            affine += frame[:, k] / taper
            constant += b0[il] / taper
        row[:3] += affine
        b1[j] = constant - affine.sum()
        w2[0, j] = -1.0

    return {
        'layers.0.weight': w0.astype(np.float32),
        'layers.0.bias': b0.astype(np.float32),
        'layers.1.weight': w1.astype(np.float32),
        'layers.1.bias': b1.astype(np.float32),
        'layers.2.weight': w2.astype(np.float32),
        'layers.2.bias': b2.astype(np.float32)
    }
