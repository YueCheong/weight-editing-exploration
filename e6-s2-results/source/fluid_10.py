import numpy as np
from scipy.spatial import cKDTree


def build(points):
    p = np.asarray(points, dtype=np.float64)
    if p.shape != (2048, 3) or not np.isfinite(p).all():
        raise ValueError('Expected finite (2048, 3) points')

    def principal_axes(a):
        d = a - a.mean(axis=0)
        _, v = np.linalg.eigh(d.T.dot(d))
        for j in range(3):
            if v[np.argmax(np.abs(v[:, j])), j] < 0:
                v[:, j] *= -1
        return v

    tree = cKDTree(p)
    distances = tree.query(p, k=2)[0][:, 1]
    distances = distances[distances > 1e-10]
    delta = max(1e-5, 0.5 * float(np.median(distances))) if distances.size else 1e-5

    w0 = np.zeros((64, 3), dtype=np.float64)
    b0 = np.zeros(64, dtype=np.float64)
    w1 = np.zeros((64, 64), dtype=np.float64)
    b1 = np.zeros(64, dtype=np.float64)
    w2 = np.zeros((1, 64), dtype=np.float64)
    b2 = np.array([delta], dtype=np.float64)
    w0[:3] = np.eye(3)
    b0[:3] = 1.0
    cursor = 3

    def hinge(a, b):
        nonlocal cursor
        j = cursor
        if j >= 64:
            raise RuntimeError('Construction budget exceeded')
        w0[j] = a
        b0[j] = b
        cursor += 1
        return j

    frame = principal_axes(p)[:, ::-1]
    projected = p.dot(frame)
    labels = np.empty((len(p), 3), dtype=np.int64)
    boundaries = []
    for j, bins in enumerate((5, 3, 3)):
        cuts = np.quantile(projected[:, j], np.linspace(0.0, 1.0, bins + 1))
        boundaries.append([hinge(frame[:, j], -float(t)) for t in cuts])
        labels[:, j] = np.searchsorted(cuts[1:-1], projected[:, j], side='right')

    cells, membership = np.unique(labels, axis=0, return_inverse=True)
    groups = [np.flatnonzero(membership == j) for j in range(len(cells))]
    counts = np.array([len(g) for g in groups], dtype=np.int64)
    root_count = len(groups)
    extra = (47 - root_count) // 2
    quotas = np.ones(root_count, dtype=np.int64)
    if extra:
        positions = (np.arange(extra) + 0.5) * len(p) / extra
        owners = np.searchsorted(np.cumsum(counts), positions, side='right')
        quotas += np.bincount(owners, minlength=root_count)
    quotas = np.minimum(quotas, np.maximum(1, counts // 12))
    leaves = []

    def partition(ids, quota, constraints):
        if quota <= 1:
            leaves.append((ids, constraints))
            return
        a = principal_axes(p[ids])[:, -1]
        values = p[ids].dot(a)
        order = np.argsort(values, kind='mergesort')
        left_quota = quota // 2
        cut_index = len(ids) * left_quota // quota
        threshold = 0.5 * (values[order[cut_index - 1]] + values[order[cut_index]])
        h = hinge(a, -float(threshold))
        partition(ids[order[:cut_index]], left_quota, constraints + [(h, 1)])
        partition(ids[order[cut_index:]], quota - left_quota, constraints + [(h, -1)])

    for cell, ids, quota in zip(cells, groups, quotas):
        constraints = []
        for j in range(3):
            k = int(cell[j])
            constraints.extend([(boundaries[j][k], -1), (boundaries[j][k + 1], 1)])
        partition(ids, int(quota), constraints)

    for i, (ids, constraints) in enumerate(leaves):
        sample = p[ids]
        center = sample.mean(axis=0)
        if len(sample) < 12:
            neighborhood = p[tree.query(center, k=16)[1]]
        else:
            neighborhood = sample
        normal = principal_axes(neighborhood)[:, 0]
        h = hinge(normal, -float(normal.dot(center)))
        w1[i, h] = -2.0
        linear = normal.copy()
        constant = 2.0 * delta + b0[h]
        for j, sign in constraints:
            w1[i, j] -= 1.0
            if sign < 0:
                linear += w0[j]
                constant += b0[j]
        w1[i, :3] = linear
        b1[i] = constant - linear.sum()
        w2[0, i] = -1.0

    return {
        'layers.0.weight': w0.astype(np.float32),
        'layers.0.bias': b0.astype(np.float32),
        'layers.1.weight': w1.astype(np.float32),
        'layers.1.bias': b1.astype(np.float32),
        'layers.2.weight': w2.astype(np.float32),
        'layers.2.bias': b2.astype(np.float32)
    }
