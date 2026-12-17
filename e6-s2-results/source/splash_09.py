import numpy as np
from scipy.spatial import cKDTree


def build(points):
    P = np.asarray(points, dtype=np.float64)
    N = len(P)
    tree = cKDTree(P)
    distances, _ = tree.query(P, k=9)
    spacing = distances[:, 8]
    radius = max(1e-8, 2.5 * float(np.median(spacing)))
    parent = np.arange(N)

    def root(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = int(parent[a])
        return a

    for a, b in sorted(tree.query_pairs(radius)):
        a, b = root(a), root(b)
        if a != b:
            parent[max(a, b)] = min(a, b)
    buckets = {}
    for j in range(N):
        buckets.setdefault(root(j), []).append(j)
    groups = [np.asarray(v, dtype=np.int64) for v in buckets.values()]
    groups.sort(key=lambda ids: tuple(P[ids].mean(axis=0)))
    if len(groups) > 10:
        groups = [np.concatenate([groups[int(j)] for j in block])
                  for block in np.array_split(np.arange(len(groups)), 10)]
    count = len(groups)
    thickness = [max(1e-5, 0.2 * float(np.median(spacing[g])))
                 for g in groups]
    lows = [P[g].min(axis=0) - t for g, t in zip(groups, thickness)]
    highs = [P[g].max(axis=0) + t for g, t in zip(groups, thickness)]
    gap = float('inf')
    for i in range(count):
        for j in range(i):
            sep = np.maximum(lows[i] - highs[j], lows[j] - highs[i])
            gap = min(gap, max(0.0, float(sep.max())))
    margin = 0.05 if count == 1 else max(1e-5, 0.24 * gap)

    W0 = np.zeros((64, 3), dtype=np.float64)
    B0 = np.zeros(64, dtype=np.float64)
    W1 = np.zeros((64, 64), dtype=np.float64)
    B1 = np.zeros(64, dtype=np.float64)
    W2 = np.zeros((1, 64), dtype=np.float64)
    B2 = np.array([0.5], dtype=np.float64)
    W0[:3] = np.eye(3)
    B0[:3] = 1.0
    cursor = 3
    remaining = 61 - 6 * count
    records = []

    for i, ids in enumerate(groups):
        X = P[ids]
        center = X.mean(axis=0)
        Q = X - center
        _, frame = np.linalg.eigh(Q.T.dot(Q) / len(X))
        for j in range(3):
            if frame[np.argmax(np.abs(frame[:, j])), j] < 0:
                frame[:, j] *= -1
        normal = frame[:, 0]
        axes = (frame[:, 2], frame[:, 1])
        height = Q.dot(normal)
        gate = np.arange(cursor, cursor + 6)
        for j in range(3):
            W0[cursor, j] = 1.0
            B0[cursor] = -highs[i][j]
            W0[cursor + 1, j] = -1.0
            B0[cursor + 1] = lows[i][j]
            cursor += 2

        budget = remaining // count + int(i < remaining % count)
        allocations = ((budget + 1) // 2, budget // 2)
        coefficients = np.zeros(64, dtype=np.float64)
        linear = normal.copy()
        intercept = 0.0
        for axis, hinges in zip(axes, allocations):
            coordinate = Q.dot(axis)
            order = np.argsort(coordinate, kind='mergesort')
            strata = np.array_split(order, min(len(X), hinges + 2))
            knots = np.array([coordinate[s].mean() for s in strata])
            values = np.array([height[s].mean() for s in strata])
            unique, inverse = np.unique(knots, return_inverse=True)
            values = (np.bincount(inverse, weights=values) /
                      np.bincount(inverse))
            knots = unique
            if len(knots) == 1:
                intercept += values[0]
                continue
            slopes = np.diff(values) / np.maximum(np.diff(knots), 1e-12)
            linear -= slopes[0] * axis
            intercept += values[0] - slopes[0] * knots[0]
            for j in range(1, len(knots) - 1):
                W0[cursor] = axis
                B0[cursor] = -axis.dot(center) - knots[j]
                coefficients[cursor] = -(slopes[j] - slopes[j - 1])
                cursor += 1
        coefficients[:3] = linear
        offset = -linear.dot(center) - intercept - linear.sum()
        scale = 1.0 / (2.0 * thickness[i])
        records.append((coefficients * scale, offset * scale, gate))

    # Analytic upper bounds on first-layer activations over the query cube.
    upper = np.maximum(0.0, B0 + 0.6 * np.abs(W0).sum(axis=1))
    for i, (coefficients, offset, gate) in enumerate(records):
        residual_bound = abs(offset) + np.abs(coefficients).dot(upper)
        barrier = np.zeros(64, dtype=np.float64)
        barrier[gate] = (2.0 + residual_bound) / margin
        row = 3 * i
        W1[row] = -barrier
        B1[row] = 1.0
        W1[row + 1] = coefficients - barrier
        B1[row + 1] = offset
        W1[row + 2] = -coefficients - barrier
        B1[row + 2] = -offset
        W2[0, row:row + 3] = (-1.0, 1.0, 1.0)

    return {
        'layers.0.weight': W0.astype(np.float32),
        'layers.0.bias': B0.astype(np.float32),
        'layers.1.weight': W1.astype(np.float32),
        'layers.1.bias': B1.astype(np.float32),
        'layers.2.weight': W2.astype(np.float32),
        'layers.2.bias': B2.astype(np.float32)
    }
