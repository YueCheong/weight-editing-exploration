import numpy as np
from scipy.spatial import cKDTree


def build(points):
    P = np.asarray(points, dtype=np.float64)
    N = len(P)
    budget = 20
    scale = max(float(np.linalg.norm(np.ptp(P, axis=0))), 1e-6)
    floor = 1e-4 * scale
    tree = cKDTree(P)
    distances, _ = tree.query(P, k=9)
    spacing = max(float(np.median(distances[:, 4])), floor)
    radius = max(4.0 * float(np.median(distances[:, 8])), 4.0 * floor)

    # Finite proximity-component assembly; no model is evaluated.
    parent = np.arange(N)

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = int(parent[i])
        return i

    for i, j in sorted(tree.query_pairs(radius)):
        a, b = root(i), root(j)
        if a != b:
            parent[max(a, b)] = min(a, b)
    buckets = {}
    for i in range(N):
        buckets.setdefault(root(i), []).append(i)
    groups = [np.asarray(buckets[k], dtype=np.int64) for k in sorted(buckets)]
    if len(groups) > budget:
        groups = [np.arange(N)]

    def frame(ids):
        Q = P[ids]
        c = Q.mean(axis=0)
        Z = Q - c
        values, axes = np.linalg.eigh(Z.T.dot(Z) / len(Q))
        for j in range(3):
            k = int(np.argmax(np.abs(axes[:, j])))
            if axes[k, j] < 0.0:
                axes[:, j] *= -1.0
        return c, axes, np.maximum(values, 0.0)

    # One geometric budget allocation, followed by recursive partitioning.
    areas = []
    for ids in groups:
        _, _, e = frame(ids)
        areas.append(max(float(np.sqrt(e[1] * e[2])), spacing * spacing))
    areas = np.asarray(areas)
    raw = (budget - len(groups)) * areas / areas.sum()
    extra = np.floor(raw).astype(np.int64)
    remainder = budget - len(groups) - int(extra.sum())
    order = np.argsort(-(raw - extra), kind='mergesort')
    extra[order[:remainder]] += 1
    leaves = []

    def partition(ids, count):
        if count <= 1:
            leaves.append(ids)
            return
        c, axes, _ = frame(ids)
        order = np.argsort((P[ids] - c).dot(axes[:, 2]), kind='mergesort')
        ids = ids[order]
        left = count // 2
        cut = len(ids) * left // count
        partition(ids[:cut], left)
        partition(ids[cut:], count - left)

    for ids, count in zip(groups, extra + 1):
        count = min(int(count), max(1, len(ids) // 12))
        partition(ids, count)

    W0 = np.zeros((64, 3), dtype=np.float64)
    b0 = np.zeros(64, dtype=np.float64)
    W1 = np.zeros((64, 64), dtype=np.float64)
    b1 = np.zeros(64, dtype=np.float64)
    W2 = np.zeros((1, 64), dtype=np.float64)
    b2 = np.array([0.05], dtype=np.float64)
    W0[:3] = np.eye(3)
    b0[:3] = 1.0
    beta = 0.95

    for j, ids in enumerate(leaves):
        c, axes, _ = frame(ids)
        n, v, u = axes[:, 0], axes[:, 1], axes[:, 2]
        projection = (P[ids] - c).dot(np.column_stack((u, v)))
        lo, hi = projection.min(axis=0), projection.max(axis=0)
        middle = 0.5 * (lo + hi)
        s = max(float(np.median(distances[ids, 4])), floor)
        a, b = np.maximum(0.5 * (hi - lo) + 0.5 * s, s)
        c = c + middle[0] * u + middle[1] * v
        h = 1.5 * s
        A = np.stack((n / h,
                      0.5 * (u / a + v / b),
                      0.5 * (u / a - v / b)))
        k = 3 + 3 * j
        W0[k:k + 3] = A
        b0[k:k + 3] = -A.dot(c)
        total = A.sum(axis=0)
        # 1-beta*sum(abs(A*x+b)) using shared affine copies.
        W1[j, :3] = beta * total
        W1[j, k:k + 3] = -2.0 * beta
        b1[j] = 1.0 + beta * b0[k:k + 3].sum() - beta * total.sum()
        W2[0, j] = -1.0

    return {
        'layers.0.weight': W0.astype(np.float32),
        'layers.0.bias': b0.astype(np.float32),
        'layers.1.weight': W1.astype(np.float32),
        'layers.1.bias': b1.astype(np.float32),
        'layers.2.weight': W2.astype(np.float32),
        'layers.2.bias': b2.astype(np.float32)
    }
