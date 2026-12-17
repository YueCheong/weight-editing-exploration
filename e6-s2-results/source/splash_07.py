import numpy as np
from scipy.spatial import cKDTree


def build(points):
    P = np.asarray(points, dtype=np.float64)
    N = len(P)
    K = 20
    dist, near = cKDTree(P).query(P, k=17)
    parent = np.arange(N)

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = int(parent[i])
        return i

    for i in range(N):
        for j in near[i, 1:]:
            a, b = root(i), root(int(j))
            if a != b:
                if a > b:
                    a, b = b, a
                parent[b] = a
    components = {}
    for i in range(N):
        components.setdefault(root(i), []).append(i)
    groups = [np.asarray(components[k], dtype=np.int64)
              for k in sorted(components)]
    if len(groups) > K:
        groups = [np.arange(N)]
    sizes = np.asarray([len(g) for g in groups], dtype=np.int64)
    cumulative = (K - len(groups)) * np.cumsum(sizes) // N
    quotas = 1 + np.diff(np.r_[0, cumulative])

    def frame(ids):
        c = P[ids].mean(axis=0)
        Q = P[ids] - c
        values, axes = np.linalg.eigh(Q.T.dot(Q) / len(ids))
        values = np.maximum(values[::-1], 0.0)
        axes = axes[:, ::-1].copy()
        for j in range(3):
            k = int(np.argmax(np.abs(axes[:, j])))
            if axes[k, j] < 0:
                axes[:, j] *= -1
        return c, values, axes

    leaves = []

    def partition(ids, count):
        if count == 1:
            leaves.append(ids)
            return
        c, values, axes = frame(ids)
        order = np.argsort((P[ids] - c).dot(axes[:, 0]),
                           kind='mergesort')
        left = count // 2
        cut = len(ids) * left // count
        partition(ids[order[:cut]], left)
        partition(ids[order[cut:]], count - left)

    for ids, count in zip(groups, quotas):
        partition(ids, int(count))

    W0 = np.zeros((64, 3), dtype=np.float64)
    b0 = np.zeros(64, dtype=np.float64)
    W1 = np.zeros((64, 64), dtype=np.float64)
    b1 = np.zeros(64, dtype=np.float64)
    W2 = np.zeros((1, 64), dtype=np.float64)
    tau = 1.0 / 16.0
    b2 = np.asarray([tau], dtype=np.float64)
    W0[:3] = np.eye(3)
    b0[:3] = 1.0
    coefficients = np.asarray([1.0, 0.5, 0.5])

    for i, ids in enumerate(leaves):
        c, values, axes = frame(ids)
        u, v, n = axes[:, 0], axes[:, 1], axes[:, 2]
        tangent = (P[ids] - c).dot(axes[:, :2])
        low, high = tangent.min(axis=0), tangent.max(axis=0)
        c = c + axes[:, :2].dot(0.5 * (low + high))
        s = max(float(np.median(dist[ids, 1])), 1e-6)
        radii = np.maximum(0.5 * (high - low) + 0.5 * s, 1e-5)
        h = max(0.5 * np.sqrt(values[2]) + 0.25 * s, 1e-5)
        A = (1.0 - tau) * np.vstack((n / h,
                u / radii[0] + v / radii[1],
                u / radii[0] - v / radii[1]))
        start = 3 + 3 * i
        W0[start:start + 3] = A
        b0[start:start + 3] = -A.dot(c)
        linear = coefficients.dot(A)
        W1[i, :3] = linear
        W1[i, start:start + 3] = -2.0 * coefficients
        b1[i] = 1.0 - linear.dot(c) - linear.sum()
        W2[0, i] = -1.0

    return {
        'layers.0.weight': W0.astype(np.float32),
        'layers.0.bias': b0.astype(np.float32),
        'layers.1.weight': W1.astype(np.float32),
        'layers.1.bias': b1.astype(np.float32),
        'layers.2.weight': W2.astype(np.float32),
        'layers.2.bias': b2.astype(np.float32)
    }
