import numpy as np
from scipy.spatial import cKDTree


def build(points):
    P = np.asarray(points, dtype=np.float64)
    P = P[np.lexsort((P[:, 2], P[:, 1], P[:, 0]))].copy()
    N = len(P)
    K = 16
    tree = cKDTree(P)
    distances, _ = tree.query(P, k=9)
    spacing = np.maximum(distances[:, 8], 1.0e-5)
    radius = 3.0 * float(np.median(spacing))

    # Geometric radius-graph connected components.
    parent = np.arange(N, dtype=np.int64)

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = int(parent[i])
        return i

    for i, j in sorted(tree.query_pairs(radius)):
        a, b = root(i), root(j)
        if a != b:
            parent[max(a, b)] = min(a, b)
    grouped = {}
    for i in range(N):
        grouped.setdefault(root(i), []).append(i)
    groups = [np.asarray(grouped[r], dtype=np.int64)
              for r in sorted(grouped)]
    if len(groups) > K:
        groups = [np.arange(N, dtype=np.int64)]

    # Each eigensolve estimates geometric principal axes only.
    def frame(Q):
        c = Q.mean(axis=0)
        X = Q - c
        _, E = np.linalg.eigh(X.T.dot(X) / float(len(Q)))
        u, v = E[:, 2].copy(), E[:, 1].copy()
        if u[np.argmax(np.abs(u))] < 0.0:
            u = -u
        if v[np.argmax(np.abs(v))] < 0.0:
            v = -v
        return c, np.column_stack((u, v, np.cross(u, v)))

    # Fixed-budget partition, with no reconstruction evaluation.
    capacity = np.array([len(g) - 1 for g in groups], dtype=np.int64)
    cumulative = np.r_[0, np.cumsum(capacity)]
    extra = K - len(groups)
    total = int(capacity.sum())
    quotas = (1 + extra * cumulative[1:] // total
              - extra * cumulative[:-1] // total)
    leaves = []

    def partition(ids, quota):
        if quota == 1:
            leaves.append(ids)
            return
        c, A = frame(P[ids])
        projection = (P[ids] - c).dot(A[:, 0])
        order = np.argsort(projection, kind='mergesort')
        left = quota // 2
        cut = len(ids) * left // quota
        partition(ids[order[:cut]], left)
        partition(ids[order[cut:]], quota - left)

    for ids, quota in zip(groups, quotas):
        partition(ids, int(quota))

    W0 = np.zeros((64, 3), dtype=np.float64)
    b0 = np.zeros(64, dtype=np.float64)
    W1 = np.zeros((64, 64), dtype=np.float64)
    b1 = np.zeros(64, dtype=np.float64)
    W2 = np.zeros((1, 64), dtype=np.float64)
    b2 = np.array([0.5], dtype=np.float64)
    signs = np.array([[-1., -1., 1.], [1., -1., -1.],
                      [1., 1., 1.], [-1., 1., -1.]])

    for i, ids in enumerate(leaves):
        Q = P[ids]
        c, A = frame(Q)
        tangent = (Q - c).dot(A[:, :2])
        lo, hi = tangent.min(axis=0), tangent.max(axis=0)
        local_spacing = float(np.median(spacing[ids]))
        halfwidth = np.maximum(0.5 * (hi - lo), 0.5 * local_spacing)
        center = c + A[:, :2].dot(0.5 * (lo + hi))
        thickness = max(1.0e-5, min(0.35 * local_spacing,
                                   0.08 * float(halfwidth.min())))
        scales = np.array([halfwidth[0], halfwidth[1], thickness])

        # -32*lambda_s = -8*(1 + s dot q), in original XYZ.
        affine = -8.0 * signs.dot((A / scales[None, :]).T)
        sl = slice(4 * i, 4 * i + 4)
        W0[sl] = affine
        b0[sl] = -8.0 - affine.dot(center)
        W1[i, sl] = -1.0
        b1[i] = 1.0
        W2[0, i] = -1.0

    return {
        'layers.0.weight': W0.astype(np.float32),
        'layers.0.bias': b0.astype(np.float32),
        'layers.1.weight': W1.astype(np.float32),
        'layers.1.bias': b1.astype(np.float32),
        'layers.2.weight': W2.astype(np.float32),
        'layers.2.bias': b2.astype(np.float32)
    }
