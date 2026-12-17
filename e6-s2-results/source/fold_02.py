import numpy as np


def build(points):
    P = np.asarray(points, dtype=np.float64)
    W0 = np.zeros((64, 3), dtype=np.float64)
    b0 = np.zeros(64, dtype=np.float64)
    W1 = np.zeros((64, 64), dtype=np.float64)
    b1 = np.zeros(64, dtype=np.float64)
    W2 = np.zeros((1, 64), dtype=np.float64)
    lo, hi = P.min(axis=0), P.max(axis=0)
    eps = 0.002 * max(float(np.linalg.norm(hi - lo)), 1e-6)

    # Coordinate carriers are affine throughout the specified query cube.
    W0[:3] = np.eye(3)
    b0[:3] = 0.6
    for a in range(3):
        j = 3 + 2 * a
        W0[j, a], b0[j] = 1.0, -hi[a]
        W0[j + 1, a], b0[j + 1] = -1.0, lo[a]

    cursor = 9
    cuts, leaves = [], []

    def canonical(v):
        return v if v[np.argmax(np.abs(v))] >= 0.0 else -v

    def feature(v, b):
        nonlocal cursor
        j = cursor
        cursor += 1
        W0[j], b0[j] = v, b
        return j

    def partition(ids, count, path):
        Q = P[ids]
        c = Q.mean(axis=0)
        X = Q - c
        _, V = np.linalg.eigh(X.T.dot(X) / len(ids))
        if count == 1:
            n = canonical(V[:, 0])
            j = feature(n, -float(n.dot(c)))
            leaves.append((ids, j, dict(path)))
            return
        axis = canonical(V[:, 2])
        t = Q.dot(axis)
        order = np.argsort(t, kind='mergesort')
        left_count = count // 2
        k = len(ids) * left_count // count
        offset = 0.5 * (t[order[k - 1]] + t[order[k]])
        j = feature(axis, -float(offset))
        cuts.append(j)
        partition(ids[order[:k]], left_count, path + ((j, 0),))
        partition(ids[order[k:]], count - left_count,
                  path + ((j, 1),))

    partition(np.arange(len(P)), 28, ())

    for row, (ids, normal, path) in enumerate(leaves):
        W1[row, 3:9] = -1.0
        W1[row, normal] = -2.0
        affine = W0[normal].copy()
        intercept = eps + b0[normal]
        Q = P[ids]
        for j in cuts:
            side = path.get(j)
            if side is None:
                t = Q.dot(W0[j]) + b0[j]
                if t.max() <= 0.0:
                    side = 0
                elif t.min() >= 0.0:
                    side = 1
                else:
                    continue
            W1[row, j] = -1.0
            if side == 1:
                affine += W0[j]
                intercept += b0[j]
        W1[row, :3] = affine
        b1[row] = intercept - 0.6 * affine.sum()
        W2[0, row] = -1.0

    return {
        'layers.0.weight': W0.astype(np.float32),
        'layers.0.bias': b0.astype(np.float32),
        'layers.1.weight': W1.astype(np.float32),
        'layers.1.bias': b1.astype(np.float32),
        'layers.2.weight': W2.astype(np.float32),
        'layers.2.bias': np.array([0.25 * eps], dtype=np.float32)
    }

# cx-trace-8fa10c08237b6ed4
