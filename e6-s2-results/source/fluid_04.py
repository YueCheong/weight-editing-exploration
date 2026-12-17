import numpy as np


def build(points):
    P = np.asarray(points, dtype=np.float64)
    if P.shape != (2048, 3) or not np.isfinite(P).all():
        raise ValueError('Expected finite points with shape (2048, 3)')
    P = P[np.lexsort((P[:, 2], P[:, 1], P[:, 0]))]

    def canonical(v):
        v = v.copy()
        if v[np.argmax(np.abs(v))] < 0.0:
            v = -v
        return v

    leaves = []

    def partition(ids, budget):
        if budget == 1:
            leaves.append(ids)
            return
        Q = P[ids]
        X = Q - Q.mean(axis=0)
        _, V = np.linalg.eigh(X.T.dot(X) / len(ids))
        axis = canonical(V[:, -1])
        order = np.argsort(X.dot(axis), kind='mergesort')
        left_budget = budget // 2
        cut = len(ids) * left_budget // budget
        partition(ids[order[:cut]], left_budget)
        partition(ids[order[cut:]], budget - left_budget)

    partition(np.arange(len(P)), 20)
    W0 = np.zeros((64, 3), dtype=np.float64)
    B0 = np.zeros(64, dtype=np.float64)
    W1 = np.zeros((64, 64), dtype=np.float64)
    B1 = np.zeros(64, dtype=np.float64)
    W2 = np.zeros((1, 64), dtype=np.float64)
    delta = 1.0 / 16.0
    rho = 1.0 - delta / 2.0
    B2 = np.array([delta / 2.0], dtype=np.float64)
    W0[:3] = np.eye(3)
    B0[:3] = 1.0

    for i, ids in enumerate(leaves):
        Q = P[ids]
        centroid = Q.mean(axis=0)
        X = Q - centroid
        eigenvalues, V = np.linalg.eigh(X.T.dot(X) / len(ids))
        u = canonical(V[:, 2])
        n = canonical(V[:, 0])
        v = np.cross(n, u)
        v /= np.sqrt(v.dot(v))
        U = X.dot(u)
        T = X.dot(v)
        ulo, uhi = float(U.min()), float(U.max())
        vlo, vhi = float(T.min()), float(T.max())
        a0 = 0.5 * (uhi - ulo)
        b0 = 0.5 * (vhi - vlo)
        spacing = np.sqrt(max(4.0 * a0 * b0, 1e-12) / len(ids))
        a = max(a0 + 0.5 * spacing, 1e-4)
        b = max(b0 + 0.5 * spacing, 1e-4)
        sigma = np.sqrt(max(float(eigenvalues[0]), 0.0))
        thickness = max(0.2 * spacing + 0.1 * sigma, 2e-4)
        center = centroid + 0.5 * (ulo + uhi) * u
        center = center + 0.5 * (vlo + vhi) * v
        A = rho * np.vstack((0.5 * (u / a + v / b),
                             0.5 * (u / a - v / b),
                             n / thickness))
        d = -A.dot(center)
        first = 3 + 3 * i
        W0[first:first + 3] = A
        B0[first:first + 3] = d
        s = A.sum(axis=0)
        second = 2 * i
        W1[second:second + 2, :3] = s
        W1[second:second + 2, first:first + 3] = -2.0
        bias = 1.0 + float(d.sum()) - float(s.sum())
        B1[second] = bias
        B1[second + 1] = bias - delta
        W2[0, second] = -1.0
        W2[0, second + 1] = 1.0

    return {
        'layers.0.weight': W0.astype(np.float32),
        'layers.0.bias': B0.astype(np.float32),
        'layers.1.weight': W1.astype(np.float32),
        'layers.1.bias': B1.astype(np.float32),
        'layers.2.weight': W2.astype(np.float32),
        'layers.2.bias': B2.astype(np.float32)
    }

# cx-trace-919e8b9e0386e92f