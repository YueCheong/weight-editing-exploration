import numpy as np
from scipy.spatial import cKDTree


def build(points):
    P = np.asarray(points, dtype=np.float64)
    Z = P - P.mean(axis=0)
    _, V = np.linalg.eigh(Z.T.dot(Z))
    R = V[:, [2, 1, 0]].copy()
    for a in range(3):
        if R[np.argmax(np.abs(R[:, a])), a] < 0:
            R[:, a] *= -1.0
    Y = P.dot(R)
    lo, hi = Y.min(axis=0), Y.max(axis=0)
    hi = np.maximum(hi, lo + 1e-6)
    edges = [np.linspace(lo[0], hi[0], 8),
             np.linspace(lo[1], hi[1], 7),
             np.array([lo[2], hi[2]])]
    tree = cKDTree(P)
    spacing = max(float(np.median(tree.query(P, k=2)[0][:, 1])), 1e-4)
    t = max(0.004, 1.5 * spacing)
    margin = max(0.001, 0.5 * spacing)
    bins = [np.clip(np.searchsorted(edges[a], Y[:, a], side='right') - 1,
                    0, len(edges[a]) - 2) for a in range(2)]

    W0 = np.zeros((64, 3), dtype=np.float64)
    b0 = np.zeros(64, dtype=np.float64)
    W1 = np.zeros((64, 64), dtype=np.float64)
    b1 = np.zeros(64, dtype=np.float64)
    W2 = np.zeros((1, 64), dtype=np.float64)
    b2 = np.array([0.5], dtype=np.float64)
    shift = 0.625
    W0[:3] = np.eye(3)
    b0[:3] = shift
    k = 3
    gate_ids = []
    for a in range(3):
        ids = []
        for bound in edges[a]:
            W0[k] = R[:, a]
            b0[k] = -bound
            ids.append(k)
            k += 1
        gate_ids.append(ids)

    records = []
    for i in range(7):
        for j in range(6):
            Q = P[(bins[0] == i) & (bins[1] == j)]
            if len(Q) == 0:
                continue
            c = Q.mean(axis=0)
            S = Q if len(Q) >= 8 else P[tree.query(c, k=8)[1]]
            D = S - S.mean(axis=0)
            ev, U = np.linalg.eigh(D.T.dot(D))
            n = U[:, 0].copy() if ev[1] > 1e-14 else R[:, 2].copy()
            if np.dot(n, R[:, 2]) < 0:
                n *= -1.0
            row = len(records)
            W0[k] = n
            b0[k] = -np.dot(n, c)
            W1[row, k] = -2.0 / t
            k += 1
            A = n / t
            C = 1.0 - np.dot(n, c) / t
            for a, cell in enumerate((i, j, 0)):
                lower, upper = gate_ids[a][cell:cell + 2]
                W1[row, lower] -= 1.0 / margin
                W1[row, upper] -= 1.0 / margin
                A = A + R[:, a] / margin
                C -= edges[a][cell] / margin
            W1[row, :3] = A
            b1[row] = C - shift * A.sum()
            W2[0, row] = -1.0
            records.append((i, j, Q))

    occupied = set((i, j) for i, j, Q in records)
    supports = []
    for row, (i, j, Q) in enumerate(records):
        outward = np.zeros(2)
        for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            if (i + di, j + dj) not in occupied:
                outward += np.array([di, dj])
        length = np.linalg.norm(outward)
        if length > 0:
            a = R[:, :2].dot(outward / length)
            bound = float(np.max(Q.dot(a))) + 0.5 * spacing
            supports.append((row, a, bound))
    count = min(64 - k, len(supports))
    for s in range(count):
        index = int((s + 0.5) * len(supports) / count)
        row, a, bound = supports[index]
        W0[k] = a
        b0[k] = -bound
        W1[row, k] = -1.0 / margin
        k += 1

    return {'layers.0.weight': W0.astype(np.float32),
            'layers.0.bias': b0.astype(np.float32),
            'layers.1.weight': W1.astype(np.float32),
            'layers.1.bias': b1.astype(np.float32),
            'layers.2.weight': W2.astype(np.float32),
            'layers.2.bias': b2.astype(np.float32)}
