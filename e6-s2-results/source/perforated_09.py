import numpy as np
from scipy.spatial import cKDTree


def build(points):
    X = np.asarray(points, dtype=np.float64)
    tree = cKDTree(X)
    distances, _ = tree.query(X, k=7)
    spacing = distances[:, 6] / np.sqrt(6.0)

    def axes(P):
        Q = P - P.mean(axis=0)
        _, V = np.linalg.eigh(Q.T.dot(Q) / len(P))
        for j in range(3):
            if V[np.argmax(np.abs(V[:, j])), j] < 0:
                V[:, j] *= -1.0
        return V

    W0 = np.zeros((64, 3), dtype=np.float64)
    b0 = np.zeros(64, dtype=np.float64)
    W1 = np.zeros((64, 64), dtype=np.float64)
    b1 = np.zeros(64, dtype=np.float64)
    W2 = np.zeros((1, 64), dtype=np.float64)
    b2 = np.ones(1, dtype=np.float64)
    W0[:3] = np.eye(3)
    b0[:3] = 1.0
    used = [3, 0]

    def hinge(a, cut):
        j = used[0]
        used[0] += 1
        W0[j] = a
        b0[j] = -cut
        return j

    V = axes(X)
    U = V[:, [1, 2, 0]]
    T = X.dot(U)
    cuts = [np.quantile(T[:, j], np.linspace(0.0, 1.0, 6))
            for j in range(2)]
    cuts.append(np.array([T[:, 2].min(), T[:, 2].max()]))
    marks = [[hinge(U[:, j], float(t)) for t in cuts[j]]
             for j in range(3)]
    ix = np.searchsorted(cuts[0][1:-1], T[:, 0], side='right')
    iy = np.searchsorted(cuts[1][1:-1], T[:, 1], side='right')
    cells = []
    for i in range(5):
        for j in range(5):
            ids = np.flatnonzero((ix == i) & (iy == j))
            if len(ids):
                bounds = [(marks[0][i], -1), (marks[0][i + 1], 1),
                          (marks[1][j], -1), (marks[1][j + 1], 1),
                          (marks[2][0], -1), (marks[2][1], 1)]
                cells.append((ids, bounds))

    K = len(cells)
    capacity = np.array([len(c[0]) - 1 for c in cells], dtype=np.float64)
    splits = min((64 - used[0] - K) // 2, int(capacity.sum()))
    extra = np.zeros(K, dtype=np.int64)
    if splits:
        cumulative = np.r_[0.0, np.cumsum(capacity)]
        allocation = np.floor(splits * cumulative / cumulative[-1] + 1e-10)
        extra = np.diff(allocation).astype(np.int64)

    def emit(ids, bounds):
        P = X[ids]
        center = P.mean(axis=0)
        if len(ids) < 8:
            _, near = tree.query(center, k=16)
            normal = axes(X[np.asarray(near)])[:, 0]
        else:
            normal = axes(P)[:, 0]
        spread = np.sqrt(np.mean(((P - center).dot(normal)) ** 2))
        step = max(float(np.median(spacing[ids])), 1e-5)
        thickness = max(0.5 * spread, 0.25 * step, 1e-5)
        padding = max(0.5 * step, 1e-5)
        cut = float(normal.dot(center))
        plane = hinge(normal, cut)

        # D = coefficients.dot(first_layer) + linear.dot(x) + constant.
        coefficients = np.zeros(64, dtype=np.float64)
        coefficients[plane] = 2.0 / thickness
        linear = -normal / thickness
        constant = cut / thickness
        for j, side in bounds:
            coefficients[j] += 1.0 / padding
            if side < 0:
                linear -= W0[j] / padding
                constant -= b0[j] / padding

        row = used[1]
        used[1] += 1
        delta = 0.05
        W1[row] = -coefficients / delta
        W1[row, :3] -= linear / delta
        b1[row] = (1.0 + delta - constant + linear.sum()) / delta
        W2[0, row] = -1.0

    def partition(ids, bounds, budget):
        if budget == 1:
            emit(ids, bounds)
            return
        direction = axes(X[ids])[:, 2]
        projection = X[ids].dot(direction)
        order = np.argsort(projection, kind='mergesort')
        left_budget = budget // 2
        right_budget = budget - left_budget
        m = len(ids) * left_budget // budget
        m = max(left_budget, min(m, len(ids) - right_budget))
        cut = 0.5 * (projection[order[m - 1]] + projection[order[m]])
        j = hinge(direction, float(cut))
        partition(ids[order[:m]], bounds + [(j, 1)], left_budget)
        partition(ids[order[m:]], bounds + [(j, -1)], right_budget)

    for i, (ids, bounds) in enumerate(cells):
        partition(ids, bounds, 1 + int(extra[i]))

    return {
        'layers.0.weight': W0.astype(np.float32),
        'layers.0.bias': b0.astype(np.float32),
        'layers.1.weight': W1.astype(np.float32),
        'layers.1.bias': b1.astype(np.float32),
        'layers.2.weight': W2.astype(np.float32),
        'layers.2.bias': b2.astype(np.float32)
    }
