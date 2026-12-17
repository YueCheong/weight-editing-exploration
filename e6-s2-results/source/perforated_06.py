import numpy as np
from scipy.spatial import cKDTree


def build(points):
    p = np.asarray(points, dtype=np.float64)
    N = len(p)

    def frame(a):
        y = a - a.mean(axis=0)
        _, v = np.linalg.eigh(y.T.dot(y))
        v = v[:, ::-1].copy()
        for j in range(3):
            if v[np.argmax(np.abs(v[:, j])), j] < 0:
                v[:, j] *= -1.0
        return v

    tree = cKDTree(p)
    spacing = tree.query(p, k=2)[0][:, 1]
    positive = spacing[spacing > 1e-12]
    h = max(float(np.median(positive)) if len(positive) else 0.001, 1e-5)
    origin = p.mean(axis=0)
    R = frame(p)
    q = (p - origin).dot(R)
    planes = []

    def plane(a, d):
        index = 3 + len(planes)
        planes.append((np.asarray(a, dtype=np.float64).copy(), float(d)))
        return index

    cuts, cut_ids, bins = [], [], []
    for j, count in enumerate((4, 4, 3)):
        c = np.unique(np.quantile(q[:, j], np.arange(1, count) / float(count)))
        c = c[(c > q[:, j].min()) & (c < q[:, j].max())]
        cuts.append(c)
        a = R[:, j]
        cut_ids.append([plane(a, a.dot(origin) + z) for z in c])
        bins.append(np.searchsorted(c, q[:, j], side='right'))
    bins = np.column_stack(bins)
    cells = []
    for address in np.ndindex(tuple(len(c) + 1 for c in cuts)):
        mask = np.ones(N, dtype=bool)
        constraints = []
        for j, k in enumerate(address):
            mask &= bins[:, j] == k
            if k > 0:
                constraints.append((cut_ids[j][k - 1], True))
            if k < len(cuts[j]):
                constraints.append((cut_ids[j][k], False))
        ids = np.flatnonzero(mask)
        if len(ids):
            cells.append((ids, constraints))

    extra = (64 - 3 - len(planes) - len(cells)) // 2
    leaves = []

    def partition(ids, constraints, budget):
        if budget <= 1:
            leaves.append((ids, constraints))
            return
        a = frame(p[ids])[:, 0]
        z = p[ids].dot(a)
        order = np.argsort(z, kind='mergesort')
        left_budget = budget // 2
        k = max(1, min(len(ids) - 1, len(ids) * left_budget // budget))
        lower, upper = z[order[k - 1]], z[order[k]]
        if upper - lower <= 1e-12:
            leaves.append((ids, constraints))
            return
        index = plane(a, 0.5 * (lower + upper))
        partition(ids[order[:k]], constraints + [(index, False)], left_budget)
        partition(ids[order[k:]], constraints + [(index, True)], budget - left_budget)

    cumulative = 0
    for ids, constraints in cells:
        count = len(ids)
        allocation = extra * (cumulative + count) // N - extra * cumulative // N
        budget = min(1 + allocation, max(1, count // 8))
        partition(ids, constraints, budget)
        cumulative += count

    patches = []
    for ids, constraints in leaves:
        cloud = p[ids]
        c = cloud.mean(axis=0)
        if len(ids) < 8:
            near = tree.query(c, k=min(16, N))[1]
            normal = frame(p[np.atleast_1d(near)])[:, 2]
        else:
            normal = frame(cloud)[:, 2]
        hi = max(0.5 * h, float(np.median(spacing[ids])))
        normal_spread = float(np.sqrt(np.mean(((cloud - c).dot(normal)) ** 2)))
        thickness = 0.5 * hi + 0.25 * normal_spread
        d = float(normal.dot(c))
        index = plane(normal, d)
        patches.append((constraints, index, normal, d, thickness, hi))

    w0 = np.zeros((64, 3), dtype=np.float64)
    b0 = np.zeros(64, dtype=np.float64)
    w1 = np.zeros((64, 64), dtype=np.float64)
    b1 = np.zeros(64, dtype=np.float64)
    w2 = np.zeros((1, 64), dtype=np.float64)
    b2 = np.ones(1, dtype=np.float64)
    w0[:3] = np.eye(3)
    b0[:3] = 1.0
    for j, (a, d) in enumerate(planes, 3):
        w0[j] = a
        b0[j] = -d

    for j, (constraints, index, normal, d, t, margin) in enumerate(patches):
        linear = normal / t
        offset = 2.0 - d / t
        w1[j, index] = -2.0 / t
        for feature, right in constraints:
            w1[j, feature] -= 1.0 / margin
            if right:
                a, cut = planes[feature - 3]
                linear = linear + a / margin
                offset -= cut / margin
        w1[j, :3] = linear
        b1[j] = offset - linear.sum()
        w2[0, j] = -1.0

    directions = []
    for j in range(3):
        v = np.eye(3)[j]
        directions.extend((v, -v))
    for s in (-1.0, 1.0):
        for t in (-1.0, 1.0):
            v = np.array([1.0, s, t]) / np.sqrt(3.0)
            directions.extend((v, -v))
    for j, k in ((0, 1), (0, 2), (1, 2)):
        for s in (-1.0, 1.0):
            v = np.zeros(3)
            v[j], v[k] = 1.0, s
            v /= np.sqrt(2.0)
            directions.extend((v, -v))
    L = len(patches)
    available = min(len(directions), 2 * ((64 - L) // 2))
    gamma = 2.0 * L / h
    for j, v in enumerate(directions[:available], L):
        a = R.dot(v)
        bound = float(np.max(p.dot(a))) + 0.5 * h
        w1[j, :3] = a
        b1[j] = -bound - a.sum()
        w2[0, j] = gamma

    return {
        'layers.0.weight': w0.astype(np.float32),
        'layers.0.bias': b0.astype(np.float32),
        'layers.1.weight': w1.astype(np.float32),
        'layers.1.bias': b1.astype(np.float32),
        'layers.2.weight': w2.astype(np.float32),
        'layers.2.bias': b2.astype(np.float32)
    }
