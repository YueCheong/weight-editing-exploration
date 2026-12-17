import numpy as np
from numpy.linalg import eigh
from scipy.spatial import cKDTree


def build(points):
    p = np.asarray(points, dtype=np.float64)
    if p.shape != (2048, 3) or not np.isfinite(p).all():
        raise ValueError('Expected finite (2048, 3) points')

    # Geometric connectivity and sampling distances.
    tree = cKDTree(p)
    distances, _ = tree.query(p, k=7)
    spacing = np.maximum(distances[:, 1], 1e-5)
    radius = max(4.0 * float(np.median(distances[:, 6])), 1e-4)
    parent = np.arange(len(p))

    def root(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in tree.query_pairs(radius, output_type='ndarray'):
        a, b = root(int(a)), root(int(b))
        if a != b:
            parent[max(a, b)] = min(a, b)
    labels = np.array([root(i) for i in range(len(p))])
    groups = [np.flatnonzero(labels == k) for k in np.unique(labels)]
    if len(groups) > 12:
        centers = np.array([p[g].mean(axis=0) for g in groups])
        order = np.lexsort((centers[:, 2], centers[:, 1], centers[:, 0]))
        groups = [np.concatenate([groups[int(i)] for i in chunk])
                  for chunk in np.array_split(order, 12)]
    groups.sort(key=lambda g: (-len(g), int(g.min())))

    # Allocate a finite geometric partition within the first-layer budget.
    count = len(groups)
    mass = np.array([len(g) ** 0.75 for g in groups])
    quota = (61 - 5 * count) * mass / mass.sum()
    whole = np.floor(quota).astype(np.int64)
    budgets = 5 + whole
    remainder = int(61 - budgets.sum())
    order = np.argsort(-(quota - whole), kind='mergesort')
    budgets[order[:remainder]] += 1
    charts = []
    for ids, budget in zip(groups, budgets):
        z = p[ids] - p[ids].mean(axis=0)
        _, axes = eigh(z.T.dot(z) / len(ids))
        frame = axes[:, ::-1].copy()
        for k in range(3):
            if frame[np.argmax(np.abs(frame[:, k])), k] < 0:
                frame[:, k] *= -1
        q = p[ids].dot(frame)
        extent = np.maximum(np.ptp(q, axis=0), 1e-5)
        aspect = extent[0] / extent[1]
        nv = max(1, int(np.sqrt((budget - 1) / aspect) + 0.5) - 1)
        nv = min(nv, int((budget - 3) // 2))
        nu = int((budget - 1) // (nv + 1) - 1)
        charts.append([ids, frame, q, nu, nv])
    spare = 61 - sum(c[3] * c[4] + c[3] + c[4] + 2 for c in charts)
    for c in charts:
        extra = spare // (c[4] + 1)
        c[3] += extra
        spare -= extra * (c[4] + 1)

    w0 = np.zeros((64, 3), dtype=np.float64)
    b0 = np.zeros(64, dtype=np.float64)
    w1 = np.zeros((64, 64), dtype=np.float64)
    b1 = np.zeros(64, dtype=np.float64)
    w2 = np.zeros((1, 64), dtype=np.float64)
    b2 = np.array([0.03], dtype=np.float64)
    # These three ReLUs pass affine coordinates throughout the query cube.
    w0[:3] = np.eye(3)
    b0[:3] = 0.75
    feature = 3
    unit = 0

    def hinge(direction, bias):
        nonlocal feature
        index = feature
        w0[index] = direction
        b0[index] = bias
        feature += 1
        return index

    for ids, frame, q, nu, nv in charts:
        u, v, w = frame[:, 0], frame[:, 1], frame[:, 2]
        low = q.min(axis=0)
        extent = np.maximum(np.ptp(q, axis=0), 1e-5)
        du, dv = extent[0] / nu, extent[1] / nv
        iu = np.clip(((q[:, 0] - low[0]) / du).astype(np.int64), 0, nu - 1)
        iv = np.clip(((q[:, 1] - low[1]) / dv).astype(np.int64), 0, nv - 1)
        au = np.array([np.median(q[iu == i, 0]) if np.any(iu == i)
                       else low[0] + (i + 0.5) * du for i in range(nu)])
        av = np.array([np.median(q[iv == j, 1]) if np.any(iv == j)
                       else low[1] + (j + 0.5) * dv for j in range(nv)])
        hu = [hinge(u, -a) for a in au]
        hv = [hinge(v, -a) for a in av]
        margin = max(1e-4, 0.5 * float(np.median(spacing[ids])))
        lower = float(q[:, 2].min()) - margin
        upper = float(q[:, 2].max()) + margin
        hl = hinge(-w, lower)
        hh = hinge(w, -upper)

        for i in range(nu):
            for j in range(nv):
                selected = (iu == i) & (iv == j)
                cell = ids[selected]
                if len(cell) == 0:
                    continue
                center = p[cell].mean(axis=0)
                z = p[cell] - center
                covariance = z.T.dot(z) / len(cell)
                normal = w.copy()
                if len(cell) >= 3:
                    values, vectors = eigh(covariance)
                    if values[1] > 1e-12:
                        normal = vectors[:, 0]
                if normal.dot(w) < 0:
                    normal = -normal
                normal_spread = np.sqrt(max(0.0, float(normal.dot(covariance.dot(normal)))))
                thickness = max(1e-4, 1.5 * normal_spread
                                + 0.25 * float(np.median(spacing[cell])))

                x = np.abs(q[selected, 0] - au[i])
                y = np.abs(q[selected, 1] - av[j])
                ru = max(float(x.max()), 0.15 * du, 1e-5)
                rv = max(float(y.max()), 0.15 * dv, 1e-5)
                dilation = 1.1 * max(1.0, float(np.max(x / ru + y / rv)))
                ru *= dilation
                rv *= dilation
                offset = float(normal.dot(center))
                hn = hinge(normal, -offset)

                # |s| = 2 ReLU(s) - s: an exact analytic conversion.
                linear = u / ru + v / rv + normal / thickness
                w1[unit, :3] = linear
                w1[unit, hu[i]] = -2.0 / ru
                w1[unit, hv[j]] = -2.0 / rv
                w1[unit, hn] = -2.0 / thickness
                w1[unit, hl] = -1.0 / margin
                w1[unit, hh] = -1.0 / margin
                b1[unit] = (1.0 - au[i] / ru - av[j] / rv
                            - offset / thickness - 0.75 * linear.sum())
                w2[0, unit] = -1.0
                unit += 1

    return {
        'layers.0.weight': w0.astype(np.float32),
        'layers.0.bias': b0.astype(np.float32),
        'layers.1.weight': w1.astype(np.float32),
        'layers.1.bias': b1.astype(np.float32),
        'layers.2.weight': w2.astype(np.float32),
        'layers.2.bias': b2.astype(np.float32)
    }
