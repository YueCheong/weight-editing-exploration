import numpy as np
from scipy.spatial import cKDTree


def build(points):
    p = np.asarray(points, dtype=np.float64)

    def canonical(v):
        v = v.copy()
        if v[np.argmax(np.abs(v))] < 0:
            v = -v
        return v

    def pca(x):
        c = x.mean(axis=0)
        z = x - c
        values, vectors = np.linalg.eigh(z.T.dot(z) / len(x))
        return c, values, vectors

    _, _, vectors = pca(p)
    frame = np.column_stack([canonical(vectors[:, j]) for j in (2, 1, 0)])
    q = p.dot(frame)
    nearest = cKDTree(p).query(p, k=2)[0][:, 1]
    spacing = max(float(np.median(nearest)), 1e-5)

    # Fixed geometric partition; no candidate reconstructions are evaluated.
    groups = [np.arange(len(p))]
    for depth in range(5):
        children = []
        for ids in groups:
            c, _, v = pca(q[ids])
            direction = canonical(v[:, 2])
            order = np.argsort((q[ids] - c).dot(direction), kind='mergesort')
            ids = ids[order]
            cut = len(ids) // 2
            children.extend((ids[:cut], ids[cut:]))
        groups = children

    planes, patches, projected = [], [], []
    for k, ids in enumerate(groups):
        y = q[ids]
        c, values, v = pca(y)
        n = canonical(v[:, 0])
        d = float(n.dot(c))
        t = max(0.002, 0.5 * spacing + 0.1 * np.sqrt(max(values[0], 0.0)))
        planes.append((n, d, t))
        y = y - (y.dot(n) - d)[:, None] * n[None, :]
        projected.append(y)
        order = np.argsort((y - c).dot(canonical(v[:, 2])), kind='mergesort')
        cut = len(order) // 2
        patches.extend(((k, y[order[:cut]]), (k, y[order[cut:]])))

    cloud = np.vstack([q] + projected)
    lo, hi = cloud.min(axis=0), cloud.max(axis=0)
    span = np.maximum(hi - lo, 1e-3)
    quota = 20.0 * span / span.sum()
    counts = 3 + np.floor(quota).astype(np.int64)
    remainder = 29 - int(counts.sum())
    order = np.argsort(-(quota - np.floor(quota)), kind='mergesort')
    counts[order[:remainder]] += 1
    pad = 0.12 * span + 1e-4

    w0 = np.zeros((64, 3), dtype=np.float64)
    b0 = np.zeros(64, dtype=np.float64)
    w1 = np.zeros((64, 64), dtype=np.float64)
    b1 = np.zeros(64, dtype=np.float64)
    lift = 1.0 + 0.6 * np.sum(np.abs(frame), axis=0)
    w0[:3] = frame.T
    b0[:3] = lift

    sites, columns, steps = [], [], []
    cursor = 3
    for j in range(3):
        m = int(counts[j])
        s = np.linspace(lo[j] - pad[j], hi[j] + pad[j], m + 1)
        cols = np.arange(cursor, cursor + m)
        w0[cols] = frame[:, j]
        b0[cols] = -0.5 * (s[:-1] + s[1:])
        sites.append(s)
        columns.append(cols)
        steps.append(s[1] - s[0])
        cursor += m
    steps = np.asarray(steps)
    starts = np.array([s[0] for s in sites])
    for k, (n, d, t) in enumerate(planes):
        w0[32 + k] = frame.dot(n)
        b0[32 + k] = -d

    for row, (k, y) in enumerate(patches):
        n, d, t = planes[k]
        c = y.mean(axis=0)
        extent = np.max(np.abs(y - c), axis=0)
        a = 1.0 / (extent + 0.5 * steps) ** 2
        minimum = np.zeros(3)
        geometric_values = np.zeros(len(y))
        for j, s in enumerate(sites):
            interval = int(np.floor((c[j] - s[0]) / steps[j]))
            interval = max(0, min(len(s) - 2, interval))
            left, right = s[interval], s[interval + 1]
            mid = 0.5 * (left + right)
            minimum[j] = (c[j] - mid) ** 2 - 0.25 * (right - left) ** 2
            envelope = np.max(2.0 * y[:, j, None] * s[None, :] - s[None, :] ** 2, axis=1)
            geometric_values += a[j] * (envelope - 2.0 * c[j] * y[:, j] + c[j] ** 2 - minimum[j])
        radius = max(1e-8, 1.10 * float(np.max(geometric_values)))
        linear = -2.0 * a * (starts - c) / radius + n / t
        w1[row, :3] = linear
        for j, s in enumerate(sites):
            w1[row, columns[j]] = -2.0 * a[j] * np.diff(s) / radius
        w1[row, 32 + k] = -2.0 / t
        constant = np.dot(a, c * c - starts * starts - minimum)
        b1[row] = 1.0 - constant / radius - d / t - np.dot(linear, lift)

    return {
        'layers.0.weight': w0.astype(np.float32),
        'layers.0.bias': b0.astype(np.float32),
        'layers.1.weight': w1.astype(np.float32),
        'layers.1.bias': b1.astype(np.float32),
        'layers.2.weight': -np.ones((1, 64), dtype=np.float32),
        'layers.2.bias': np.array([0.03], dtype=np.float32)
    }
