import numpy as np


def build(points):
    p = np.asarray(points, dtype=np.float64)

    def pca(q):
        c = q.mean(axis=0)
        d = q - c
        val, vec = np.linalg.eigh(d.T.dot(d) / len(q))
        return c, d, np.maximum(val, 0.0), vec

    def canonical(v):
        v = v.copy()
        if v[np.argmax(np.abs(v))] < 0.0:
            v = -v
        return v

    # Fixed-depth geometric partition; no candidates or refinement.
    groups = [np.arange(len(p))]
    for depth in range(5):
        children = []
        for ids in groups:
            c, d, val, vec = pca(p[ids])
            axis = canonical(vec[:, 2])
            order = np.argsort(d.dot(axis), kind='mergesort')
            mid = len(ids) // 2
            children.extend([ids[order[:mid]], ids[order[mid:]]])
        groups = children

    lo = p.min(axis=0) - 1.0e-4
    hi = p.max(axis=0) + 1.0e-4
    span = hi - lo
    quota = 20.0 * span / span.sum()
    counts = 3 + np.floor(quota).astype(np.int64)
    order = np.argsort(-(quota - np.floor(quota)), kind='mergesort')
    counts[order[:int(29 - counts.sum())]] += 1
    step = span / (counts - 1)

    w0 = np.zeros((64, 3), dtype=np.float64)
    b0 = np.zeros(64, dtype=np.float64)
    w1 = np.zeros((64, 64), dtype=np.float64)
    b1 = np.zeros(64, dtype=np.float64)
    w2 = np.zeros((1, 64), dtype=np.float64)
    b2 = np.array([0.5], dtype=np.float64)
    shift = 0.625
    w0[:3] = np.eye(3)
    b0[:3] = shift

    starts = []
    stops = []
    row = 3
    for j in range(3):
        knots = np.linspace(lo[j], hi[j], int(counts[j]))
        starts.append(row)
        stops.append(row + len(knots))
        w0[row:row + len(knots), j] = 1.0
        b0[row:row + len(knots)] = -knots
        row += len(knots)

    # Q_j(x) = 2*step_j*sum ReLU(x-knot) + qa_j*x + qb_j.
    qa = 2.0 * lo - step
    qb = -lo * lo + step * lo
    eta = 0.125
    for i, ids in enumerate(groups):
        c, d, val, vec = pca(p[ids])
        n = canonical(vec[:, 0])
        tangent = d - np.outer(d.dot(n), n)
        variance = np.mean(tangent * tangent, axis=0)
        spacing = np.sqrt(max(4.0 * np.pi * np.sqrt(val[1] * val[2]) / len(ids), 1.0e-12))
        floor = max(0.08 * variance.max(), 0.25 * spacing * spacing, 1.0e-10)
        shape = np.maximum(variance, floor)
        width = max(0.35 * np.sqrt(val[0]), 0.20 * spacing, 1.0e-5)

        nearest = np.floor((c - lo) / step + 0.5)
        nearest = np.clip(nearest, 0, counts - 1)
        delta = lo + nearest * step - c
        radial = np.sum(tangent * tangent / shape, axis=1)
        bound = np.sum(np.maximum(0.25 * step * step - delta * delta, 0.0) / shape)
        radius = max(float(np.quantile(radial, 0.90)) + bound, 1.0e-8)
        beta = 1.0 / (shape * radius)

        normal_row = 32 + i
        w0[normal_row] = n
        b0[normal_row] = -n.dot(c)
        g = np.zeros(64, dtype=np.float64)
        linear = beta * (qa - 2.0 * c) - n / width
        g[:3] = linear
        for j in range(3):
            g[starts[j]:stops[j]] = 2.0 * step[j] * beta[j]
        g[normal_row] = 2.0 / width
        gb = n.dot(c) / width + beta.dot(qb + c * c - delta * delta)
        gb -= shift * linear.sum()

        w1[2 * i] = -g / eta
        w1[2 * i + 1] = -g / eta
        base = (1.0 - gb) / eta
        b1[2 * i] = base + 1.0
        b1[2 * i + 1] = base
        w2[0, 2 * i] = -1.0
        w2[0, 2 * i + 1] = 1.0

    return {
        'layers.0.weight': w0.astype(np.float32),
        'layers.0.bias': b0.astype(np.float32),
        'layers.1.weight': w1.astype(np.float32),
        'layers.1.bias': b1.astype(np.float32),
        'layers.2.weight': w2.astype(np.float32),
        'layers.2.bias': b2.astype(np.float32)
    }
