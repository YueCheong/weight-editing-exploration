import numpy as np

def build(points):
    p = np.asarray(points, dtype=np.float64)
    if p.shape != (2048, 3) or not np.isfinite(p).all():
        raise ValueError('Expected finite (2048,3) points')

    def orient(v):
        return -v if v[np.argmax(np.abs(v))] < 0.0 else v

    parts = []
    def partition(q, count):
        if count == 1:
            parts.append(q)
            return
        z = q - q.mean(axis=0)
        _, axes = np.linalg.eigh(z.T.dot(z))
        direction = orient(axes[:, 2])
        order = np.argsort(z.dot(direction), kind='mergesort')
        left = count // 2
        cut = len(q) * left // count
        partition(q[order[:cut]], left)
        partition(q[order[cut:]], count - left)

    partition(p, 20)
    w0 = np.zeros((64, 3), dtype=np.float64)
    b0 = np.zeros(64, dtype=np.float64)
    w1 = np.zeros((64, 64), dtype=np.float64)
    b1 = np.zeros(64, dtype=np.float64)
    w2 = np.zeros((1, 64), dtype=np.float64)
    b2 = np.array([0.5], dtype=np.float64)
    shift, delta = 0.75, 1.0 / 16.0
    w0[:3] = np.eye(3)
    b0[:3] = shift

    for j, q in enumerate(parts):
        mean = q.mean(axis=0)
        z = q - mean
        _, axes = np.linalg.eigh(z.T.dot(z) / len(q))
        n = orient(axes[:, 0])
        u = orient(axes[:, 2])
        v = orient(axes[:, 1])
        t = z.dot(np.column_stack((u, v)))
        lo, hi = t.min(axis=0), t.max(axis=0)
        half = np.maximum(0.5 * (hi - lo), 1e-6)
        spacing = 2.0 * np.sqrt(half[0] * half[1] / len(q))
        a, b = half + 0.5 * spacing
        h = max(0.35 * spacing, 1e-5)
        mid = 0.5 * (lo + hi)
        c = mean + mid[0] * u + mid[1] * v
        r = np.stack((n / h, 0.5 * (u / a + v / b),
                      0.5 * (u / a - v / b)))
        first, second = 3 + 3 * j, 2 * j
        w0[first:first+3] = r
        b0[first:first+3] = -r.dot(c)
        s = r.sum(axis=0)
        w1[second:second+2, :3] = s
        w1[second:second+2, first:first+3] = -2.0
        bias = 1.0 + 0.5 * delta - s.dot(c + shift)
        b1[second] = bias
        b1[second+1] = bias - delta
        w2[0, second] = -1.0 / delta
        w2[0, second+1] = 1.0 / delta

    return {
        'layers.0.weight': w0.astype(np.float32),
        'layers.0.bias': b0.astype(np.float32),
        'layers.1.weight': w1.astype(np.float32),
        'layers.1.bias': b1.astype(np.float32),
        'layers.2.weight': w2.astype(np.float32),
        'layers.2.bias': b2.astype(np.float32)
    }
