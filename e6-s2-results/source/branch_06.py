import numpy as np
from scipy.spatial import cKDTree


def build(points):
    p = np.asarray(points, dtype=np.float64)
    scale = max(float(np.linalg.norm(np.ptp(p, axis=0))), 1e-8)
    spacing = cKDTree(p).query(p, k=2)[0][:, 1]

    def frame(q):
        c = q.mean(axis=0)
        z = q - c
        values, vectors = np.linalg.eigh(z.T.dot(z) / float(len(q)))
        axes = vectors[:, ::-1].copy()
        for k in range(3):
            if axes[np.argmax(np.abs(axes[:, k])), k] < 0.0:
                axes[:, k] *= -1.0
        return c, values[::-1], axes

    leaves = []

    def partition(indices, count):
        if count == 1:
            leaves.append(indices)
            return
        q = p[indices]
        c, _, axes = frame(q)
        order = np.argsort((q - c).dot(axes[:, 0]), kind='mergesort')
        ordered = indices[order]
        left = count // 2
        cut = len(indices) * left // count
        partition(ordered[:cut], left)
        partition(ordered[cut:], count - left)

    partition(np.arange(len(p)), 20)

    w0 = np.zeros((64, 3), dtype=np.float64)
    b0 = np.zeros(64, dtype=np.float64)
    w1 = np.zeros((64, 64), dtype=np.float64)
    b1 = np.zeros(64, dtype=np.float64)
    w2 = np.zeros((1, 64), dtype=np.float64)
    b2 = np.array([0.05], dtype=np.float64)

    # These three ReLUs transmit x + 1 throughout the query cube.
    w0[:3] = np.eye(3)
    b0[:3] = 1.0
    absolute_weights = np.array([0.5, 0.5, 1.0])

    for j, indices in enumerate(leaves):
        q = p[indices]
        c, values, axes = frame(q)
        coordinates = (q - c).dot(axes)
        lo = coordinates.min(axis=0)
        hi = coordinates.max(axis=0)
        step = max(float(np.median(spacing[indices])), 0.0005 * scale)

        # Center the tangent rectangle while retaining the PCA plane.
        c = c + axes[:, :2].dot(0.5 * (lo[:2] + hi[:2]))
        a = 0.5 * (hi[0] - lo[0]) + step
        b = 0.5 * (hi[1] - lo[1]) + step
        h = max(0.0005 * scale,
                0.4 * step + 0.5 * np.sqrt(max(float(values[2]), 0.0)))

        u = axes[:, 0] / a
        v = axes[:, 1] / b
        n = axes[:, 2] / h
        directions = np.stack((u + v, u - v, n))
        start = 3 + 3 * j
        slots = slice(start, start + 3)
        w0[slots] = directions
        b0[slots] = -directions.dot(c)

        # g = (|u.d+v.d| + |u.d-v.d|)/2 + |n.d|.
        # Implement ReLU(1.05-g) using |t| = 2*ReLU(t)-t.
        linear = absolute_weights.dot(directions)
        w1[j, slots] = -2.0 * absolute_weights
        w1[j, :3] = linear
        b1[j] = 1.05 + absolute_weights.dot(b0[slots]) - linear.sum()
        w2[0, j] = -1.0

    return {
        'layers.0.weight': w0.astype(np.float32),
        'layers.0.bias': b0.astype(np.float32),
        'layers.1.weight': w1.astype(np.float32),
        'layers.1.bias': b1.astype(np.float32),
        'layers.2.weight': w2.astype(np.float32),
        'layers.2.bias': b2.astype(np.float32)
    }
