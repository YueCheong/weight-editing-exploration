import numpy as np


def build(points):
    p = np.asarray(points, dtype=np.float64)
    scale = max(float(np.linalg.norm(np.ptp(p, axis=0))), 1.0e-6)
    leaves = []

    def frame(ids):
        center = p[ids].mean(axis=0)
        y = p[ids] - center
        values, axes = np.linalg.eigh(y.T.dot(y) / len(ids))
        for j in range(3):
            if axes[np.argmax(np.abs(axes[:, j])), j] < 0.0:
                axes[:, j] *= -1.0
        return center, values, axes

    def partition(ids, count):
        center, values, axes = frame(ids)
        if count == 1:
            leaves.append((ids, center, values, axes))
            return
        projection = (p[ids] - center).dot(axes[:, 2])
        order = np.argsort(projection, kind='mergesort')
        left = count // 2
        cut = len(ids) * left // count
        partition(ids[order[:cut]], left)
        partition(ids[order[cut:]], count - left)

    partition(np.arange(len(p)), 20)
    w0 = np.zeros((64, 3), dtype=np.float64)
    b0 = np.zeros(64, dtype=np.float64)
    w1 = np.zeros((64, 64), dtype=np.float64)
    b1 = np.zeros(64, dtype=np.float64)
    w2 = np.zeros((1, 64), dtype=np.float64)
    b2 = np.array([0.1], dtype=np.float64)
    w0[:3] = np.eye(3)
    b0[:3] = 1.0

    for j, (ids, mean, values, axes) in enumerate(leaves):
        u, v, normal = axes[:, 2], axes[:, 1], axes[:, 0]
        uv = (p[ids] - mean).dot(axes[:, [2, 1]])
        low, high = uv.min(axis=0), uv.max(axis=0)
        middle = 0.5 * (low + high)
        center = mean + middle[0] * u + middle[1] * v
        radius = np.maximum(0.5 * (high - low), 1.0e-6 * scale)
        spacing = np.sqrt(4.0 * radius[0] * radius[1] / len(ids))
        radius = radius + 0.5 * spacing
        spread = np.sqrt(max(float(values[0]), 0.0))
        thickness = max(1.0e-4 * scale,
                        min(0.15 * float(radius.min()),
                            0.5 * spread + 0.2 * spacing))
        a, b = radius
        rows = np.vstack((normal,
                          0.5 * thickness * (u / a + v / b),
                          0.5 * thickness * (u / a - v / b)))
        first = 3 + 3 * j
        w0[first:first + 3] = rows
        b0[first:first + 3] = -rows.dot(center)
        linear = rows.sum(axis=0)
        w1[j, :3] = linear
        w1[j, first:first + 3] = -2.0
        b1[j] = (1.1 * thickness - linear.dot(center)
                 - linear.sum())
        w2[0, j] = -1.0 / thickness

    return {
        'layers.0.weight': w0.astype(np.float32),
        'layers.0.bias': b0.astype(np.float32),
        'layers.1.weight': w1.astype(np.float32),
        'layers.1.bias': b1.astype(np.float32),
        'layers.2.weight': w2.astype(np.float32),
        'layers.2.bias': b2.astype(np.float32)
    }
