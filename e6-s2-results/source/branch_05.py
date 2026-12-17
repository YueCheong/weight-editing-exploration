import numpy as np


def build(points):
    p = np.asarray(points, dtype=np.float64)
    if p.shape != (2048, 3):
        raise ValueError('Expected shape (2048, 3)')

    def frame(ids):
        c = p[ids].mean(axis=0)
        q = p[ids] - c
        values, axes = np.linalg.eigh(q.T.dot(q) / len(ids))
        return c, values, axes

    leaves = []

    def partition(ids, count):
        if count == 1:
            leaves.append(ids)
            return
        c, values, axes = frame(ids)
        direction = axes[:, 2].copy()
        if direction[np.argmax(np.abs(direction))] < 0:
            direction = -direction
        order = np.argsort((p[ids] - c).dot(direction), kind='mergesort')
        ordered = ids[order]
        left_count = count // 2
        cut = len(ids) * left_count // count
        partition(ordered[:cut], left_count)
        partition(ordered[cut:], count - left_count)

    partition(np.arange(len(p)), 20)

    w0 = np.zeros((64, 3), dtype=np.float64)
    b0 = np.zeros(64, dtype=np.float64)
    w1 = np.zeros((64, 64), dtype=np.float64)
    b1 = np.zeros(64, dtype=np.float64)
    w2 = np.zeros((1, 64), dtype=np.float64)
    b2 = np.array([0.05], dtype=np.float64)

    # These three ReLUs pass affine coordinates throughout the query cube.
    shift = 0.625
    w0[:3] = np.eye(3)
    b0[:3] = shift

    for i, ids in enumerate(leaves):
        c, values, axes = frame(ids)
        u, v, normal = axes[:, 2], axes[:, 1], axes[:, 0]
        projected = (p[ids] - c).dot(np.column_stack((u, v)))
        lo, hi = projected.min(axis=0), projected.max(axis=0)
        midpoint = 0.5 * (lo + hi)
        span = hi - lo
        spacing = max(float(np.sqrt(max(float(span[0] * span[1]), 0.0) / len(ids))), 1e-5)
        radii = 0.5 * span + spacing
        thickness = max(2.0 * float(np.sqrt(max(float(values[0]), 0.0))), 0.5 * spacing, 1e-5)
        c = c + midpoint[0] * u + midpoint[1] * v

        # Sum of these three absolute affine forms is the patch gauge D.
        a = np.vstack((normal / thickness,
                       0.5 * (u / radii[0] + v / radii[1]),
                       0.5 * (u / radii[0] - v / radii[1])))
        slots = slice(3 + 3 * i, 6 + 3 * i)
        w0[slots] = a
        b0[slots] = -a.dot(c)
        summed = a.sum(axis=0)
        base = -float(summed.dot(c + shift))
        j = 2 * i
        for row, level in ((j, 1.05), (j + 1, 0.95)):
            w1[row, :3] = summed
            w1[row, slots] = -2.0
            b1[row] = base + level
        w2[0, j] = -1.0
        w2[0, j + 1] = 1.0

    return {
        'layers.0.weight': w0.astype(np.float32),
        'layers.0.bias': b0.astype(np.float32),
        'layers.1.weight': w1.astype(np.float32),
        'layers.1.bias': b1.astype(np.float32),
        'layers.2.weight': w2.astype(np.float32),
        'layers.2.bias': b2.astype(np.float32)
    }
