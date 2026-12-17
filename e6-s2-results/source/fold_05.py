import numpy as np

def build(points):
    p = np.asarray(points, dtype=np.float64)
    if p.shape != (2048, 3):
        raise ValueError('Expected (2048, 3) points')

    # Geometric sampling scale: exhaustive pairwise distances, not field targets.
    d2 = np.sum((p[:, None, :] - p[None, :, :]) ** 2, axis=2)
    np.fill_diagonal(d2, np.inf)
    t = max(float(np.median(np.sqrt(np.min(d2, axis=1)))), 1e-5)
    del d2

    w0 = np.zeros((64, 3), dtype=np.float64)
    b0 = np.zeros(64, dtype=np.float64)
    w1 = np.zeros((64, 64), dtype=np.float64)
    b1 = np.zeros(64, dtype=np.float64)
    w2 = np.zeros((1, 64), dtype=np.float64)
    b2 = np.array([0.5 * t], dtype=np.float64)

    # ReLU(x_j + 1) = x_j + 1 throughout the query cube.
    w0[:3] = np.eye(3)
    b0[:3] = 1.0
    lo, hi = p.min(axis=0), p.max(axis=0)
    for a in range(3):
        k = 3 + 2 * a
        w0[k, a], b0[k] = 1.0, -hi[a]
        w0[k + 1, a], b0[k + 1] = -1.0, lo[a]

    def canonical(v):
        return -v if v[np.argmax(np.abs(v))] < 0.0 else v

    leaves = []
    next_unit = 9

    def partition(ids, count, path):
        nonlocal next_unit
        q = p[ids]
        c = q.mean(axis=0)
        centered = q - c
        # Covariance eigensolve estimates geometric axes and tangent planes.
        _, axes = np.linalg.eigh(centered.T.dot(centered))
        if count == 1:
            leaves.append((c, canonical(axes[:, 0]), path))
            return
        axis = canonical(axes[:, -1])
        projection = q.dot(axis)
        order = np.argsort(projection, kind='mergesort')
        left_count = count // 2
        cut_index = len(ids) * left_count // count
        ordered = ids[order]
        cut = 0.5 * (projection[order[cut_index - 1]] +
                     projection[order[cut_index]])
        k = next_unit
        next_unit += 1
        w0[k], b0[k] = axis, -cut
        partition(ordered[:cut_index], left_count, path + [(k, False)])
        partition(ordered[cut_index:], count - left_count, path + [(k, True)])

    partition(np.arange(len(p)), 28, [])

    for i, (c, normal, path) in enumerate(leaves):
        k = next_unit
        next_unit += 1
        plane_bias = -float(normal.dot(c))
        w0[k], b0[k] = normal, plane_bias

        # Preactivation: t - |plane| - sum of halfspace violations.
        w1[i, k] = -2.0
        linear = normal.copy()
        constant = t + plane_bias
        w1[i, 3:9] = -1.0
        for split_unit, right_child in path:
            w1[i, split_unit] -= 1.0
            if right_child:
                linear += w0[split_unit]
                constant += b0[split_unit]
        w1[i, :3] = linear
        b1[i] = constant - linear.sum()
        w2[0, i] = -1.0

    return {
        'layers.0.weight': w0.astype(np.float32),
        'layers.0.bias': b0.astype(np.float32),
        'layers.1.weight': w1.astype(np.float32),
        'layers.1.bias': b1.astype(np.float32),
        'layers.2.weight': w2.astype(np.float32),
        'layers.2.bias': b2.astype(np.float32)
    }
