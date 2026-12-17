import numpy as np


def build(points):
    p = np.asarray(points, dtype=np.float64)
    count = len(p)

    # Geometric sample-spacing statistic, including self at rank zero.
    sq = np.sum(p * p, axis=1)
    dist2 = sq[:, None] + sq[None, :] - 2.0 * p.dot(p.T)
    np.maximum(dist2, 0.0, out=dist2)
    dist2[np.arange(count), np.arange(count)] = 0.0
    spacing = np.sqrt(np.partition(dist2, 6, axis=1)[:, 6])
    del dist2

    def canonical(v):
        v = v.copy()
        if v[np.argmax(np.abs(v))] < 0.0:
            v = -v
        return v

    leaves = []

    def partition(ids, budget):
        if budget == 1:
            leaves.append(ids)
            return
        q = p[ids]
        q = q - q.mean(axis=0)
        # Covariance PCA: spatial direction only, no target values.
        axis = canonical(np.linalg.eigh(q.T.dot(q))[1][:, -1])
        order = np.argsort(q.dot(axis), kind='mergesort')
        left_budget = budget // 2
        cut = len(ids) * left_budget // budget
        partition(ids[order[:cut]], left_budget)
        partition(ids[order[cut:]], budget - left_budget)

    partition(np.arange(count), 20)

    W0 = np.zeros((64, 3), dtype=np.float64)
    B0 = np.zeros(64, dtype=np.float64)
    W1 = np.zeros((64, 64), dtype=np.float64)
    B1 = np.zeros(64, dtype=np.float64)
    W2 = np.zeros((1, 64), dtype=np.float64)
    delta = 1.0 / 16.0
    B2 = np.array([delta], dtype=np.float64)
    shift = 5.0 / 8.0
    W0[:3] = np.eye(3)
    B0[:3] = shift
    root3half = np.sqrt(3.0) / 2.0
    directions = np.array([[1.0, 0.0],
                           [0.5, root3half],
                           [-0.5, root3half]])

    for i, ids in enumerate(leaves):
        q = p[ids]
        mean = q.mean(axis=0)
        centered = q - mean
        axes = np.linalg.eigh(centered.T.dot(centered))[1]
        u = canonical(axes[:, 2])
        v = canonical(axes[:, 1])
        normal = np.cross(u, v)
        normal /= np.linalg.norm(normal)
        tangent = np.column_stack((u, v))
        uv = centered.dot(tangent)
        low = uv.min(axis=0)
        high = uv.max(axis=0)
        midpoint = 0.5 * (low + high)
        center = mean + tangent.dot(midpoint)
        uv = uv - midpoint
        step = max(float(np.median(spacing[ids])), 1e-5)
        radii = np.maximum(0.5 * (high - low), step)

        # Three paired support lines form a symmetric enclosing hexagon.
        support = np.max(np.abs((uv / radii).dot(directions.T)), axis=0)
        support += 0.45 * step * np.linalg.norm(directions / radii, axis=1)
        a, b, c = support
        vertex0 = np.array([a, (b - 0.5 * a) / root3half])
        vertex1 = np.array([b - c, (b + c) / (2.0 * root3half)])
        vertex2 = np.array([-a, (c - 0.5 * a) / root3half])
        top = np.array([vertex0, vertex2, -vertex1]) * radii
        normal_offsets = centered.dot(normal)
        thickness = max(0.55 * np.sqrt(np.mean(normal_offsets ** 2))
                        + 0.10 * step, 1e-5)
        V = tangent.dot(top.T) + thickness * normal[:, None]

        # Reciprocal geometric basis: conv(+/- columns of V) is an octahedron.
        r0 = np.cross(V[:, 1], V[:, 2])
        r1 = np.cross(V[:, 2], V[:, 0])
        r2 = np.cross(V[:, 0], V[:, 1])
        determinant = np.dot(V[:, 0], r0)
        A = np.vstack((r0, r1, r2)) / determinant

        start = 3 + 3 * i
        W0[start:start + 3] = A
        B0[start:start + 3] = -A.dot(center)
        linear = A.sum(axis=0)
        W1[i, :3] = linear
        W1[i, start:start + 3] = -2.0
        B1[i] = 1.0 + delta - linear.dot(center + shift)
        W2[0, i] = -1.0

    names = ('layers.0.weight', 'layers.0.bias',
             'layers.1.weight', 'layers.1.bias',
             'layers.2.weight', 'layers.2.bias')
    arrays = (W0, B0, W1, B1, W2, B2)
    return {name: array.astype(np.float32) for name, array in zip(names, arrays)}
