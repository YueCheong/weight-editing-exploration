import numpy as np
from scipy.spatial import cKDTree


def build(points):
    p = np.asarray(points, dtype=np.float64)
    if p.shape != (2048, 3) or not np.isfinite(p).all():
        raise ValueError('Expected finite (2048,3) points')

    # Geometric sampling scale only; no scalar-field targets are generated.
    distances = cKDTree(p).query(p, k=2)[0][:, 1]
    s = max(float(np.median(distances)), 1.0e-5)
    delta = 0.35 * s
    lo = p.min(axis=0) - 0.5 * s
    hi = p.max(axis=0) + 0.5 * s

    W0 = np.zeros((64, 3), dtype=np.float64)
    b0 = np.zeros(64, dtype=np.float64)
    W1 = np.zeros((64, 64), dtype=np.float64)
    b1 = np.zeros(64, dtype=np.float64)
    W2 = np.zeros((1, 64), dtype=np.float64)
    b2 = np.array([0.5], dtype=np.float64)

    # These carriers equal x+shift throughout the specified query cube.
    shift = 0.625
    W0[:3] = np.eye(3)
    b0[:3] = shift
    for a in range(3):
        r = 3 + 2 * a
        W0[r, a] = 1.0
        b0[r] = -hi[a]
        W0[r + 1, a] = -1.0
        b0[r + 1] = lo[a]

    def canonical(v):
        v = v.copy()
        if v[int(np.argmax(np.abs(v)))] < 0.0:
            v = -v
        return v

    leaves = []
    cursor = 9

    def partition(ids, count, path):
        nonlocal cursor
        x = p[ids]
        center = x.mean(axis=0)
        q = x - center
        # Covariance eigensolve: principal directions and normal spread.
        values, axes = np.linalg.eigh(q.T.dot(q) / len(ids))
        if count == 1:
            normal = canonical(axes[:, 0])
            spread = np.sqrt(max(float(values[0]), 0.0))
            thickness = max(0.35 * s, 0.5 * spread)
            leaves.append((center, normal, thickness, path))
            return
        direction = canonical(axes[:, -1])
        projection = x.dot(direction)
        order = np.argsort(projection, kind='mergesort')
        left_count = count // 2
        m = len(ids) * left_count // count
        cut = 0.5 * (projection[order[m - 1]] + projection[order[m]])
        row = cursor
        cursor += 1
        W0[row] = direction
        b0[row] = -cut
        partition(ids[order[:m]], left_count, path + ((row, False),))
        partition(ids[order[m:]], count - left_count, path + ((row, True),))

    partition(np.arange(len(p)), 28, ())
    assert cursor + len(leaves) == 64
    inv_gate = 1.0 / delta

    for j, (center, normal, thickness, path) in enumerate(leaves):
        row = cursor + j
        W0[row] = normal
        b0[row] = -normal.dot(center)
        inv_normal = 1.0 / (2.0 * thickness)

        # Preactivation is exactly 1-D_j inside the query cube.
        linear = normal * inv_normal
        offset = 1.0 + b0[row] * inv_normal
        W1[j, row] = -2.0 * inv_normal
        W1[j, 3:9] = -inv_gate
        for split_row, right in path:
            W1[j, split_row] -= inv_gate
            if right:
                # Negative-side hinge from ReLU(-a)=ReLU(a)-a.
                linear += W0[split_row] * inv_gate
                offset += b0[split_row] * inv_gate
        W1[j, :3] = linear
        b1[j] = offset - shift * linear.sum()
        W2[0, j] = -1.0

    arrays = {
        'layers.0.weight': W0,
        'layers.0.bias': b0,
        'layers.1.weight': W1,
        'layers.1.bias': b1,
        'layers.2.weight': W2,
        'layers.2.bias': b2
    }
    return {name: value.astype(np.float32) for name, value in arrays.items()}
