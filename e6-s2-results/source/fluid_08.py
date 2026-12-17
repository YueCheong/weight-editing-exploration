import numpy as np
from scipy.spatial import cKDTree


def build(points):
    p = np.asarray(points, dtype=np.float64)
    if p.shape != (2048, 3) or not np.isfinite(p).all():
        raise ValueError('Expected finite points with shape (2048, 3)')

    nearest = cKDTree(p).query(p, k=2)[0][:, 1]
    spacing = max(float(np.median(nearest)), 1e-5)
    leaves = []
    splits = []

    def canonical(v):
        v = v.copy()
        if v[np.argmax(np.abs(v))] < 0:
            v = -v
        return v

    def partition(ids, count):
        q = p[ids]
        center = q.mean(axis=0)
        z = q - center
        _, axes = np.linalg.eigh(z.T.dot(z))
        if count == 1:
            leaves.append((ids, center, canonical(axes[:, 0])))
            return
        direction = canonical(axes[:, -1])
        projection = q.dot(direction)
        order = np.argsort(projection, kind='mergesort')
        left_count = count // 2
        k = len(ids) * left_count // count
        cut = 0.5 * (projection[order[k - 1]] + projection[order[k]])
        splits.append((direction, -cut))
        partition(ids[order[:k]], left_count)
        partition(ids[order[k:]], count - left_count)

    partition(np.arange(len(p)), 28)
    directions = np.asarray([v for v, b in splits])
    offsets = np.asarray([b for v, b in splits])

    w0 = np.zeros((64, 3), dtype=np.float64)
    b0 = np.zeros(64, dtype=np.float64)
    w1 = np.zeros((64, 64), dtype=np.float64)
    b1 = np.zeros(64, dtype=np.float64)
    w2 = np.zeros((1, 64), dtype=np.float64)
    b2 = np.array([0.5], dtype=np.float64)

    # These three activations equal x + shift throughout the query cube.
    shift = 0.625
    w0[:3] = np.eye(3)
    b0[:3] = shift

    lower = p.min(axis=0) - spacing
    upper = p.max(axis=0) + spacing
    w0[3:6] = np.eye(3)
    b0[3:6] = -upper
    w0[6:9] = -np.eye(3)
    b0[6:9] = lower
    w0[9:36] = directions
    b0[9:36] = offsets

    for i, (ids, center, normal) in enumerate(leaves):
        local_spacing = max(float(np.median(nearest[ids])), 0.5 * spacing)
        normal_scale = 0.5 * local_spacing
        collar_scale = 1.5 * local_spacing
        inv_collar = 1.0 / collar_scale
        plane_offset = -float(normal.dot(center))
        normal_index = 36 + i
        w0[normal_index] = normal
        b0[normal_index] = plane_offset

        # 1 - |normal.x + plane_offset| / normal_scale.
        w1[i, normal_index] = -2.0 / normal_scale
        affine = normal / normal_scale
        constant = 1.0 + plane_offset / normal_scale
        w1[i, 3:9] = -inv_collar

        # Intersect all available halfspaces containing this leaf's samples.
        signed = p[ids].dot(directions.T) + offsets
        for j in range(27):
            if signed[:, j].max() <= 1e-12:
                w1[i, 9 + j] -= inv_collar
            if signed[:, j].min() >= -1e-12:
                # ReLU(-a) = ReLU(a) - a.
                w1[i, 9 + j] -= inv_collar
                affine = affine + directions[j] * inv_collar
                constant += offsets[j] * inv_collar

        w1[i, :3] = affine
        b1[i] = constant - shift * affine.sum()
        w2[0, i] = -1.0

    return {
        'layers.0.weight': w0.astype(np.float32),
        'layers.0.bias': b0.astype(np.float32),
        'layers.1.weight': w1.astype(np.float32),
        'layers.1.bias': b1.astype(np.float32),
        'layers.2.weight': w2.astype(np.float32),
        'layers.2.bias': b2.astype(np.float32)
    }

# cx-trace-11024302cfb0a966
