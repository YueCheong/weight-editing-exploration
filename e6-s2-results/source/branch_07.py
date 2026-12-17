import numpy as np
from scipy.spatial import cKDTree


def build(points):
    p = np.asarray(points, dtype=np.float64)
    if p.shape != (2048, 3) or not np.isfinite(p).all():
        raise ValueError('Expected 2048 finite XYZ points')
    p = p[np.lexsort((p[:, 2], p[:, 1], p[:, 0]))]
    spacing = cKDTree(p).query(p, k=2)[0][:, 1]
    leaves = []

    def partition(ids, count):
        q = p[ids]
        center = q.mean(axis=0)
        z = q - center
        values, axes = np.linalg.eigh(z.T.dot(z) / len(ids))
        for j in range(3):
            if axes[np.argmax(np.abs(axes[:, j])), j] < 0.0:
                axes[:, j] *= -1.0
        if count == 1:
            leaves.append((ids, center, values, axes))
            return
        order = np.argsort(z.dot(axes[:, 2]), kind='mergesort')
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
    b2 = np.array([1.0 / 32.0], dtype=np.float64)

    # These three ReLUs transmit x + shift throughout the query cube.
    shift = 0.625
    w0[60:63] = np.eye(3)
    b0[60:63] = shift

    for i, (ids, center, values, axes) in enumerate(leaves):
        u, v, normal = axes[:, 2], axes[:, 1], axes[:, 0]
        tangent = (p[ids] - center).dot(np.column_stack((u, v)))
        low = tangent.min(axis=0)
        high = tangent.max(axis=0)
        midpoint = 0.5 * (low + high)
        center = center + midpoint[0] * u + midpoint[1] * v
        s = max(float(np.median(spacing[ids])), 1.0e-4)
        halfwidth = np.maximum(1.05 * 0.5 * (high - low) + s, 1.0e-4)
        a, b = halfwidth
        thickness = max(float(np.sqrt(max(values[0], 0.0))),
                        0.5 * s, 1.0e-4)

        # Sum of these three absolute affine forms equals
        # max(|u.(x-center)|/a, |v.(x-center)|/b)
        # + |normal.(x-center)|/thickness.
        directions = np.stack((0.5 * (u / a + v / b),
                               0.5 * (u / a - v / b),
                               normal / thickness))
        offsets = -directions.dot(center)
        k = 3 * i
        w0[k:k + 3] = directions
        b0[k:k + 3] = offsets

        # |z| = 2*ReLU(z) - z, with the affine terms carried above.
        affine = directions.sum(axis=0)
        w1[i, k:k + 3] = -2.0
        w1[i, 60:63] = affine
        b1[i] = 1.0 + offsets.sum() - shift * affine.sum()
        w2[0, i] = -1.0

    return {
        'layers.0.weight': w0.astype(np.float32),
        'layers.0.bias': b0.astype(np.float32),
        'layers.1.weight': w1.astype(np.float32),
        'layers.1.bias': b1.astype(np.float32),
        'layers.2.weight': w2.astype(np.float32),
        'layers.2.bias': b2.astype(np.float32)
    }
