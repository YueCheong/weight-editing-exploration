import numpy as np
from scipy.spatial import cKDTree


def build(points):
    p = np.asarray(points, dtype=np.float64)
    spacing = cKDTree(p).query(p, k=2)[0][:, 1]
    patches = []

    def partition(ids, count):
        q = p[ids]
        center = q.mean(axis=0)
        y = q - center
        values, axes = np.linalg.eigh(np.dot(y.T, y) / len(ids))
        for j in range(3):
            pivot = np.argmax(np.abs(axes[:, j]))
            if axes[pivot, j] < 0.0:
                axes[:, j] *= -1.0
        if count == 1:
            patches.append((ids, center, values, axes))
            return
        order = np.argsort(np.dot(y, axes[:, 2]), kind='mergesort')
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
    eta = 0.05
    b2 = np.array([eta], dtype=np.float64)

    # These three activations equal x + shift throughout the query cube.
    shift = 0.625
    w0[:3] = np.eye(3)
    b0[:3] = shift

    for i, (ids, mean, values, axes) in enumerate(patches):
        u, v, normal = axes[:, 2], axes[:, 1], axes[:, 0]
        tangent = np.column_stack((u, v))
        projected = np.dot(p[ids] - mean, tangent)
        low = projected.min(axis=0)
        high = projected.max(axis=0)
        center = mean + np.dot(tangent, 0.5 * (low + high))
        step = max(float(np.median(spacing[ids])), 1.0e-4)
        a, b = 0.5 * (high - low) + step
        normal_sd = np.sqrt(max(float(values[0]), 0.0))
        h = max(1.0e-5, min(0.08 * min(a, b),
                           0.25 * step + 0.5 * normal_sd))

        # Sum of the three absolute affine forms is the patch gauge.
        rows = np.vstack((0.5 * (u / a + v / b),
                          0.5 * (u / a - v / b),
                          normal / h))
        start = 3 + 3 * i
        w0[start:start + 3] = rows
        b0[start:start + 3] = -np.dot(rows, center)
        row_sum = rows.sum(axis=0)
        w1[i, :3] = row_sum
        w1[i, start:start + 3] = -2.0
        b1[i] = 1.0 + eta - np.dot(row_sum, center + shift)
        w2[0, i] = -1.0

    return {
        'layers.0.weight': w0.astype(np.float32),
        'layers.0.bias': b0.astype(np.float32),
        'layers.1.weight': w1.astype(np.float32),
        'layers.1.bias': b1.astype(np.float32),
        'layers.2.weight': w2.astype(np.float32),
        'layers.2.bias': b2.astype(np.float32)
    }
