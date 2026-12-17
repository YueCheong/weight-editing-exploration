import numpy as np
from scipy.spatial import cKDTree


def build(points):
    p = np.asarray(points, dtype=np.float64)
    spacing = cKDTree(p).query(p, k=2)[0][:, 1]
    patches = []

    def partition(ids, count):
        x = p[ids]
        center = x.mean(axis=0)
        d = x - center
        _, axes = np.linalg.eigh(d.T.dot(d))
        for j in range(3):
            v = axes[:, j]
            if v[np.argmax(np.abs(v))] < 0.0:
                axes[:, j] = -v
        if count == 1:
            patches.append((ids, center, axes))
            return
        left = count // 2
        cut = len(ids) * left // count
        order = np.argsort(d.dot(axes[:, 2]), kind='mergesort')
        partition(ids[order[:cut]], left)
        partition(ids[order[cut:]], count - left)

    partition(np.arange(len(p)), 20)
    w0 = np.zeros((64, 3), dtype=np.float64)
    b0 = np.zeros(64, dtype=np.float64)
    w1 = np.zeros((64, 64), dtype=np.float64)
    b1 = np.zeros(64, dtype=np.float64)
    w2 = np.zeros((1, 64), dtype=np.float64)
    b2 = np.array([0.04], dtype=np.float64)
    w0[:3] = np.eye(3)
    b0[:3] = 1.0

    for j, (ids, mean, axes) in enumerate(patches):
        u, v, normal = axes[:, 2], axes[:, 1], axes[:, 0]
        d = p[ids] - mean
        pu, pv, pn = d.dot(u), d.dot(v), d.dot(normal)
        ulo, uhi = pu.min(), pu.max()
        vlo, vhi = pv.min(), pv.max()
        s = max(float(np.median(spacing[ids])), 1.0e-4)
        a = max(0.5 * (uhi - ulo) + 0.5 * s, 1.0e-4)
        b = max(0.5 * (vhi - vlo) + 0.5 * s, 1.0e-4)
        h = max(5.0e-4, 0.6 * s,
                1.25 * float(np.sqrt(np.mean(pn * pn))))
        center = mean + 0.5 * (ulo + uhi) * u
        center = center + 0.5 * (vlo + vhi) * v
        forms = np.stack((0.5 * (u / a + v / b),
                          0.5 * (u / a - v / b), normal / h))
        offsets = -forms.dot(center)
        start = 3 + 3 * j
        w0[start:start + 3] = forms
        b0[start:start + 3] = offsets
        linear = forms.sum(axis=0)
        w1[j, :3] = linear
        w1[j, start:start + 3] = -2.0
        b1[j] = 1.08 + offsets.sum() - linear.sum()
        w2[0, j] = -1.0

    return {
        'layers.0.weight': w0.astype(np.float32),
        'layers.0.bias': b0.astype(np.float32),
        'layers.1.weight': w1.astype(np.float32),
        'layers.1.bias': b1.astype(np.float32),
        'layers.2.weight': w2.astype(np.float32),
        'layers.2.bias': b2.astype(np.float32)
    }
