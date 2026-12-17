import numpy as np
from scipy.spatial import cKDTree


def build(points):
    p = np.asarray(points, dtype=np.float64)

    def frame(q):
        c = q.mean(axis=0)
        r = q - c
        # Covariance eigenvectors estimate geometric principal axes only.
        _, v = np.linalg.eigh(r.T.dot(r))
        for j in range(3):
            if v[np.argmax(np.abs(v[:, j])), j] < 0.0:
                v[:, j] *= -1.0
        return c, r, v

    leaves = []

    def partition(ids, count):
        if count == 1:
            leaves.append(ids)
            return
        _, r, v = frame(p[ids])
        order = np.argsort(r.dot(v[:, 2]), kind='mergesort')
        ids = ids[order]
        left = count // 2
        cut = len(ids) * left // count
        partition(ids[:cut], left)
        partition(ids[cut:], count - left)

    partition(np.arange(len(p)), 20)
    distances = cKDTree(p).query(p, k=7)[0]
    spacing = distances[:, 6] / np.sqrt(6.0)

    w0 = np.zeros((64, 3), dtype=np.float64)
    b0 = np.zeros(64, dtype=np.float64)
    w1 = np.zeros((64, 64), dtype=np.float64)
    b1 = np.zeros(64, dtype=np.float64)
    w2 = np.zeros((1, 64), dtype=np.float64)
    b2 = np.array([0.05], dtype=np.float64)

    # These three ReLUs equal x+1 everywhere in the query cube.
    w0[:3] = np.eye(3)
    b0[:3] = 1.0

    for j, ids in enumerate(leaves):
        c, r, v = frame(p[ids])
        tangent = v[:, [2, 1]]
        uv = r.dot(tangent)
        lo = uv.min(axis=0)
        hi = uv.max(axis=0)
        s = max(float(np.median(spacing[ids])), 1.0e-6)
        half = 0.5 * (hi - lo) + 0.75 * s
        center = c + tangent.dot(0.5 * (lo + hi))
        thickness = 0.7 * s

        u = tangent[:, 0] / half[0]
        z = tangent[:, 1] / half[1]
        q = 0.95 * np.vstack((0.5 * (u + z),
                              0.5 * (u - z),
                              v[:, 0] / thickness))
        offset = -q.dot(center)
        start = 3 + 3 * j
        w0[start:start + 3] = q
        b0[start:start + 3] = offset

        # 1-sum(abs(q*x+offset)), using abs(a)=2*ReLU(a)-a.
        linear = q.sum(axis=0)
        w1[j, :3] = linear
        w1[j, start:start + 3] = -2.0
        b1[j] = 1.0 + offset.sum() - linear.sum()
        w2[0, j] = -1.0

    return {
        'layers.0.weight': w0.astype(np.float32),
        'layers.0.bias': b0.astype(np.float32),
        'layers.1.weight': w1.astype(np.float32),
        'layers.1.bias': b1.astype(np.float32),
        'layers.2.weight': w2.astype(np.float32),
        'layers.2.bias': b2.astype(np.float32)
    }
