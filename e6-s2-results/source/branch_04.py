import numpy as np
from scipy.spatial import cKDTree


def build(points):
    p = np.asarray(points, dtype=np.float64)
    if p.shape != (2048, 3) or not np.isfinite(p).all():
        raise ValueError('Expected finite (2048,3) points')

    # Covariance eigenvectors estimate geometric axes, not neural coefficients.
    def axes(q):
        _, e = np.linalg.eigh(q.T.dot(q))
        for k in range(3):
            if e[np.argmax(np.abs(e[:, k])), k] < 0:
                e[:, k] *= -1
        return e

    groups = []
    def partition(ids, count):
        if count == 1:
            groups.append(ids)
            return
        q = p[ids] - p[ids].mean(axis=0)
        direction = axes(q)[:, 2]
        order = np.argsort(q.dot(direction), kind='mergesort')
        left = count // 2
        cut = len(ids) * left // count
        partition(ids[order[:cut]], left)
        partition(ids[order[cut:]], count - left)

    partition(np.arange(len(p)), 20)
    nearest = cKDTree(p).query(p, k=2)[0][:, 1]
    positive = nearest[nearest > 1e-12]
    base = float(np.median(positive)) if len(positive) else 0.001

    w0 = np.zeros((64, 3), dtype=np.float64)
    b0 = np.zeros(64, dtype=np.float64)
    w1 = np.zeros((64, 64), dtype=np.float64)
    b1 = np.zeros(64, dtype=np.float64)
    w2 = np.zeros((1, 64), dtype=np.float64)
    b2 = np.array([0.05], dtype=np.float64)

    # These channels equal x+1 throughout the specified query cube.
    w0[:3] = np.eye(3)
    b0[:3] = 1.0

    for j, ids in enumerate(groups):
        cloud = p[ids]
        mean = cloud.mean(axis=0)
        q = cloud - mean
        e = axes(q)
        u, v, normal = e[:, 2], e[:, 1], e[:, 0]
        uv = q.dot(np.column_stack((u, v)))
        low, high = uv.min(axis=0), uv.max(axis=0)
        middle = 0.5 * (low + high)
        center = mean + middle[0] * u + middle[1] * v
        spacing = max(float(np.median(nearest[ids])), 0.25 * base, 1e-5)
        half = np.maximum(0.5 * (high - low) + 0.5 * spacing, spacing)
        a, b = half
        h = max(0.001, 0.75 * spacing)

        # Three absolute affine forms sum to 0.95*D.
        forms = 0.95 * np.vstack((
            0.5 * (u / a + v / b),
            0.5 * (u / a - v / b),
            normal / h))
        offsets = -forms.dot(center)
        start = 3 + 3 * j
        w0[start:start + 3] = forms
        b0[start:start + 3] = offsets

        # 1-sum|q| = 1-2*sum ReLU(q)+sum q.
        linear = forms.sum(axis=0)
        w1[j, :3] = linear
        w1[j, start:start + 3] = -2.0
        b1[j] = 1.0 + offsets.sum() - linear.sum()
        w2[0, j] = -1.0

    return {
        'layers.0.weight': w0.astype(np.float32),
        'layers.0.bias': b0.astype(np.float32),
        'layers.1.weight': w1.astype(np.float32),
        'layers.1.bias': b1.astype(np.float32),
        'layers.2.weight': w2.astype(np.float32),
        'layers.2.bias': b2.astype(np.float32)
    }
