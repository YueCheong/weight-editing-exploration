import numpy as np
from scipy.spatial import cKDTree


def build(points):
    p = np.asarray(points, dtype=np.float64)
    if p.shape != (2048, 3) or not np.isfinite(p).all():
        raise ValueError('Expected finite points with shape (2048, 3)')
    count = len(p)
    budget = 20
    tau = 0.0625
    rho = 1.0 - tau

    # Geometric neighborhood distances and connected components.
    distances, neighbors = cKDTree(p).query(p, k=13)
    spacing = np.maximum(distances[:, 6] / np.sqrt(6.0), 1e-6)
    link_radius = max(4.0 * float(np.median(distances[:, 6])), 1e-6)
    parent = np.arange(count)

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = int(parent[i])
        return i

    for i in range(count):
        for k in range(1, 13):
            if distances[i, k] <= link_radius:
                a, b = root(i), root(int(neighbors[i, k]))
                if a != b:
                    if a > b:
                        a, b = b, a
                    parent[b] = a
    grouped = {}
    for i in range(count):
        grouped.setdefault(root(i), []).append(i)
    groups = [np.asarray(g, dtype=np.int64) for g in grouped.values()]
    if len(groups) > budget:
        groups = [np.arange(count)]

    # Predetermined patch counts apportioned by sample count.
    sizes = np.asarray([len(g) for g in groups], dtype=np.int64)
    shares = (budget - len(groups)) * sizes.astype(np.float64) / count
    quotas = 1 + np.floor(shares).astype(np.int64)
    remaining = budget - int(quotas.sum())
    order = np.argsort(-(shares - np.floor(shares)), kind='mergesort')
    for j in order:
        if remaining == 0:
            break
        if quotas[j] < sizes[j]:
            quotas[j] += 1
            remaining -= 1

    def geometry(ids):
        x = p[ids]
        center = x.mean(axis=0)
        y = x - center
        eigenvalues, eigenvectors = np.linalg.eigh(y.T.dot(y) / len(ids))
        frame = eigenvectors[:, ::-1].T.copy()
        for row in frame:
            if row[int(np.argmax(np.abs(row)))] < 0.0:
                row *= -1.0
        return center, np.maximum(eigenvalues, 0.0), frame

    # Finite spatial partition; no field construction or scoring in this loop.
    patches = []

    def partition(ids, quota):
        if quota == 1:
            patches.append(ids)
            return
        center, _, frame = geometry(ids)
        projection = (p[ids] - center).dot(frame[0])
        ordered = ids[np.argsort(projection, kind='mergesort')]
        left = quota // 2
        cut = len(ids) * left // quota
        cut = max(left, min(cut, len(ids) - (quota - left)))
        partition(ordered[:cut], left)
        partition(ordered[cut:], quota - left)

    for ids, quota in zip(groups, quotas):
        partition(ids, int(quota))

    w0 = np.zeros((64, 3), dtype=np.float64)
    b0 = np.zeros(64, dtype=np.float64)
    w1 = np.zeros((64, 64), dtype=np.float64)
    b1 = np.zeros(64, dtype=np.float64)
    w2 = np.zeros((1, 64), dtype=np.float64)
    b2 = np.asarray([tau], dtype=np.float64)

    # These three ReLUs carry x + 0.6 throughout the query cube.
    w0[:3] = np.eye(3)
    b0[:3] = 0.6

    for j, ids in enumerate(patches):
        center, eigenvalues, frame = geometry(ids)
        uv = (p[ids] - center).dot(frame[:2].T)
        low, high = uv.min(axis=0), uv.max(axis=0)
        center = center + (0.5 * (low + high)).dot(frame[:2])
        step = float(np.median(spacing[ids]))
        radii = np.maximum(0.5 * (high - low) + step, 2.0 * step)
        height = max(step, float(np.sqrt(eigenvalues[0])))
        u = frame[0] / radii[0]
        v = frame[1] / radii[1]
        normal = frame[2] / height

        # |(u+v)/2| + |(u-v)/2| = max(|u|, |v|).
        a = rho * np.stack((0.5 * (u + v), 0.5 * (u - v), normal))
        offset = -a.dot(center)
        start = 3 + 3 * j
        w0[start:start + 3] = a
        b0[start:start + 3] = offset

        # 1 - sum |a_r x + offset_r|, using |z| = 2 ReLU(z) - z.
        total = a.sum(axis=0)
        w1[j, :3] = total
        w1[j, start:start + 3] = -2.0
        b1[j] = 1.0 + offset.sum() - 0.6 * total.sum()
        w2[0, j] = -1.0

    return {
        'layers.0.weight': w0.astype(np.float32),
        'layers.0.bias': b0.astype(np.float32),
        'layers.1.weight': w1.astype(np.float32),
        'layers.1.bias': b1.astype(np.float32),
        'layers.2.weight': w2.astype(np.float32),
        'layers.2.bias': b2.astype(np.float32)
    }
