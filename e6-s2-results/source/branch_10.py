import numpy as np


def build(points):
    p = np.asarray(points, dtype=np.float64)
    if p.shape != (2048, 3) or not np.isfinite(p).all():
        raise ValueError('Expected finite points with shape (2048, 3)')

    count = 20
    eta = 1.0 / 16.0
    offset = 0.625
    floor = max(1e-8, 1e-6 * float(np.linalg.norm(np.ptp(p, axis=0))))

    def frame(q):
        c = q.mean(axis=0)
        z = q - c
        _, axes = np.linalg.eigh(z.T.dot(z) / float(len(q)))
        axes = axes[:, ::-1].copy()
        for j in range(3):
            k = int(np.argmax(np.abs(axes[:, j])))
            if axes[k, j] < 0.0:
                axes[:, j] *= -1.0
        return c, axes

    leaves = []

    def partition(ids, budget):
        if budget == 1:
            leaves.append(ids)
            return
        q = p[ids]
        c, axes = frame(q)
        order = np.argsort((q - c).dot(axes[:, 0]), kind='mergesort')
        left = budget // 2
        cut = len(ids) * left // budget
        partition(ids[order[:cut]], left)
        partition(ids[order[cut:]], budget - left)

    partition(np.arange(len(p)), count)

    w0 = np.zeros((64, 3), dtype=np.float32)
    b0 = np.zeros(64, dtype=np.float32)
    w1 = np.zeros((64, 64), dtype=np.float32)
    b1 = np.zeros(64, dtype=np.float32)
    w2 = np.zeros((1, 64), dtype=np.float32)
    b2 = np.array([eta], dtype=np.float32)
    w0[:3] = np.eye(3, dtype=np.float32)
    b0[:3] = offset

    for j, ids in enumerate(leaves):
        q = p[ids]
        mean, axes = frame(q)
        z = (q - mean).dot(axes)
        lo = z[:, :2].min(axis=0)
        hi = z[:, :2].max(axis=0)
        mid = 0.5 * (lo + hi)
        radii = np.maximum(0.5 * (hi - lo), floor)
        pitch = max(floor, float(np.sqrt(4.0 * radii[0] * radii[1] / len(q))))
        radii += 0.5 * pitch
        thickness = max(floor, 0.25 * pitch,
                        float(np.sqrt(np.mean(z[:, 2] ** 2))))
        center = mean + axes[:, :2].dot(mid)
        u = axes[:, 0] / radii[0]
        v = axes[:, 1] / radii[1]
        rows = np.stack((0.5 * (u + v), 0.5 * (u - v),
                         axes[:, 2] / thickness), axis=0)
        sl = slice(3 + 3 * j, 6 + 3 * j)
        w0[sl] = rows
        b0[sl] = -rows.dot(center)

        summed = w0[sl].astype(np.float64).sum(axis=0)
        constants = float(b0[sl].astype(np.float64).sum())
        w1[j, :3] = summed
        w1[j, sl] = -2.0
        b1[j] = 1.0 + eta + constants - offset * summed.sum()
        w2[0, j] = -1.0

    return {
        'layers.0.weight': w0,
        'layers.0.bias': b0,
        'layers.1.weight': w1,
        'layers.1.bias': b1,
        'layers.2.weight': w2,
        'layers.2.bias': b2,
    }
