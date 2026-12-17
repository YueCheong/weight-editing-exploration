import numpy as np


def build(points):
    p = np.asarray(points, dtype=np.float64)
    if p.shape != (2048, 3):
        raise ValueError('Expected points with shape (2048, 3)')

    def frame(q):
        c = q.mean(axis=0)
        d = q - c
        _, e = np.linalg.eigh(d.T.dot(d))
        e = e[:, [2, 1, 0]].copy()
        for j in range(3):
            k = int(np.argmax(np.abs(e[:, j])))
            if e[k, j] < 0.0:
                e[:, j] *= -1.0
        return c, e

    groups = [p]
    for depth in range(4):
        children = []
        for q in groups:
            c, e = frame(q)
            order = np.argsort((q - c).dot(e[:, 0]), kind='mergesort')
            m = len(q) // 2
            children.extend((q[order[:m]], q[order[m:]]))
        groups = children

    w0 = np.zeros((64, 3), dtype=np.float64)
    b0 = np.zeros(64, dtype=np.float64)
    w1 = np.zeros((64, 64), dtype=np.float64)
    b1 = np.zeros(64, dtype=np.float64)
    w2 = np.zeros((1, 64), dtype=np.float64)
    b2 = np.array([0.5], dtype=np.float64)
    signs = np.array([[1., 1., 1.], [1., -1., -1.],
                      [-1., 1., -1.], [-1., -1., 1.]])

    for i, q in enumerate(groups):
        c, e = frame(q)
        u = (q - c).dot(e)
        lo = u[:, :2].min(axis=0)
        hi = u[:, :2].max(axis=0)

        delta = q[:, None, :] - q[None, :, :]
        d2 = np.einsum('ijk,ijk->ij', delta, delta)
        np.fill_diagonal(d2, np.inf)
        sixth = np.sqrt(np.partition(d2, 5, axis=1)[:, 5])
        spacing = max(float(np.median(sixth)) / np.sqrt(6.0), 1e-5)

        c = c + e[:, :2].dot(0.5 * (lo + hi))
        radii = np.empty(3, dtype=np.float64)
        radii[:2] = np.maximum(0.5 * (hi - lo) + 0.25 * spacing, 1e-5)
        radii[2] = max(0.5 * spacing, 1e-5)

        # Four outward half-space inequalities of a flattened tetrahedron.
        a = -(signs / radii).dot(e.T)
        block = slice(4 * i, 4 * i + 4)
        w0[block] = a
        b0[block] = -1.0 - a.dot(c)

        # Compact bump: ReLU(1 - 25 * sum(face violations)).
        w1[i, block] = -25.0
        b1[i] = 1.0
        w2[0, i] = -1.0

    return {
        'layers.0.weight': w0.astype(np.float32),
        'layers.0.bias': b0.astype(np.float32),
        'layers.1.weight': w1.astype(np.float32),
        'layers.1.bias': b1.astype(np.float32),
        'layers.2.weight': w2.astype(np.float32),
        'layers.2.bias': b2.astype(np.float32)
    }
