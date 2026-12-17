import numpy as np
from scipy.spatial import cKDTree

def build(points):
    p = np.asarray(points, dtype=np.float64)
    n = p.shape[0]
    lo = p.min(axis=0)
    hi = p.max(axis=0)
    diag = float(np.linalg.norm(hi - lo))
    tiny = max(1e-6, 1e-5 * diag)
    tree = cKDTree(p)
    nd = tree.query(p, k=2)[0][:, 1]
    nn = float(np.median(nd[np.isfinite(nd)]))
    if not np.isfinite(nn) or nn <= 0.0:
        nn = tiny

    gc = p.mean(axis=0)
    gd = p - gc
    cov = (gd.T @ gd) / float(n)
    _, gv = np.linalg.eigh(cov)
    gu = gd @ gv
    gmin = gu.min(axis=0)
    gspan = np.ptp(gu, axis=0)
    q = np.clip((gu - gmin) / (gspan + tiny), 0.0, 1.0 - 1e-12)
    cell = np.floor(4.0 * q).astype(np.int64)
    key = cell[:, 0] + 4 * cell[:, 1] + 16 * cell[:, 2]
    order = np.argsort(key, kind='mergesort')
    groups = np.array_split(order, 10)

    W0 = np.zeros((64, 3), dtype=np.float64)
    b0 = np.zeros(64, dtype=np.float64)
    W1 = np.zeros((64, 64), dtype=np.float64)
    b1 = np.zeros(64, dtype=np.float64)
    W2 = np.zeros((1, 64), dtype=np.float64)
    b2 = np.array([0.05], dtype=np.float64)

    for j, ids in enumerate(groups):
        x = p[ids]
        c = x.mean(axis=0)
        d = x - c
        lc = (d.T @ d) / float(len(ids))
        ev, evec = np.linalg.eigh(lc)
        axes = np.column_stack((evec[:, 2], evec[:, 1], evec[:, 0]))
        uv = d @ axes
        ext = np.max(np.abs(uv), axis=0)
        scales = np.array((ext[0] + 2.0 * nn,
                           ext[1] + 2.0 * nn,
                           max(np.sqrt(max(float(ev[0]), 0.0)), nn)), dtype=np.float64)
        radii = np.sum(np.abs(uv) / scales[None, :], axis=1)
        radius = max(float(np.max(radii)), 1e-6)
        for k in range(3):
            w = axes[:, k] / scales[k]
            a = 6 * j + 2 * k
            W0[a] = w
            b0[a] = -float(w @ c)
            W0[a + 1] = -w
            b0[a + 1] = float(w @ c)
        W1[j, 6 * j:6 * j + 6] = -1.0
        b1[j] = radius
        W2[0, j] = -1.0 / radius

    return {
        'layers.0.weight': W0.astype(np.float32),
        'layers.0.bias': b0.astype(np.float32),
        'layers.1.weight': W1.astype(np.float32),
        'layers.1.bias': b1.astype(np.float32),
        'layers.2.weight': W2.astype(np.float32),
        'layers.2.bias': b2.astype(np.float32)
    }
