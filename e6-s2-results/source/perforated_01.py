import numpy as np
from scipy.spatial import cKDTree

def build(points):
    p = np.asarray(points, dtype=np.float64)
    mu = p.mean(axis=0)
    d = p - mu
    _, axes = np.linalg.eigh(d.T.dot(d))

    def canonical(a):
        return a if a[np.argmax(np.abs(a))] >= 0 else -a

    u = canonical(axes[:, 2])
    v = canonical(axes[:, 1])
    ref = canonical(axes[:, 0])
    uv = np.column_stack((d.dot(u), d.dot(v)))
    nu, nv = 7, 5
    ue = np.linspace(uv[:, 0].min(), uv[:, 0].max(), nu + 1)
    ve = np.linspace(uv[:, 1].min(), uv[:, 1].max(), nv + 1)
    iu = np.clip(np.searchsorted(ue, uv[:, 0], side='right') - 1, 0, nu - 1)
    iv = np.clip(np.searchsorted(ve, uv[:, 1], side='right') - 1, 0, nv - 1)
    tree = cKDTree(p)
    spacing = max(float(np.median(tree.query(p, k=7)[0][:, -1])), 1e-4)
    sn, sg = 2.0 / spacing, 1.0 / spacing
    shift = 0.625
    W0 = np.zeros((64, 3))
    B0 = np.zeros(64)
    W1 = np.zeros((64, 64))
    B1 = np.zeros(64)
    W2 = np.zeros((1, 64))
    used = 0

    def add(w, b):
        nonlocal used
        k = used
        W0[k] = w
        B0[k] = b
        used += 1
        return k

    for a in np.eye(3):
        add(a, shift)
    uh = [add(u, -u.dot(mu) - a) for a in ue[1:-1]]
    vh = [add(v, -v.dot(mu) - a) for a in ve[1:-1]]
    outer = [add(-u, u.dot(mu) + ue[0]),
             add(u, -u.dot(mu) - ue[-1])]
    crops = [[] for _ in range(nu)]
    for i in range(nu):
        ids = np.flatnonzero(iu == i)
        if len(ids) == 0:
            continue
        a = uv[ids]
        mid = 0.5 * (ue[i] + ue[i + 1])
        left = a[a[:, 0] <= mid]
        right = a[a[:, 0] > mid]
        for sign in (-1.0, 1.0):
            if len(left) and len(right):
                yl = sign * np.max(sign * left[:, 1])
                yr = sign * np.max(sign * right[:, 1])
                dx = right[:, 0].mean() - left[:, 0].mean()
                direction = sign * np.array([yl - yr, dx])
                length = np.linalg.norm(direction)
                if length > 1e-12:
                    direction /= length
                else:
                    direction = np.array([0.0, sign])
            else:
                direction = np.array([0.0, sign])
            w = direction[0] * u + direction[1] * v
            crops[i].append(add(w, -np.max(p[ids].dot(w))))

    patches = 0
    for i in range(nu):
        for j in range(nv):
            ids = np.flatnonzero((iu == i) & (iv == j))
            if len(ids) == 0:
                continue
            q = p[ids]
            c = q.mean(axis=0)
            if len(q) < 12:
                q = p[tree.query(c, k=12)[1]]
            z = q - q.mean(axis=0)
            eigenvalues, eigenvectors = np.linalg.eigh(z.T.dot(z))
            n = eigenvectors[:, 0] if eigenvalues[1] > 1e-14 else ref
            if n.dot(ref) < 0:
                n = -n
            h = add(n, -n.dot(c))
            row = patches
            W1[row, :3] = sn * n
            W1[row, h] = -2.0 * sn
            B1[row] = 1.0 - sn * (n.dot(c) + shift * n.sum())
            for h in outer + crops[i]:
                W1[row, h] -= sg
            for cell, edges, hinges, axis, count in (
                    (i, ue, uh, u, nu), (j, ve, vh, v, nv)):
                if cell > 0:
                    W1[row, hinges[cell - 1]] -= sg
                    W1[row, :3] += sg * axis
                    B1[row] -= sg * (axis.dot(mu) + edges[cell] + shift * axis.sum())
                if cell < count - 1:
                    W1[row, hinges[cell]] -= sg
            W2[0, row] = -1.0
            patches += 1

    if used + 2 <= 64:
        depth = p.dot(ref)
        lo = add(-ref, depth.min())
        hi = add(ref, -depth.max())
        W1[:patches, lo] -= sg
        W1[:patches, hi] -= sg

    names = ('layers.0.weight', 'layers.0.bias',
             'layers.1.weight', 'layers.1.bias',
             'layers.2.weight', 'layers.2.bias')
    values = (W0, B0, W1, B1, W2, np.array([0.5]))
    return {name: value.astype(np.float32) for name, value in zip(names, values)}