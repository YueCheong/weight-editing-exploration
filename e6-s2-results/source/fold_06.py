import numpy as np
from scipy.spatial import cKDTree


def build(points):
    p = np.asarray(points, dtype=np.float64)
    tree = cKDTree(p)
    nearest = tree.query(p, k=2)[0][:, 1]
    spacing = max(float(np.median(nearest)), 1e-5)
    lower = p.min(axis=0) - 0.5 * spacing
    upper = p.max(axis=0) + 0.5 * spacing
    edges = lower[:, None] + (upper-lower)[:, None] * np.linspace(0.0, 1.0, 5)[None, :]
    bins = np.clip(np.floor(4.0 * (p-lower) / (upper-lower)).astype(np.int64), 0, 3)
    walls = [(a, float(edges[a, k])) for a in range(3) for k in range(5)]

    # Finite breadth-first partition; no plane estimates are made here.
    pending = [np.arange(len(p), dtype=np.int64)]
    terminal = []
    while pending and len(pending) + len(terminal) < 46:
        ids = pending.pop(0)
        bmin = bins[ids].min(axis=0)
        bmax = bins[ids].max(axis=0)
        extent = (bmax-bmin) * (upper-lower)
        if not np.any(bmax > bmin):
            terminal.append(ids)
            continue
        a = int(np.argmax(extent))
        cut = int((bmin[a] + bmax[a] + 1) // 2)
        left = bins[ids, a] < cut
        pending.append(ids[left])
        pending.append(ids[~left])

    groups = []
    for ids in terminal + pending:
        bmin = bins[ids].min(axis=0)
        bmax = bins[ids].max(axis=0) + 1
        lo = [5*a + int(bmin[a]) for a in range(3)]
        hi = [5*a + int(bmax[a]) for a in range(3)]
        groups.append((ids, lo, hi))

    # Each extra geometric split needs one new wall and one extra plane.
    extra = (64 - 3 - len(walls) - len(groups)) // 2
    for _ in range(extra):
        j = int(np.argmax([len(g[0]) for g in groups]))
        ids, lo, hi = groups[j]
        if len(ids) < 2:
            break
        a = int(np.argmax(np.ptp(p[ids], axis=0)))
        order = ids[np.argsort(p[ids, a], kind='mergesort')]
        mid = len(order) // 2
        cut = 0.5 * float(p[order[mid-1], a] + p[order[mid], a])
        wi = len(walls)
        walls.append((a, cut))
        left_hi = hi.copy()
        right_lo = lo.copy()
        left_hi[a] = wi
        right_lo[a] = wi
        groups[j] = (order[:mid], lo.copy(), left_hi)
        groups.append((order[mid:], right_lo, hi.copy()))

    w0 = np.zeros((64, 3), dtype=np.float64)
    b0 = np.zeros(64, dtype=np.float64)
    w1 = np.zeros((64, 64), dtype=np.float64)
    b1 = np.zeros(64, dtype=np.float64)
    w2 = np.zeros((1, 64), dtype=np.float64)
    b2 = np.ones(1, dtype=np.float64)

    # ReLU(x_a+1)=x_a+1 throughout the specified query cube.
    w0[:3] = np.eye(3)
    b0[:3] = 1.0
    for k, (a, value) in enumerate(walls):
        w0[3+k, a] = 1.0
        b0[3+k] = -value

    delta = 0.1 * spacing
    gamma = 0.6
    plane_start = 3 + len(walls)
    for j, (ids, lo, hi) in enumerate(groups):
        c = p[ids].mean(axis=0)
        centered = p[ids] - c
        if len(ids) < 12:
            near = tree.query(c, k=24)[1]
            q = p[near]
            q = q - q.mean(axis=0)
        else:
            q = centered
        # Geometric covariance eigensolve: smallest axis is a plane normal.
        _, axes = np.linalg.eigh(q.T.dot(q) / len(q))
        normal = axes[:, 0]
        if normal[int(np.argmax(np.abs(normal)))] < 0.0:
            normal = -normal
        scatter = float(np.sqrt(np.mean(centered.dot(normal)**2)))
        local_spacing = max(spacing, float(np.median(nearest[ids])))
        thickness = 0.35 * local_spacing + 0.5 * scatter
        offset = float(normal.dot(c))

        pi = plane_start + j
        w0[pi] = normal
        b0[pi] = -offset
        w1[j, pi] = -2.0
        linear = normal.copy()
        constant = thickness + delta - offset
        for a in range(3):
            w1[j, 3+lo[a]] -= gamma
            w1[j, 3+hi[a]] -= gamma
            linear[a] += gamma
            constant -= gamma * walls[lo[a]][1]
        w1[j, :3] = linear
        b1[j] = constant - linear.sum()
        w1[j] /= delta
        b1[j] /= delta
        w2[0, j] = -1.0

    return {
        'layers.0.weight': w0.astype(np.float32),
        'layers.0.bias': b0.astype(np.float32),
        'layers.1.weight': w1.astype(np.float32),
        'layers.1.bias': b1.astype(np.float32),
        'layers.2.weight': w2.astype(np.float32),
        'layers.2.bias': b2.astype(np.float32)
    }
