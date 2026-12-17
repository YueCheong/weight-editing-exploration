import numpy as np
from scipy.spatial import cKDTree


def build(points):
    p = np.asarray(points, dtype=np.float64)
    tree = cKDTree(p)
    distances, _ = tree.query(p, k=2)
    nearest = distances[:, 1]
    spacing = max(float(np.median(nearest)), 1e-5)
    lo, hi = p.min(axis=0), p.max(axis=0)
    span = hi - lo
    divisions = np.full(3, 4, dtype=np.int64)
    divisions[int(np.argmin(span))] = 3
    labels = np.floor((p-lo) / np.maximum(span, 1e-10) * divisions).astype(np.int64)
    labels = np.minimum(np.maximum(labels, 0), divisions-1)

    # Each plane is an axis index and a world-coordinate offset.
    planes, offsets = [], []
    for d in range(3):
        offsets.append(len(planes))
        for value in np.linspace(lo[d], hi[d], int(divisions[d])+1):
            planes.append((d, float(value)))
    cells, keys = [], []
    for key in np.ndindex(tuple(divisions)):
        ids = np.flatnonzero(np.all(labels == np.asarray(key), axis=1))
        if len(ids):
            lower = np.array([offsets[d]+key[d] for d in range(3)], dtype=np.int64)
            cells.append([ids, lower, lower+1])
            keys.append(key)
    if len(cells) == 48:
        d = int(np.argmax(span))
        neighbor = [0, 0, 0]
        neighbor[d] = 1
        j = keys.index(tuple(neighbor))
        cells[0][0] = np.concatenate((cells[0][0], cells[j][0]))
        cells[0][2][d] = cells[j][2][d]
        del cells[j]

    # Spatial partition only; neural arrays do not yet exist.
    # A split adds one shared boundary hinge and one patch hinge.
    while 3 + len(planes) + len(cells) + 2 <= 64:
        sizes = np.array([len(cell[0]) for cell in cells])
        j = int(np.argmax(sizes))
        if sizes[j] < 16:
            break
        ids, lower, upper = cells[j]
        extent = np.ptp(p[ids], axis=0)
        d = int(np.argmax(extent))
        if extent[d] <= 1e-10:
            break
        order = ids[np.argsort(p[ids, d], kind='mergesort')]
        mid = len(order)//2
        a, b = p[order[mid-1], d], p[order[mid], d]
        cut = float(0.5*(a+b))
        if a < b:
            left, right = order[:mid], order[mid:]
        else:
            cut = float(0.5*(p[order[0], d]+p[order[-1], d]))
            mask = p[ids, d] <= cut
            left, right = ids[mask], ids[~mask]
        g = len(planes)
        planes.append((d, cut))
        new_upper, new_lower = upper.copy(), lower.copy()
        new_upper[d], new_lower[d] = g, g
        cells[j] = [left, lower.copy(), new_upper]
        cells.append([right, new_lower, upper.copy()])

    W0 = np.zeros((64, 3), dtype=np.float64)
    b0 = np.zeros(64, dtype=np.float64)
    W1 = np.zeros((64, 64), dtype=np.float64)
    b1 = np.zeros(64, dtype=np.float64)
    W2 = np.zeros((1, 64), dtype=np.float64)
    b2 = np.array([0.5], dtype=np.float64)
    W0[:3] = np.eye(3)
    b0[:3] = 1.0
    for g, (d, cut) in enumerate(planes):
        W0[3+g, d] = 1.0
        b0[3+g] = -cut

    for j, (ids, lower, upper) in enumerate(cells):
        q = p[ids]
        center = q.mean(axis=0)
        support = q
        if len(ids) < 6:
            _, neighbors = tree.query(center, k=16)
            support = p[np.asarray(neighbors)]
        y = support-support.mean(axis=0)
        _, axes = np.linalg.eigh(y.T.dot(y)/len(support))
        normal = axes[:, 0]
        if normal[int(np.argmax(np.abs(normal)))] < 0:
            normal = -normal
        s = max(float(np.median(nearest[ids])), 0.5*spacing)
        deviation = (q-center).dot(normal)
        t = float(np.sqrt(np.mean(deviation*deviation)+(0.35*s)**2))
        h = 2.0*t
        width = max(s, 0.5*t)
        offset = float(normal.dot(center))
        k = 3+len(planes)+j
        W0[k] = normal
        b0[k] = -offset
        W1[j, k] = -2.0/h
        linear = normal/h
        constant = 1.0-offset/h
        for d in range(3):
            gl, gu = int(lower[d]), int(upper[d])
            W1[j, 3+gl] -= 1.0/width
            W1[j, 3+gu] -= 1.0/width
            linear[d] += 1.0/width
            constant -= planes[gl][1]/width
        W1[j, :3] = linear
        b1[j] = constant-linear.sum()
        W2[0, j] = -1.0

    return {
        'layers.0.weight': W0.astype(np.float32),
        'layers.0.bias': b0.astype(np.float32),
        'layers.1.weight': W1.astype(np.float32),
        'layers.1.bias': b1.astype(np.float32),
        'layers.2.weight': W2.astype(np.float32),
        'layers.2.bias': b2.astype(np.float32)
    }
