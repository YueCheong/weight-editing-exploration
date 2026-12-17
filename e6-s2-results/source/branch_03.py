import numpy as np
from numpy.linalg import eigh
from scipy.spatial import cKDTree


def build(points):
    p = np.asarray(points, dtype=np.float64)
    if p.shape != (2048, 3) or not np.isfinite(p).all():
        raise ValueError('Expected finite (2048, 3) points')
    p = p[np.lexsort((p[:, 2], p[:, 1], p[:, 0]))]
    centered = p - p.mean(axis=0)
    _, basis = eigh(centered.T @ centered)
    basis = basis[:, ::-1].copy()
    for a in range(3):
        if basis[np.argmax(np.abs(basis[:, a])), a] < 0:
            basis[:, a] *= -1.0
    q = p @ basis
    tree = cKDTree(q)
    distances = tree.query(q, k=2)[0][:, 1]
    positive = distances[distances > 1e-12]
    scale = max(float(np.linalg.norm(np.ptp(p, axis=0))), 1e-6)
    spacing = float(np.median(positive)) if positive.size else 0.002 * scale
    thickness = max(0.65 * spacing, 1e-4 * scale)
    epsilon = 0.25 * thickness
    lower = q.min(axis=0) - 0.5 * thickness
    upper = q.max(axis=0) + 0.5 * thickness

    def faces(cell):
        return [(a, float(v)) for a in range(3)
                for v in (cell[1][a], cell[2][a])]

    # Partition geometry before constructing any neural parameters.
    cells = [(np.arange(len(q)), lower, upper, 0)]
    alive = {0}
    references = {key: 1 for key in faces(cells[0])}
    cursor = 0
    while cursor < len(cells):
        index = cursor
        cursor += 1
        ids, lo, hi, depth = cells[index]
        if len(ids) < 8 or depth >= 12:
            continue
        axis = int(np.argmax(hi - lo))
        cut = float(0.5 * (lo[axis] + hi[axis]))
        mask = q[ids, axis] <= cut
        children = []
        if mask.any():
            child_hi = hi.copy()
            child_hi[axis] = cut
            children.append((ids[mask], lo.copy(), child_hi, depth + 1))
        if (~mask).any():
            child_lo = lo.copy()
            child_lo[axis] = cut
            children.append((ids[~mask], child_lo, hi.copy(), depth + 1))
        updated = references.copy()
        for key in faces(cells[index]):
            updated[key] -= 1
            if updated[key] == 0:
                del updated[key]
        for child in children:
            for key in faces(child):
                updated[key] = updated.get(key, 0) + 1
        leaf_count = len(alive) - 1 + len(children)
        if 3 + len(updated) + leaf_count > 64:
            break
        references = updated
        alive.remove(index)
        for child in children:
            alive.add(len(cells))
            cells.append(child)

    keys = sorted(references)
    lookup = {key: 3 + i for i, key in enumerate(keys)}
    knots = [np.array([v for a, v in keys if a == axis])
             for axis in range(3)]
    shift = 0.6 * np.abs(basis).sum(axis=0) + 0.02
    w0 = np.zeros((64, 3), dtype=np.float64)
    b0 = np.zeros(64, dtype=np.float64)
    w1 = np.zeros((64, 64), dtype=np.float64)
    b1 = np.zeros(64, dtype=np.float64)
    w2 = np.zeros((1, 64), dtype=np.float64)
    b2 = np.array([epsilon], dtype=np.float64)
    w0[:3] = basis.T
    b0[:3] = shift
    for key, column in lookup.items():
        axis, value = key
        w0[column] = basis[:, axis]
        b0[column] = -value

    normal_start = 3 + len(keys)
    penalty = 2.0
    for row, index in enumerate(sorted(alive)):
        ids, original_lo, original_hi, _ = cells[index]
        samples = q[ids]
        center = samples.mean(axis=0)
        neighborhood = samples
        if len(ids) < 8:
            neighborhood = q[tree.query(center, k=16)[1]]
        offsets = neighborhood - neighborhood.mean(axis=0)
        _, vectors = eigh(offsets.T @ offsets)
        normal = vectors[:, 0].copy()
        if normal[np.argmax(np.abs(normal))] < 0:
            normal *= -1.0

        # Tighten cells using existing shared planes, without extra neurons.
        lo, hi = original_lo.copy(), original_hi.copy()
        sample_lo = samples.min(axis=0) - 0.5 * thickness
        sample_hi = samples.max(axis=0) + 0.5 * thickness
        for axis in range(3):
            values = knots[axis]
            left = np.searchsorted(values, sample_lo[axis], side='right') - 1
            right = np.searchsorted(values, sample_hi[axis], side='left')
            lo[axis] = max(lo[axis], values[max(0, left)])
            hi[axis] = min(hi[axis], values[min(len(values) - 1, right)])

        column = normal_start + row
        offset = float(normal @ center)
        w0[column] = basis @ normal
        b0[column] = -offset
        coefficients = normal + penalty
        w1[row, :3] = coefficients
        w1[row, column] = -2.0
        for axis in range(3):
            w1[row, lookup[(axis, float(lo[axis]))]] -= penalty
            w1[row, lookup[(axis, float(hi[axis]))]] -= penalty
        b1[row] = (thickness + epsilon - offset
                   - coefficients @ shift - penalty * lo.sum())
        w2[0, row] = -1.0

    return {
        'layers.0.weight': w0.astype(np.float32),
        'layers.0.bias': b0.astype(np.float32),
        'layers.1.weight': w1.astype(np.float32),
        'layers.1.bias': b1.astype(np.float32),
        'layers.2.weight': w2.astype(np.float32),
        'layers.2.bias': b2.astype(np.float32)
    }
