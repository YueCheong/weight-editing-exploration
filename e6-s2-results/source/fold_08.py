import numpy as np


def build(points):
    P = np.asarray(points, dtype=np.float64)
    if P.shape != (2048, 3) or not np.isfinite(P).all():
        raise ValueError('Expected finite (2048, 3) points')

    def pca(Q):
        c = Q.mean(axis=0)
        Z = Q - c
        values, V = np.linalg.eigh(Z.T.dot(Z) / len(Q))
        for a in range(3):
            if V[np.argmax(np.abs(V[:, a])), a] < 0:
                V[:, a] *= -1.0
        return c, values, V

    # A geometric sampling length from pairwise point distances.
    squared = np.sum(P * P, axis=1)
    distances = squared[:, None] + squared[None, :] - 2.0 * P.dot(P.T)
    np.maximum(distances, 0.0, out=distances)
    np.fill_diagonal(distances, np.inf)
    spacing = max(float(np.median(np.sqrt(distances.min(axis=1)))), 1e-6)
    del distances

    W0 = np.zeros((64, 3), dtype=np.float64)
    B0 = np.zeros(64, dtype=np.float64)
    W1 = np.zeros((64, 64), dtype=np.float64)
    B1 = np.zeros(64, dtype=np.float64)
    W2 = np.zeros((1, 64), dtype=np.float64)
    B2 = np.array([0.5], dtype=np.float64)

    # These three ReLUs transmit affine coordinates throughout the query cube.
    shift = 0.625
    W0[:3] = np.eye(3)
    B0[:3] = shift
    used = 3

    def add_plane(v, b):
        nonlocal used
        index = used
        W0[index] = v
        B0[index] = b
        used += 1
        return index

    center, _, frame = pca(P)
    frame = frame[:, ::-1].copy()
    U = (P - center).dot(frame)
    lower = U.min(axis=0)
    extent = np.maximum(U.max(axis=0) - lower, 1e-9)
    counts = np.array([4, 4, 3], dtype=np.int64)
    bins = np.floor((U - lower) / extent * counts).astype(np.int64)
    bins = np.minimum(np.maximum(bins, 0), counts - 1)

    boundaries = []
    for a in range(3):
        v = frame[:, a]
        cuts = np.linspace(lower[a], lower[a] + extent[a], int(counts[a]) + 1)
        boundaries.append([add_plane(v, -float(v.dot(center)) - t) for t in cuts])

    # Merge two predetermined corner boxes: at most 47 initial cells.
    cells = []
    for i in range(4):
        for j in range(4):
            for k in range(3):
                if i == 1 and j == 0 and k == 0:
                    continue
                end = 2 if (i == 0 and j == 0 and k == 0) else i + 1
                mask = ((bins[:, 0] >= i) & (bins[:, 0] < end) &
                        (bins[:, 1] == j) & (bins[:, 2] == k))
                indices = np.flatnonzero(mask)
                if not len(indices):
                    continue
                low_index = (i, j, k)
                high_index = (end, j + 1, k + 1)
                faces = []
                for a in range(3):
                    faces.append((boundaries[a][low_index[a]], -1))
                    faces.append((boundaries[a][high_index[a]], 1))
                cells.append((indices, faces))

    # Fix all subdivision quotas from counts before constructing any patch.
    splits = (64 - used - len(cells)) // 2
    mass = sum(len(indices) - 1 for indices, _ in cells)
    leaves = []

    def partition(indices, faces, quota):
        if quota == 1:
            leaves.append((indices, faces))
            return
        Q = P[indices]
        c, _, V = pca(Q)
        v = V[:, 2]
        projection = (Q - c).dot(v)
        order = np.argsort(projection, kind='mergesort')
        left_quota = quota // 2
        cut_index = len(indices) * left_quota // quota
        cut = 0.5 * (projection[order[cut_index - 1]] + projection[order[cut_index]])
        feature = add_plane(v, -float(v.dot(c)) - cut)
        partition(indices[order[:cut_index]], faces + [(feature, 1)], left_quota)
        partition(indices[order[cut_index:]], faces + [(feature, -1)], quota - left_quota)

    cumulative = 0
    previous = 0
    for indices, faces in cells:
        cumulative += len(indices) - 1
        allocated = splits * cumulative // mass if mass else 0
        quota = 1 + allocated - previous
        previous = allocated
        partition(indices, faces, quota)

    gate_width = 0.5 * spacing
    for row, (indices, faces) in enumerate(leaves):
        Q = P[indices]
        c, _, V = pca(Q)
        if len(Q) < 6:
            distance = np.sum((P - c) ** 2, axis=1)
            neighborhood = np.argsort(distance, kind='mergesort')[:16]
            _, _, V = pca(P[neighborhood])
        normal = V[:, 0]
        offset = -float(normal.dot(c))
        sigma = float(np.sqrt(np.mean(((Q - c).dot(normal)) ** 2)))
        diameter = float(np.linalg.norm(np.ptp(Q, axis=0)))
        thickness = max(0.5 * spacing, min(1.5 * sigma, 0.1 * diameter))
        feature = add_plane(normal, offset)

        # 1 - |normal.x + offset|/thickness - halfspace violations/gate_width.
        affine = normal / thickness
        constant = 1.0 + offset / thickness
        W1[row, feature] = -2.0 / thickness
        for boundary, side in faces:
            W1[row, boundary] -= 1.0 / gate_width
            if side < 0:
                affine = affine + W0[boundary] / gate_width
                constant += B0[boundary] / gate_width
        W1[row, :3] = affine
        B1[row] = constant - shift * float(affine.sum())
        W2[0, row] = -1.0

    return {
        'layers.0.weight': W0.astype(np.float32),
        'layers.0.bias': B0.astype(np.float32),
        'layers.1.weight': W1.astype(np.float32),
        'layers.1.bias': B1.astype(np.float32),
        'layers.2.weight': W2.astype(np.float32),
        'layers.2.bias': B2.astype(np.float32)
    }
