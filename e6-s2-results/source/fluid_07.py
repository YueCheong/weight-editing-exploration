import numpy as np
from scipy.spatial import cKDTree


def build(points):
    P = np.asarray(points, dtype=np.float64)
    if P.shape != (2048, 3) or not np.isfinite(P).all():
        raise ValueError('Expected finite points with shape (2048, 3)')

    def axes(Q):
        X = Q - Q.mean(axis=0)
        _, V = np.linalg.eigh(X.T.dot(X))
        for k in range(3):
            if V[np.argmax(np.abs(V[:, k])), k] < 0:
                V[:, k] *= -1
        return V

    distances = cKDTree(P).query(P, k=2)[0][:, 1]
    h = max(float(np.median(distances)), 1e-5)
    A = np.zeros((64, 3), dtype=np.float64)
    a = np.zeros(64, dtype=np.float64)
    A[:3] = np.eye(3)
    a[:3] = 1.0
    used = 3

    def add_plane(normal, offset):
        nonlocal used
        r = used
        A[r] = normal
        a[r] = offset
        used += 1
        return r

    # Six outward halfspaces of a geometric PCA bounding box.
    V = axes(P)
    for k in range(3):
        direction = V[:, k]
        projection = P.dot(direction)
        add_plane(direction, -float(projection.max()))
        add_plane(-direction, float(projection.min()))

    leaves = []

    def partition(ids, count, path):
        if count == 1:
            leaves.append((ids, path))
            return
        Q = P[ids]
        direction = axes(Q)[:, 2]
        projection = Q.dot(direction)
        order = np.argsort(projection, kind='mergesort')
        left_count = count // 2
        cut = len(ids) * left_count // count
        threshold = 0.5 * (projection[order[cut - 1]] +
                           projection[order[cut]])
        r = add_plane(direction, -float(threshold))
        partition(ids[order[:cut]], left_count, path + [(r, 1)])
        partition(ids[order[cut:]], count - left_count,
                  path + [(r, -1)])

    partition(np.arange(len(P)), 28, [])
    patches = []
    for ids, path in leaves:
        Q = P[ids]
        center = Q.mean(axis=0)
        normal = axes(Q)[:, 0]
        residual = (Q - center).dot(normal)
        thickness = max(float(np.sqrt(np.mean(residual * residual))),
                        0.25 * h)
        r = add_plane(normal, -float(normal.dot(center)))
        patches.append((ids, path, r, thickness))

    B = np.zeros((64, 64), dtype=np.float64)
    b = np.zeros(64, dtype=np.float64)

    def add_affine(j, normal, offset):
        # On the query cube, the first three activations equal x + 1.
        B[j, :3] += normal
        b[j] += offset - float(normal.sum())

    for j, (ids, path, normal_row, thickness) in enumerate(patches):
        Q = P[ids]
        faces = [(r, 1) for r in range(3, 9)] + path
        ancestors = set(r for r, _ in path)
        # Intersect additional existing geometric halfspaces whenever
        # they contain every point of this group with clearance h.
        for r in range(9, used):
            if r == normal_row or r in ancestors:
                continue
            projection = Q.dot(A[r]) + a[r]
            if float(projection.max()) <= -h:
                faces.append((r, 1))
            elif float(projection.min()) >= h:
                faces.append((r, -1))

        b[j] = 1.0
        # |s| = 2 ReLU(s) - s.
        B[j, normal_row] -= 2.0 / thickness
        add_affine(j, A[normal_row] / thickness,
                   a[normal_row] / thickness)
        for r, sign in faces:
            B[j, r] -= 1.0 / h
            if sign < 0:
                # ReLU(-s) = ReLU(s) - s.
                add_affine(j, A[r] / h, a[r] / h)

    C = np.zeros((1, 64), dtype=np.float32)
    C[0, :len(patches)] = -1.0
    c = np.array([0.05], dtype=np.float32)
    return {
        'layers.0.weight': A.astype(np.float32),
        'layers.0.bias': a.astype(np.float32),
        'layers.1.weight': B.astype(np.float32),
        'layers.1.bias': b.astype(np.float32),
        'layers.2.weight': C,
        'layers.2.bias': c
    }

# cx-trace-fa953926e3511d7c