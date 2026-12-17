import numpy as np
from scipy.spatial import cKDTree


def build(points):
    P = np.asarray(points, dtype=np.float64)
    if P.shape != (2048, 3):
        raise ValueError('Expected (2048,3) points')
    tree = cKDTree(P)
    distances = tree.query(P, k=2)[0][:, 1]
    positive = distances[distances > 1e-9]
    spacing = max(float(np.median(positive)) if positive.size else 1e-3, 2e-4)

    origin = P.mean(axis=0)
    X = P - origin
    axes = np.linalg.eigh(X.T.dot(X) / len(P))[1][:, ::-1].copy()
    for a in range(3):
        if axes[np.argmax(np.abs(axes[:, a])), a] < 0:
            axes[:, a] *= -1
    Y = X.dot(axes)
    edges = []
    columns = []
    for a, count in enumerate((6, 6, 4)):
        e = np.unique(np.quantile(Y[:, a], np.linspace(0.0, 1.0, count + 1)))
        if len(e) < 2:
            e = np.array([e[0] - spacing, e[0] + spacing])
        edges.append(e)
        columns.append(np.clip(np.searchsorted(e, Y[:, a], side='right') - 1,
                               0, len(e) - 2))
    bins = np.column_stack(columns).astype(np.int64)
    dimensions = [len(e) - 1 for e in edges]
    cell_id = (bins[:, 0] * dimensions[1] + bins[:, 1]) * dimensions[2] + bins[:, 2]

    W0 = np.zeros((64, 3), dtype=np.float32)
    b0 = np.zeros(64, dtype=np.float32)
    W1 = np.zeros((64, 64), dtype=np.float32)
    b1 = np.zeros(64, dtype=np.float32)
    W2 = np.zeros((1, 64), dtype=np.float32)
    b2 = np.array([1.0 / 16.0], dtype=np.float32)
    carrier = 0.625
    W0[:3] = np.eye(3, dtype=np.float32)
    b0[:3] = carrier
    boundary_features = []
    next_feature = 3
    for a, e in enumerate(edges):
        indices = np.arange(next_feature, next_feature + len(e))
        boundary_features.append(indices)
        W0[indices] = axes[:, a]
        b0[indices] = -origin.dot(axes[:, a]) - e
        next_feature += len(e)

    leaves = []
    budget = min(64 - next_feature, len(np.unique(cell_id)))

    def partition(indices, quota):
        cells = bins[indices]
        lo = cells.min(axis=0)
        hi = cells.max(axis=0) + 1
        if quota <= 1 or np.all(hi - lo <= 1):
            leaves.append(indices)
            return
        spans = np.ptp(Y[indices], axis=0)
        spans[hi - lo <= 1] = -1.0
        a = int(np.argmax(spans))
        cut = int((lo[a] + hi[a]) // 2)
        mask = cells[:, a] < cut
        left, right = indices[mask], indices[~mask]
        cap_left = len(np.unique(cell_id[left]))
        cap_right = len(np.unique(cell_id[right]))
        wanted = int(quota * len(left) / float(len(indices)) + 0.5)
        lower = max(1, quota - cap_right)
        upper = min(cap_left, quota - 1)
        left_quota = min(upper, max(lower, wanted))
        partition(left, left_quota)
        partition(right, quota - left_quota)

    partition(np.arange(len(P)), budget)

    for row, indices in enumerate(leaves):
        local = P[indices]
        center = local.mean(axis=0)
        Q = local - center
        if len(indices) < 6:
            neighbors = tree.query(center, k=16)[1]
            Z = P[neighbors]
            Z = Z - Z.mean(axis=0)
        else:
            Z = Q
        normal = np.linalg.eigh(Z.T.dot(Z) / len(Z))[1][:, 0]
        if normal[np.argmax(np.abs(normal))] < 0:
            normal = -normal
        sigma = float(np.sqrt(np.mean(Q.dot(normal) ** 2)))
        h = max(0.5 * spacing, 0.25 * sigma, 1e-4)
        gamma = h / spacing
        plane_feature = next_feature + row
        W0[plane_feature] = normal
        b0[plane_feature] = -normal.dot(center)

        # Compile h - |plane| - gamma * box violations.
        # Affine terms use the already rounded first-layer planes.
        affine = W0[plane_feature].astype(np.float64)
        constant = h + float(b0[plane_feature])
        W1[row, plane_feature] = -2.0
        lo = bins[indices].min(axis=0)
        hi = bins[indices].max(axis=0) + 1
        for a in range(3):
            lower_feature = boundary_features[a][lo[a]]
            upper_feature = boundary_features[a][hi[a]]
            W1[row, lower_feature] -= gamma
            W1[row, upper_feature] -= gamma
            affine += gamma * W0[lower_feature].astype(np.float64)
            constant += gamma * float(b0[lower_feature])
        W1[row, :3] = affine
        b1[row] = constant - carrier * affine.sum()
        W2[0, row] = -1.0 / h

    return {'layers.0.weight': W0, 'layers.0.bias': b0,
            'layers.1.weight': W1, 'layers.1.bias': b1,
            'layers.2.weight': W2, 'layers.2.bias': b2}
