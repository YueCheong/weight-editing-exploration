import numpy as np
from scipy.spatial import cKDTree


def build(points):
    # Return order: layers.0.weight, layers.0.bias,
    # layers.1.weight, layers.1.bias, layers.2.weight, layers.2.bias.
    p = np.asarray(points, dtype=np.float64)
    count = len(p)
    tree = cKDTree(p)
    distances, neighbors = tree.query(p, k=24)
    radius = max(4.0 * float(np.median(distances[:, 8])), 1e-5)

    parent = list(range(count))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    # Finite geometric connected-component assembly.
    for i in range(count):
        for k in range(1, 13):
            if distances[i, k] <= radius:
                a, b = root(i), root(int(neighbors[i, k]))
                if a != b:
                    if a > b:
                        a, b = b, a
                    parent[b] = a
    buckets = {}
    for i in range(count):
        buckets.setdefault(root(i), []).append(i)
    groups = [np.asarray(v, dtype=np.int64) for v in buckets.values()]
    groups.sort(key=lambda ids: tuple(p[ids].mean(axis=0)))
    if len(groups) > 7:
        blocks = np.array_split(np.arange(len(groups)), 7)
        groups = [np.concatenate([groups[int(j)] for j in block])
                  for block in blocks]

    # Batched local PCA estimates geometric tangent-plane normals.
    neighborhoods = p[neighbors].copy()
    neighborhoods -= neighborhoods.mean(axis=1, keepdims=True)
    cov = np.einsum('nki,nkj->nij', neighborhoods, neighborhoods)
    local_normals = np.linalg.eigh(cov)[1][:, :, 0]

    def frame(x):
        center = x.mean(axis=0)
        q = x - center
        axes = np.linalg.eigh(q.T.dot(q))[1]
        return center, axes

    W0 = np.zeros((64, 3), dtype=np.float64)
    B0 = np.zeros(64, dtype=np.float64)
    W1 = np.zeros((64, 64), dtype=np.float64)
    B1 = np.zeros(64, dtype=np.float64)
    W2 = np.zeros((1, 64), dtype=np.float64)
    B2 = np.array([0.5], dtype=np.float64)
    W0[:3] = np.eye(3)
    B0[:3] = 0.75
    cursor = 3

    def feature(weight, bias):
        nonlocal cursor
        index = cursor
        W0[index] = weight
        B0[index] = bias
        cursor += 1
        return index

    components = len(groups)
    fold_budget = 64 - 3 - 8 * components
    folds_each, extra = divmod(fold_budget, components)

    for component, ids in enumerate(groups):
        x = p[ids]
        center, axes = frame(x)
        normal = axes[:, 0].copy()
        if normal[np.argmax(np.abs(normal))] < 0:
            normal = -normal
        tangent = axes[:, 1:]

        # A covariance eigensolve estimates normal-variation direction.
        normals = local_normals[ids].copy()
        normals[normals.dot(normal) < 0] *= -1.0
        projected = normals.dot(tangent)
        projected -= projected.mean(axis=0)
        direction = np.linalg.eigh(projected.T.dot(projected))[1][:, 1]
        spine = tangent.dot(direction)
        if spine[np.argmax(np.abs(spine))] < 0:
            spine = -spine

        spacing = max(float(np.median(distances[ids, 6])), 1e-5)
        delta = max(0.2 * spacing, 2e-4)
        margin = max(0.5 * spacing, 5e-4)
        folds = folds_each + int(component < extra)
        pieces = min(folds + 1, max(1, len(ids) // 8))
        order = np.argsort((x - center).dot(spine), kind='mergesort')
        partitions = np.array_split(order, pieces)

        # Independent geometric planes; no scalar-field targets are used.
        plane_weights = []
        plane_biases = []
        for part in partitions:
            pc, pa = frame(x[part])
            v = pa[:, 0].copy()
            alignment = float(v.dot(normal))
            if alignment < 0:
                v = -v
                alignment = -alignment
            a = normal + (v - alignment * normal) / max(alignment, 0.25)
            plane_weights.append(a)
            plane_biases.append(-float(a.dot(pc)))

        gw = np.zeros(64, dtype=np.float64)
        a0 = plane_weights[0]
        gw[:3] = a0 / delta
        gb = (plane_biases[0] - 0.75 * a0.sum()) / delta
        for j in range(1, pieces):
            da = plane_weights[j] - plane_weights[j - 1]
            db = plane_biases[j] - plane_biases[j - 1]
            sign = 1.0 if da.dot(spine) >= 0 else -1.0
            index = feature(sign * da, sign * db)
            gw[index] = sign / delta

        # t = 1 minus capped violations of four footprint halfspaces.
        tw = np.zeros(64, dtype=np.float64)
        for axis in tangent.T:
            coordinate = (x - center).dot(axis)
            low, high = float(coordinate.min()), float(coordinate.max())
            for sign, limit in ((1.0, high), (-1.0, -low)):
                outward = sign * axis
                bound = float(outward.dot(center)) + limit
                weight = outward / margin
                bias = -bound / margin
                i0 = feature(weight, bias)
                i1 = feature(weight, bias - 1.0)
                tw[i0] = -1.0
                tw[i1] = 1.0

        row = 4 * component
        for j, (sign, offset) in enumerate(((1.0, 0.5),
                                           (1.0, -0.5),
                                           (-1.0, 0.5),
                                           (-1.0, -0.5))):
            W1[row + j] = gw + sign * tw
            B1[row + j] = gb + sign + offset
        W2[0, row:row + 4] = (-1.0, 1.0, 1.0, -1.0)

    return tuple(a.astype(np.float32) for a in (W0, B0, W1, B1, W2, B2))
