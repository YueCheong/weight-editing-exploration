import numpy as np
from scipy.spatial import cKDTree


def build(points):
    P = np.asarray(points, dtype=np.float64)
    if P.shape != (2048, 3) or not np.isfinite(P).all():
        raise ValueError('Expected finite points with shape (2048, 3)')
    origin = P.mean(axis=0)
    D = P - origin
    B = np.linalg.eigh(D.T.dot(D) / len(P))[1][:, ::-1].copy()
    for j in range(3):
        if B[np.argmax(np.abs(B[:, j])), j] < 0:
            B[:, j] *= -1
    Q = D.dot(B)
    tree = cKDTree(P)
    distances = tree.query(P, k=2)[0][:, 1]
    distances = distances[distances > 1e-12]
    spacing = max(float(np.median(distances)) if distances.size else 1e-3, 1e-5)
    thickness = 0.5 * spacing

    W0 = np.zeros((64, 3), dtype=np.float64)
    b0 = np.zeros(64, dtype=np.float64)
    W1 = np.zeros((64, 64), dtype=np.float64)
    b1 = np.zeros(64, dtype=np.float64)
    W2 = np.zeros((1, 64), dtype=np.float64)
    b2 = np.ones(1, dtype=np.float64)
    W0[:3] = np.eye(3)
    b0[:3] = 0.6
    used = 3

    def feature(a, b):
        nonlocal used
        index = used
        W0[index] = a
        b0[index] = b
        used += 1
        return index

    partitions = []
    for axis, count in enumerate((6, 5)):
        values = Q[:, axis]
        edges = np.quantile(values, np.linspace(0.0, 1.0, count + 1))
        if np.min(np.diff(edges)) <= 1e-9:
            edges = np.linspace(values.min() - spacing, values.max() + spacing, count + 1)
        edges[0] -= 0.5 * spacing
        edges[-1] += 0.5 * spacing
        labels = (values[:, None] >= edges[None, 1:-1]).sum(axis=1)
        a = B[:, axis]
        shift = float(origin.dot(a))
        gates = []
        for j in range(count):
            margin = min(0.2 * spacing, 0.2 * (edges[j + 1] - edges[j]))
            lower = feature(-a, shift + edges[j] + margin)
            upper = feature(a, -shift - edges[j + 1] + margin)
            gates.append((lower, upper, 2.0 / margin))
        partitions.append((labels, gates))

    active = 0
    for i in range(6):
        for j in range(5):
            mask = (partitions[0][0] == i) & (partitions[1][0] == j)
            A = P[mask]
            if len(A) == 0:
                continue
            center = A.mean(axis=0)
            reference = A if len(A) >= 6 else P[tree.query(center, k=12)[1]]
            C = reference - reference.mean(axis=0)
            normal = np.linalg.eigh(C.T.dot(C) / len(C))[1][:, 0]
            if normal.dot(B[:, 2]) < 0:
                normal = -normal
            v = normal / thickness
            offset = -float(v.dot(center))
            hinge = feature(v, offset)
            W1[active, :3] = v
            W1[active, hinge] = -2.0
            b1[active] = 2.0 + offset - 0.6 * float(v.sum())
            for axis, cell in ((0, i), (1, j)):
                lower, upper, scale = partitions[axis][1][cell]
                W1[active, lower] = -scale
                W1[active, upper] = -scale
            W2[0, active] = -1.0
            active += 1

    # Shared support halfplanes bound the plates in all three dimensions.
    count = 64 - used - 2
    directions = [B[:, 2], -B[:, 2]]
    for j in range(count):
        angle = 2.0 * np.pi * (j + 0.5) / count
        directions.append(np.cos(angle) * B[:, 0] + np.sin(angle) * B[:, 1])
    for a in directions:
        limit = float(np.max(P.dot(a))) + 0.25 * spacing
        index = feature(a, -limit)
        W1[:active, index] = -2.0 / spacing

    return {
        'layers.0.weight': W0.astype(np.float32),
        'layers.0.bias': b0.astype(np.float32),
        'layers.1.weight': W1.astype(np.float32),
        'layers.1.bias': b1.astype(np.float32),
        'layers.2.weight': W2.astype(np.float32),
        'layers.2.bias': b2.astype(np.float32)
    }

# cx-trace-6f026c7bac31838c
