import numpy as np
from scipy.spatial import cKDTree


def build(points):
    p = np.asarray(points, dtype=np.float64)
    if p.shape != (2048, 3) or not np.isfinite(p).all():
        raise ValueError('Expected finite points with shape (2048, 3)')
    p = p[np.lexsort((p[:, 2], p[:, 1], p[:, 0]))]
    lo, hi = p.min(axis=0), p.max(axis=0)
    scale = max(float(np.linalg.norm(hi - lo)), 1e-12)

    # Geometric neighborhoods and unoriented tangent-plane projectors.
    distances, neighbors = cKDTree(p).query(p, k=17)
    spacing = max(float(np.median(distances[:, 1])), 1e-5 * scale)
    u = p[neighbors[:, 1:]]
    u = u - u.mean(axis=1, keepdims=True)
    cov = np.einsum('nki,nkj->nij', u, u) / 16.0
    normals = np.linalg.eigh(cov)[1][:, :, 0]
    nx, ny, nz = normals.T
    rt2 = np.sqrt(2.0)
    projectors = np.column_stack((nx*nx, ny*ny, nz*nz,
                                  rt2*nx*ny, rt2*nx*nz, rt2*ny*nz))
    length = max(2.0 * float(np.median(distances[:, -1])), spacing)
    features = np.concatenate((p, length * projectors), axis=1)

    # Exactly five median-partition levels; no partition refinement.
    groups = [np.arange(len(p))]
    for depth in range(5):
        children = []
        for ids in groups:
            a = features[ids]
            a = a - a.mean(axis=0)
            direction = np.linalg.eigh(a.T.dot(a))[1][:, -1]
            if direction[np.argmax(np.abs(direction))] < 0.0:
                direction = -direction
            order = np.argsort(a.dot(direction), kind='mergesort')
            ordered = ids[order]
            middle = len(ordered) // 2
            children.extend((ordered[:middle], ordered[middle:]))
        groups = children

    # Twenty-nine shared coordinate planes define polyhedral gauges.
    counts = np.full(3, 9, dtype=np.int64)
    counts[np.argsort(-(hi - lo), kind='mergesort')[:2]] += 1
    axes = np.concatenate([np.full(int(counts[j]), j, dtype=np.int64)
                           for j in range(3)])
    knots = np.concatenate([np.linspace(lo[j] - spacing, hi[j] + spacing,
                                        int(counts[j])) for j in range(3)])
    increments = np.concatenate([
        np.full(int(counts[j]),
                2.0 * (hi[j] - lo[j] + 2.0 * spacing) / (counts[j] - 1))
        for j in range(3)])

    w0 = np.zeros((64, 3), dtype=np.float64)
    b0 = np.zeros(64, dtype=np.float64)
    w1 = np.zeros((64, 64), dtype=np.float64)
    b1 = np.zeros(64, dtype=np.float64)
    w2 = np.zeros((1, 64), dtype=np.float64)
    delta = 0.125
    b2 = np.array([delta], dtype=np.float64)
    w0[:3] = np.eye(3)
    b0[:3] = 0.6
    w0[np.arange(3, 32), axes] = 1.0
    b0[3:32] = -knots

    for i, ids in enumerate(groups):
        samples = p[ids]
        center = samples.mean(axis=0)
        x = samples - center
        normal = np.linalg.eigh(x.T.dot(x))[1][:, 0]
        if normal[np.argmax(np.abs(normal))] < 0.0:
            normal = -normal
        plane_bias = -float(normal.dot(center))
        tangent = x - np.outer(x.dot(normal), normal)
        projected = center + tangent
        variance = np.mean(tangent * tangent, axis=0)
        metric = 1.0 / np.maximum(variance,
                                  variance.sum() / 16.0 + spacing * spacing)
        raw = increments * metric[axes]
        active = center[axes] > knots

        # Enclosing extent of projected points in the polyhedral gauge.
        displacement = projected[:, axes] - knots
        outward = np.where(active, -displacement, displacement)
        geometric_distances = np.maximum(outward, 0.0).dot(raw)
        extent = max(float(geometric_distances.max()), 1.0)
        coefficients = raw / extent
        gradient = np.bincount(axes, weights=coefficients * active,
                               minlength=3)
        constant = float(coefficients[active].dot(knots[active]))
        thickness = max(0.25 * float(np.median(distances[ids, 1])),
                        1e-5 * scale)

        # Analytic expansion of D(x) + |normal.x + plane_bias| / thickness.
        w0[32 + i] = normal
        b0[32 + i] = plane_bias
        linear = gradient + normal / thickness
        base = -constant + plane_bias / thickness - 0.6 * linear.sum()
        rows = slice(2 * i, 2 * i + 2)
        w1[rows, :3] = linear
        w1[rows, 3:32] = -coefficients
        w1[rows, 32 + i] = -2.0 / thickness
        b1[2 * i] = base + 1.0 + delta
        b1[2 * i + 1] = base + 1.0 - delta
        w2[0, 2 * i] = -1.0
        w2[0, 2 * i + 1] = 1.0

    return {
        'layers.0.weight': w0.astype(np.float32),
        'layers.0.bias': b0.astype(np.float32),
        'layers.1.weight': w1.astype(np.float32),
        'layers.1.bias': b1.astype(np.float32),
        'layers.2.weight': w2.astype(np.float32),
        'layers.2.bias': b2.astype(np.float32)
    }

# cx-trace-2aad2c56ca7e36a1