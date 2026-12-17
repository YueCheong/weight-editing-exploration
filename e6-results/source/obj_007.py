import numpy as np
from scipy.spatial import cKDTree, Delaunay


def build(points):
    raw = np.asarray(points, dtype=np.float64)
    if raw.shape != (2048, 3) or not np.isfinite(raw).all():
        raise ValueError('Expected a finite (2048, 3) point array')
    # Sorting and removing exact duplicates do not change coordinates.
    p = np.unique(raw, axis=0)
    n = len(p)
    lo = p.min(axis=0)
    hi = p.max(axis=0)
    tree = cKDTree(p)
    distances, neighbors = tree.query(p, k=18)
    spacing2 = distances[:, 6] ** 2 / 6.0

    # Local geometric tangent planes; these are only 3x3 covariances.
    local = p[neighbors]
    local = local - local.mean(axis=1, keepdims=True)
    covariance = np.einsum('nki,nkj->nij', local, local) / 18.0
    _, eigenvectors = np.linalg.eigh(covariance)
    normals = eigenvectors[:, :, 0].copy()

    # A geometric spanning forest transports the signs of unoriented normals.
    pairs = sorted({
        (min(i, int(j)), max(i, int(j)))
        for i in range(n) for j in neighbors[i, 1:]
        if int(j) != i
    })
    pairs = np.asarray(pairs, dtype=np.int64)
    left, right = pairs[:, 0], pairs[:, 1]
    edge = p[right] - p[left]
    edge /= np.maximum(np.linalg.norm(edge, axis=1), 1e-15)[:, None]
    alignment = np.abs(np.einsum('ij,ij->i', normals[left], normals[right]))
    tangent_left = np.einsum('ij,ij->i', normals[left], edge)
    tangent_right = np.einsum('ij,ij->i', normals[right], edge)
    edge_cost = 1.0 - alignment + 0.5 * (tangent_left ** 2 + tangent_right ** 2)
    parent = np.arange(n, dtype=np.int64)
    sizes = np.ones(n, dtype=np.int64)
    adjacency = [[] for _ in range(n)]

    def find_root(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = int(parent[a])
        return a

    for e in np.argsort(edge_cost, kind='mergesort'):
        a, b = int(left[e]), int(right[e])
        ra, rb = find_root(a), find_root(b)
        if ra == rb:
            continue
        if sizes[ra] < sizes[rb]:
            ra, rb = rb, ra
        parent[rb] = ra
        sizes[ra] += sizes[rb]
        adjacency[a].append(b)
        adjacency[b].append(a)

    visited = np.zeros(n, dtype=bool)
    for root in range(n):
        if visited[root]:
            continue
        component = [root]
        visited[root] = True
        for a in component:
            for b in adjacency[a]:
                if visited[b]:
                    continue
                if np.dot(normals[a], normals[b]) < 0.0:
                    normals[b] *= -1.0
                visited[b] = True
                component.append(b)
        ids = np.asarray(component, dtype=np.int64)
        origin = p[ids].mean(axis=0)
        # Discrete divergence-theorem orientation, with local area estimates.
        orientation = np.sum(spacing2[ids] * np.einsum(
            'ij,ij->i', normals[ids], p[ids] - origin))
        if orientation < 0.0:
            normals[ids] *= -1.0

    # Circumcenters by explicit tetrahedral geometry, without a linear solve.
    tetrahedra = Delaunay(p).simplices
    a = p[tetrahedra[:, 1]] - p[tetrahedra[:, 0]]
    b = p[tetrahedra[:, 2]] - p[tetrahedra[:, 0]]
    c = p[tetrahedra[:, 3]] - p[tetrahedra[:, 0]]
    aa = np.einsum('ij,ij->i', a, a)
    bb = np.einsum('ij,ij->i', b, b)
    cc = np.einsum('ij,ij->i', c, c)
    bc = np.cross(b, c)
    ca = np.cross(c, a)
    ab = np.cross(a, b)
    denominator = 2.0 * np.einsum('ij,ij->i', a, bc)
    numerator = aa[:, None] * bc + bb[:, None] * ca + cc[:, None] * ab
    nondegenerate = np.abs(denominator) > 2e-10 * np.sqrt(aa * bb * cc)
    t = tetrahedra[nondegenerate]
    centers = p[t[:, 0]] + numerator[nondegenerate] / denominator[nondegenerate][:, None]
    radii2 = np.sum((centers - p[t[:, 0]]) ** 2, axis=1)
    bounded = (np.all((centers >= lo) & (centers <= hi), axis=1)
               & np.isfinite(radii2) & (radii2 > 1e-12))
    centers, radii2, t = centers[bounded], radii2[bounded], t[bounded]
    displacement = p[t] - centers[:, None, :]
    cosines = np.einsum('nki,nki->nk', displacement, normals[t])
    cosines /= np.sqrt(radii2)[:, None]
    interior = ((np.count_nonzero(cosines > 0.0, axis=1) >= 3)
                & (cosines.mean(axis=1) > 0.35))
    centers, radii2 = centers[interior], radii2[interior]
    if len(centers) == 0:
        # A point-derived geometric fallback if the interior test is inconclusive.
        offset = distances[:, 6]
        centers = p - offset[:, None] * normals
        radii2 = offset ** 2

    # Aggregate geometrically close Voronoi vertices before spatial subdivision.
    cell_width = max(2.0 * float(np.median(distances[:, 1])), 1e-5)
    cells = np.floor((centers - lo) / cell_width).astype(np.int64)
    unique_cells, inverse = np.unique(cells, axis=0, return_inverse=True)
    count = len(unique_cells)
    geometric_mass = np.maximum(radii2, 1e-15)
    total_mass = np.bincount(inverse, weights=geometric_mass, minlength=count)
    centers = np.column_stack([
        np.bincount(inverse, weights=geometric_mass * centers[:, axis],
                    minlength=count) / total_mass
        for axis in range(3)
    ])
    center_distances, _ = tree.query(centers, k=1)
    geometric_mass = np.maximum(center_distances ** 2, 1e-15)

    # Six fixed levels assemble at most 64 geometric components.
    groups = [np.arange(len(centers), dtype=np.int64)]
    for _ in range(6):
        next_groups = []
        for ids in groups:
            if len(ids) < 2:
                next_groups.append(ids)
                continue
            extent = np.ptp(centers[ids], axis=0)
            axis = int(np.argmax(extent))
            ordered = ids[np.argsort(centers[ids, axis], kind='mergesort')]
            middle = len(ordered) // 2
            next_groups.append(ordered[:middle])
            next_groups.append(ordered[middle:])
        groups = next_groups

    balls = []
    for ids in groups:
        mass = geometric_mass[ids]
        center = np.sum(centers[ids] * mass[:, None], axis=0) / mass.sum()
        ds, ns = tree.query(center, k=6)
        directions = p[ns] - center
        signs = np.einsum('ij,ij->i', directions, normals[ns])
        signs /= np.maximum(ds, 1e-15)
        if np.count_nonzero(signs > 0.0) < 4 or signs.mean() <= 0.15:
            continue
        # Correct the empty-point-ball radius for typical tangential sample spacing.
        radius2 = float(ds[0] ** 2 - spacing2[int(ns[0])])
        if radius2 > 0.0:
            balls.append((center, radius2))

    w0 = np.zeros((64, 3), dtype=np.float64)
    b0 = np.zeros(64, dtype=np.float64)
    w1 = np.zeros((64, 64), dtype=np.float64)
    b1 = np.zeros(64, dtype=np.float64)
    w2 = np.zeros((1, 64), dtype=np.float64)
    b2 = np.array([-1e-6], dtype=np.float64)

    # Exact hinge coefficients of a quadratic secant spline.
    # On [-0.6, 0.6], x_axis = ReLU(x_axis + 0.6) - 0.6.
    qcoeff = np.zeros(64, dtype=np.float64)
    qconstant = 3.0 * 0.6 ** 2
    carriers = []
    padding = max(float(np.median(distances[:, 1])), 1e-5)
    for axis in range(3):
        start = 21 * axis
        carriers.append(start)
        inner_lo = max(-0.599, float(lo[axis]) - padding)
        inner_hi = min(0.599, float(hi[axis]) + padding)
        inner = np.linspace(inner_lo, inner_hi, 20)
        knots = np.concatenate(([-0.6], inner, [0.6]))
        slopes = knots[:-1] + knots[1:]
        w0[start:start + 21, axis] = 1.0
        b0[start:start + 21] = -knots[:-1]
        qcoeff[start] = slopes[0]
        qcoeff[start + 1:start + 21] = np.diff(slopes)
        # The fixed minimax vertical shift on the uniformly spaced inner intervals.
        step = float(inner[1] - inner[0])
        qconstant -= step * step / 8.0

    carriers = np.asarray(carriers, dtype=np.int64)
    for row, (center, radius2) in enumerate(balls):
        w1[row] = -qcoeff
        w1[row, carriers] += 2.0 * center
        b1[row] = (radius2 - np.dot(center, center) - qconstant
                   - 1.2 * np.sum(center))
        w2[0, row] = 1.0

    return {
        'layers.0.weight': w0.astype(np.float32),
        'layers.0.bias': b0.astype(np.float32),
        'layers.1.weight': w1.astype(np.float32),
        'layers.1.bias': b1.astype(np.float32),
        'layers.2.weight': w2.astype(np.float32),
        'layers.2.bias': b2.astype(np.float32),
    }
