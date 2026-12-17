import numpy as np
from scipy.spatial import cKDTree, Delaunay


def build(points):
    p = np.asarray(points, dtype=np.float64)
    if p.shape != (2048, 3) or not np.all(np.isfinite(p)):
        raise ValueError('Expected finite points with shape (2048, 3)')
    p = p[np.lexsort((p[:, 2], p[:, 1], p[:, 0]))].copy()
    n = len(p)
    lo = p.min(axis=0)
    hi = p.max(axis=0)
    tree = cKDTree(p)
    distances, neighbors = tree.query(p, k=25)
    tri = Delaunay(p)

    # Closed-form local plane normals; these are geometric quantities.
    local = p[neighbors[:, :16]]
    local = local - local.mean(axis=1, keepdims=True)
    covariance = np.einsum('nki,nkj->nij', local, local)
    _, eigenvectors = np.linalg.eigh(covariance)
    normals = eigenvectors[:, :, 0].copy()
    patch_area = np.maximum(distances[:, 12], 1e-12) ** 2

    # Orient normals through a geometric spanning forest. Edge lengths
    # penalize connections across sheets and disagreement between planes.
    ii = np.repeat(np.arange(n), 24)
    jj = neighbors[:, 1:25].reshape(-1)
    keep = ii < jj
    ii, jj = ii[keep], jj[keep]
    edges = p[jj] - p[ii]
    lengths = np.sqrt(np.sum(edges * edges, axis=1))
    keep = lengths > 1e-14
    ii, jj = ii[keep], jj[keep]
    edges, lengths = edges[keep], lengths[keep]
    directions = edges / lengths[:, None]
    alignment = np.abs(np.sum(normals[ii] * normals[jj], axis=1))
    transverse = (np.sum(normals[ii] * directions, axis=1) ** 2
                  + np.sum(normals[jj] * directions, axis=1) ** 2)
    edge_lengths = lengths * (1.0 + 3.0 * transverse
                              + 2.0 * (1.0 - np.minimum(alignment, 1.0)))
    parent = list(range(n))
    sizes = [1] * n
    adjacency = [[] for _ in range(n)]

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for e in np.argsort(edge_lengths, kind='mergesort'):
        i, j = int(ii[e]), int(jj[e])
        a, b = root(i), root(j)
        if a == b:
            continue
        if sizes[a] < sizes[b]:
            a, b = b, a
        parent[b] = a
        sizes[a] += sizes[b]
        adjacency[i].append(j)
        adjacency[j].append(i)

    # Convex-hull faces provide unambiguous outward orientation anchors.
    faces = tri.convex_hull
    face_vectors = np.cross(p[faces[:, 1]] - p[faces[:, 0]],
                            p[faces[:, 2]] - p[faces[:, 0]])
    face_centers = p[faces].mean(axis=1)
    inward = np.sum(face_vectors * (face_centers - p.mean(axis=0)), axis=1) < 0
    face_vectors[inward] *= -1.0
    anchors = np.zeros_like(p)
    for j in range(3):
        np.add.at(anchors, faces[:, j], face_vectors)

    visited = np.zeros(n, dtype=bool)
    for start in range(n):
        if visited[start]:
            continue
        visited[start] = True
        stack = [start]
        component = []
        while stack:
            i = stack.pop()
            component.append(i)
            for j in adjacency[i]:
                if visited[j]:
                    continue
                if np.dot(normals[i], normals[j]) < 0:
                    normals[j] *= -1.0
                visited[j] = True
                stack.append(j)
        ids = np.asarray(component, dtype=np.int64)
        vote = float(np.sum(normals[ids] * anchors[ids]))
        if abs(vote) < 1e-14:
            center = np.average(p[ids], axis=0, weights=patch_area[ids])
            vote = float(np.sum(patch_area[ids]
                                * np.sum(normals[ids] * (p[ids] - center), axis=1)))
        if vote < 0:
            normals[ids] *= -1.0

    # Delaunay circumspheres, using an explicit 3D geometric formula.
    tetrahedra = tri.simplices
    origin = p[tetrahedra[:, 0]]
    u = p[tetrahedra[:, 1]] - origin
    v = p[tetrahedra[:, 2]] - origin
    w = p[tetrahedra[:, 3]] - origin
    vxw = np.cross(v, w)
    wxu = np.cross(w, u)
    uxv = np.cross(u, v)
    determinant = np.sum(u * vxw, axis=1)
    u2 = np.sum(u * u, axis=1)
    v2 = np.sum(v * v, axis=1)
    w2 = np.sum(w * w, axis=1)
    volume_scale = np.sqrt(u2 * v2 * w2)
    keep = np.abs(determinant) > 1e-10 * np.maximum(volume_scale, 1e-30)
    tetrahedra = tetrahedra[keep]
    numerator = (u2[:, None] * vxw + v2[:, None] * wxu
                 + w2[:, None] * uxv)[keep]
    offset = numerator / (2.0 * determinant[keep, None])
    centers = origin[keep] + offset
    radius_squared = np.sum(offset * offset, axis=1)
    margins = np.minimum(centers - lo, hi - centers).min(axis=1)
    spacing = float(np.median(distances[:, 1]))
    keep = (np.all(np.isfinite(centers), axis=1)
            & np.isfinite(radius_squared)
            & (radius_squared > 1e-16)
            & (margins > 0.0)
            & (np.sqrt(radius_squared) <= margins + 2.0 * spacing))
    tetrahedra = tetrahedra[keep]
    centers = centers[keep]
    radius_squared = radius_squared[keep]
    if len(centers):
        inward_cosines = np.einsum('tvi,tvi->tv',
                                   centers[:, None, :] - p[tetrahedra],
                                   normals[tetrahedra])
        inward_cosines /= np.sqrt(radius_squared)[:, None]
        keep = ((inward_cosines.max(axis=1) < 0.25)
                & (inward_cosines.mean(axis=1) < -0.35))
        tetrahedra = tetrahedra[keep]
        centers = centers[keep]
        radius_squared = radius_squared[keep]

    # The inward pole is the farthest admissible incident Voronoi vertex.
    # This is a geometric definition, independent of network predictions.
    pole = np.full(n, -1, dtype=np.int64)
    for t in np.argsort(radius_squared, kind='mergesort'):
        pole[tetrahedra[t]] = int(t)
    raw_centers = p - 0.5 * distances[:, 12, None] * normals
    has_pole = pole >= 0
    raw_centers[has_pole] = centers[pole[has_pole]]
    keep = np.all((raw_centers > lo) & (raw_centers < hi), axis=1)
    raw_centers = raw_centers[keep]
    raw_mass = patch_area[keep]
    if not len(raw_centers):
        raw_centers = ((lo + hi) * 0.5)[None, :]
        raw_mass = np.ones(1, dtype=np.float64)
    medial, inverse = np.unique(raw_centers, axis=0, return_inverse=True)
    mass = np.bincount(inverse, weights=raw_mass, minlength=len(medial))
    medial_radius = tree.query(medial, k=1)[0]
    medial_radius = np.minimum(medial_radius,
                               np.minimum(medial - lo, hi - medial).min(axis=1))

    # A fixed recursive spatial partition assembles at most 64 components.
    # There is no network evaluation, loss, or parameter fitting.
    leaves = []

    def partition(ids, count):
        if count == 1:
            leaves.append(ids)
            return
        axis = int(np.argmax(np.ptp(medial[ids], axis=0)))
        ordered = ids[np.argsort(medial[ids, axis], kind='mergesort')]
        left_count = count // 2
        right_count = count - left_count
        cumulative = np.cumsum(mass[ordered])
        cut = int(np.searchsorted(cumulative, 0.5 * cumulative[-1])) + 1
        cut = max(left_count, min(cut, len(ordered) - right_count))
        partition(ordered[:cut], left_count)
        partition(ordered[cut:], right_count)

    partition(np.arange(len(medial)), min(64, len(medial)))
    balls = []
    for ids in leaves:
        center = np.average(medial[ids], axis=0, weights=mass[ids])
        displacement = medial[ids] - center
        contained = np.any(np.sum(displacement * displacement, axis=1)
                           < medial_radius[ids] ** 2)
        if not contained:
            center = medial[ids[0]].copy()
        radius = float(tree.query(center, k=1)[0])
        radius = min(radius, float(np.min(center - lo)),
                     float(np.min(hi - center)))
        balls.append((center, max(radius, 0.0)))

    # Explicit compilation of squared-distance polyhedra.
    # Twenty knots per coordinate implement a quadratic interpolant,
    # extended by endpoint tangents. A fixed minimax offset reduces its
    # interpolation error; it is not estimated from targets.
    padding = 0.05 * float(np.max(hi - lo))
    lower = lo - padding
    upper = hi + padding
    step = (upper - lower) / 19.0
    square_offset = float(np.sum(step * step) / 8.0)
    w0 = np.zeros((64, 3), dtype=np.float64)
    b0 = np.zeros(64, dtype=np.float64)
    hinge_coefficients = np.zeros(60, dtype=np.float64)
    for axis in range(3):
        for j in range(20):
            index = 20 * axis + j
            w0[index, axis] = 1.0
            b0[index] = -(lower[axis] + j * step[axis])
            hinge_coefficients[index] = step[axis] * (1.0 if j in (0, 19) else 2.0)
    w0[60:63] = np.eye(3)
    b0[60:63] = 0.6

    w1 = np.zeros((64, 64), dtype=np.float64)
    b1 = np.full(64, -1.0, dtype=np.float64)
    epsilon = 1e-6
    for i, (center, radius) in enumerate(balls):
        linear = 2.0 * (center - lower)
        w1[i, :60] = -hinge_coefficients
        w1[i, 60:63] = linear
        b1[i] = (radius * radius + np.dot(lower, lower)
                 - np.dot(center, center) + square_offset
                 - 0.6 * np.sum(linear) + epsilon)
    w2 = np.ones((1, 64), dtype=np.float64)
    b2 = np.array([-epsilon], dtype=np.float64)
    return {
        'layers.0.weight': w0.astype(np.float32),
        'layers.0.bias': b0.astype(np.float32),
        'layers.1.weight': w1.astype(np.float32),
        'layers.1.bias': b1.astype(np.float32),
        'layers.2.weight': w2.astype(np.float32),
        'layers.2.bias': b2.astype(np.float32),
    }
