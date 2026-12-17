import numpy as np
from scipy.spatial import cKDTree, ConvexHull, Delaunay


def build(points):
    P = np.asarray(points, dtype=np.float64)
    if P.shape != (2048, 3) or not np.isfinite(P).all():
        raise ValueError('Expected a finite (2048, 3) point array.')
    n = len(P)
    lo, hi = P.min(axis=0), P.max(axis=0)
    span = hi - lo
    if np.any(span <= 0):
        raise ValueError('The surface must span three dimensions.')

    W0 = np.zeros((64, 3), dtype=np.float64)
    b0 = np.zeros(64, dtype=np.float64)
    W1 = np.zeros((64, 64), dtype=np.float64)
    b1 = np.zeros(64, dtype=np.float64)
    W2 = np.zeros((1, 64), dtype=np.float64)
    b2 = np.array([-1.0e-6], dtype=np.float64)

    def result():
        return {
            'layers.0.weight': W0.astype(np.float32),
            'layers.0.bias': b0.astype(np.float32),
            'layers.1.weight': W1.astype(np.float32),
            'layers.1.bias': b1.astype(np.float32),
            'layers.2.weight': W2.astype(np.float32),
            'layers.2.bias': b2.astype(np.float32),
        }

    # Analytical hinge representation of coordinate-square interpolants.
    # Coordinates themselves are unchanged. ReLU(x_a + 0.6) passes each
    # coordinate affinely throughout the specified query domain.
    intervals = np.full(3, 21, dtype=np.int64)
    intervals[int(np.argmax(span))] += 1
    grid_lo = lo - 0.05 * span
    grid_hi = hi + 0.05 * span
    step = (grid_hi - grid_lo) / intervals
    layout = []
    cursor = 0
    for a in range(3):
        linear_slot = cursor
        W0[cursor, a] = 1.0
        b0[cursor] = 0.6
        cursor += 1
        count = int(intervals[a]) - 1
        slots = np.arange(cursor, cursor + count)
        knots = grid_lo[a] + step[a] * np.arange(1, count + 1)
        W0[slots, a] = 1.0
        b0[slots] = -knots
        cursor += count
        layout.append((linear_slot, slots))
    assert cursor == 64

    # Local tangent planes: only 3-by-3 geometric covariance eigensystems.
    tree = cKDTree(P)
    distances, neighbors = tree.query(P, k=20)
    bandwidth = np.maximum(0.6 * distances[:, -1], 1.0e-12)
    local_weights = np.exp(-0.5 * (distances / bandwidth[:, None]) ** 2)
    local_points = P[neighbors]
    totals = local_weights.sum(axis=1)
    local_centers = (local_weights[:, :, None] * local_points).sum(axis=1)
    local_centers /= totals[:, None]
    offsets = local_points - local_centers[:, None, :]
    covariance = np.einsum('ni,nij,nik->njk', local_weights, offsets, offsets)
    covariance /= totals[:, None, None]
    _, eigenvectors = np.linalg.eigh(covariance)
    normals = eigenvectors[:, :, 0].copy()

    # Convex-hull support normals provide outward orientation anchors.
    hull = ConvexHull(P)
    planes = hull.equations
    triangles = P[hull.simplices]
    twice_area = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                        triangles[:, 2] - triangles[:, 0]), axis=1)
    hull_vectors = np.zeros_like(P)
    for corner in range(3):
        np.add.at(hull_vectors, hull.simplices[:, corner],
                  twice_area[:, None] * planes[:, :3])
    hull_lengths = np.linalg.norm(hull_vectors, axis=1)
    anchor_dot = np.einsum('ij,ij->i', normals, hull_vectors)
    anchored = (hull_lengths > 0) & (np.abs(anchor_dot) > 0.25 * hull_lengths)
    anchors = np.zeros(n, dtype=np.int8)
    anchors[anchored] = np.where(anchor_dot[anchored] >= 0, 1, -1)

    # A geometric spanning forest propagates tangent-plane orientation.
    # Edge quantities describe plane agreement and tangential proximity;
    # no neural features, predictions, targets, or losses are evaluated.
    pairs = set()
    for i in range(n):
        for value in neighbors[i, 1:]:
            j = int(value)
            if i != j:
                pairs.add((min(i, j), max(i, j)))
    sampling_spacing = max(float(np.median(distances[:, 1])), 1.0e-12)
    edges = []
    for i, j in sorted(pairs):
        displacement = P[j] - P[i]
        length = float(np.linalg.norm(displacement))
        if length <= 1.0e-14:
            continue
        agreement = float(np.dot(normals[i], normals[j]))
        transverse = (abs(float(np.dot(normals[i], displacement))) +
                      abs(float(np.dot(normals[j], displacement)))) / length
        edge_length = (1.0 - abs(agreement) + 0.5 * transverse +
                       0.01 * length / sampling_spacing)
        edges.append((edge_length, i, j, 1 if agreement >= 0 else -1))
    edges.sort()

    parent = np.arange(n)
    parity = np.ones(n, dtype=np.int8)
    sizes = np.ones(n, dtype=np.int64)

    def find(i):
        p = int(parent[i])
        if p != i:
            root, sign = find(p)
            parity[i] = int(parity[i]) * sign
            parent[i] = root
        return int(parent[i]), int(parity[i])

    for _, i, j, relation in edges:
        ri, si = find(i)
        rj, sj = find(j)
        if ri == rj:
            continue
        link = relation * si * sj
        if anchors[ri] and anchors[rj]:
            if int(anchors[rj]) != link * int(anchors[ri]):
                continue
        if sizes[ri] < sizes[rj]:
            ri, rj = rj, ri
        parent[rj] = ri
        parity[rj] = link
        sizes[ri] += sizes[rj]
        if not anchors[ri]:
            anchors[ri] = link * int(anchors[rj])

    roots = np.empty(n, dtype=np.int64)
    signs = np.empty(n, dtype=np.int8)
    for i in range(n):
        roots[i], signs[i] = find(i)
    radial = np.einsum('ij,ij->i', normals, P - 0.5 * (lo + hi)) * signs
    component_radial = np.bincount(roots, weights=radial, minlength=n)
    for i in range(n):
        root = roots[i]
        outward = int(anchors[root])
        if outward == 0:
            outward = 1 if component_radial[root] >= 0 else -1
        normals[i] *= int(signs[i]) * outward

    # Delaunay empty circumspheres, using the explicit tetrahedral formula.
    simplices = Delaunay(P).simplices
    A = P[simplices[:, 0]]
    U = P[simplices[:, 1]] - A
    V = P[simplices[:, 2]] - A
    T = P[simplices[:, 3]] - A
    uu = np.einsum('ij,ij->i', U, U)
    vv = np.einsum('ij,ij->i', V, V)
    tt = np.einsum('ij,ij->i', T, T)
    cross_vt = np.cross(V, T)
    determinant = np.einsum('ij,ij->i', U, cross_vt)
    usable = np.abs(determinant) > 1.0e-11 * np.sqrt(uu * vv * tt)
    if not np.any(usable):
        return result()
    numerator = (uu[:, None] * cross_vt + vv[:, None] * np.cross(T, U) +
                 tt[:, None] * np.cross(U, V))
    relative = numerator[usable] / (2.0 * determinant[usable, None])
    C = A[usable] + relative
    R = np.linalg.norm(relative, axis=1)
    S = simplices[usable]
    finite_inside_box = (np.isfinite(C).all(axis=1) & np.isfinite(R) &
                         (C >= lo).all(axis=1) & (C <= hi).all(axis=1) & (R > 0))
    C, R, S = C[finite_inside_box], R[finite_inside_box], S[finite_inside_box]
    if len(C) == 0:
        return result()

    # Interior evidence comes from the oriented contact tangent planes.
    contact = np.einsum('tij,tij->ti', normals[S], C[:, None, :] - P[S])
    inward = ((contact < -0.05 * R[:, None]).sum(axis=1) >= 3)
    inward &= contact.mean(axis=1) < -0.20 * R
    inward &= contact.max(axis=1) < 0.40 * R
    C, R, S = C[inward], R[inward], S[inward]
    if len(C) == 0:
        return result()

    # Limit every empty ball by the geometric convex-hull support planes.
    clearance = np.empty(len(C), dtype=np.float64)
    for start in range(0, len(C), 256):
        end = min(start + 256, len(C))
        clearance[start:end] = np.min(
            -(C[start:end] @ planes[:, :3].T + planes[:, 3]), axis=1)
    valid = clearance > 0
    C, R, S = C[valid], np.minimum(R[valid], clearance[valid]), S[valid]
    if len(C) == 0:
        return result()

    # Associate each sample with its largest incident inward empty ball.
    # This is a geometric Voronoi-incidence construction, not weight fitting.
    incident_ball = np.full(n, -1, dtype=np.int64)
    incident_radius = np.full(n, -1.0, dtype=np.float64)
    for t, vertices in enumerate(S):
        for value in vertices:
            i = int(value)
            if R[t] > incident_radius[i]:
                incident_radius[i] = R[t]
                incident_ball[i] = t
    ids, multiplicity = np.unique(incident_ball[incident_ball >= 0], return_counts=True)
    C, R = C[ids], R[ids]
    mass = multiplicity.astype(np.float64) * R ** 3

    # Exactly six levels of spatial median subdivision; no refinement loop.
    groups = [np.arange(len(C), dtype=np.int64)]
    for depth in range(6):
        children = []
        for group in groups:
            if len(group) < 2:
                children.append(group)
                continue
            axis = int(np.argmax(np.ptp(C[group], axis=0)))
            order = np.argsort(C[group, axis], kind='mergesort')
            ordered = group[order]
            middle = len(ordered) // 2
            children.extend((ordered[:middle], ordered[middle:]))
        groups = children

    representatives = []
    for group in groups:
        barycenter = np.sum(C[group] * mass[group, None], axis=0) / mass[group].sum()
        displacement = C[group] - barycenter
        nearest = int(np.argmin(np.einsum('ij,ij->i', displacement, displacement)))
        representatives.append(int(group[nearest]))
    centers = C[np.asarray(representatives, dtype=np.int64)]
    nearest_surface, _ = tree.query(centers, k=1)
    hull_clearance = np.min(-(centers @ planes[:, :3].T + planes[:, 3]), axis=1)
    radii = np.minimum(nearest_surface, hull_clearance)

    # Compile the balls analytically. For grid origin a and interval h,
    # I(x) = a^2 + (2a+h)(x-a) + 2h*sum_k ReLU(x-(a+k*h))
    # interpolates x^2. Its mean interpolation error is h^2/6.
    # Each second-layer preactivation is r^2 - sum_a(I_a(x_a)
    # - 2*c_a*x_a + c_a^2), with that fixed mean error subtracted.
    correction = float(np.sum(step ** 2) / 6.0)
    for row, (center, radius) in enumerate(zip(centers, radii)):
        b1[row] = radius * radius + correction
        for a in range(3):
            linear_slot, slots = layout[a]
            origin = grid_lo[a]
            h = step[a]
            slope = 2.0 * origin + h - 2.0 * center[a]
            W1[row, linear_slot] = -slope
            W1[row, slots] = -2.0 * h
            b1[row] += slope * (0.6 + origin) - (origin - center[a]) ** 2
        W2[0, row] = 1.0

    return result()
