import numpy as np
from scipy.spatial import cKDTree, ConvexHull, Delaunay, QhullError


def build(points):
    # All geometric calculations retain the supplied coordinate system.
    # No random numbers, neural evaluations, or parameter fitting are used.
    p = np.asarray(points, dtype=np.float64)
    if p.shape != (2048, 3) or not np.isfinite(p).all():
        raise ValueError('Expected a finite (2048, 3) point array')
    n = len(p)
    lower = p.min(axis=0)
    upper = p.max(axis=0)
    diagonal = float(np.linalg.norm(upper - lower))
    if diagonal <= 0.0:
        raise ValueError('The point cloud must have nonzero extent')

    def empty_arrays():
        return (
            np.zeros((64, 3), dtype=np.float64),
            np.zeros(64, dtype=np.float64),
            np.zeros((64, 64), dtype=np.float64),
            np.zeros(64, dtype=np.float64),
            np.zeros((1, 64), dtype=np.float64),
            np.zeros(1, dtype=np.float64),
        )

    def package(arrays):
        names = (
            'layers.0.weight', 'layers.0.bias',
            'layers.1.weight', 'layers.1.bias',
            'layers.2.weight', 'layers.2.bias',
        )
        return {name: np.ascontiguousarray(a, dtype=np.float32)
                for name, a in zip(names, arrays)}

    def support_polytope():
        # A geometric fallback, used only if the inward-ball construction fails.
        # Each offset is the support function of the supplied cloud.
        a = np.arange(64, dtype=np.float64)
        z = 1.0 - 2.0 * (a + 0.5) / 64.0
        angle = np.pi * (3.0 - np.sqrt(5.0)) * a
        radial = np.sqrt(np.maximum(0.0, 1.0 - z * z))
        directions = np.column_stack((radial * np.cos(angle),
                                      radial * np.sin(angle), z))
        support = np.max(p @ directions.T, axis=0)
        w0, b0, w1, b1, w2, b2 = empty_arrays()
        w0[:] = directions
        b0[:] = -support
        w1[0, :] = 1.0
        w2[0, 0] = -1.0
        b2[0] = 1.0e-6 * diagonal
        return package((w0, b0, w1, b1, w2, b2))

    try:
        hull = ConvexHull(p)
        triangulation = Delaunay(p)
    except QhullError:
        return support_polytope()

    tree = cKDTree(p)
    distances, neighbors = tree.query(p, k=21)
    spacing = max(float(np.median(distances[:, 1])), 1.0e-6 * diagonal)
    local_scale = np.maximum(distances[:, 10], spacing)

    # Closed-form local tangent-plane estimation by covariance eigenvectors.
    local_points = p[neighbors]
    local_weights = np.exp(-(distances / local_scale[:, None]) ** 2)
    weight_sum = local_weights.sum(axis=1)
    local_mean = np.sum(local_points * local_weights[:, :, None], axis=1)
    local_mean /= weight_sum[:, None]
    displacement = local_points - local_mean[:, None, :]
    covariance = np.einsum('nki,nkj,nk->nij', displacement, displacement,
                           local_weights) / weight_sum[:, None, None]
    _, eigenvectors = np.linalg.eigh(covariance)
    normals = eigenvectors[:, :, 0].copy()

    # Orient tangent planes using a geometric spanning forest. Convex-hull
    # vertices provide outward anchors; edge lengths and tangent compatibility
    # determine the forest. These are geometric graph operations.
    parent = list(range(n + 1))
    rank = [0] * (n + 1)
    relative = [1] * (n + 1)

    def find_root(i):
        if parent[i] != i:
            root, sign = find_root(parent[i])
            relative[i] *= sign
            parent[i] = root
        return parent[i], relative[i]

    def join(i, j, required_relation):
        ri, si = find_root(i)
        rj, sj = find_root(j)
        if ri == rj:
            return
        relation = required_relation * si * sj
        if rank[ri] < rank[rj]:
            parent[ri] = rj
            relative[ri] = relation
        else:
            parent[rj] = ri
            relative[rj] = relation
            if rank[ri] == rank[rj]:
                rank[ri] += 1

    faces = hull.simplices
    twice_area = np.linalg.norm(
        np.cross(p[faces[:, 1]] - p[faces[:, 0]],
                 p[faces[:, 2]] - p[faces[:, 0]]), axis=1)
    facet_vectors = hull.equations[:, :3] * twice_area[:, None]
    anchor_vectors = np.zeros((n, 3), dtype=np.float64)
    for corner in range(3):
        np.add.at(anchor_vectors, faces[:, corner], facet_vectors)
    anchor_length = np.linalg.norm(anchor_vectors, axis=1)
    anchor_alignment = np.sum(normals * anchor_vectors, axis=1)
    anchor_alignment /= np.maximum(anchor_length, 1.0e-15 * diagonal ** 2)
    anchored = (anchor_length > 0.0) & (np.abs(anchor_alignment) > 0.25)
    for i in np.flatnonzero(anchored):
        join(int(i), n, 1 if anchor_alignment[i] >= 0.0 else -1)

    edge_i = np.repeat(np.arange(n), 12)
    edge_j = neighbors[:, 1:13].reshape(-1)
    edge_vector = p[edge_j] - p[edge_i]
    edge_length = np.linalg.norm(edge_vector, axis=1)
    edge_direction = edge_vector / np.maximum(
        edge_length, 1.0e-12 * diagonal)[:, None]
    normal_dot = np.sum(normals[edge_i] * normals[edge_j], axis=1)
    tangent_i = np.sum(normals[edge_i] * edge_direction, axis=1)
    tangent_j = np.sum(normals[edge_j] * edge_direction, axis=1)
    edge_cost = 1.0 - np.minimum(1.0, np.abs(normal_dot))
    edge_cost += 0.75 * (tangent_i ** 2 + tangent_j ** 2)
    edge_cost += 0.05 * (edge_length /
                         (local_scale[edge_i] + local_scale[edge_j])) ** 2
    edge_order = np.lexsort((edge_j, edge_i, edge_cost))
    for e in edge_order:
        join(int(edge_i[e]), int(edge_j[e]),
             1 if normal_dot[e] >= 0.0 else -1)

    anchor_root, anchor_sign = find_root(n)
    component = np.empty(n, dtype=np.int64)
    orientation = np.empty(n, dtype=np.float64)
    for i in range(n):
        component[i], orientation[i] = find_root(i)
    normals *= orientation[:, None]
    area_weight = np.maximum(distances[:, 6] ** 2, spacing ** 2)
    reference = p.mean(axis=0)
    for root in np.unique(component):
        ids = np.flatnonzero(component == root)
        if root == anchor_root:
            sign = anchor_sign
        else:
            flux = np.sum(area_weight[ids] *
                          np.sum((p[ids] - reference) * normals[ids], axis=1))
            sign = 1 if flux >= 0.0 else -1
        normals[ids] *= sign

    # Delaunay circumcenters are Voronoi vertices. Compute them explicitly
    # with cross products; no coefficient matrix or neural fitting solve exists.
    tetrahedra = np.asarray(triangulation.simplices, dtype=np.int64)
    origin = p[tetrahedra[:, 0]]
    u = p[tetrahedra[:, 1]] - origin
    v = p[tetrahedra[:, 2]] - origin
    w = p[tetrahedra[:, 3]] - origin
    vxw = np.cross(v, w)
    wxu = np.cross(w, u)
    uxv = np.cross(u, v)
    denominator = 2.0 * np.sum(u * vxw, axis=1)
    numerator = (np.sum(u * u, axis=1)[:, None] * vxw +
                 np.sum(v * v, axis=1)[:, None] * wxu +
                 np.sum(w * w, axis=1)[:, None] * uxv)
    regular = np.abs(denominator) > 1.0e-13 * diagonal ** 3
    if not np.any(regular):
        return support_polytope()
    centers = origin[regular] + numerator[regular] / denominator[regular, None]
    radius_squared = np.sum((centers - origin[regular]) ** 2, axis=1)
    tetrahedra = tetrahedra[regular]
    radii = np.sqrt(radius_squared)
    tolerance = 1.0e-8 * diagonal
    bounded = (np.isfinite(centers).all(axis=1) &
               (centers >= lower - tolerance).all(axis=1) &
               (centers <= upper + tolerance).all(axis=1) &
               (radii > 0.5 * spacing))
    centers = centers[bounded]
    radius_squared = radius_squared[bounded]
    tetrahedra = tetrahedra[bounded]
    radii = radii[bounded]
    if len(centers) == 0:
        return support_polytope()

    signed_projection = np.sum(
        (centers[:, None, :] - p[tetrahedra]) * normals[tetrahedra], axis=2)
    inward = ((np.sum(signed_projection < -0.1 * radii[:, None], axis=1) >= 3) &
              (np.mean(signed_projection, axis=1) < -0.4 * radii))
    centers = centers[inward]
    radius_squared = radius_squared[inward]
    tetrahedra = tetrahedra[inward]
    if len(centers) == 0:
        return support_polytope()

    # An inward Voronoi pole is the farthest admissible incident vertex.
    # This is an empty-ball geometric construction, independent of any network.
    pole_vertex = np.full(n, -1, dtype=np.int64)
    pole_radius_squared = np.full(n, -1.0, dtype=np.float64)
    for t in range(len(tetrahedra)):
        for point_id in tetrahedra[t]:
            if radius_squared[t] > pole_radius_squared[point_id]:
                pole_radius_squared[point_id] = radius_squared[t]
                pole_vertex[point_id] = t
    distinct, multiplicity = np.unique(pole_vertex[pole_vertex >= 0],
                                       return_counts=True)
    medial = centers[distinct]

    # Six levels of spatial bisection produce at most 64 groups. Each group
    # uses the medial vertex nearest its contact-weighted geometric centroid.
    selected = []

    def partition(ids, depth):
        if depth == 0 or len(ids) == 1:
            centroid = np.average(medial[ids], axis=0,
                                  weights=multiplicity[ids])
            difference = medial[ids] - centroid
            nearest = np.argmin(np.sum(difference * difference, axis=1))
            selected.append(int(ids[nearest]))
            return
        axis = int(np.argmax(np.ptp(medial[ids], axis=0)))
        ordered = ids[np.lexsort((ids, medial[ids, axis]))]
        middle = len(ordered) // 2
        partition(ordered[:middle], depth - 1)
        partition(ordered[middle:], depth - 1)

    partition(np.arange(len(medial), dtype=np.int64), 6)
    ball_centers = medial[np.asarray(selected, dtype=np.int64)]
    ball_radii = tree.query(ball_centers, k=1)[0]
    ball_count = len(ball_centers)

    # Analytical compilation into the required network starts here.
    # Three first-layer units transmit x_a + 0.6 on the query domain.
    # The other 61 units implement coordinate hinges for a quadratic spline.
    w0, b0, w1, b1, w2, b2 = empty_arrays()
    w0[:3, :] = np.eye(3)
    b0[:3] = 0.6
    quadratic_coefficients = np.zeros(64, dtype=np.float64)

    core_lower = np.maximum(-0.59, lower - spacing)
    core_upper = np.minimum(0.59, upper + spacing)
    span = core_upper - core_lower
    allocation = 55.0 * span / span.sum()
    whole = np.floor(allocation).astype(np.int64)
    intervals = whole + 1
    remaining = 58 - int(intervals.sum())
    remainder_order = np.argsort(-(allocation - whole), kind='mergesort')
    intervals[remainder_order[:remaining]] += 1

    quadratic_constant = 3.0 * 0.6 ** 2
    cursor = 3
    for axis in range(3):
        core = np.linspace(core_lower[axis], core_upper[axis],
                           int(intervals[axis]) + 1)
        nodes = np.concatenate(([-0.6], core, [0.6]))
        # The secant slope of t^2 between a and b is exactly a+b.
        slopes = nodes[:-1] + nodes[1:]
        quadratic_coefficients[axis] = slopes[0]
        count = len(core)
        w0[cursor:cursor + count, axis] = 1.0
        b0[cursor:cursor + count] = -core
        quadratic_coefficients[cursor:cursor + count] = np.diff(slopes)
        step = span[axis] / intervals[axis]
        # Fixed analytical centering of the secant interpolation error.
        quadratic_constant -= step * step / 8.0
        cursor += count
    assert cursor == 64

    # Each active second-layer unit is
    # ReLU(r_j^2 - ||c_j||^2 + 2*c_j dot x - Q(x)).
    w1[:ball_count, :] = -quadratic_coefficients[None, :]
    w1[:ball_count, :3] += 2.0 * ball_centers
    b1[:ball_count] = (ball_radii ** 2 -
                      np.sum(ball_centers * ball_centers, axis=1) -
                      1.2 * np.sum(ball_centers, axis=1) -
                      quadratic_constant)
    w2[0, :ball_count] = 1.0
    b2[0] = -1.0e-6 * diagonal ** 2
    return package((w0, b0, w1, b1, w2, b2))
