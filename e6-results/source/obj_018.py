import numpy as np
from scipy.spatial import cKDTree, Delaunay


def build(points):
    """Construct geometry first, then analytically compile it into six arrays."""
    p = np.asarray(points, dtype=np.float64)
    if p.shape != (2048, 3) or not np.isfinite(p).all():
        raise ValueError('Expected a finite (2048, 3) point array')
    # Sorting and duplicate removal preserve every retained coordinate.
    # No random operations, coordinate normalization, or rotation are used.
    p = np.unique(p, axis=0)
    n = len(p)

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

    if n < 4:
        return result()
    lo = p.min(axis=0)
    hi = p.max(axis=0)
    span = hi - lo
    scale = float(np.linalg.norm(span))
    if np.min(span) <= 1.0e-12:
        return result()

    # GEOMETRY: estimate local tangent planes by covariance eigendecomposition.
    tree = cKDTree(p)
    k = min(20, n)
    distances, neighbors = tree.query(p, k=k)
    tiny = max(1.0e-12 * scale, 1.0e-14)
    bandwidth = np.maximum(distances[:, min(10, k - 1)], tiny)
    weights = np.exp(-0.5 * (distances / bandwidth[:, None]) ** 2)
    neighborhood = p[neighbors]
    weight_sum = weights.sum(axis=1)
    local_center = (weights[:, :, None] * neighborhood).sum(axis=1)
    local_center /= weight_sum[:, None]
    displacement = neighborhood - local_center[:, None, :]
    covariance = np.einsum('ni,nij,nik->njk',
                           weights, displacement, displacement)
    covariance /= weight_sum[:, None, None]
    _, eigenvectors = np.linalg.eigh(covariance)
    normals = eigenvectors[:, :, 0].copy()
    area = np.maximum(distances[:, -1] ** 2 / max(k - 1, 1), tiny ** 2)

    # Orient tangent normals along a deterministic geometric spanning forest.
    # Tangential neighbor connections are preferred over cross-sheet links.
    edges = []
    graph_k = min(13, k)
    for i in range(n):
        for j0 in neighbors[i, 1:graph_k]:
            j = int(j0)
            if i == j:
                continue
            u, v = (i, j) if i < j else (j, i)
            delta = p[v] - p[u]
            length2 = float(np.dot(delta, delta))
            if length2 <= tiny ** 2:
                continue
            direction = delta / np.sqrt(length2)
            tangent_u = float(np.dot(normals[u], direction))
            tangent_v = float(np.dot(normals[v], direction))
            alignment = min(1.0, abs(float(np.dot(normals[u], normals[v]))))
            edge_length = 1.0 - alignment
            edge_length += 0.4 * (tangent_u ** 2 + tangent_v ** 2)
            edge_length += 0.02 * length2 / (bandwidth[u] * bandwidth[v])
            edges.append((edge_length, u, v))
    edges.sort()

    parent = np.arange(n)
    rank = np.zeros(n, dtype=np.int64)
    adjacency = [[] for _ in range(n)]

    def find_root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = int(parent[i])
        return i

    for _, u, v in edges:
        ru = find_root(u)
        rv = find_root(v)
        if ru == rv:
            continue
        if rank[ru] < rank[rv]:
            ru, rv = rv, ru
        parent[rv] = ru
        if rank[ru] == rank[rv]:
            rank[ru] += 1
        adjacency[u].append(v)
        adjacency[v].append(u)

    visited = np.zeros(n, dtype=bool)
    for root in range(n):
        if visited[root]:
            continue
        visited[root] = True
        stack = [root]
        component = []
        while stack:
            u = stack.pop()
            component.append(u)
            for v in adjacency[u]:
                if visited[v]:
                    continue
                if np.dot(normals[u], normals[v]) < 0.0:
                    normals[v] *= -1.0
                visited[v] = True
                stack.append(v)
        component = np.asarray(component, dtype=np.int64)
        component_center = np.average(p[component], axis=0,
                                      weights=area[component])
        volume_orientation = np.sum(
            area[component] * np.einsum(
                'ij,ij->i', normals[component],
                p[component] - component_center))
        if volume_orientation < 0.0:
            normals[component] *= -1.0

    # GEOMETRY: Delaunay circumcenters, using the explicit cross-product formula.
    # These are 3D geometric quantities, not solutions of feature matrices.
    tetrahedra = Delaunay(p, qhull_options='Qbb Qc Qz Q12').simplices
    a = p[tetrahedra[:, 0]]
    u = p[tetrahedra[:, 1]] - a
    v = p[tetrahedra[:, 2]] - a
    w = p[tetrahedra[:, 3]] - a
    vxw = np.cross(v, w)
    wxu = np.cross(w, u)
    uxv = np.cross(u, v)
    denominator = 2.0 * np.einsum('ij,ij->i', u, vxw)
    nondegenerate = np.abs(denominator) > 1.0e-12 * scale ** 3
    if not np.any(nondegenerate):
        return result()
    numerator = (
        np.einsum('ij,ij->i', u, u)[:, None] * vxw
        + np.einsum('ij,ij->i', v, v)[:, None] * wxu
        + np.einsum('ij,ij->i', w, w)[:, None] * uxv)
    centers = a[nondegenerate] + (
        numerator[nondegenerate] / denominator[nondegenerate, None])
    tetrahedra = tetrahedra[nondegenerate]

    bounded = np.isfinite(centers).all(axis=1)
    bounded &= np.all(centers >= lo[None, :], axis=1)
    bounded &= np.all(centers <= hi[None, :], axis=1)
    centers = centers[bounded]
    tetrahedra = tetrahedra[bounded]
    if len(centers) == 0:
        return result()

    # Empty-ball radius is a nearest-surface-sample distance.
    radii = tree.query(centers, k=1)[0]
    tangent_sides = np.einsum(
        'tij,tij->ti', normals[tetrahedra],
        centers[:, None, :] - p[tetrahedra])
    spacing = max(float(np.median(distances[:, 1])), tiny)
    interior = radii > 0.35 * spacing
    interior &= np.max(tangent_sides, axis=1) < 0.10 * radii
    interior &= np.mean(tangent_sides, axis=1) < -0.40 * radii
    centers = centers[interior]
    radii = radii[interior]
    tetrahedra = tetrahedra[interior]
    if len(centers) == 0:
        return result()

    # The inward Voronoi pole at a sample is its farthest incident interior
    # Voronoi vertex. This geometric extremum suppresses near-surface slivers.
    pole_owner = np.full(n, -1, dtype=np.int64)
    pole_radius = np.full(n, -1.0, dtype=np.float64)
    for t in range(len(centers)):
        radius = radii[t]
        for vertex in tetrahedra[t]:
            if radius > pole_radius[vertex]:
                pole_radius[vertex] = radius
                pole_owner[vertex] = t
    associated = pole_owner >= 0
    support_area = np.zeros(len(centers), dtype=np.float64)
    np.add.at(support_area, pole_owner[associated], area[associated])
    used = np.flatnonzero(support_area > 0.0)
    centers = centers[used]
    radii = radii[used]
    support_area = support_area[used]
    if len(centers) == 0:
        return result()

    # Six fixed levels of spatial median subdivision give at most 64 groups.
    # Each representative is the pole nearest its group's geometric centroid.
    groups = [np.arange(len(centers), dtype=np.int64)]
    for _ in range(6):
        next_groups = []
        for ids in groups:
            if len(ids) <= 1:
                next_groups.append(ids)
                continue
            axis = int(np.argmax(np.ptp(centers[ids], axis=0)))
            order = np.argsort(centers[ids, axis], kind='mergesort')
            ordered = ids[order]
            middle = len(ordered) // 2
            next_groups.append(ordered[:middle])
            next_groups.append(ordered[middle:])
        groups = next_groups

    representatives = []
    for ids in groups:
        centroid = np.average(centers[ids], axis=0,
                              weights=support_area[ids])
        delta = centers[ids] - centroid
        nearest = int(np.argmin(np.einsum('ij,ij->i', delta, delta)))
        representatives.append(int(ids[nearest]))
    ball_centers = centers[representatives]
    ball_radii = radii[representatives]

    # ANALYTICAL COMPILATION ONLY BELOW THIS LINE.
    # Q(x) is the sum of linear interpolants of x_j^2. Its exterior slopes
    # are -1.2 and +1.2, so Q(x) >= ||x||^2 throughout [-0.6, 0.6]^3.
    # Three first-layer units carry x_j + 0.6. The other 61 are knot hinges.
    knot_counts = np.full(3, 21, dtype=np.int64)
    knot_counts[int(np.argmin(span))] = 19
    q_coefficients = np.zeros(64, dtype=np.float64)
    q_constant = 0.0
    left_slope = -1.2
    cursor = 3
    for axis in range(3):
        W0[axis, axis] = 1.0
        b0[axis] = 0.6
        q_coefficients[axis] = left_slope
        q_constant += (lo[axis] ** 2 - left_slope * lo[axis]
                       - 0.6 * left_slope)
        knots = np.linspace(lo[axis], hi[axis], int(knot_counts[axis]))
        slopes = np.empty(len(knots) + 1, dtype=np.float64)
        slopes[0] = left_slope
        slopes[1:-1] = knots[:-1] + knots[1:]
        slopes[-1] = 1.2
        slope_jumps = np.diff(slopes)
        for knot, jump in zip(knots, slope_jumps):
            W0[cursor, axis] = 1.0
            b0[cursor] = -knot
            q_coefficients[cursor] = jump
            cursor += 1

    # Unit i computes ReLU(r_i^2 - ||c_i||^2 + 2 c_i.x - Q(x)).
    # The final affine layer combines these geometric ball interiors.
    for i, (center, radius) in enumerate(zip(ball_centers, ball_radii)):
        W1[i] = -q_coefficients
        W1[i, :3] += 2.0 * center
        b1[i] = (radius ** 2 - np.dot(center, center) - q_constant
                 - 1.2 * np.sum(center))
        W2[0, i] = 1.0

    return result()
