import numpy as np
from scipy.spatial import cKDTree, Delaunay


def build(points):
    P = np.asarray(points, dtype=np.float64)
    if P.shape != (2048, 3) or not np.all(np.isfinite(P)):
        raise ValueError('Expected a finite (2048, 3) point array.')
    P = P.copy()
    n = len(P)
    tiny = 1.0e-15
    lower = P.min(axis=0)
    upper = P.max(axis=0)

    W0 = np.zeros((64, 3), dtype=np.float64)
    b0 = np.zeros(64, dtype=np.float64)
    W1 = np.zeros((64, 64), dtype=np.float64)
    b1 = np.full(64, -1.0, dtype=np.float64)
    W2 = np.zeros((1, 64), dtype=np.float64)
    b2 = np.array([-1.0e-4], dtype=np.float64)

    def result():
        return {
            'layers.0.weight': W0.astype(np.float32),
            'layers.0.bias': b0.astype(np.float32),
            'layers.1.weight': W1.astype(np.float32),
            'layers.1.bias': b1.astype(np.float32),
            'layers.2.weight': W2.astype(np.float32),
            'layers.2.bias': b2.astype(np.float32),
        }

    # Exact hinge representation of a prescribed quadratic interpolant.
    # Three first hinges also carry x_a = ReLU(x_a + 0.6) - 0.6
    # throughout the specified query domain.
    quadratic_coeff = np.zeros(64, dtype=np.float64)
    coordinate_rows = []
    quadratic_constant = 3.0 * 0.6 * 0.6
    offset = 0
    for axis, count in enumerate((21, 21, 22)):
        lo = max(-0.59, float(lower[axis]) - 0.015)
        hi = min(0.59, float(upper[axis]) + 0.015)
        internal = np.linspace(lo, hi, count - 1)
        knots = np.concatenate(([-0.6], internal, [0.6]))
        slopes = knots[:-1] + knots[1:]
        rows = slice(offset, offset + count)
        W0[rows, axis] = 1.0
        b0[rows] = -knots[:-1]
        quadratic_coeff[offset] = slopes[0]
        quadratic_coeff[offset + 1:offset + count] = np.diff(slopes)
        coordinate_rows.append(offset)
        # Integral mean error of linear interpolation of t^2 on an
        # interval of length h is h^2/6. This is an analytical correction.
        h = (hi - lo) / (count - 2)
        quadratic_constant -= h * h / 6.0
        offset += count

    # Estimate tangent planes by local geometric covariance, without
    # constructing or solving any neural-feature system.
    tree = cKDTree(P)
    distances, neighbors = tree.query(P, k=19)
    bandwidth = np.maximum(distances[:, 10], 1.0e-10)
    local_weights = np.exp(-(distances / bandwidth[:, None]) ** 2)
    weight_sum = local_weights.sum(axis=1)
    neighborhoods = P[neighbors]
    means = np.sum(local_weights[:, :, None] * neighborhoods, axis=1)
    means /= weight_sum[:, None]
    centered = neighborhoods - means[:, None, :]
    covariance = np.einsum('nk,nki,nkj->nij',
                           local_weights, centered, centered)
    covariance /= weight_sum[:, None, None]
    _, eigenvectors = np.linalg.eigh(covariance)
    normals = eigenvectors[:, :, 0].copy()
    areas = np.pi * distances[:, 12] ** 2 / 12.0
    areas = np.maximum(areas, tiny)
    sampling_gap = 0.5 * float(np.median(distances[:, 1]))

    # Assemble a geometric spanning forest for normal orientation.
    # The edge metric discourages connections across opposing sheets.
    edge_i = np.repeat(np.arange(n), 18)
    edge_j = neighbors[:, 1:].reshape(-1)
    edge_vectors = P[edge_j] - P[edge_i]
    edge_lengths = np.linalg.norm(edge_vectors, axis=1)
    directions = edge_vectors / np.maximum(edge_lengths[:, None], tiny)
    a = np.einsum('ij,ij->i', normals[edge_i], directions)
    b = np.einsum('ij,ij->i', normals[edge_j], directions)
    alignment = np.abs(np.einsum('ij,ij->i',
                                 normals[edge_i], normals[edge_j]))
    edge_metric = edge_lengths * (1.0 + 4.0 * (a*a + b*b))
    edge_metric /= 0.25 + alignment
    edge_order = np.argsort(edge_metric, kind='mergesort')
    parent = np.arange(n)
    rank = np.zeros(n, dtype=np.int32)
    adjacency = [[] for _ in range(n)]

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = int(parent[i])
        return i

    accepted = 0
    for e in edge_order:
        i, j = int(edge_i[e]), int(edge_j[e])
        ri, rj = root(i), root(j)
        if ri == rj:
            continue
        if rank[ri] < rank[rj]:
            ri, rj = rj, ri
        parent[rj] = ri
        if rank[ri] == rank[rj]:
            rank[ri] += 1
        adjacency[i].append(j)
        adjacency[j].append(i)
        accepted += 1
        if accepted == n - 1:
            break

    visited = np.zeros(n, dtype=bool)
    reference = P.mean(axis=0)
    for start in range(n):
        if visited[start]:
            continue
        component = [start]
        visited[start] = True
        for i in component:
            for j in adjacency[i]:
                if not visited[j]:
                    if np.dot(normals[i], normals[j]) < 0.0:
                        normals[j] *= -1.0
                    visited[j] = True
                    component.append(j)
        ids = np.asarray(component, dtype=np.int64)
        flux = np.sum(areas[ids] * np.einsum(
            'ij,ij->i', normals[ids], P[ids] - reference))
        if flux < 0.0:
            normals[ids] *= -1.0

    # Point-area quadrature of the oriented solid-angle integral.
    # It is used only for geometric interior membership during build().
    def winding(query):
        values = np.empty(len(query), dtype=np.float64)
        for begin in range(0, len(query), 96):
            end = min(begin + 96, len(query))
            displacement = P[None, :, :] - query[begin:end, None, :]
            squared = np.einsum('bni,bni->bn', displacement, displacement)
            squared = np.maximum(squared, 1.0e-20)
            numerator = np.einsum('bni,ni->bn', displacement, normals)
            values[begin:end] = np.sum(
                numerator * areas[None, :] / (squared * np.sqrt(squared)),
                axis=1) / (4.0 * np.pi)
        return values

    def interior_and_distance(query):
        if len(query) == 0:
            return np.zeros(0, dtype=bool), np.zeros(0)
        d, ids = tree.query(query, k=8)
        displacement = query[:, None, :] - P[ids]
        signed = np.einsum('bki,bki->bk', displacement, normals[ids])
        locally_inward = (np.sum(signed < 0.0, axis=1) >= 6)
        locally_inward &= signed.mean(axis=1) < -0.05 * d[:, 0]
        inside = np.zeros(len(query), dtype=bool)
        selected = np.flatnonzero(locally_inward)
        if len(selected):
            inside[selected] = winding(query[selected]) > 0.5
        return inside, d[:, 0]

    # Finite Voronoi vertices from tetrahedron circumcenters.
    # This cross-product formula is solely Euclidean geometry.
    triangulation = Delaunay(P)
    tetrahedra = triangulation.simplices.copy()
    origin = P[tetrahedra[:, 0]]
    u = P[tetrahedra[:, 1]] - origin
    v = P[tetrahedra[:, 2]] - origin
    w = P[tetrahedra[:, 3]] - origin
    vxw = np.cross(v, w)
    wxu = np.cross(w, u)
    uxv = np.cross(u, v)
    denominator = 2.0 * np.einsum('ij,ij->i', u, vxw)
    scale = np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1)
    scale *= np.linalg.norm(w, axis=1)
    valid = np.abs(denominator) > 1.0e-10 * np.maximum(scale, tiny)
    tetrahedra = tetrahedra[valid]
    numerator = (np.sum(u*u, axis=1)[:, None] * vxw
                 + np.sum(v*v, axis=1)[:, None] * wxu
                 + np.sum(w*w, axis=1)[:, None] * uxv)
    vertices = origin[valid] + numerator[valid] / denominator[valid, None]
    bounded = np.all((vertices > lower) & (vertices < upper), axis=1)
    vertices, tetrahedra = vertices[bounded], tetrahedra[bounded]
    if len(vertices) == 0:
        return result()
    in_hull = triangulation.find_simplex(vertices) >= 0
    vertices, tetrahedra = vertices[in_hull], tetrahedra[in_hull]
    inside, nearest = interior_and_distance(vertices)
    inside &= nearest > max(sampling_gap, 1.0e-6)
    vertices, tetrahedra = vertices[inside], tetrahedra[inside]
    radii_squared = nearest[inside] ** 2
    if len(vertices) == 0:
        return result()

    # The inward pole of a sample is its farthest incident interior
    # Voronoi vertex. This is a geometric extremum, not model scoring.
    pole_of_sample = np.full(n, -1, dtype=np.int64)
    for k in np.argsort(radii_squared, kind='mergesort'):
        pole_of_sample[tetrahedra[k]] = k
    pole_ids = np.unique(pole_of_sample[pole_of_sample >= 0])
    poles = vertices[pole_ids]
    pole_radii_squared = radii_squared[pole_ids]

    # Six fixed levels of spatial median cuts give at most 64 groups.
    # No partition is revised and no reconstruction loss is evaluated.
    groups = [np.arange(len(poles), dtype=np.int64)]
    for depth in range(6):
        children = []
        for ids in groups:
            if len(ids) < 2:
                children.append(ids)
                continue
            extent = np.ptp(poles[ids], axis=0)
            axis = int(np.argmax(extent))
            ordered = ids[np.argsort(poles[ids, axis], kind='mergesort')]
            middle = len(ordered) // 2
            children.append(ordered[:middle])
            children.append(ordered[middle:])
        groups = children

    centers = []
    for ids in groups:
        mass = np.maximum(pole_radii_squared[ids], tiny)
        centers.append(np.sum(poles[ids] * mass[:, None], axis=0) / mass.sum())
    centers = np.asarray(centers, dtype=np.float64).reshape(-1, 3)
    inside, nearest = interior_and_distance(centers)
    # An interior ball must also lie within the observed bounding box.
    box_clearance = np.min(np.minimum(centers - lower, upper - centers), axis=1)
    clearance = np.minimum(nearest, box_clearance)
    ball_radii_squared = clearance ** 2 - sampling_gap ** 2
    keep = inside & (clearance > 0.0) & (ball_radii_squared > 1.0e-10)
    centers = centers[keep]
    ball_radii_squared = ball_radii_squared[keep]

    # Analytical compilation of the estimated balls.
    # Q(x) = quadratic_constant + quadratic_coeff @ ReLU(W0*x+b0).
    # Each second-layer unit is ReLU((r^2-Q(x)+2*c.x-|c|^2)/(2*r)).
    for j, (center, radius_squared) in enumerate(zip(centers, ball_radii_squared)):
        radius = np.sqrt(radius_squared)
        denominator = 2.0 * radius
        W1[j] = -quadratic_coeff / denominator
        for axis in range(3):
            W1[j, coordinate_rows[axis]] += center[axis] / radius
        b1[j] = (radius_squared - np.dot(center, center)
                 - quadratic_constant - 1.2 * center.sum()) / denominator
        W2[0, j] = 1.0

    return result()
