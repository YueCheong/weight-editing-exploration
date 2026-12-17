import numpy as np
from scipy.spatial import Delaunay, cKDTree


def build(points):
    """Construct geometry first, then analytically encode it. No weight fitting."""
    p = np.asarray(points, dtype=np.float64)
    if p.shape != (2048, 3) or not np.isfinite(p).all():
        raise ValueError('Expected a finite (2048, 3) point array')
    p = np.unique(p, axis=0)
    n = len(p)
    lo = p.min(axis=0)
    hi = p.max(axis=0)
    reference = p.mean(axis=0)

    # All geometry remains in the supplied coordinate system.
    # Qhull is used without randomized perturbations.
    triangulation = Delaunay(p, qhull_options='Qbb Qc Qz Q12')
    tree = cKDTree(p)
    k = min(19, n)
    distances, neighbors = tree.query(p, k=k)

    # Local tangent planes: eigendecomposition of spatial 3x3 covariances.
    neighborhood = p[neighbors]
    bandwidth = np.maximum(distances[:, -1], 1.0e-12)
    weights = np.exp(-2.0 * (distances / bandwidth[:, None]) ** 2)
    weights /= weights.sum(axis=1, keepdims=True)
    local_mean = np.einsum('ij,ijk->ik', weights, neighborhood)
    centered = neighborhood - local_mean[:, None, :]
    covariance = np.einsum('ij,ijk,ijl->ikl', weights, centered, centered)
    normals = np.linalg.eigh(covariance)[1][:, :, 0].copy()

    # Build a tangent-continuous spanning forest to orient neighboring planes.
    # These edge quantities describe geometry; no neural field is evaluated.
    local_spacing = distances[:, min(3, k - 1)]
    edges = []
    seen = set()
    for i in range(n):
        for neighbor in neighbors[i, 1:]:
            j = int(neighbor)
            a, b = (i, j) if i < j else (j, i)
            if a == b or (a, b) in seen:
                continue
            seen.add((a, b))
            displacement = p[b] - p[a]
            length = float(np.linalg.norm(displacement))
            if length <= 1.0e-12:
                continue
            if length > 3.0 * max(local_spacing[a], local_spacing[b]):
                continue
            direction = displacement / length
            agreement = abs(float(np.dot(normals[a], normals[b])))
            transverse_a = float(np.dot(normals[a], direction))
            transverse_b = float(np.dot(normals[b], direction))
            continuity = (1.0 - agreement + transverse_a ** 2
                          + transverse_b ** 2)
            if continuity <= 1.0:
                edges.append((continuity, length, a, b))
    edges.sort()

    parent = list(range(n))
    sizes = [1] * n
    adjacency = [[] for _ in range(n)]

    def root(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for _, _, a, b in edges:
        ra, rb = root(a), root(b)
        if ra == rb:
            continue
        if sizes[ra] < sizes[rb]:
            ra, rb = rb, ra
        parent[rb] = ra
        sizes[ra] += sizes[rb]
        adjacency[a].append(b)
        adjacency[b].append(a)

    # Convex-hull area normals provide outward orientation anchors only.
    # The reconstructed solid itself is not restricted to the convex hull.
    faces = triangulation.convex_hull
    vertices = p[faces]
    area_vectors = 0.5 * np.cross(vertices[:, 1] - vertices[:, 0],
                                  vertices[:, 2] - vertices[:, 0])
    inward = np.einsum('ij,ij->i', area_vectors,
                       vertices.mean(axis=1) - reference) < 0.0
    area_vectors[inward] *= -1.0
    anchors = np.zeros((n, 3), dtype=np.float64)
    for corner in range(3):
        np.add.at(anchors, faces[:, corner], area_vectors)

    visited = np.zeros(n, dtype=bool)
    area_scale = distances[:, min(6, k - 1)] ** 2
    for start in range(n):
        if visited[start]:
            continue
        visited[start] = True
        stack = [start]
        component = []
        while stack:
            a = stack.pop()
            component.append(a)
            for b in adjacency[a]:
                if visited[b]:
                    continue
                if np.dot(normals[a], normals[b]) < 0.0:
                    normals[b] *= -1.0
                visited[b] = True
                stack.append(b)
        component = np.asarray(component, dtype=np.int64)
        orientation = float(np.sum(normals[component] * anchors[component]))
        if abs(orientation) < 1.0e-14:
            radial_flux = np.einsum('ij,ij->i', normals[component],
                                    p[component] - reference)
            orientation = float(np.dot(area_scale[component], radial_flux))
        if orientation < 0.0:
            normals[component] *= -1.0

    # Delaunay circumcenters are Voronoi vertices. Compute their spheres by
    # the explicit three-dimensional cross-product formula, not a fit.
    tetrahedra = triangulation.simplices.copy()
    a = p[tetrahedra[:, 0]]
    u = p[tetrahedra[:, 1]] - a
    v = p[tetrahedra[:, 2]] - a
    w = p[tetrahedra[:, 3]] - a
    vxw = np.cross(v, w)
    determinant = np.einsum('ij,ij->i', u, vxw)
    volume_scale = (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1)
                    * np.linalg.norm(w, axis=1))
    nonsingular = np.abs(determinant) > 1.0e-10 * volume_scale
    tetrahedra = tetrahedra[nonsingular]
    a, u, v, w = a[nonsingular], u[nonsingular], v[nonsingular], w[nonsingular]
    determinant = determinant[nonsingular]
    numerator = (np.sum(u * u, axis=1)[:, None] * np.cross(v, w)
                 + np.sum(v * v, axis=1)[:, None] * np.cross(w, u)
                 + np.sum(w * w, axis=1)[:, None] * np.cross(u, v))
    offsets = numerator / (2.0 * determinant[:, None])
    centers = a + offsets
    radii = np.linalg.norm(offsets, axis=1)

    bounded = (np.isfinite(centers).all(axis=1) & np.isfinite(radii)
               & np.all(centers > lo, axis=1)
               & np.all(centers < hi, axis=1))
    centers, radii = centers[bounded], radii[bounded]
    tetrahedra = tetrahedra[bounded]

    # Retain spheres whose centers lie on the inward side of all four
    # generating points' oriented tangent planes.
    signed_offsets = np.einsum('ijk,ijk->ij', normals[tetrahedra],
                               centers[:, None, :] - p[tetrahedra])
    inside = np.all(signed_offsets < 0.0, axis=1)
    centers, radii = centers[inside], radii[inside]
    tetrahedra = tetrahedra[inside]
    box_clearance = np.min(np.minimum(centers - lo, hi - centers), axis=1)
    radii = np.minimum(radii, box_clearance)
    usable = radii > 1.0e-8
    centers, radii = centers[usable], radii[usable]
    tetrahedra = tetrahedra[usable]

    # An inward pole is the largest retained incident empty sphere at a
    # surface sample. This is a geometric radius extremum, not field fitting.
    pole_ids = np.full(n, -1, dtype=np.int64)
    pole_radii = np.full(n, -np.inf, dtype=np.float64)
    for sphere_id in range(len(centers)):
        radius = radii[sphere_id]
        for vertex in tetrahedra[sphere_id]:
            if radius > pole_radii[vertex]:
                pole_radii[vertex] = radius
                pole_ids[vertex] = sphere_id
    retained = np.unique(pole_ids[pole_ids >= 0])
    centers, radii = centers[retained], radii[retained]

    # A purely geometric fallback if tangent orientation rejected all poles.
    if len(centers) == 0:
        depth = 0.5 * distances[:, min(6, k - 1)]
        centers = p - depth[:, None] * normals
        radii = tree.query(centers, k=1)[0]
        box_clearance = np.min(np.minimum(centers - lo, hi - centers), axis=1)
        radii = np.minimum(radii, box_clearance)
        usable = radii > 1.0e-8
        centers, radii = centers[usable], radii[usable]
        if len(centers) == 0:
            centers = reference[None, :].copy()
            radius = min(float(tree.query(reference, k=1)[0]),
                         float(np.min(np.minimum(reference - lo, hi - reference))))
            radii = np.array([max(radius, 1.0e-8)], dtype=np.float64)

    # Six predetermined median-bisection levels give at most 64 spatial
    # groups. Keep the largest geometric sphere in each group.
    groups = [np.arange(len(centers), dtype=np.int64)]
    for _ in range(6):
        children = []
        for ids in groups:
            if len(ids) <= 1:
                children.append(ids)
                continue
            extent = np.ptp(centers[ids], axis=0)
            axis = int(np.argmax(extent))
            order = np.lexsort((ids, centers[ids, axis]))
            ordered = ids[order]
            midpoint = len(ordered) // 2
            children.append(ordered[:midpoint])
            children.append(ordered[midpoint:])
        groups = children
    selected = np.asarray([ids[int(np.argmax(radii[ids]))] for ids in groups],
                          dtype=np.int64)
    centers, radii = centers[selected], radii[selected]
    count = len(centers)

    # Analytical network compilation begins here. The network is never
    # evaluated, optimized, or compared against point-derived targets.
    w0 = np.zeros((64, 3), dtype=np.float64)
    b0 = np.zeros(64, dtype=np.float64)
    w1 = np.zeros((64, 64), dtype=np.float64)
    b1 = np.zeros(64, dtype=np.float64)
    w2 = np.zeros((1, 64), dtype=np.float64)
    b2 = np.array([-1.0e-6], dtype=np.float64)

    # q_axis is linear interpolation of t^2 on uniform knots, shifted by
    # -step^2/8. Its slope jumps are exactly 2*step. End segments extrapolate.
    # Three coordinate carriers plus 61 hinges use all 64 first-layer units.
    largest_axis = int(np.argmax(hi - lo))
    carrier_shift = 0.61
    quadratic_constant = 0.0
    column = 0
    for axis in range(3):
        segments = 22 if axis == largest_axis else 21
        step = float((hi[axis] - lo[axis]) / (segments - 2))
        left = float(lo[axis] - step)
        next_knot = float(lo[axis])
        initial_slope = left + next_knot
        quadratic_constant += -left * next_knot - step * step / 8.0

        # ReLU(x_axis + 0.61) = x_axis + 0.61 throughout the query domain.
        w0[column, axis] = 1.0
        b0[column] = carrier_shift
        coefficient = 2.0 * centers[:, axis] - initial_slope
        w1[:count, column] = coefficient
        b1[:count] -= carrier_shift * coefficient
        column += 1

        for j in range(1, segments):
            knot = left + j * step
            w0[column, axis] = 1.0
            b0[column] = -knot
            w1[:count, column] = -2.0 * step
            column += 1

    # Each second-layer preactivation is
    # radius^2 - ||center||^2 + 2*center.dot(x) - Q(x).
    b1[:count] += (radii * radii - np.sum(centers * centers, axis=1)
                   - quadratic_constant)
    w2[0, :count] = 1.0
    assert column == 64

    return {
        'layers.0.weight': w0.astype(np.float32),
        'layers.0.bias': b0.astype(np.float32),
        'layers.1.weight': w1.astype(np.float32),
        'layers.1.bias': b1.astype(np.float32),
        'layers.2.weight': w2.astype(np.float32),
        'layers.2.bias': b2.astype(np.float32),
    }
