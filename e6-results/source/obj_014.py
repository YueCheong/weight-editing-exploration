import numpy as np
from scipy.spatial import cKDTree, Delaunay, QhullError


def build(points):
    p = np.asarray(points, dtype=np.float64)
    if p.shape != (2048, 3) or not np.isfinite(p).all():
        raise ValueError('Expected finite points with shape (2048, 3).')
    count = len(p)
    lower = p.min(axis=0)
    upper = p.max(axis=0)
    diagonal2 = float(np.sum((upper - lower) ** 2))
    tree = cKDTree(p)
    distances, neighbors = tree.query(p, k=25)

    # Local tangent planes: only 3-by-3 geometric covariance eigensystems.
    patches = p[neighbors[:, :13]]
    patches = patches - patches.mean(axis=1, keepdims=True)
    covariance = np.einsum('nki,nkj->nij', patches, patches)
    normals = np.linalg.eigh(covariance)[1][:, :, 0].copy()
    areas = np.maximum(distances[:, 6] ** 2, 1e-14)
    spacing = max(float(np.median(distances[:, 6])), 1e-7)

    # A geometric minimum spanning forest transports normal signs.
    edges = []
    encountered = set()
    for i in range(count):
        for neighbor in neighbors[i, 1:]:
            j = int(neighbor)
            a, b = (i, j) if i < j else (j, i)
            if a == b or (a, b) in encountered:
                continue
            encountered.add((a, b))
            displacement = p[b] - p[a]
            length = float(np.linalg.norm(displacement))
            if length <= 1e-14:
                continue
            direction = displacement / length
            agreement = abs(float(np.dot(normals[a], normals[b])))
            transverse = (abs(float(np.dot(normals[a], direction)))
                          + abs(float(np.dot(normals[b], direction))))
            local_spacing = float(np.sqrt(0.5 * (areas[a] + areas[b])))
            edge_cost = (1.0 - agreement + 0.5 * transverse
                         + 0.05 * length / local_spacing)
            edges.append((edge_cost, a, b))
    edges.sort()
    parent = list(range(count))
    rank = [0] * count
    adjacency = [[] for _ in range(count)]

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for _, a, b in edges:
        ra, rb = root(a), root(b)
        if ra == rb:
            continue
        if rank[ra] < rank[rb]:
            ra, rb = rb, ra
        parent[rb] = ra
        if rank[ra] == rank[rb]:
            rank[ra] += 1
        adjacency[a].append(b)
        adjacency[b].append(a)

    visited = np.zeros(count, dtype=bool)
    for start in range(count):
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
                if np.dot(normals[i], normals[j]) < 0.0:
                    normals[j] *= -1.0
                visited[j] = True
                stack.append(j)
        ids = np.asarray(component, dtype=np.int64)
        center = np.sum(p[ids] * areas[ids, None], axis=0) / areas[ids].sum()
        flux = np.sum(areas[ids] * np.sum((p[ids] - center) * normals[ids], axis=1))
        if flux < 0.0:
            normals[ids] *= -1.0

    # Empty circumspheres are obtained by the explicit cross-product formula.
    try:
        tetrahedra = Delaunay(p).simplices
    except QhullError:
        tetrahedra = np.empty((0, 4), dtype=np.int64)
    vertices = p[tetrahedra]
    u = vertices[:, 1] - vertices[:, 0]
    v = vertices[:, 2] - vertices[:, 0]
    w = vertices[:, 3] - vertices[:, 0]
    vw = np.cross(v, w)
    wu = np.cross(w, u)
    uv = np.cross(u, v)
    determinant = np.sum(u * vw, axis=1)
    scale = (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1)
             * np.linalg.norm(w, axis=1))
    nondegenerate = (scale > 0.0) & (np.abs(determinant) > 1e-12 * scale)
    tetrahedra = tetrahedra[nondegenerate]
    vertices = vertices[nondegenerate]
    u, v, w = u[nondegenerate], v[nondegenerate], w[nondegenerate]
    vw, wu, uv = vw[nondegenerate], wu[nondegenerate], uv[nondegenerate]
    determinant = determinant[nondegenerate]
    offsets = (np.sum(u * u, axis=1)[:, None] * vw
               + np.sum(v * v, axis=1)[:, None] * wu
               + np.sum(w * w, axis=1)[:, None] * uv)
    offsets = offsets / (2.0 * determinant[:, None])
    ball_centers = vertices[:, 0] + offsets
    ball_radii = np.linalg.norm(offsets, axis=1)
    contact_sides = np.sum(
        (ball_centers[:, None, :] - vertices) * normals[tetrahedra], axis=2)
    interior = np.isfinite(ball_centers).all(axis=1) & np.isfinite(ball_radii)
    interior &= (ball_centers >= lower).all(axis=1)
    interior &= (ball_centers <= upper).all(axis=1)
    interior &= (contact_sides <= 0.05 * ball_radii[:, None]).all(axis=1)
    interior &= contact_sides.mean(axis=1) < -0.35 * ball_radii
    interior &= ball_radii > 1e-10
    tetrahedra = tetrahedra[interior]
    ball_centers = ball_centers[interior]
    ball_radii = ball_radii[interior]

    # Bound the geometric balls by a sampling-padded observed bounding box.
    box_lower = lower - 0.5 * spacing
    box_upper = upper + 0.5 * spacing
    box_clearance = np.minimum(ball_centers - box_lower,
                               box_upper - ball_centers).min(axis=1)
    ball_radii = np.minimum(ball_radii, box_clearance)

    # Each surface sample contributes its largest incident interior empty ball.
    pole = np.full(count, -1, dtype=np.int64)
    pole_radius = np.full(count, -1.0, dtype=np.float64)
    for t in range(len(ball_centers)):
        ids = tetrahedra[t]
        ids = ids[ball_radii[t] > pole_radius[ids]]
        pole[ids] = t
        pole_radius[ids] = ball_radii[t]
    used = np.unique(pole[pole >= 0])
    center_parts = [ball_centers[used]]
    radius_parts = [ball_radii[used]]

    # Samples without an interior pole contribute small inward-offset balls.
    missing = np.flatnonzero(pole < 0)
    if len(missing):
        offset_radius = np.maximum(0.5 * distances[missing, 4], 1e-7)
        fallback_centers = p[missing] - offset_radius[:, None] * normals[missing]
        fallback_radii = tree.query(fallback_centers, k=1)[0]
        center_parts.append(fallback_centers)
        radius_parts.append(fallback_radii)
    centers = np.concatenate(center_parts, axis=0)
    radii = np.concatenate(radius_parts, axis=0)
    clearance = np.minimum(centers - box_lower, box_upper - centers).min(axis=1)
    radii = np.minimum(radii, clearance)
    valid = np.isfinite(centers).all(axis=1) & np.isfinite(radii) & (radii > 1e-9)
    centers, radii = centers[valid], radii[valid]
    if len(centers) == 0:
        raise ValueError('No positive-radius geometric components could be constructed.')

    # Six fixed median subdivisions, followed by a median-rank representative.
    # There is no field evaluation, reconstruction objective, or weight fitting.
    cells = [np.arange(len(centers), dtype=np.int64)]
    for _ in range(6):
        divided = []
        for ids in cells:
            if len(ids) < 2:
                divided.append(ids)
                continue
            axis = int(np.argmax(np.ptp(centers[ids], axis=0)))
            ordered = ids[np.argsort(centers[ids, axis], kind='mergesort')]
            middle = len(ordered) // 2
            divided.append(ordered[:middle])
            divided.append(ordered[middle:])
        cells = divided
    representatives = []
    for ids in cells:
        axis = int(np.argmax(np.ptp(centers[ids], axis=0)))
        ordered = ids[np.argsort(centers[ids, axis], kind='mergesort')]
        representatives.append(int(ordered[len(ordered) // 2]))
    centers = centers[representatives]
    radii = radii[representatives]
    components = len(centers)

    # Piecewise-linear interpolation of x_j squared, with 21 intervals per axis.
    extent_lower = np.min(centers - radii[:, None], axis=0)
    extent_upper = np.max(centers + radii[:, None], axis=0)
    padding = np.maximum(extent_upper - extent_lower, 1e-5) / 20.0 + 1e-6
    knots = np.linspace(extent_lower - padding, extent_upper + padding, 22)
    first_slope = knots[0] + knots[1]
    intercept = -knots[0] * knots[1]

    weight0 = np.zeros((64, 3), dtype=np.float64)
    bias0 = np.zeros(64, dtype=np.float64)
    weight1 = np.zeros((64, 64), dtype=np.float64)
    bias1 = np.zeros(64, dtype=np.float64)
    weight2 = np.zeros((1, 64), dtype=np.float64)
    bias2 = np.array([-1e-7 * max(diagonal2, 1e-12)], dtype=np.float64)

    # On the prescribed domain, these three ReLUs equal x_j + 0.6.
    weight0[:3] = np.eye(3)
    bias0[:3] = 0.6
    weight1[:components, :3] = 2.0 * centers - first_slope
    channel = 3
    for axis in range(3):
        for k in range(1, 21):
            weight0[channel, axis] = 1.0
            bias0[channel] = -knots[k, axis]
            weight1[:components, channel] = -(knots[k + 1, axis] - knots[k - 1, axis])
            channel += 1
    bias1[:components] = (
        radii ** 2 - np.sum(centers ** 2, axis=1) - np.sum(intercept)
        - 0.6 * np.sum(weight1[:components, :3], axis=1))
    weight2[0, :components] = 1.0

    return {
        'layers.0.weight': weight0.astype(np.float32),
        'layers.0.bias': bias0.astype(np.float32),
        'layers.1.weight': weight1.astype(np.float32),
        'layers.1.bias': bias1.astype(np.float32),
        'layers.2.weight': weight2.astype(np.float32),
        'layers.2.bias': bias2.astype(np.float32),
    }
