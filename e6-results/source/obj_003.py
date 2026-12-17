import numpy as np
from scipy.spatial import cKDTree, Voronoi


def build(points):
    p = np.asarray(points, dtype=np.float64)
    if p.shape != (2048, 3) or not np.isfinite(p).all():
        raise ValueError('Expected a finite (2048, 3) point array')
    # Sorting changes neither coordinates nor orientation.
    p = p[np.lexsort((p[:, 2], p[:, 1], p[:, 0]))].copy()
    n = len(p)
    lo = p.min(axis=0)
    hi = p.max(axis=0)
    tree = cKDTree(p)

    # Closed-form local tangent-plane estimation.
    distances, neighbors = tree.query(p, k=17)
    scale = np.maximum(distances[:, -1], 1.0e-12)
    spatial_mass = np.exp(-2.0 * (distances / scale[:, None]) ** 2)
    patches = p[neighbors]
    mass_sum = spatial_mass.sum(axis=1)
    centroids = (patches * spatial_mass[:, :, None]).sum(axis=1)
    centroids /= mass_sum[:, None]
    delta = patches - centroids[:, None, :]
    covariance = np.einsum('nk,nki,nkj->nij', spatial_mass, delta, delta)
    covariance /= mass_sum[:, None, None]
    _, eigenvectors = np.linalg.eigh(covariance)
    normals = eigenvectors[:, :, 0].copy()

    # A geometric minimum spanning forest propagates normal signs.
    # Its edge lengths concern tangent continuity, never network outputs.
    ii = np.repeat(np.arange(n), 16)
    jj = neighbors[:, 1:].reshape(-1)
    edges = p[jj] - p[ii]
    edge_length = np.linalg.norm(edges, axis=1)
    directions = edges / np.maximum(edge_length[:, None], 1.0e-12)
    alignment = np.abs(np.einsum('ij,ij->i', normals[ii], normals[jj]))
    tilt_i = np.abs(np.einsum('ij,ij->i', normals[ii], directions))
    tilt_j = np.abs(np.einsum('ij,ij->i', normals[jj], directions))
    edge_metric = (1.0 - alignment + 0.5 * (tilt_i + tilt_j)
                   + 0.02 * edge_length / (scale[ii] + scale[jj]))
    admissible = (edge_length > 1.0e-12) & (tilt_i + tilt_j < 1.6)
    order = np.lexsort((jj, ii, edge_metric))
    parent = np.arange(n)
    rank = np.zeros(n, dtype=np.int32)
    adjacency = [[] for _ in range(n)]

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = int(parent[i])
        return i

    for edge_id in order:
        if not admissible[edge_id]:
            continue
        a = int(ii[edge_id])
        b = int(jj[edge_id])
        ra = root(a)
        rb = root(b)
        if ra == rb:
            continue
        if rank[ra] < rank[rb]:
            ra, rb = rb, ra
        parent[rb] = ra
        if rank[ra] == rank[rb]:
            rank[ra] += 1
        adjacency[a].append(b)
        adjacency[b].append(a)

    visited = np.zeros(n, dtype=bool)
    patch_area = np.maximum(distances[:, 8] ** 2, 1.0e-16)
    for seed in range(n):
        if visited[seed]:
            continue
        visited[seed] = True
        stack = [seed]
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
        reference = p[component].mean(axis=0)
        # Discrete divergence-theorem orientation of this surface component.
        flux = np.sum(patch_area[component, None]
                      * (p[component] - reference) * normals[component])
        if flux < 0.0:
            normals[component] *= -1.0

    def geometric_inside_balls(centers):
        # Infer containment from nearby oriented tangent planes.
        radii = np.zeros(len(centers), dtype=np.float64)
        interior = np.zeros(len(centers), dtype=bool)
        bounded = (np.isfinite(centers).all(axis=1)
                   & (centers > lo).all(axis=1)
                   & (centers < hi).all(axis=1))
        selected = np.flatnonzero(bounded)
        if len(selected):
            d, near = tree.query(centers[selected], k=8)
            displacement = centers[selected, None, :] - p[near]
            signed_plane_distance = np.einsum(
                'nki,nki->nk', displacement, normals[near])
            inward_votes = np.sum(signed_plane_distance < -0.05 * d, axis=1)
            accepted = ((inward_votes >= 6)
                        & (np.median(signed_plane_distance, axis=1)
                           < -0.2 * d[:, 0])
                        & (d[:, 0] > 1.0e-10))
            radii[selected] = d[:, 0]
            interior[selected] = accepted
        return radii, interior

    # Voronoi vertices are centers of geometrically empty circumspheres.
    voronoi = Voronoi(p)
    vertices = voronoi.vertices
    vertex_radii, inward_vertex = geometric_inside_balls(vertices)
    pole_ids = set()
    missing = []
    for i in range(n):
        region = voronoi.regions[voronoi.point_region[i]]
        incident = [v for v in region if v >= 0 and inward_vertex[v]]
        if incident:
            incident = np.asarray(incident, dtype=np.int64)
            # The inward pole is the farthest inward vertex of this cell.
            pole = incident[np.argmax(vertex_radii[incident])]
            pole_ids.add(int(pole))
        else:
            missing.append(i)

    pole_ids = np.asarray(sorted(pole_ids), dtype=np.int64)
    centers = vertices[pole_ids].copy()
    radii = vertex_radii[pole_ids].copy()

    # Local inward balls provide geometric support where no pole survived.
    if missing:
        missing = np.asarray(missing, dtype=np.int64)
        offsets = 0.5 * distances[missing, 8]
        local_centers = p[missing] - offsets[:, None] * normals[missing]
        local_radii, local_inside = geometric_inside_balls(local_centers)
        centers = np.concatenate((centers, local_centers[local_inside]), axis=0)
        radii = np.concatenate((radii, local_radii[local_inside]), axis=0)

    # Fixed-depth spatial subdivision, with no reconstruction objective.
    representatives = []
    if len(centers):
        groups = [np.arange(len(centers), dtype=np.int64)]
        for _ in range(6):
            next_groups = []
            for group in groups:
                if len(group) < 2:
                    next_groups.append(group)
                    continue
                axis = int(np.argmax(np.ptp(centers[group], axis=0)))
                sequence = np.argsort(centers[group, axis], kind='mergesort')
                ordered = group[sequence]
                middle = len(ordered) // 2
                next_groups.append(ordered[:middle])
                next_groups.append(ordered[middle:])
            groups = next_groups
        for group in groups:
            centroid = centers[group].mean(axis=0)
            squared_distance = np.sum((centers[group] - centroid) ** 2, axis=1)
            representatives.append(int(group[np.argmin(squared_distance)]))

    # Analytical compilation. No neural forward pass or fitting occurs.
    w0 = np.zeros((64, 3), dtype=np.float64)
    b0 = np.zeros(64, dtype=np.float64)
    w1 = np.zeros((64, 64), dtype=np.float64)
    b1 = np.zeros(64, dtype=np.float64)
    w2 = np.zeros((1, 64), dtype=np.float64)
    epsilon = 1.0e-6
    b2 = np.array([-epsilon], dtype=np.float64)

    # These ReLUs carry x + shift exactly throughout the query domain.
    shift = 0.625
    w0[:3] = np.eye(3)
    b0[:3] = shift

    # For each axis, the maximum of tangents 2*t*x - t*t is
    # 2*lo*x - lo*lo + sum_j jump_j*ReLU(x - midpoint_j).
    jumps = []
    row = 3
    for axis, count in enumerate((20, 20, 21)):
        supports = np.linspace(lo[axis], hi[axis], count + 1)
        for k in range(count):
            left = supports[k]
            right = supports[k + 1]
            midpoint = 0.5 * (left + right)
            w0[row, axis] = 1.0
            b0[row] = -midpoint
            jumps.append(2.0 * (right - left))
            row += 1
    jumps = np.asarray(jumps, dtype=np.float64)
    lo_squared = float(np.dot(lo, lo))

    for unit, representative in enumerate(representatives):
        center = centers[representative]
        radius = radii[representative]
        linear = 2.0 * (center - lo)
        w1[unit, :3] = linear
        w1[unit, 3:] = -jumps
        b1[unit] = (radius * radius - float(np.dot(center, center))
                    + lo_squared - shift * float(linear.sum()) + epsilon)
        w2[0, unit] = 1.0

    return {
        'layers.0.weight': w0.astype(np.float32),
        'layers.0.bias': b0.astype(np.float32),
        'layers.1.weight': w1.astype(np.float32),
        'layers.1.bias': b1.astype(np.float32),
        'layers.2.weight': w2.astype(np.float32),
        'layers.2.bias': b2.astype(np.float32),
    }
