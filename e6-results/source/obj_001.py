import numpy as np
from scipy.spatial import cKDTree


def build(points):
    p = np.asarray(points, dtype=np.float64)
    if p.shape != (2048, 3) or not np.isfinite(p).all():
        raise ValueError('Expected a finite (2048, 3) point cloud.')
    p = p.copy()
    count = len(p)
    tree = cKDTree(p)
    distances, neighbors = tree.query(p, k=24)
    spacing = max(float(np.median(distances[:, 6])), 1e-8)

    # Geometric tangent estimation: only 3-by-3 covariance eigensystems.
    local = p[neighbors[:, :18]]
    centered = local - local.mean(axis=1, keepdims=True)
    covariance = np.einsum('nki,nkj->nij', centered, centered) / 18.0
    _, eigenvectors = np.linalg.eigh(covariance)
    normals = eigenvectors[:, :, 0].copy()

    # Orient neighboring tangent planes using a geometric spanning forest.
    # Tangential edges are preferred to edges across nearby surface sheets.
    edges = []
    for i in range(count):
        for j0 in neighbors[i, 1:]:
            j = int(j0)
            if i == j:
                continue
            displacement = p[j] - p[i]
            length = float(np.linalg.norm(displacement))
            if length <= 1e-14:
                direction = np.zeros(3, dtype=np.float64)
            else:
                direction = displacement / length
            alignment = min(1.0, abs(float(np.dot(normals[i], normals[j]))))
            transverse = abs(float(np.dot(normals[i], direction)))
            transverse += abs(float(np.dot(normals[j], direction)))
            edge_length = 1.0 - alignment + 0.25 * transverse
            edge_length += 0.01 * length / spacing
            edges.append((edge_length, min(i, j), max(i, j)))
    edges.sort()
    parent = np.arange(count, dtype=np.int64)
    size = np.ones(count, dtype=np.int64)
    adjacency = [[] for _ in range(count)]

    def root_of(i):
        while int(parent[i]) != i:
            parent[i] = parent[int(parent[i])]
            i = int(parent[i])
        return i

    for _, i, j in edges:
        ri = root_of(i)
        rj = root_of(j)
        if ri == rj:
            continue
        if size[ri] < size[rj]:
            ri, rj = rj, ri
        parent[rj] = ri
        size[ri] += size[rj]
        adjacency[i].append(j)
        adjacency[j].append(i)

    visited = np.zeros(count, dtype=bool)
    area_proxy = np.maximum(distances[:, 6], 1e-9) ** 2
    global_center = 0.5 * (p.min(axis=0) + p.max(axis=0))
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
                if float(np.dot(normals[i], normals[j])) < 0.0:
                    normals[j] *= -1.0
                visited[j] = True
                stack.append(j)
        ids = np.asarray(component, dtype=np.int64)
        origin = p[ids].mean(axis=0)
        flux = float(np.sum(area_proxy[ids] * np.einsum(
            'ij,ij->i', normals[ids], p[ids] - origin)))
        if abs(flux) < 1e-14:
            offsets = p[ids] - global_center
            far = int(np.argmax(np.einsum('ij,ij->i', offsets, offsets)))
            flux = float(np.dot(normals[ids[far]], offsets[far]))
        if flux < 0.0:
            normals[ids] *= -1.0

    # Assemble 46 spatial surface patches without optimizing a field.
    patches = []

    def partition(ids, pieces):
        if pieces == 1:
            patches.append(ids)
            return
        spread = np.ptp(p[ids], axis=0)
        axis = int(np.argmax(spread))
        order = ids[np.argsort(p[ids, axis], kind='mergesort')]
        left_pieces = pieces // 2
        cut = len(order) * left_pieces // pieces
        partition(order[:cut], left_pieces)
        partition(order[cut:], pieces - left_pieces)

    partition(np.arange(count, dtype=np.int64), 46)
    anchors = np.zeros((46, 3), dtype=np.float64)
    plane_normals = np.zeros((46, 3), dtype=np.float64)
    patch_of_point = np.empty(count, dtype=np.int64)
    for j, ids in enumerate(patches):
        centroid = p[ids].mean(axis=0)
        offsets = p[ids] - centroid
        representative = int(ids[np.argmin(np.einsum(
            'ij,ij->i', offsets, offsets))])
        anchors[j] = p[representative]
        normal = normals[ids].sum(axis=0)
        magnitude = float(np.linalg.norm(normal))
        if magnitude < 1e-12:
            normal = normals[representative].copy()
        elif float(np.dot(normal, normals[representative])) < 0.25 * magnitude:
            normal = normals[representative].copy()
        else:
            normal /= magnitude
        plane_normals[j] = normal
        patch_of_point[ids] = j
    plane_offsets = np.einsum('ij,ij->i', plane_normals, anchors)

    # All geometric calculations retain the supplied coordinate system.
    lower = p.min(axis=0)
    upper = p.max(axis=0)
    if np.any(upper - lower <= 1e-10):
        raise ValueError('The surface must span three dimensions.')
    knots = np.stack([np.linspace(lower[a], upper[a], 5)
                      for a in range(3)])
    point_cells = np.empty((count, 3), dtype=np.int64)
    for a in range(3):
        point_cells[:, a] = np.clip(
            np.searchsorted(knots[a], p[:, a], side='right') - 1, 0, 3)
    point_cell_ids = (point_cells[:, 0] * 4 + point_cells[:, 1]) * 4
    point_cell_ids += point_cells[:, 2]
    cell_indices = [(i, j, k) for i in range(4)
                    for j in range(4) for k in range(4)]
    cell_centers = np.asarray([
        [0.5 * (knots[a, index[a]] + knots[a, index[a] + 1])
         for a in range(3)] for index in cell_indices])
    _, nearest = tree.query(cell_centers, k=1)

    w0 = np.zeros((64, 3), dtype=np.float64)
    b0 = np.zeros(64, dtype=np.float64)
    w1 = np.zeros((64, 64), dtype=np.float64)
    b1 = np.zeros(64, dtype=np.float64)
    w2 = np.ones((1, 64), dtype=np.float64)
    epsilon = 0.001
    b2 = np.asarray([-0.5 * epsilon], dtype=np.float64)

    # The first three activations equal x_a + 1 throughout the query domain.
    for a in range(3):
        w0[a, a] = 1.0
        b0[a] = 1.0
        for t in range(5):
            h = 3 + 5 * a + t
            w0[h, a] = 1.0
            b0[h] = -knots[a, t]
    w0[18:64] = plane_normals
    b0[18:64] = -plane_offsets

    convex_tolerance = 0.05 * spacing
    for row, index in enumerate(cell_indices):
        # A cell's six nonnegative boundary violations are computed exactly:
        # [lo-x]+ + [x-hi]+ = [x-lo]+ + [x-hi]+ - (x+1) + lo+1.
        b1[row] = epsilon
        for a in range(3):
            t = index[a]
            w1[row, a] += 1.0
            w1[row, 3 + 5 * a + t] -= 1.0
            w1[row, 3 + 5 * a + t + 1] -= 1.0
            b1[row] -= 1.0 + knots[a, t]

        primary = int(patch_of_point[int(nearest[row])])
        included = [primary]
        local_patch_ids = np.unique(patch_of_point[point_cell_ids == row])
        # Additional planes are intersected only where their sampled surface
        # anchors lie on mutually compatible, locally convex halfspaces.
        for candidate0 in local_patch_ids:
            candidate = int(candidate0)
            if candidate == primary:
                continue
            compatible = True
            for existing in included:
                if float(np.dot(plane_normals[candidate],
                                plane_normals[existing])) < 0.35:
                    compatible = False
                    break
                delta = anchors[candidate] - anchors[existing]
                if float(np.dot(plane_normals[existing], delta)) > convex_tolerance:
                    compatible = False
                    break
                if float(np.dot(plane_normals[candidate], -delta)) > convex_tolerance:
                    compatible = False
                    break
            if compatible:
                included.append(candidate)
        for j in included:
            w1[row, 18 + j] = -1.0

    # Fixed analytical compilation, with no feature solve, loss, or training.
    return {
        'layers.0.weight': w0.astype(np.float32),
        'layers.0.bias': b0.astype(np.float32),
        'layers.1.weight': w1.astype(np.float32),
        'layers.1.bias': b1.astype(np.float32),
        'layers.2.weight': w2.astype(np.float32),
        'layers.2.bias': b2.astype(np.float32),
    }
