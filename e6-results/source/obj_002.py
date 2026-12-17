import numpy as np
from scipy.spatial import cKDTree


def build(points):
    p = np.asarray(points, dtype=np.float64)
    if p.shape != (2048, 3) or not np.isfinite(p).all():
        raise ValueError('Expected a finite (2048, 3) point array')
    count = len(p)
    tree = cKDTree(p)
    distances, neighbors = tree.query(p, k=19)
    spacing = max(float(np.median(distances[:, 1])), 1e-6)

    # These eigendecompositions estimate geometric tangent planes only.
    neighborhood = p[neighbors[:, 1:]]
    centered = neighborhood - neighborhood.mean(axis=1, keepdims=True)
    covariance = np.einsum('nki,nkj->nij', centered, centered) / 18.0
    _, frames = np.linalg.eigh(covariance)
    normals = frames[:, :, 0].copy()

    # Orient the unsigned normals on a geometric spanning forest.
    edges = []
    for i in range(count):
        for jj in neighbors[i, 1:]:
            j = int(jj)
            delta = p[j] - p[i]
            length = max(float(np.linalg.norm(delta)), 1e-12)
            agreement = abs(float(np.dot(normals[i], normals[j])))
            transverse = (
                abs(float(np.dot(normals[i], delta)))
                + abs(float(np.dot(normals[j], delta)))
            ) / (2.0 * length)
            key = (
                1.0 - agreement + transverse
                + 0.05 * length
                / max(float(distances[i, -1] + distances[j, -1]), 1e-12)
            )
            edges.append((key, min(i, j), max(i, j)))
    edges.sort()
    parent = list(range(count))
    rank = [0] * count
    adjacency = [[] for _ in range(count)]

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for _, i, j in edges:
        a, b = root(i), root(j)
        if a == b:
            continue
        if rank[a] < rank[b]:
            a, b = b, a
        parent[b] = a
        if rank[a] == rank[b]:
            rank[a] += 1
        adjacency[i].append(j)
        adjacency[j].append(i)

    reference = 0.5 * (p.min(axis=0) + p.max(axis=0))
    area = distances[:, -1] ** 2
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
        flux = np.sum(area[ids] * np.einsum(
            'ij,ij->i', normals[ids], p[ids] - reference
        ))
        if flux < 0.0:
            normals[ids] *= -1.0

    # Construct geometry completely before compiling network parameters.
    padding = 0.15 * spacing
    lower = p.min(axis=0) - padding
    upper = p.max(axis=0) + padding
    divisions = (4, 4, 3)
    ticks = [np.linspace(lower[a], upper[a], divisions[a] + 1)
             for a in range(3)]
    plane_normals = []
    plane_biases = []

    def add_plane(normal, bias):
        index = len(plane_normals)
        plane_normals.append(np.asarray(normal, dtype=np.float64).copy())
        plane_biases.append(float(bias))
        return index

    grid_planes = []
    axes = np.eye(3, dtype=np.float64)
    for a in range(3):
        grid_planes.append([add_plane(axes[a], -t) for t in ticks[a]])

    bins = np.empty((count, 3), dtype=np.int64)
    for a in range(3):
        bins[:, a] = np.clip(
            np.searchsorted(ticks[a], p[:, a], side='right') - 1,
            0, divisions[a] - 1
        )

    cells = []
    component_count = 0
    for ix in range(4):
        for iy in range(4):
            for iz in range(3):
                # Merge two adjacent corner cells: 48 boxes become 47.
                if ix == 0 and iy == 0 and iz == 1:
                    continue
                low_index = (ix, iy, iz)
                high_index = (ix + 1, iy + 1, iz + 1)
                if ix == 0 and iy == 0 and iz == 0:
                    high_index = (1, 1, 2)
                lo = np.array([ticks[a][low_index[a]] for a in range(3)])
                hi = np.array([ticks[a][high_index[a]] for a in range(3)])
                center = 0.5 * (lo + hi)
                mask = np.ones(count, dtype=bool)
                for a in range(3):
                    mask &= (bins[:, a] >= low_index[a])
                    mask &= (bins[:, a] < high_index[a])
                ids = np.flatnonzero(mask)
                cell = {
                    'low_index': low_index, 'high_index': high_index,
                    'lo': lo, 'center': center, 'ids': ids,
                    'cuts': [], 'union': False, 'active': False,
                    'pivot': None
                }
                if len(ids):
                    delta = p[ids] - center
                    pivot = int(ids[np.argmin(np.einsum('ij,ij->i', delta, delta))])
                    cell['pivot'] = pivot
                    cell['cuts'].append(add_plane(
                        normals[pivot], -np.dot(normals[pivot], p[pivot])
                    ))
                    cell['active'] = True
                else:
                    _, nearest = tree.query(center, k=1)
                    nearest = int(nearest)
                    cell['active'] = bool(
                        np.dot(normals[nearest], center - p[nearest]) <= 0.0
                    )
                component_count += int(cell['active'])
                cells.append(cell)

    # Add a second geometric boundary where opposing sheets are observed.
    # Fixed cell order allocates capacity; there is no loss or model scoring.
    for cell in cells:
        if len(plane_normals) >= 61:
            break
        pivot = cell['pivot']
        if pivot is None:
            continue
        ids = cell['ids']
        opposing = ids[(normals[ids] @ normals[pivot]) < -0.4]
        if not len(opposing):
            continue
        delta = p[opposing] - cell['center']
        other = int(opposing[np.argmin(np.einsum('ij,ij->i', delta, delta))])
        separation = p[other] - p[pivot]
        side0 = float(np.dot(normals[pivot], separation))
        side1 = float(np.dot(normals[other], -separation))
        tolerance = 0.25 * spacing
        if side0 < -tolerance and side1 < -tolerance:
            use_union = False
        elif side0 > tolerance and side1 > tolerance:
            if component_count >= 64:
                continue
            use_union = True
        else:
            continue
        cell['cuts'].append(add_plane(
            normals[other], -np.dot(normals[other], p[other])
        ))
        cell['union'] = use_union
        component_count += int(use_union)

    # Analytical compilation of the halfspace geometry.
    w0 = np.zeros((64, 3), dtype=np.float64)
    b0 = np.zeros(64, dtype=np.float64)
    w1 = np.zeros((64, 64), dtype=np.float64)
    b1 = np.zeros(64, dtype=np.float64)
    w2 = np.zeros((1, 64), dtype=np.float64)
    b2 = np.array([-0.5], dtype=np.float64)

    # On the specified query domain, ReLU(x_a + 0.6) = x_a + 0.6.
    w0[:3] = np.eye(3)
    b0[:3] = 0.6
    for index, (normal, bias) in enumerate(zip(plane_normals, plane_biases)):
        w0[3 + index] = normal
        b0[3 + index] = bias

    epsilon = max(2e-4, min(1e-3, 0.1 * spacing))
    gain = 1.0 / epsilon
    row = 0
    for cell in cells:
        if not cell['active']:
            continue
        groups = ([[cut] for cut in cell['cuts']]
                  if cell['union'] else [cell['cuts']])
        for cuts in groups:
            # Lower-face violation uses ReLU(-t) = ReLU(t) - t.
            w1[row, :3] = gain
            b1[row] = 1.0 - gain * (1.8 + float(np.sum(cell['lo'])))
            for a in range(3):
                low_plane = grid_planes[a][cell['low_index'][a]]
                high_plane = grid_planes[a][cell['high_index'][a]]
                w1[row, 3 + low_plane] -= gain
                w1[row, 3 + high_plane] -= gain
            for cut in cuts:
                w1[row, 3 + cut] -= gain
            w2[0, row] = 1.0
            row += 1

    return {
        'layers.0.weight': w0.astype(np.float32),
        'layers.0.bias': b0.astype(np.float32),
        'layers.1.weight': w1.astype(np.float32),
        'layers.1.bias': b1.astype(np.float32),
        'layers.2.weight': w2.astype(np.float32),
        'layers.2.bias': b2.astype(np.float32)
    }
