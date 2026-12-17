import numpy as np
from scipy.spatial import cKDTree, ConvexHull


def build(points):
    p = np.asarray(points, dtype=np.float64)
    if p.shape != (2048, 3) or not np.isfinite(p).all():
        raise ValueError('Expected a finite (2048, 3) point array')
    # Sorting changes only enumeration, never coordinates.
    order = np.lexsort((p[:, 2], p[:, 1], p[:, 0]))
    p = p[order].copy()
    count = len(p)
    tree = cKDTree(p)
    distances, neighbors = tree.query(p, k=17, workers=1)
    spacing = max(float(np.median(distances[:, 1])), 1.0e-6)

    # Geometric PCA: covariance matrices are 3 by 3, not feature matrices.
    patches = p[neighbors]
    centered = patches - patches.mean(axis=1, keepdims=True)
    covariance = np.einsum('nki,nkj->nij', centered, centered) / 17.0
    _, vectors = np.linalg.eigh(covariance)
    normals = vectors[:, :, 0].copy()

    # Construct an undirected, locally tangential neighborhood graph.
    source = np.repeat(np.arange(count), 16)
    target = neighbors[:, 1:].reshape(-1)
    pairs = np.sort(np.column_stack((source, target)), axis=1)
    pairs = np.unique(pairs, axis=0)
    delta = p[pairs[:, 1]] - p[pairs[:, 0]]
    length = np.sqrt(np.sum(delta * delta, axis=1))
    direction = delta / np.maximum(length[:, None], 1.0e-15)
    na = normals[pairs[:, 0]]
    nb = normals[pairs[:, 1]]
    alignment = np.abs(np.sum(na * nb, axis=1))
    tangent_a = np.abs(np.sum(na * direction, axis=1))
    tangent_b = np.abs(np.sum(nb * direction, axis=1))
    admissible = ((length > 0.0) & (alignment >= 0.30)
                  & (np.maximum(tangent_a, tangent_b) <= 0.80))
    adjacency = [[] for _ in range(count)]
    for a, b in pairs[admissible]:
        a, b = int(a), int(b)
        adjacency[a].append(b)
        adjacency[b].append(a)

    # Orient each graph tree once, starting at its radially extreme sample.
    midpoint = 0.5 * (p.min(axis=0) + p.max(axis=0))
    radial = p - midpoint
    root_order = np.argsort(-np.sum(radial * radial, axis=1), kind='mergesort')
    visited = np.zeros(count, dtype=bool)
    for root in root_order:
        root = int(root)
        if visited[root]:
            continue
        if np.dot(normals[root], radial[root]) < 0.0:
            normals[root] *= -1.0
        visited[root] = True
        queue = [root]
        head = 0
        while head < len(queue):
            a = queue[head]
            head += 1
            for b in adjacency[a]:
                if visited[b]:
                    continue
                if np.dot(normals[a], normals[b]) < 0.0:
                    normals[b] *= -1.0
                visited[b] = True
                queue.append(b)

    hull = ConvexHull(p)
    hull_n = hull.equations[:, :3]
    hull_b = hull.equations[:, 3]
    padding = 0.35 * spacing
    lower = p.min(axis=0) - padding
    upper = p.max(axis=0) + padding
    knots = [np.linspace(lower[a], upper[a], 5) for a in range(3)]
    fine_axes = [np.linspace(lower[a], upper[a], 33) for a in range(3)]
    lattice = np.stack(np.meshgrid(*fine_axes, indexing='ij'), axis=-1)
    queries = lattice.reshape(-1, 3)
    margin = np.empty(len(queries), dtype=np.float64)
    regularizer = (0.15 * spacing) ** 2

    # This samples a geometric tangent-distance construction, not a network.
    for start in range(0, len(queries), 1024):
        stop = min(start + 1024, len(queries))
        x = queries[start:stop]
        distance, index = tree.query(x, k=3, workers=1)
        displacement = p[index] - x[:, None, :]
        tangent_margin = np.sum(normals[index] * displacement, axis=2)
        weight = 1.0 / (distance * distance + regularizer)
        local_margin = np.sum(weight * tangent_margin, axis=1) / weight.sum(axis=1)
        hull_margin = -np.max(x @ hull_n.T + hull_b, axis=1)
        margin[start:stop] = np.minimum(local_margin, hull_margin)
    margin = margin.reshape(33, 33, 33)

    inward = p - 0.30 * spacing * normals
    inward_valid = np.max(inward @ hull_n.T + hull_b, axis=1) <= 1.0e-10
    components = []

    # Assemble local convex covers. Edge intersections are geometric vertices.
    for ix in range(4):
        for iy in range(4):
            for iz in range(4):
                cell_index = (ix, iy, iz)
                lo = np.array([knots[a][cell_index[a]] for a in range(3)])
                hi = np.array([knots[a][cell_index[a] + 1] for a in range(3)])
                sl = tuple(slice(8 * i, 8 * i + 9) for i in cell_index)
                xyz = lattice[sl]
                values = margin[sl]
                surface_mask = np.all((p >= lo) & (p <= hi), axis=1)
                inside_mask = values > 0.0
                if not inside_mask.any() and not surface_mask.any():
                    continue
                chunks = []
                if inside_mask.any():
                    chunks.append(xyz[inside_mask])
                if surface_mask.any():
                    chunks.append(p[surface_mask])
                shifted_mask = (surface_mask & inward_valid
                                & np.all((inward >= lo) & (inward <= hi), axis=1))
                if shifted_mask.any():
                    chunks.append(inward[shifted_mask])
                for axis in range(3):
                    left = [slice(None)] * 3
                    right = [slice(None)] * 3
                    left[axis] = slice(0, -1)
                    right[axis] = slice(1, None)
                    left, right = tuple(left), tuple(right)
                    vl, vr = values[left], values[right]
                    crossing = (vl > 0.0) != (vr > 0.0)
                    if crossing.any():
                        t = vl[crossing] / (vl[crossing] - vr[crossing])
                        xl, xr = xyz[left][crossing], xyz[right][crossing]
                        chunks.append(xl + t[:, None] * (xr - xl))
                q = np.unique(np.concatenate(chunks, axis=0), axis=0)
                center = q.mean(axis=0)
                centered_q = q - center
                geometric_covariance = centered_q.T @ centered_q / len(q)
                _, basis = np.linalg.eigh(geometric_covariance)
                box_center = 0.5 * (lo + hi)
                faces = []
                for axis in range(3):
                    direction = basis[:, axis].copy()
                    orientation = float(np.dot(direction, box_center - center))
                    if orientation < 0.0:
                        direction *= -1.0
                    elif orientation == 0.0:
                        dominant = int(np.argmax(np.abs(direction)))
                        if direction[dominant] < 0.0:
                            direction *= -1.0
                    for sign in (1.0, -1.0):
                        normal = sign * direction
                        offset = float(np.max(q @ normal))
                        box_support = float(np.dot(np.where(normal >= 0.0, hi, lo), normal))
                        # Remove only constraints already implied by the cell.
                        if box_support - offset > 1.0e-9:
                            faces.append((normal.copy(), offset))
                components.append({
                    'index': cell_index,
                    'lo': lo,
                    'hi': hi,
                    'roof': faces[0] if faces else None,
                    'remaining': faces[1:] if faces else [],
                    'extra': []
                })

    # Geometry is now converted directly into affine parameters.
    w0 = np.zeros((64, 3), dtype=np.float64)
    b0 = np.zeros(64, dtype=np.float64)
    w1 = np.zeros((64, 64), dtype=np.float64)
    b1 = np.zeros(64, dtype=np.float64)
    w2 = np.zeros((1, 64), dtype=np.float64)
    b2 = np.array([-0.005], dtype=np.float64)

    # On the query domain, these three ReLUs equal x_a + 0.6.
    w0[:3] = np.eye(3)
    b0[:3] = 0.6
    for axis in range(3):
        for k in range(5):
            slot = 3 + 5 * axis + k
            w0[slot, axis] = 1.0
            b0[slot] = -knots[axis][k]

    # Fixed round-robin allocation; no comparison of reconstruction errors.
    slot = 18
    for rank in range(5):
        if slot == 64:
            break
        for component in components:
            if slot == 64:
                break
            if rank < len(component['remaining']):
                normal, offset = component['remaining'][rank]
                w0[slot] = normal
                b0[slot] = -offset
                component['extra'].append(slot)
                slot += 1

    for row, component in enumerate(components):
        lo, hi = component['lo'], component['hi']
        width = float(np.min(hi - lo))
        penalty = 128.0 / width
        if component['roof'] is None:
            affine = np.zeros(3, dtype=np.float64)
            constant = 1.0
        else:
            normal, offset = component['roof']
            minimum_projection = float(np.dot(np.where(normal >= 0.0, lo, hi), normal))
            denominator = max(offset - minimum_projection, 0.25 * width)
            affine = -normal / denominator
            constant = offset / denominator
        w1[row, :3] = affine
        b1[row] = constant - 0.6 * float(affine.sum())
        for axis in range(3):
            k = component['index'][axis]
            left_slot = 3 + 5 * axis + k
            right_slot = left_slot + 1
            # ReLU(lo-x) = ReLU(x-lo) - (x+0.6) + lo+0.6.
            w1[row, left_slot] -= penalty
            w1[row, right_slot] -= penalty
            w1[row, axis] += penalty
            b1[row] -= penalty * (lo[axis] + 0.6)
        for extra_slot in component['extra']:
            w1[row, extra_slot] -= penalty
        w2[0, row] = 1.0

    return {
        'layers.0.weight': w0.astype(np.float32),
        'layers.0.bias': b0.astype(np.float32),
        'layers.1.weight': w1.astype(np.float32),
        'layers.1.bias': b1.astype(np.float32),
        'layers.2.weight': w2.astype(np.float32),
        'layers.2.bias': b2.astype(np.float32)
    }
