import numpy as np
from scipy.spatial import cKDTree


def build(points):
    p = np.asarray(points, dtype=np.float64)
    if p.shape != (2048, 3) or not np.all(np.isfinite(p)):
        raise ValueError('Expected a finite (2048, 3) point array')
    n = len(p)
    lower = p.min(axis=0)
    upper = p.max(axis=0)
    if np.any(upper <= lower):
        raise ValueError('Expected a three-dimensional surface cloud')

    # Geometric tangent-plane estimation, not neural-weight fitting.
    tree = cKDTree(p)
    neighbor_dist, neighbor_idx = tree.query(p, k=25)
    patches = p[neighbor_idx[:, :13]]
    centered = patches - patches.mean(axis=1, keepdims=True)
    covariance = np.einsum('nki,nkj->nij', centered, centered) / 13.0
    _, eigenvectors = np.linalg.eigh(covariance)
    normals = eigenvectors[:, :, 0].copy()
    rows = np.arange(n)
    pivot = np.argmax(np.abs(normals), axis=1)
    normals *= np.where(normals[rows, pivot] < 0.0, -1.0, 1.0)[:, None]
    area = np.maximum(np.pi * neighbor_dist[:, 12] ** 2 / 12.0, 1e-20)

    # Construct an undirected geometric spanning forest. The edge metric
    # favors short connections lying approximately in both tangent planes.
    edge_i = np.repeat(rows, 24)
    edge_j = neighbor_idx[:, 1:].reshape(-1)
    chord = p[edge_j] - p[edge_i]
    length = np.linalg.norm(chord, axis=1)
    direction = chord / np.maximum(length[:, None], 1e-15)
    alignment = np.abs(np.einsum('ij,ij->i', normals[edge_i], normals[edge_j]))
    tilt = 0.5 * (
        np.abs(np.einsum('ij,ij->i', normals[edge_i], direction))
        + np.abs(np.einsum('ij,ij->i', normals[edge_j], direction))
    )
    edge_metric = length * (1.0 + 12.0 * tilt ** 2) / (0.1 + alignment ** 2)
    order = np.lexsort((edge_j, edge_i, edge_metric))
    parent = np.arange(n)
    rank = np.zeros(n, dtype=np.int32)
    adjacency = [[] for _ in range(n)]

    def find_root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = int(parent[i])
        return i

    accepted = 0
    for e in order:
        i, j = int(edge_i[e]), int(edge_j[e])
        ri, rj = find_root(i), find_root(j)
        if ri == rj:
            continue
        relation = 1 if np.dot(normals[i], normals[j]) >= 0.0 else -1
        adjacency[i].append((j, relation))
        adjacency[j].append((i, relation))
        if rank[ri] < rank[rj]:
            ri, rj = rj, ri
        parent[rj] = ri
        if rank[ri] == rank[rj]:
            rank[ri] += 1
        accepted += 1
        if accepted == n - 1:
            break

    # Propagate orientation, then choose each component's outward sign
    # using its discrete divergence integral.
    signs = np.zeros(n, dtype=np.int8)
    for root in range(n):
        if signs[root] != 0:
            continue
        signs[root] = 1
        stack = [root]
        component = []
        while stack:
            i = stack.pop()
            component.append(i)
            for j, relation in adjacency[i]:
                if signs[j] == 0:
                    signs[j] = signs[i] * relation
                    stack.append(j)
        ids = np.asarray(component, dtype=np.int64)
        oriented = normals[ids] * signs[ids, None]
        center = p[ids].mean(axis=0)
        flux = np.sum(area[ids] * np.einsum('ij,ij->i', oriented, p[ids] - center))
        if flux < 0.0:
            oriented = -oriented
        normals[ids] = oriented

    # Fixed geometric grid in the original coordinate system.
    resolution = 20
    spacing = (upper - lower) / resolution
    knots = [lower[a] + (np.arange(resolution) + 0.5) * spacing[a]
             for a in range(3)]
    grid_indices = np.indices((resolution, resolution, resolution)).reshape(3, -1).T
    queries = np.column_stack([knots[a][grid_indices[:, a]] for a in range(3)])

    # Nearby tangent planes resolve the sign close to the sampled surface.
    near_dist, near_idx = tree.query(queries, k=4)
    displacement = queries[:, None, :] - p[near_idx]
    plane_distance = np.einsum('qki,qki->qk', displacement, normals[near_idx])
    local_radius = neighbor_dist[near_idx, 12]
    geometric_weight = 1.0 / np.maximum(
        near_dist ** 2 + (0.1 * local_radius) ** 2, 1e-24
    )
    local_signed = np.sum(geometric_weight * plane_distance, axis=1) / np.sum(
        geometric_weight, axis=1
    )
    near_surface = near_dist[:, 0] <= 0.5 * local_radius[:, 0]
    occupied = np.zeros(len(queries), dtype=bool)
    occupied[near_surface] = local_signed[near_surface] < 0.0

    # Away from the surface, use regularized oriented-area quadrature.
    # These values construct a geometric occupied set; they are never
    # targets for fitting network coefficients.
    far_ids = np.flatnonzero(~near_surface)
    core_squared = (0.35 ** 2) * area / np.pi
    for start in range(0, len(far_ids), 128):
        ids = far_ids[start:start + 128]
        delta = p[None, :, :] - queries[ids, None, :]
        radius_squared = np.einsum('bni,bni->bn', delta, delta)
        oriented_area = np.einsum('bni,ni->bn', delta, normals) * area[None, :]
        denominator = np.maximum(radius_squared + core_squared[None, :], 1e-24) ** 1.5
        winding = np.sum(oriented_area / denominator, axis=1) / (4.0 * np.pi)
        occupied[ids] = winding > 0.5

    # Six fixed levels of geometric subdivision produce at most 64 boxes.
    # Splits use coordinate order statistics, with no network evaluation.
    boxes = []

    def partition(cells, depth):
        if len(cells) == 0:
            return
        lo = cells.min(axis=0)
        hi = cells.max(axis=0)
        if depth == 6 or np.all(lo == hi):
            boxes.append((lo, hi))
            return
        axis = int(np.argmax((hi - lo) * spacing))
        levels, counts = np.unique(cells[:, axis], return_counts=True)
        split_index = int(np.searchsorted(
            np.cumsum(counts), (len(cells) + 1) // 2, side='left'
        ))
        split_index = min(split_index, len(levels) - 2)
        left = cells[:, axis] <= levels[split_index]
        partition(cells[left], depth + 1)
        partition(cells[~left], depth + 1)

    partition(grid_indices[occupied], 0)

    # Explicit analytical compilation of the geometric box ramps.
    w0 = np.zeros((64, 3), dtype=np.float64)
    b0 = np.zeros(64, dtype=np.float64)
    w1 = np.zeros((64, 64), dtype=np.float64)
    b1 = np.zeros(64, dtype=np.float64)
    w2 = np.zeros((1, 64), dtype=np.float64)
    b2 = np.array([-0.75], dtype=np.float64)
    shift = 0.61
    scale = 2.0 * spacing

    for a in range(3):
        # On the query domain this ReLU equals (x_a + shift)/scale_a.
        w0[a, a] = 1.0 / scale[a]
        b0[a] = shift / scale[a]
        for k in range(resolution):
            feature = 3 + resolution * a + k
            w0[feature, a] = 1.0 / scale[a]
            b0[feature] = -knots[a][k] / scale[a]

    for j, (lo, hi) in enumerate(boxes):
        b1[j] = 1.0
        for a in range(3):
            lower_feature = 3 + resolution * a + int(lo[a])
            upper_feature = 3 + resolution * a + int(hi[a])
            w1[j, a] += 1.0
            w1[j, lower_feature] -= 1.0
            w1[j, upper_feature] -= 1.0
            b1[j] -= (knots[a][lo[a]] + shift) / scale[a]
        w2[0, j] = 1.0

    # Identity used above:
    # dist(x,[l,u]) = ReLU(x-l) - x + l + ReLU(x-u).
    # All geometric processing ends here; inference uses only these arrays.
    return {
        'layers.0.weight': w0.astype(np.float32),
        'layers.0.bias': b0.astype(np.float32),
        'layers.1.weight': w1.astype(np.float32),
        'layers.1.bias': b1.astype(np.float32),
        'layers.2.weight': w2.astype(np.float32),
        'layers.2.bias': b2.astype(np.float32),
    }
