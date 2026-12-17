import numpy as np
from scipy.spatial import cKDTree, Delaunay


def build(points):
    P = np.asarray(points, dtype=np.float64)
    if P.shape != (2048, 3) or not np.isfinite(P).all():
        raise ValueError('Expected a finite (2048, 3) point array')
    n = len(P)
    lo = P.min(axis=0)
    hi = P.max(axis=0)
    diagonal = float(np.linalg.norm(hi - lo))
    if diagonal <= 0.0:
        raise ValueError('Degenerate point cloud')
    tiny = diagonal * 1.0e-12
    tree = cKDTree(P)
    distances, neighbors = tree.query(P, k=18)

    # Geometric tangent planes and local surface-area estimates.
    local_count = 12
    patches = P[neighbors[:, :local_count]]
    centered = patches - patches.mean(axis=1, keepdims=True)
    covariance = np.einsum('nki,nkj->nij', centered, centered)
    _, eigenvectors = np.linalg.eigh(covariance)
    normals = eigenvectors[:, :, 0].copy()
    areas = np.pi * distances[:, local_count - 1] ** 2 / (local_count - 1)

    # A geometric spanning forest propagates normal signs.
    src = np.repeat(np.arange(n), 17)
    dst = neighbors[:, 1:].reshape(-1)
    displacement = P[dst] - P[src]
    lengths = np.linalg.norm(displacement, axis=1)
    directions = displacement / np.maximum(lengths[:, None], tiny)
    agreement = np.abs(np.einsum('ij,ij->i', normals[src], normals[dst]))
    tangent_a = np.einsum('ij,ij->i', normals[src], directions)
    tangent_b = np.einsum('ij,ij->i', normals[dst], directions)
    edge_measure = 1.0 - np.minimum(agreement, 1.0)
    edge_measure += 2.0 * (tangent_a ** 2 + tangent_b ** 2)
    edge_measure += 0.05 * lengths / np.maximum(
        distances[src, -1] + distances[dst, -1], tiny)
    edge_order = np.lexsort((dst, src, edge_measure))
    parent = list(range(n))
    rank = [0] * n
    adjacency = [[] for _ in range(n)]

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    connections = 0
    for edge in edge_order:
        a = int(src[edge])
        b = int(dst[edge])
        ra, rb = find(a), find(b)
        if ra == rb:
            continue
        if rank[ra] < rank[rb]:
            ra, rb = rb, ra
        parent[rb] = ra
        if rank[ra] == rank[rb]:
            rank[ra] += 1
        adjacency[a].append(b)
        adjacency[b].append(a)
        connections += 1
        if connections == n - 1:
            break

    reference = P.mean(axis=0)
    root_order = np.argsort(-np.sum((P - reference) ** 2, axis=1), kind='mergesort')
    visited = np.zeros(n, dtype=bool)
    for root_value in root_order:
        root = int(root_value)
        if visited[root]:
            continue
        if np.dot(normals[root], P[root] - reference) < 0.0:
            normals[root] *= -1.0
        visited[root] = True
        stack = [root]
        while stack:
            a = stack.pop()
            for b in adjacency[a]:
                if visited[b]:
                    continue
                if np.dot(normals[a], normals[b]) < 0.0:
                    normals[b] *= -1.0
                visited[b] = True
                stack.append(b)
    oriented_volume = np.sum(areas * np.sum(normals * (P - reference), axis=1))
    if oriented_volume < 0.0:
        normals *= -1.0

    def winding(X):
        result = np.empty(len(X), dtype=np.float64)
        for start in range(0, len(X), 128):
            stop = min(start + 128, len(X))
            displacement = P[None, :, :] - X[start:stop, None, :]
            squared = np.maximum(np.sum(displacement ** 2, axis=2), tiny ** 2)
            flux = np.einsum('bni,ni->bn', displacement, normals)
            result[start:stop] = np.sum(
                flux * areas[None, :] / (squared * np.sqrt(squared)), axis=1
            ) / (4.0 * np.pi)
        return result

    # Circumsphere geometry, using cross products rather than linear solves.
    tetrahedra = Delaunay(P).simplices
    A = P[tetrahedra[:, 0]]
    U = P[tetrahedra[:, 1]] - A
    V = P[tetrahedra[:, 2]] - A
    W = P[tetrahedra[:, 3]] - A
    cross_vw = np.cross(V, W)
    cross_wu = np.cross(W, U)
    cross_uv = np.cross(U, V)
    determinant = np.einsum('ij,ij->i', U, cross_vw)
    valid = np.abs(determinant) > diagonal ** 3 * 1.0e-13
    tetrahedra = tetrahedra[valid]
    A, U, V, W = A[valid], U[valid], V[valid], W[valid]
    cross_vw = cross_vw[valid]
    cross_wu = cross_wu[valid]
    cross_uv = cross_uv[valid]
    determinant = determinant[valid]
    offsets = (
        np.sum(U ** 2, axis=1)[:, None] * cross_vw
        + np.sum(V ** 2, axis=1)[:, None] * cross_wu
        + np.sum(W ** 2, axis=1)[:, None] * cross_uv
    ) / (2.0 * determinant[:, None])
    centers = A + offsets
    circumradii = np.linalg.norm(offsets, axis=1)
    volumes = np.abs(determinant) / 6.0
    valid = np.isfinite(centers).all(axis=1)
    valid &= np.all(centers >= lo, axis=1) & np.all(centers <= hi, axis=1)
    valid &= np.isfinite(circumradii) & (circumradii > tiny)
    centers = centers[valid]
    circumradii = circumradii[valid]
    volumes = volumes[valid]
    tetrahedra = tetrahedra[valid]
    if len(centers):
        inward_support = np.einsum(
            'mki,mki->mk', normals[tetrahedra],
            P[tetrahedra] - centers[:, None, :])
        valid = np.sum(inward_support > 0.0, axis=1) >= 3
        valid &= inward_support.mean(axis=1) > 0.15 * circumradii
        centers, volumes = centers[valid], volumes[valid]
        valid = winding(centers) > 0.5
        centers, volumes = centers[valid], volumes[valid]

    # Fixed-depth geometric partition; no network evaluation or fitting.
    groups = [np.arange(len(centers))] if len(centers) else []
    for _ in range(6):
        children = []
        for indices in groups:
            if len(indices) <= 1:
                children.append(indices)
                continue
            axis = int(np.argmax(np.ptp(centers[indices], axis=0)))
            ordered = indices[np.argsort(centers[indices, axis], kind='mergesort')]
            cumulative = np.cumsum(volumes[ordered])
            cut = int(np.searchsorted(cumulative, 0.5 * cumulative[-1], side='left')) + 1
            cut = max(1, min(cut, len(ordered) - 1))
            children.append(ordered[:cut])
            children.append(ordered[cut:])
        groups = children
    ball_centers = []
    for indices in groups:
        mass = volumes[indices]
        ball_centers.append(np.sum(centers[indices] * mass[:, None], axis=0) / mass.sum())
    if ball_centers:
        ball_centers = np.asarray(ball_centers)
        radii = tree.query(ball_centers, k=1)[0]
        box_clearance = np.minimum(ball_centers - lo, hi - ball_centers).min(axis=1)
        radii = np.minimum(radii, box_clearance)
        valid = (radii > tiny) & (winding(ball_centers) > 0.5)
        ball_centers, radii = ball_centers[valid], radii[valid]
    else:
        ball_centers = np.empty((0, 3), dtype=np.float64)
        radii = np.empty(0, dtype=np.float64)

    W0 = np.zeros((64, 3), dtype=np.float64)
    b0 = np.zeros(64, dtype=np.float64)
    W1 = np.zeros((64, 64), dtype=np.float64)
    b1 = np.zeros(64, dtype=np.float64)
    W2 = np.zeros((1, 64), dtype=np.float64)
    b2 = np.array([-1.0e-6 * diagonal ** 2], dtype=np.float64)

    # Q is the secant interpolant of squared coordinates inside the box,
    # extended by the endpoint tangent lines outside it.
    q_coefficients = np.zeros(64, dtype=np.float64)
    q_constant = 0.0
    for axis in range(3):
        W0[axis, axis] = 1.0
        b0[axis] = 0.6
        q_coefficients[axis] = 2.0 * lo[axis]
        q_constant += -lo[axis] ** 2 - 1.2 * lo[axis]
    row = 3
    for axis, count in enumerate((21, 20, 20)):
        knots = np.linspace(lo[axis], hi[axis], count)
        slopes = knots[:-1] + knots[1:]
        changes = np.empty(count, dtype=np.float64)
        changes[0] = slopes[0] - 2.0 * lo[axis]
        changes[1:-1] = np.diff(slopes)
        changes[-1] = 2.0 * hi[axis] - slopes[-1]
        for knot, change in zip(knots, changes):
            W0[row, axis] = 1.0
            b0[row] = -knot
            q_coefficients[row] = change
            row += 1

    # Direct algebraic conversion of the geometric components.
    for j, (center, radius) in enumerate(zip(ball_centers, radii)):
        W1[j] = -q_coefficients
        W1[j, :3] += 2.0 * center
        b1[j] = (radius ** 2 - np.dot(center, center)
                 - q_constant - 1.2 * center.sum())
        W2[0, j] = 1.0

    return {
        'layers.0.weight': W0.astype(np.float32),
        'layers.0.bias': b0.astype(np.float32),
        'layers.1.weight': W1.astype(np.float32),
        'layers.1.bias': b1.astype(np.float32),
        'layers.2.weight': W2.astype(np.float32),
        'layers.2.bias': b2.astype(np.float32),
    }
