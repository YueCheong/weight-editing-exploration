import numpy as np
from scipy.spatial import cKDTree, Delaunay


def build(points):
    # Deterministic geometric construction; no random numbers or neural fitting.
    p = np.asarray(points, dtype=np.float64)
    if p.shape != (2048, 3) or not np.all(np.isfinite(p)):
        raise ValueError('Expected a finite (2048, 3) point array')
    p = p[np.lexsort((p[:, 2], p[:, 1], p[:, 0]))].copy()
    n = len(p)
    lo = p.min(axis=0)
    hi = p.max(axis=0)
    span = hi - lo
    diagonal = float(np.linalg.norm(span))
    if diagonal <= 0.0 or np.any(span <= 0.0):
        raise ValueError('The cloud must span three dimensions')
    tiny = 1.0e-12 * diagonal
    tree = cKDTree(p)

    # Local geometric covariance normals.
    distances, neighbors = tree.query(p, k=19)
    bandwidth = np.maximum(distances[:, -1], tiny)
    weights = np.exp(-2.0 * (distances / bandwidth[:, None]) ** 2)
    weights /= weights.sum(axis=1, keepdims=True)
    patches = p[neighbors]
    means = np.sum(weights[:, :, None] * patches, axis=1)
    centered = patches - means[:, None, :]
    covariance = np.einsum('nk,nki,nkj->nij', weights, centered, centered)
    _, eigenvectors = np.linalg.eigh(covariance)
    normals = eigenvectors[:, :, 0].copy()

    # A spanning forest propagates normal signs. Edge costs describe only
    # geometric normal agreement and tangency, never a neural prediction.
    source = np.repeat(np.arange(n), neighbors.shape[1] - 1)
    destination = neighbors[:, 1:].reshape(-1)
    edges = p[destination] - p[source]
    lengths = np.maximum(np.linalg.norm(edges, axis=1), tiny)
    directions = edges / lengths[:, None]
    agreement = np.abs(np.sum(normals[source] * normals[destination], axis=1))
    tangent_a = np.sum(normals[source] * directions, axis=1)
    tangent_b = np.sum(normals[destination] * directions, axis=1)
    costs = 1.0 - agreement + 0.5 * (tangent_a ** 2 + tangent_b ** 2)
    edge_order = np.lexsort((destination, source, costs))
    parent = np.arange(n)
    sizes = np.ones(n, dtype=np.int64)
    adjacency = [[] for _ in range(n)]

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = int(parent[i])
        return i

    joined = 0
    for e in edge_order:
        i = int(source[e])
        j = int(destination[e])
        ri = root(i)
        rj = root(j)
        if ri == rj:
            continue
        if sizes[ri] < sizes[rj]:
            ri, rj = rj, ri
        parent[rj] = ri
        sizes[ri] += sizes[rj]
        adjacency[i].append(j)
        adjacency[j].append(i)
        joined += 1
        if joined == n - 1:
            break

    signs = np.zeros(n, dtype=np.float64)
    for start in range(n):
        if signs[start] != 0.0:
            continue
        signs[start] = 1.0
        stack = [start]
        component = []
        while stack:
            i = stack.pop()
            component.append(i)
            for j in adjacency[i]:
                if signs[j] == 0.0:
                    same = float(np.dot(normals[i], normals[j])) >= 0.0
                    signs[j] = signs[i] if same else -signs[i]
                    stack.append(j)
        ids = np.asarray(component, dtype=np.int64)
        area = np.maximum(distances[ids, -1], tiny) ** 2
        centroid = np.sum(area[:, None] * p[ids], axis=0) / area.sum()
        oriented = normals[ids] * signs[ids, None]
        flux = np.sum(area * np.sum(oriented * (p[ids] - centroid), axis=1))
        if flux < 0.0:
            signs[ids] *= -1.0
    normals *= signs[:, None]

    # Explicit tetrahedral circumcenters, using cross products rather than
    # any coefficient-fitting system. These are Voronoi vertices.
    tetrahedra = Delaunay(p, qhull_options='Qbb Qc Qz Q12').simplices
    vertices = p[tetrahedra]
    u = vertices[:, 1] - vertices[:, 0]
    v = vertices[:, 2] - vertices[:, 0]
    w = vertices[:, 3] - vertices[:, 0]
    vxw = np.cross(v, w)
    wxu = np.cross(w, u)
    uxv = np.cross(u, v)
    determinant = np.sum(u * vxw, axis=1)
    regular = np.abs(determinant) > 1.0e-12 * diagonal ** 3
    tetrahedra = tetrahedra[regular]
    base = vertices[regular, 0]
    u2 = np.sum(u[regular] ** 2, axis=1)
    v2 = np.sum(v[regular] ** 2, axis=1)
    w2 = np.sum(w[regular] ** 2, axis=1)
    offset = (u2[:, None] * vxw[regular]
              + v2[:, None] * wxu[regular]
              + w2[:, None] * uxv[regular])
    offset /= 2.0 * determinant[regular, None]
    centers = base + offset
    radii2 = np.sum(offset ** 2, axis=1)
    radii = np.sqrt(radii2)
    signed = np.sum((centers[:, None, :] - p[tetrahedra])
                    * normals[tetrahedra], axis=2)
    interior = np.all(np.isfinite(centers), axis=1)
    interior &= np.all(centers >= lo, axis=1)
    interior &= np.all(centers <= hi, axis=1)
    interior &= radii > tiny
    interior &= np.max(signed, axis=1) <= 0.1 * radii
    interior &= np.mean(signed, axis=1) < -0.25 * radii
    centers = centers[interior]
    radii2 = radii2[interior]
    tetrahedra = tetrahedra[interior]

    # An interior pole is the farthest admitted Voronoi vertex incident to
    # a surface sample. This comparison defines a geometric quantity.
    pole = np.full(n, -1, dtype=np.int64)
    pole_distance2 = np.full(n, -1.0)
    for t in range(len(tetrahedra)):
        for vertex in tetrahedra[t]:
            vertex = int(vertex)
            if radii2[t] > pole_distance2[vertex]:
                pole_distance2[vertex] = radii2[t]
                pole[vertex] = t
    pool = np.empty_like(p)
    available = pole >= 0
    pool[available] = centers[pole[available]]

    # Missing poles use the explicit empty-ball bound along the estimated
    # inward normal: r <= ||q-p||² / (-2 n dot (q-p)).
    for i in np.flatnonzero(~available):
        normal = normals[i]
        ray_limit = float('inf')
        for axis in range(3):
            if normal[axis] > 1.0e-12:
                ray_limit = min(ray_limit, (p[i, axis] - lo[axis]) / normal[axis])
            elif normal[axis] < -1.0e-12:
                ray_limit = min(ray_limit, (hi[axis] - p[i, axis]) / (-normal[axis]))
        differences = p - p[i]
        denominator = -2.0 * np.sum(differences * normal, axis=1)
        facing = denominator > tiny
        if np.any(facing):
            squared = np.sum(differences[facing] ** 2, axis=1)
            ray_limit = min(ray_limit, float(np.min(squared / denominator[facing])))
        ray_limit = max(0.0, ray_limit)
        pool[i] = p[i] - ray_limit * normal

    # Exactly six prescribed median subdivisions, with no resolution search
    # or reconstruction-error evaluation. Each leaf supplies its middle row.
    groups = [np.arange(n)]
    for _ in range(6):
        next_groups = []
        for ids in groups:
            axis = int(np.argmax(np.ptp(pool[ids], axis=0)))
            ordered = ids[np.argsort(pool[ids, axis], kind='mergesort')]
            middle = len(ordered) // 2
            next_groups.append(ordered[:middle])
            next_groups.append(ordered[middle:])
        groups = next_groups
    selected = np.asarray([ids[len(ids) // 2] for ids in groups])
    ball_centers = pool[selected]
    ball_radii = tree.query(ball_centers, k=1)[0]
    box_clearance = np.min(np.minimum(ball_centers - lo, hi - ball_centers), axis=1)
    ball_radii = np.maximum(0.0, np.minimum(ball_radii, box_clearance))

    # Analytical compiler. For each coordinate, twenty tangent supports
    # give q(t)=2*a*t-a²+2*h*sum_k ReLU(t-a-(k+1/2)*h).
    # At c, q(c)=c²-delta(c)². The correction below makes each ball's
    # second-layer preactivation equal r² at its own center.
    w0 = np.zeros((64, 3), dtype=np.float64)
    b0 = np.zeros(64, dtype=np.float64)
    w1 = np.zeros((64, 64), dtype=np.float64)
    b1 = np.zeros(64, dtype=np.float64)
    w2 = np.ones((1, 64), dtype=np.float64)
    threshold = 1.0e-6 * diagonal ** 2
    b2 = np.asarray([-threshold], dtype=np.float64)
    a = lo - 0.03 * span
    b = hi + 0.03 * span
    h = (b - a) / 19.0

    for axis in range(3):
        start = 21 * axis
        w0[start, axis] = 1.0
        w0[start + 1, axis] = -1.0
        for k in range(19):
            row = start + 2 + k
            w0[row, axis] = 1.0
            b0[row] = -(a[axis] + (k + 0.5) * h[axis])

    for j in range(64):
        c = ball_centers[j]
        r = float(ball_radii[j])
        if r * r <= threshold:
            continue
        nearest_support = np.clip(np.floor((c - a) / h + 0.5), 0.0, 19.0)
        delta = c - (a + h * nearest_support)
        linear = 2.0 * (c - a)
        for axis in range(3):
            start = 21 * axis
            w1[j, start] = linear[axis]
            w1[j, start + 1] = -linear[axis]
            w1[j, start + 2:start + 21] = -2.0 * h[axis]
        b1[j] = r * r - np.dot(c, c) + np.dot(a, a) - np.dot(delta, delta)

    return {
        'layers.0.weight': w0.astype(np.float32),
        'layers.0.bias': b0.astype(np.float32),
        'layers.1.weight': w1.astype(np.float32),
        'layers.1.bias': b1.astype(np.float32),
        'layers.2.weight': w2.astype(np.float32),
        'layers.2.bias': b2.astype(np.float32),
    }
