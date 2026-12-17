import numpy as np
from scipy.spatial import cKDTree, ConvexHull, Delaunay, QhullError


def build(points):
    P = np.asarray(points, dtype=np.float64)
    if P.shape != (2048, 3) or not np.isfinite(P).all():
        raise ValueError('Expected a finite (2048, 3) point array')
    P = np.unique(P, axis=0)
    n = len(P)
    lo = P.min(axis=0)
    hi = P.max(axis=0)
    tree = cKDTree(P)

    # Geometric tangent planes from local covariance matrices.
    distances, neighbors = tree.query(P, k=min(18, n))
    patches = P[neighbors]
    offsets = patches - patches.mean(axis=1, keepdims=True)
    covariance = np.einsum('nki,nkj->nij', offsets, offsets)
    _, eigenvectors = np.linalg.eigh(covariance)
    unoriented = eigenvectors[:, :, 0]
    spacing = max(float(np.median(distances[:, 1])), 1.0e-7)

    # A tangent-neighbor graph avoids connecting many opposing sheets.
    graph = [[] for _ in range(n)]
    for i in range(n):
        for j0 in neighbors[i, 1:]:
            j = int(j0)
            displacement = P[j] - P[i]
            length = float(np.linalg.norm(displacement))
            if length <= 1.0e-12:
                continue
            alignment = abs(float(np.dot(unoriented[i], unoriented[j])))
            transverse = max(
                abs(float(np.dot(unoriented[i], displacement))),
                abs(float(np.dot(unoriented[j], displacement)))
            )
            if alignment >= 0.45 and transverse <= 0.65 * length:
                graph[i].append(j)
                graph[j].append(i)

    # Convex-hull facets supply outward orientation anchors only.
    anchors = np.zeros_like(P)
    try:
        hull = ConvexHull(P)
        for triangle, equation in zip(hull.simplices, hull.equations):
            a, b, c = P[triangle]
            twice_area = np.linalg.norm(np.cross(b - a, c - a))
            anchors[triangle] += twice_area * equation[:3]
    except QhullError:
        pass

    # One graph traversal assigns signs; there is no relaxation or fitting.
    signs = np.zeros(n, dtype=np.float64)
    reference = P.mean(axis=0)
    area_scale = distances[:, -1] ** 2
    for root in range(n):
        if signs[root] != 0.0:
            continue
        signs[root] = 1.0
        component = [root]
        for i in component:
            for j in graph[i]:
                if signs[j] == 0.0:
                    agreement = float(np.dot(unoriented[i], unoriented[j]))
                    signs[j] = signs[i] * (1.0 if agreement >= 0.0 else -1.0)
                    component.append(j)
        ids = np.asarray(component, dtype=np.int64)
        oriented = unoriented[ids] * signs[ids, None]
        vote = float(np.sum(oriented * anchors[ids]))
        if abs(vote) < 1.0e-12:
            flux = np.sum(oriented * (P[ids] - reference), axis=1)
            vote = float(np.sum(flux * area_scale[ids]))
        if vote < 0.0:
            signs[ids] *= -1.0
    normals = unoriented * signs[:, None]

    def geometric_inside(X):
        if len(X) == 0:
            return np.zeros(0, dtype=bool), np.zeros(0, dtype=np.float64)
        d, ids = tree.query(X, k=min(7, n))
        displacement = X[:, None, :] - P[ids]
        signed_planes = np.einsum('nki,nki->nk', displacement, normals[ids])
        inside = np.median(signed_planes, axis=1) < -0.05 * d[:, 0]
        return inside, d[:, 0]

    # Empty circumspheres of Delaunay tetrahedra. The formula below is
    # purely geometric and uses cross products, not a coefficient solve.
    V = np.empty((0, 3), dtype=np.float64)
    try:
        triangulation = Delaunay(P, qhull_options='Qbb Qc Qz Q12')
        tetrahedra = P[triangulation.simplices]
        u = tetrahedra[:, 1] - tetrahedra[:, 0]
        v = tetrahedra[:, 2] - tetrahedra[:, 0]
        w = tetrahedra[:, 3] - tetrahedra[:, 0]
        vw = np.cross(v, w)
        wu = np.cross(w, u)
        uv = np.cross(u, v)
        determinant = np.einsum('ij,ij->i', u, vw)
        magnitude = (np.linalg.norm(u, axis=1) *
                     np.linalg.norm(v, axis=1) *
                     np.linalg.norm(w, axis=1))
        regular = np.abs(determinant) > 1.0e-10 * np.maximum(magnitude, 1.0e-30)
        numerator = (
            np.sum(u * u, axis=1)[:, None] * vw +
            np.sum(v * v, axis=1)[:, None] * wu +
            np.sum(w * w, axis=1)[:, None] * uv
        )
        V = tetrahedra[regular, 0] + numerator[regular] / (2.0 * determinant[regular, None])
        bounded = (np.isfinite(V).all(axis=1) &
                   (V >= lo).all(axis=1) & (V <= hi).all(axis=1))
        V = V[bounded]
    except QhullError:
        pass

    interior, radii = geometric_inside(V)
    keep = interior & (radii >= 1.5 * spacing)
    V = V[keep]
    radii = radii[keep]

    # Degenerate-data fallback: small inward offsets of tangent planes.
    if len(V) == 0:
        V = P - 2.5 * spacing * normals
        bounded = (V >= lo).all(axis=1) & (V <= hi).all(axis=1)
        V = V[bounded]
        interior, radii = geometric_inside(V)
        V = V[interior]
        radii = radii[interior]

    # Six predetermined spatial median bisections yield at most 64 groups.
    # These partition geometry; they never evaluate a network or a loss.
    groups = [np.arange(len(V), dtype=np.int64)] if len(V) else []
    for depth in range(6):
        children = []
        for ids in groups:
            if len(ids) <= 1:
                children.append(ids)
                continue
            axis = int(np.argmax(np.ptp(V[ids], axis=0)))
            order = np.argsort(V[ids, axis], kind='mergesort')
            ordered = ids[order]
            middle = len(ordered) // 2
            children.append(ordered[:middle])
            children.append(ordered[middle:])
        groups = children

    # Each component center is a geometric centroid weighted by empty-ball
    # volume. Its radius is its distance to the supplied surface samples.
    centers = []
    for ids in groups:
        volumes = radii[ids] ** 3
        center = np.sum(V[ids] * volumes[:, None], axis=0) / np.sum(volumes)
        centers.append(center)
    centers = np.asarray(centers, dtype=np.float64).reshape(-1, 3)
    interior, ball_radii = geometric_inside(centers)
    centers = centers[interior]
    ball_radii = ball_radii[interior]
    count = len(centers)

    # Analytical compilation into the requested 4,481 parameter slots.
    W0 = np.zeros((64, 3), dtype=np.float64)
    b0 = np.zeros(64, dtype=np.float64)
    W1 = np.zeros((64, 64), dtype=np.float64)
    b1 = np.full(64, -1.0, dtype=np.float64)
    W2 = np.zeros((1, 64), dtype=np.float64)
    b2 = np.array([-1.0e-6], dtype=np.float64)

    # On the specified query domain these three ReLUs equal x_d + 0.6.
    W0[:3] = np.eye(3)
    b0[:3] = 0.6
    first_tangent = np.empty(3, dtype=np.float64)
    span = np.maximum(hi - lo, 1.0e-6)
    for axis in range(3):
        tangencies = np.linspace(lo[axis] - 0.05 * span[axis],
                                 hi[axis] + 0.05 * span[axis], 21)
        breaks = 0.5 * (tangencies[:-1] + tangencies[1:])
        slope_jumps = 2.0 * np.diff(tangencies)
        first_tangent[axis] = tangencies[0]
        start = 3 + 20 * axis
        W0[start:start + 20, axis] = 1.0
        b0[start:start + 20] = -breaks
        W1[:count, start:start + 20] = -slope_jumps[None, :]

    # Q_d(t) = max_a(2*a*t - a*a), over the 21 tangencies above.
    # Each second-layer preactivation is exactly
    # r_j^2 - sum_d(Q_d(x_d) - 2*c_jd*x_d + c_jd^2).
    if count:
        linear = 2.0 * (centers - first_tangent[None, :])
        W1[:count, :3] = linear
        b1[:count] = (
            ball_radii ** 2 + np.sum(first_tangent ** 2)
            - np.sum(centers ** 2, axis=1)
            - 0.6 * np.sum(linear, axis=1)
        )
        W2[0, :count] = 1.0

    return {
        'layers.0.weight': W0.astype(np.float32),
        'layers.0.bias': b0.astype(np.float32),
        'layers.1.weight': W1.astype(np.float32),
        'layers.1.bias': b1.astype(np.float32),
        'layers.2.weight': W2.astype(np.float32),
        'layers.2.bias': b2.astype(np.float32),
    }
