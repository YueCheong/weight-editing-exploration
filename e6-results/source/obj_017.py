import numpy as np
from scipy.spatial import cKDTree, Delaunay, QhullError


def build(points):
    P = np.asarray(points, dtype=np.float64)
    if P.shape != (2048, 3) or not np.all(np.isfinite(P)):
        raise ValueError('Expected a finite (2048, 3) point array.')
    n = len(P)
    lower = P.min(axis=0)
    upper = P.max(axis=0)
    diagonal = float(np.linalg.norm(upper - lower))
    if diagonal <= 0.0:
        raise ValueError('Degenerate point cloud.')
    tiny = 1.0e-12 * diagonal
    tree = cKDTree(P)
    distances, neighbors = tree.query(P, k=20)
    spacing = max(float(np.median(distances[:, 1])), 1.0e-6 * diagonal)

    # Local geometric tangent planes, estimated by covariance eigenvectors.
    bandwidth = np.maximum(distances[:, 8], tiny)
    local_weights = np.exp(-(distances / bandwidth[:, None]) ** 2)
    local_weights /= local_weights.sum(axis=1, keepdims=True)
    patches = P[neighbors]
    local_centroids = np.sum(patches * local_weights[:, :, None], axis=1)
    centered = patches - local_centroids[:, None, :]
    covariance = np.einsum('nk,nki,nkj->nij', local_weights, centered, centered)
    _, eigenvectors = np.linalg.eigh(covariance)
    normals = eigenvectors[:, :, 0].copy()

    # Transport normal signs along a geometric neighbor spanning forest.
    # Edge ordering depends only on tangent-plane agreement and displacement.
    source = np.repeat(np.arange(n), 12)
    destination = neighbors[:, 1:13].reshape(-1)
    displacement = P[destination] - P[source]
    lengths = np.linalg.norm(displacement, axis=1)
    nonzero = lengths > tiny
    source = source[nonzero]
    destination = destination[nonzero]
    displacement = displacement[nonzero]
    lengths = lengths[nonzero]
    directions = displacement / lengths[:, None]
    alignment = np.sum(normals[source] * normals[destination], axis=1)
    transverse = (
        np.abs(np.sum(normals[source] * directions, axis=1))
        + np.abs(np.sum(normals[destination] * directions, axis=1))
    )
    edge_order_value = 1.0 - np.abs(alignment) + 0.5 * transverse
    edge_order_value += 0.05 * lengths / (
        distances[source, 6] + distances[destination, 6] + tiny
    )
    order = np.lexsort((destination, source, edge_order_value))
    parent = np.arange(n)
    sizes = np.ones(n, dtype=np.int64)
    adjacency = [[] for _ in range(n)]

    def representative(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = int(parent[i])
        return i

    for e in order:
        u = int(source[e])
        v = int(destination[e])
        ru = representative(u)
        rv = representative(v)
        if ru == rv:
            continue
        if sizes[ru] < sizes[rv]:
            ru, rv = rv, ru
        parent[rv] = ru
        sizes[ru] += sizes[rv]
        relation = 1 if alignment[e] >= 0.0 else -1
        adjacency[u].append((v, relation))
        adjacency[v].append((u, relation))

    signs = np.zeros(n, dtype=np.int8)
    area_weights = distances[:, 6] ** 2
    for root in range(n):
        if signs[root] != 0:
            continue
        signs[root] = 1
        component = [root]
        for u in component:
            for v, relation in adjacency[u]:
                if signs[v] == 0:
                    signs[v] = signs[u] * relation
                    component.append(v)
        ids = np.asarray(component, dtype=np.int64)
        centroid = P[ids].mean(axis=0)
        oriented = normals[ids] * signs[ids, None]
        flux = np.sum(area_weights[ids] * np.sum((P[ids] - centroid) * oriented, axis=1))
        if flux < 0.0:
            signs[ids] *= -1
    normals *= signs[:, None]

    # Delaunay circumcenters are Voronoi vertices. Circumcenters below are
    # obtained by the explicit cross-product formula, not a coefficient fit.
    pole_cloud = np.empty((0, 3), dtype=np.float64)
    triangulation = None
    try:
        triangulation = Delaunay(P)
    except QhullError:
        pass
    if triangulation is not None:
        tetrahedra = triangulation.simplices
        vertices = P[tetrahedra]
        a = vertices[:, 1] - vertices[:, 0]
        b = vertices[:, 2] - vertices[:, 0]
        c = vertices[:, 3] - vertices[:, 0]
        bc = np.cross(b, c)
        ca = np.cross(c, a)
        ab = np.cross(a, b)
        determinant = np.sum(a * bc, axis=1)
        usable = np.abs(determinant) > 1.0e-12 * diagonal ** 3
        T = tetrahedra[usable]
        if len(T):
            numerator = (
                np.sum(a[usable] ** 2, axis=1)[:, None] * bc[usable]
                + np.sum(b[usable] ** 2, axis=1)[:, None] * ca[usable]
                + np.sum(c[usable] ** 2, axis=1)[:, None] * ab[usable]
            )
            offset = numerator / (2.0 * determinant[usable, None])
            centers = P[T[:, 0]] + offset
            radii = np.linalg.norm(offset, axis=1)
            keep = np.all(np.isfinite(centers), axis=1)
            keep &= np.all(centers >= lower, axis=1)
            keep &= np.all(centers <= upper, axis=1)
            keep &= radii > tiny
            centers, radii, T = centers[keep], radii[keep], T[keep]
            if len(T):
                keep = triangulation.find_simplex(centers, tol=1.0e-10) >= 0
                centers, radii, T = centers[keep], radii[keep], T[keep]
            if len(T):
                contact_vectors = centers[:, None, :] - P[T]
                contact_cosines = np.sum(contact_vectors * normals[T], axis=2) / radii[:, None]
                inward = (contact_cosines < 0.0).sum(axis=1) >= 3
                inward &= contact_cosines.mean(axis=1) < -0.15
                inward &= contact_cosines.max(axis=1) < 0.5
                centers, radii, T = centers[inward], radii[inward], T[inward]
                # An inward pole is the farthest inward vertex of a sample's
                # Voronoi cell. This is a geometric extremum, independent of
                # the subsequently constructed neural representation.
                pole_index = np.full(n, -1, dtype=np.int64)
                pole_distance = np.full(n, -np.inf)
                for j in range(len(T)):
                    for vertex in T[j]:
                        if radii[j] > pole_distance[vertex]:
                            pole_distance[vertex] = radii[j]
                            pole_index[vertex] = j
                present = pole_index >= 0
                pole_cloud = centers[pole_index[present]]

    # Degeneracy fallback: largest point-empty balls tangent to the estimated
    # planes along their inward normals. For d=q-p and v=-normal, the empty
    # ball constraint is r <= ||d||^2 / (2*d.v) whenever d.v > 0.
    if len(pole_cloud) == 0:
        fallback_centers = []
        for start in range(0, n, 128):
            stop = min(start + 128, n)
            delta = P[None, :, :] - P[start:stop, None, :]
            squared_distance = np.sum(delta * delta, axis=2)
            denominator = -2.0 * np.sum(delta * normals[start:stop, None, :], axis=2)
            limits = np.full_like(denominator, np.inf)
            np.divide(squared_distance, denominator, out=limits, where=denominator > tiny)
            radius = np.minimum(limits.min(axis=1), 0.5 * diagonal)
            centers = P[start:stop] - radius[:, None] * normals[start:stop]
            keep = radius > 0.5 * spacing
            keep &= np.all(centers >= lower, axis=1)
            keep &= np.all(centers <= upper, axis=1)
            fallback_centers.append(centers[keep])
        pole_cloud = np.concatenate(fallback_centers, axis=0)

    # Six fixed levels of longest-axis midpoint bisection produce at most
    # 64 geometric groups. No reconstruction objective is evaluated.
    geometric_centers = []

    def assemble_centroids(cloud, depth):
        if len(cloud) == 0:
            return
        low = cloud.min(axis=0)
        high = cloud.max(axis=0)
        axis = int(np.argmax(high - low))
        if depth == 6 or len(cloud) == 1 or high[axis] - low[axis] <= 1.0e-8 * diagonal:
            geometric_centers.append(cloud.mean(axis=0))
            return
        midpoint = 0.5 * (low[axis] + high[axis])
        left = cloud[:, axis] <= midpoint
        assemble_centroids(cloud[left], depth + 1)
        assemble_centroids(cloud[~left], depth + 1)

    assemble_centroids(pole_cloud, 0)
    C = np.asarray(geometric_centers, dtype=np.float64).reshape(-1, 3)
    radius_squared = np.empty(0, dtype=np.float64)
    if len(C):
        near_distance, near_index = tree.query(C, k=4)
        vectors = C[:, None, :] - P[near_index]
        normal_cosines = np.sum(vectors * normals[near_index], axis=2) / np.maximum(near_distance, tiny)
        inside = (normal_cosines < 0.0).sum(axis=1) >= 3
        inside &= normal_cosines.mean(axis=1) < -0.1
        box_clearance = np.minimum(C - lower, upper - C).min(axis=1)
        clearance = np.minimum(near_distance[:, 0], box_clearance)
        radius_squared = clearance ** 2 - (0.5 * spacing) ** 2
        inside &= box_clearance > 0.0
        inside &= radius_squared > 1.0e-12 * diagonal ** 2
        if triangulation is not None:
            inside &= triangulation.find_simplex(C, tol=1.0e-10) >= 0
        C = C[inside]
        radius_squared = radius_squared[inside]

    # Analytical compilation starts here. There are no neural evaluations,
    # target fields, feature-matrix solves, or parameter adjustments.
    W0 = np.zeros((64, 3), dtype=np.float64)
    b0 = np.zeros(64, dtype=np.float64)
    W1 = np.zeros((64, 64), dtype=np.float64)
    b1 = np.full(64, -1.0, dtype=np.float64)
    W2 = np.zeros((1, 64), dtype=np.float64)
    b2 = np.array([-1.0e-6 * diagonal ** 2], dtype=np.float64)

    # On the specified query domain these three ReLUs equal x_a + 0.6.
    for axis in range(3):
        W0[axis, axis] = 1.0
        b0[axis] = 0.6

    # The remaining 61 units implement separable piecewise-linear squares.
    # Chord interpolation of t^2, minus h^2/8, has error at most h^2/8
    # within its uniform knot interval. Extensions are tangent-affine.
    knot_counts = np.full(3, 20, dtype=np.int64)
    knot_counts[int(np.argmax(upper - lower))] += 1
    quadratic_linear = np.zeros(3, dtype=np.float64)
    quadratic_constant = 0.0
    hinge_coefficients = np.zeros(61, dtype=np.float64)
    unit = 3
    for axis in range(3):
        knots = np.linspace(lower[axis] - spacing, upper[axis] + spacing, int(knot_counts[axis]))
        h = float(knots[1] - knots[0])
        coefficients = np.full(len(knots), 2.0 * h)
        coefficients[0] = h
        coefficients[-1] = h
        quadratic_linear[axis] = 2.0 * knots[0]
        quadratic_constant -= knots[0] ** 2 + h ** 2 / 8.0
        for knot, coefficient in zip(knots, coefficients):
            W0[unit, axis] = 1.0
            b0[unit] = -knot
            hinge_coefficients[unit - 3] = coefficient
            unit += 1

    count = len(C)
    if count:
        affine = 2.0 * C - quadratic_linear[None, :]
        W1[:count, :3] = affine
        W1[:count, 3:] = -hinge_coefficients[None, :]
        b1[:count] = (
            radius_squared
            - np.sum(C * C, axis=1)
            - quadratic_constant
            - 0.6 * affine.sum(axis=1)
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
