import math
import numpy as np
from scipy.spatial import cKDTree, Delaunay


def build(points):
    P = np.array(points, dtype=np.float64, copy=True)
    if P.shape != (2048, 3) or not np.all(np.isfinite(P)):
        raise ValueError('Expected a finite (2048, 3) point array.')
    n = len(P)
    lo = P.min(axis=0)
    hi = P.max(axis=0)
    span = hi - lo
    if np.any(span <= 0.0):
        raise ValueError('The cloud must span three dimensions.')

    # Geometry only: local tangent normals and surface-area quadrature.
    tree = cKDTree(P)
    distances, neighbors = tree.query(P, k=25)
    spacing = max(float(np.median(distances[:, 1])), 1.0e-8)
    local_radius = np.maximum(distances[:, 12], spacing)
    area = math.pi * local_radius**2 / 12.0
    patch = P[neighbors[:, :13]]
    bandwidth = np.maximum(distances[:, 8], spacing)
    patch_mass = np.exp(-(distances[:, :13] / bandwidth[:, None])**2)
    patch_total = patch_mass.sum(axis=1)
    patch_center = np.sum(patch * patch_mass[:, :, None], axis=1)
    patch_center /= patch_total[:, None]
    offsets = patch - patch_center[:, None, :]
    covariance = np.einsum('ni,nij,nik->njk', patch_mass, offsets, offsets)
    covariance /= patch_total[:, None, None]
    _, eigenvectors = np.linalg.eigh(covariance)
    normals = eigenvectors[:, :, 0].copy()

    # A geometric spanning forest propagates tangent-normal orientation.
    edge_set = set()
    for i in range(n):
        for j0 in neighbors[i, 1:]:
            j = int(j0)
            edge_set.add((min(i, j), max(i, j)))
    edges = np.asarray(sorted(edge_set), dtype=np.int64)
    ei, ej = edges[:, 0], edges[:, 1]
    edge_vector = P[ej] - P[ei]
    edge_length = np.maximum(np.linalg.norm(edge_vector, axis=1), 1.0e-15)
    edge_direction = edge_vector / edge_length[:, None]
    normal_agreement = np.abs(np.einsum('ij,ij->i', normals[ei], normals[ej]))
    across_i = np.einsum('ij,ij->i', normals[ei], edge_direction)
    across_j = np.einsum('ij,ij->i', normals[ej], edge_direction)
    edge_cost = 1.0 - np.minimum(normal_agreement, 1.0)
    edge_cost += 1.5 * (across_i**2 + across_j**2)
    edge_cost += 0.01 * edge_length / (local_radius[ei] + local_radius[ej])

    parent = list(range(n))
    rank = [0] * n
    adjacency = [[] for _ in range(n)]

    def find_root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    accepted = 0
    for e0 in np.argsort(edge_cost, kind='mergesort'):
        e = int(e0)
        i, j = int(ei[e]), int(ej[e])
        ri, rj = find_root(i), find_root(j)
        if ri == rj:
            continue
        if rank[ri] < rank[rj]:
            ri, rj = rj, ri
        parent[rj] = ri
        if rank[ri] == rank[rj]:
            rank[ri] += 1
        adjacency[i].append(j)
        adjacency[j].append(i)
        accepted += 1
        if accepted == n - 1:
            break

    visited = np.zeros(n, dtype=bool)
    for root in range(n):
        if visited[root]:
            continue
        visited[root] = True
        stack = [root]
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
        component_center = np.sum(P[ids] * area[ids, None], axis=0) / area[ids].sum()
        flux = np.sum(area[ids] * np.einsum(
            'ij,ij->i', normals[ids], P[ids] - component_center))
        if flux < 0.0:
            normals[ids] *= -1.0

    # Approximate oriented solid-angle integral, used only for geometry.
    def winding(locations):
        locations = np.asarray(locations, dtype=np.float64).reshape(-1, 3)
        result = np.empty(len(locations), dtype=np.float64)
        floor = (0.1 * spacing)**2
        for start in range(0, len(locations), 128):
            stop = min(start + 128, len(locations))
            vectors = P[None, :, :] - locations[start:stop, None, :]
            squared = np.einsum('bni,bni->bn', vectors, vectors)
            squared = np.maximum(squared, floor)
            numerator = np.einsum('bni,ni->bn', vectors, normals)
            result[start:stop] = np.sum(
                numerator * area[None, :] / (squared * np.sqrt(squared)),
                axis=1) / (4.0 * math.pi)
        return result

    # Delaunay circumcenters are Voronoi vertices. The cross-product
    # expression below is the explicit tetrahedral circumcenter formula.
    triangulation = Delaunay(P, qhull_options='Qbb Qc Qz Q12')
    tetrahedra = np.asarray(triangulation.simplices, dtype=np.int64)
    base = P[tetrahedra[:, 0]]
    u = P[tetrahedra[:, 1]] - base
    v = P[tetrahedra[:, 2]] - base
    w = P[tetrahedra[:, 3]] - base
    determinant = np.einsum('ij,ij->i', u, np.cross(v, w))
    determinant_scale = (np.linalg.norm(u, axis=1)
                         * np.linalg.norm(v, axis=1)
                         * np.linalg.norm(w, axis=1))
    regular = np.abs(determinant) > 1.0e-12 * np.maximum(determinant_scale, 1.0e-30)
    tetrahedra = tetrahedra[regular]
    base = base[regular]
    u, v, w = u[regular], v[regular], w[regular]
    determinant = determinant[regular]
    numerator = (
        np.sum(u*u, axis=1)[:, None] * np.cross(v, w)
        + np.sum(v*v, axis=1)[:, None] * np.cross(w, u)
        + np.sum(w*w, axis=1)[:, None] * np.cross(u, v))
    circum_offset = numerator / (2.0 * determinant[:, None])
    vertices = base + circum_offset
    circumradius = np.linalg.norm(circum_offset, axis=1)
    bounded = (np.all(np.isfinite(vertices), axis=1)
               & np.isfinite(circumradius)
               & np.all(vertices > lo, axis=1)
               & np.all(vertices < hi, axis=1)
               & (circumradius > spacing))
    vertices = vertices[bounded]
    circumradius = circumradius[bounded]
    tetrahedra = tetrahedra[bounded]
    interior = winding(vertices) > 0.5
    vertices = vertices[interior]
    circumradius = circumradius[interior]
    tetrahedra = tetrahedra[interior]

    # Each surface vertex contributes its farthest incident interior
    # Voronoi vertex: an estimated inward pole, not a neural parameter fit.
    pole_for_point = np.full(n, -1, dtype=np.int64)
    for t0 in np.argsort(circumradius, kind='mergesort'):
        t = int(t0)
        pole_for_point[tetrahedra[t]] = t
    sites = P - 0.5 * local_radius[:, None] * normals
    has_pole = pole_for_point >= 0
    sites[has_pole] = vertices[pole_for_point[has_pole]]
    sites, inverse = np.unique(sites, axis=0, return_inverse=True)
    site_mass = np.bincount(inverse, weights=area, minlength=len(sites))
    interior = winding(sites) > 0.5
    sites, site_mass = sites[interior], site_mass[interior]

    # Six levels of spatial subdivision produce at most 64 geometric
    # groups. There is no reassignment, refinement, or network evaluation.
    groups = []

    def subdivide(ids, depth):
        if depth == 6 or len(ids) <= 1:
            groups.append(ids)
            return
        axis = int(np.argmax(np.ptp(sites[ids], axis=0)))
        order = np.argsort(sites[ids, axis], kind='mergesort')
        ordered = ids[order]
        cumulative = np.cumsum(site_mass[ordered])
        cut = int(np.searchsorted(cumulative, 0.5 * cumulative[-1], side='left')) + 1
        cut = min(max(cut, 1), len(ordered) - 1)
        subdivide(ordered[:cut], depth + 1)
        subdivide(ordered[cut:], depth + 1)

    if len(sites):
        subdivide(np.arange(len(sites), dtype=np.int64), 0)
    centers_list = []
    for ids in groups:
        mass = site_mass[ids]
        centers_list.append(np.sum(sites[ids] * mass[:, None], axis=0) / mass.sum())
    centers = np.asarray(centers_list, dtype=np.float64).reshape(-1, 3)
    if len(centers):
        clearance = tree.query(centers, k=1)[0]
        box_clearance = np.min(np.minimum(centers - lo, hi - centers), axis=1)
        radii = np.minimum(clearance, box_clearance) - 0.20 * spacing
        interior = (winding(centers) > 0.5) & (radii > spacing)
        centers, radii = centers[interior], radii[interior]
    else:
        radii = np.empty(0, dtype=np.float64)

    # Analytical compilation begins here. All coefficients below follow
    # directly from the ball geometry and a fixed polygonal parabola.
    W0 = np.zeros((64, 3), dtype=np.float64)
    b0 = np.zeros(64, dtype=np.float64)
    W1 = np.zeros((64, 64), dtype=np.float64)
    b1 = np.full(64, -1.0, dtype=np.float64)
    W2 = np.zeros((1, 64), dtype=np.float64)
    b2 = np.array([-1.0e-6], dtype=np.float64)

    # On the specified domain these three ReLUs equal x_j + 0.6.
    W0[:3, :] = np.eye(3)
    b0[:3] = 0.6
    a = lo - 0.05 * span
    b = hi + 0.05 * span
    h = (b - a) / 21.0
    slope = 2.0 * a + h
    constant = float(np.sum(-a * (a + h) - h*h / 8.0))
    for j in range(3):
        start = 3 + 20 * j
        W0[start:start + 20, j] = 1.0
        b0[start:start + 20] = -(a[j] + h[j] * np.arange(1, 21))

    for k, (center, radius) in enumerate(zip(centers, radii)):
        linear = 2.0 * center - slope
        W1[k, :3] = linear
        for j in range(3):
            start = 3 + 20 * j
            W1[k, start:start + 20] = -2.0 * h[j]
        b1[k] = (radius*radius - float(np.dot(center, center))
                 - constant - 0.6 * float(linear.sum()))
        W2[0, k] = 1.0

    return {
        'layers.0.weight': W0.astype(np.float32),
        'layers.0.bias': b0.astype(np.float32),
        'layers.1.weight': W1.astype(np.float32),
        'layers.1.bias': b1.astype(np.float32),
        'layers.2.weight': W2.astype(np.float32),
        'layers.2.bias': b2.astype(np.float32),
    }
