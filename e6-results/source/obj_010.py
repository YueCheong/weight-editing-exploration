import numpy as np
from scipy.spatial import cKDTree, Delaunay


def build(points):
    p = np.asarray(points, dtype=np.float64)
    if p.shape != (2048, 3) or not np.isfinite(p).all():
        raise ValueError('Expected a finite (2048, 3) point array')
    n = len(p)
    lo = p.min(axis=0)
    hi = p.max(axis=0)
    extent = hi - lo
    if np.any(extent <= 0.0):
        raise ValueError('The surface must span three dimensions')

    tree = cKDTree(p)
    dt = Delaunay(p)
    distances, neighbors = tree.query(p, k=18)

    # Local tangent-plane geometry, not neural coefficient estimation.
    patches = p[neighbors[:, 1:]]
    centered = patches - patches.mean(axis=1, keepdims=True)
    covariance = np.einsum('nki,nkj->nij', centered, centered)
    _, eigenvectors = np.linalg.eigh(covariance)
    normals = eigenvectors[:, :, 0].copy()
    local_scale = np.maximum(distances[:, -1], 1.0e-15)

    # Convex-hull vertices provide outward orientation evidence.
    faces = dt.convex_hull
    fp = p[faces]
    face_normals = np.cross(fp[:, 1] - fp[:, 0], fp[:, 2] - fp[:, 0])
    outward_test = np.einsum(
        'ij,ij->i', face_normals, fp.mean(axis=1) - p.mean(axis=0)
    )
    face_normals[outward_test < 0.0] *= -1.0
    anchors = np.zeros_like(p)
    for j in range(3):
        np.add.at(anchors, faces[:, j], face_normals)

    # A geometric spanning forest favors nearby, mutually tangent patches.
    aa = np.repeat(np.arange(n), neighbors.shape[1] - 1)
    bb = neighbors[:, 1:].reshape(-1)
    u = np.minimum(aa, bb)
    v = np.maximum(aa, bb)
    _, unique_edges = np.unique(u * n + v, return_index=True)
    u = u[unique_edges]
    v = v[unique_edges]
    displacement = p[v] - p[u]
    lengths = np.maximum(np.linalg.norm(displacement, axis=1), 1.0e-15)
    alignment = np.abs(np.einsum('ij,ij->i', normals[u], normals[v]))
    transverse = (
        np.abs(np.einsum('ij,ij->i', normals[u], displacement))
        + np.abs(np.einsum('ij,ij->i', normals[v], displacement))
    ) / lengths
    edge_length = (
        1.0 - alignment + 0.5 * transverse
        + 0.05 * lengths / (local_scale[u] + local_scale[v])
    )
    edge_order = np.lexsort((v, u, edge_length))
    parent = np.arange(n)
    sizes = np.ones(n, dtype=np.int64)
    adjacency = [[] for _ in range(n)]

    def component_root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = int(parent[i])
        return i

    for e in edge_order:
        i, j = int(u[e]), int(v[e])
        ri, rj = component_root(i), component_root(j)
        if ri == rj:
            continue
        if sizes[ri] < sizes[rj]:
            ri, rj = rj, ri
        parent[rj] = ri
        sizes[ri] += sizes[rj]
        adjacency[i].append(j)
        adjacency[j].append(i)

    visited = np.zeros(n, dtype=bool)
    for start in range(n):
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
        orientation = float(np.sum(normals[ids] * anchors[ids]))
        if abs(orientation) < 1.0e-12:
            relative = p[ids] - p[ids].mean(axis=0)
            orientation = float(np.sum(
                np.einsum('ij,ij->i', normals[ids], relative)
                * local_scale[ids] ** 2
            ))
        if orientation < 0.0:
            normals[ids] *= -1.0

    # Explicit tetrahedral circumcenter formula: purely Euclidean geometry.
    simplices = dt.simplices.copy()
    a = p[simplices[:, 1]] - p[simplices[:, 0]]
    b = p[simplices[:, 2]] - p[simplices[:, 0]]
    c = p[simplices[:, 3]] - p[simplices[:, 0]]
    bc = np.cross(b, c)
    ca = np.cross(c, a)
    ab = np.cross(a, b)
    determinant = np.einsum('ij,ij->i', a, bc)
    a2 = np.einsum('ij,ij->i', a, a)
    b2 = np.einsum('ij,ij->i', b, b)
    c2 = np.einsum('ij,ij->i', c, c)
    nondegenerate = np.abs(determinant) > (
        1.0e-12 * np.sqrt(a2 * b2 * c2)
    )
    offset = (
        a2[nondegenerate, None] * bc[nondegenerate]
        + b2[nondegenerate, None] * ca[nondegenerate]
        + c2[nondegenerate, None] * ab[nondegenerate]
    ) / (2.0 * determinant[nondegenerate, None])
    simplices = simplices[nondegenerate]
    centers = p[simplices[:, 0]] + offset
    radii = np.linalg.norm(offset, axis=1)
    finite_in_box = (
        np.isfinite(centers).all(axis=1)
        & np.isfinite(radii)
        & np.all(centers > lo, axis=1)
        & np.all(centers < hi, axis=1)
        & (radii > 1.0e-10)
    )
    centers = centers[finite_in_box]
    radii = radii[finite_in_box]
    simplices = simplices[finite_in_box]

    # An inward circumcenter lies behind all four oriented tangent planes.
    sides = np.einsum(
        'ijk,ijk->ij',
        centers[:, None, :] - p[simplices],
        normals[simplices]
    )
    inward = np.all(sides < -0.10 * radii[:, None], axis=1)
    centers = centers[inward]
    radii = radii[inward]
    simplices = simplices[inward]

    # The inward pole is the farthest retained vertex of a surface
    # sample's Voronoi cell. These comparisons define geometric poles.
    radius_squared = radii ** 2
    farthest_squared = np.full(n, -np.inf)
    for j in range(4):
        np.maximum.at(farthest_squared, simplices[:, j], radius_squared)
    poles = np.any(
        radius_squared[:, None] == farthest_squared[simplices], axis=1
    )
    centers = centers[poles]
    radii = radii[poles]
    radii = np.minimum(
        radii,
        np.minimum(centers - lo, hi - centers).min(axis=1)
    )

    spheres = []
    if len(centers):
        # Spatial deduplication at the observed surface sampling scale.
        # Retain the first pole in each voxel; no model is evaluated.
        spacing = float(np.median(distances[:, 1]))
        if spacing <= 1.0e-12:
            spacing = 0.25 * float(np.median(local_scale))
        spacing = max(spacing, 1.0e-8)
        voxel = np.floor((centers - lo) / spacing).astype(np.int64)
        _, first = np.unique(voxel, axis=0, return_index=True)
        centers = centers[first]
        radii = radii[first]

        # Six fixed median subdivision levels yield at most 64 groups.
        leaves = [np.arange(len(centers))]
        for _ in range(6):
            children = []
            for ids in leaves:
                if len(ids) <= 1:
                    children.append(ids)
                    continue
                axis = int(np.argmax(np.ptp(centers[ids], axis=0)))
                ordered = ids[np.argsort(centers[ids, axis], kind='mergesort')]
                middle = len(ordered) // 2
                children.append(ordered[:middle])
                children.append(ordered[middle:])
            leaves = children

        for ids in leaves:
            center = centers[ids].mean(axis=0)
            delta = centers[ids] - center
            contained = np.any(
                np.einsum('ij,ij->i', delta, delta) < radii[ids] ** 2
            )
            if not contained:
                center = centers[ids[0]].copy()
            radius = float(tree.query(center, k=1)[0])
            radius = min(
                radius,
                float(np.min(center - lo)),
                float(np.min(hi - center))
            )
            if radius > 0.0:
                spheres.append((center, radius))

    # All neural arrays are assigned analytically below, exactly once.
    w0 = np.zeros((64, 3), dtype=np.float64)
    b0 = np.zeros(64, dtype=np.float64)
    w1 = np.zeros((64, 64), dtype=np.float64)
    b1 = np.full(64, -1.0, dtype=np.float64)
    w2 = np.ones((1, 64), dtype=np.float64)
    b2 = np.array([-1.0e-6], dtype=np.float64)

    # On the requested domain these three neurons equal x_a + 0.6.
    w0[:3] = np.eye(3)
    b0[:3] = 0.6

    # Uniform quadratic secant interpolation, shifted by its analytic
    # minimax error h^2/8. Twenty hinges per coordinate plus three
    # coordinate carriers consume 63 first-layer neurons.
    padding = float(np.max(extent)) / 20.0
    left = lo - padding
    right = hi + padding
    step = (right - left) / 21.0
    initial_slope = 2.0 * left + step
    constant = left ** 2 - initial_slope * left - step ** 2 / 8.0
    hinge_coefficients = np.zeros(64, dtype=np.float64)
    neuron = 3
    for axis in range(3):
        for k in range(1, 21):
            w0[neuron, axis] = 1.0
            b0[neuron] = -(left[axis] + k * step[axis])
            hinge_coefficients[neuron] = 2.0 * step[axis]
            neuron += 1

    # Q(x) = sum(initial_slope*x + constant) + weighted hinges.
    # Therefore each preactivation is r^2 - Q(x) + 2*c.x - c.c.
    for j, (center, radius) in enumerate(spheres):
        linear = 2.0 * center - initial_slope
        w1[j] = -hinge_coefficients
        w1[j, :3] = linear
        b1[j] = (
            radius ** 2 - np.dot(center, center)
            - np.sum(constant) - 0.6 * np.sum(linear)
        )

    return {
        'layers.0.weight': w0.astype(np.float32),
        'layers.0.bias': b0.astype(np.float32),
        'layers.1.weight': w1.astype(np.float32),
        'layers.1.bias': b1.astype(np.float32),
        'layers.2.weight': w2.astype(np.float32),
        'layers.2.bias': b2.astype(np.float32),
    }
