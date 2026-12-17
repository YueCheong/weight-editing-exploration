import numpy as np
from scipy.spatial import Delaunay, cKDTree


def build(points):
    P = np.asarray(points, dtype=np.float64)
    if P.shape != (2048, 3) or not np.isfinite(P).all():
        raise ValueError('Expected finite points of shape (2048, 3)')
    P = np.unique(P, axis=0)
    low = P.min(axis=0)
    high = P.max(axis=0)
    if np.any(high <= low):
        raise ValueError('The cloud must span three dimensions')

    # Geometric sampling scales; no randomness or parameter selection.
    spacing = cKDTree(P).query(P, k=7)[0][:, 6]
    triangulation = Delaunay(P)
    S = triangulation.simplices
    N = triangulation.neighbors
    nt = len(S)

    # Tetrahedral circumcenters by the explicit cross-product identity.
    # These are geometric empty-ball centers, not network coefficients.
    V = P[S]
    a = V[:, 1] - V[:, 0]
    b = V[:, 2] - V[:, 0]
    c = V[:, 3] - V[:, 0]
    bc = np.cross(b, c)
    ca = np.cross(c, a)
    ab = np.cross(a, b)
    determinant = np.einsum('ij,ij->i', a, bc)
    good = np.abs(determinant) > 1.0e-28
    numerator = (np.sum(a*a, axis=1)[:, None] * bc
                 + np.sum(b*b, axis=1)[:, None] * ca
                 + np.sum(c*c, axis=1)[:, None] * ab)
    centers = V.mean(axis=1)
    centers[good] = (V[good, 0]
                     + numerator[good] / (2.0 * determinant[good, None]))

    # The smallest empty sphere through a Delaunay face has its center
    # on the dual Voronoi segment, or on a ray for a hull face.
    barriers = np.zeros((nt, 4), dtype=bool)
    face_vertices = ((1, 2, 3), (0, 2, 3), (0, 1, 3), (0, 1, 2))
    indices = np.arange(nt)
    for side, fv in enumerate(face_vertices):
        ids = np.flatnonzero((N[:, side] < 0) | (N[:, side] > indices))
        if len(ids) == 0:
            continue
        neighbors = N[ids, side]
        F = S[ids][:, list(fv)]
        A = P[F[:, 0]]
        C0 = centers[ids]
        closest = C0.copy()
        internal = neighbors >= 0

        if np.any(internal):
            direction = centers[neighbors[internal]] - C0[internal]
            denominator = np.sum(direction*direction, axis=1)
            numerator_t = -np.sum((C0[internal]-A[internal])*direction, axis=1)
            t = np.divide(numerator_t, denominator,
                          out=np.zeros_like(denominator),
                          where=denominator > 1.0e-30)
            t = np.clip(t, 0.0, 1.0)
            closest[internal] = C0[internal] + t[:, None]*direction

        hull = ~internal
        if np.any(hull):
            FH = F[hull]
            AH = A[hull]
            normal = np.cross(P[FH[:, 1]]-AH, P[FH[:, 2]]-AH)
            normal /= np.maximum(np.linalg.norm(normal, axis=1), 1.0e-30)[:, None]
            opposite = P[S[ids[hull], side]]
            inward = np.sum(normal*(opposite-AH), axis=1) > 0.0
            normal[inward] *= -1.0
            t = np.maximum(0.0, -np.sum((C0[hull]-AH)*normal, axis=1))
            closest[hull] = C0[hull] + t[:, None]*normal

        radius_squared = np.sum((closest-A)**2, axis=1)
        threshold_squared = (1.25**2) * np.mean(spacing[F]**2, axis=1)
        blocked = (radius_squared <= threshold_squared) & good[ids]
        blocked[internal] &= good[neighbors[internal]]
        barriers[ids, side] = blocked
        if np.any(internal):
            j = neighbors[internal]
            i = ids[internal]
            reverse_side = np.argmax(N[j] == i[:, None], axis=1)
            barriers[j, reverse_side] = blocked[internal]

    # Reachability from infinity through faces without a barrier.
    exterior = np.any((N < 0) & (~barriers), axis=1)
    stack = np.flatnonzero(exterior).tolist()
    while stack:
        i = stack.pop()
        for side in range(4):
            j = int(N[i, side])
            if j >= 0 and not barriers[i, side] and not exterior[j]:
                exterior[j] = True
                stack.append(j)

    # Original coordinate axes are retained. There are 61 grid knots,
    # plus three coordinate passthrough units: exactly 64 first units.
    divisions = np.array([19, 19, 19], dtype=np.int64)
    divisions[int(np.argmax(high-low))] = 20
    edges = [np.linspace(low[a], high[a], int(divisions[a])+1)
             for a in range(3)]
    step = (high-low)/divisions
    midpoints = [(e[:-1]+e[1:])*0.5 for e in edges]
    queries = np.stack(np.meshgrid(*midpoints, indexing='ij'), axis=-1).reshape(-1, 3)
    simplex = triangulation.find_simplex(queries)
    occupied_flat = np.zeros(len(queries), dtype=bool)
    valid = simplex >= 0
    occupied_flat[valid] = ~exterior[simplex[valid]]
    occupied = occupied_flat.reshape(tuple(divisions))

    # Include cells directly intersected by observed samples.
    sample_cells = np.floor((P-low)/step).astype(np.int64)
    sample_cells = np.maximum(0, np.minimum(sample_cells, divisions-1))
    occupied[tuple(sample_cells.T)] = True

    # Fill bounded complementary voxel components geometrically.
    padded = np.pad(occupied, 1, mode='constant', constant_values=False)
    reached = np.zeros_like(padded)
    reached[0, 0, 0] = True
    stack = [(0, 0, 0)]
    shape = padded.shape
    directions = ((1, 0, 0), (-1, 0, 0), (0, 1, 0),
                  (0, -1, 0), (0, 0, 1), (0, 0, -1))
    while stack:
        x, y, z = stack.pop()
        for dx, dy, dz in directions:
            xx, yy, zz = x+dx, y+dy, z+dz
            if (0 <= xx < shape[0] and 0 <= yy < shape[1]
                    and 0 <= zz < shape[2]
                    and not padded[xx, yy, zz]
                    and not reached[xx, yy, zz]):
                reached[xx, yy, zz] = True
                stack.append((xx, yy, zz))
    occupied |= ~reached[1:-1, 1:-1, 1:-1]

    # Six prescribed spatial partition levels yield at most 64 boxes.
    # This assembles geometry; no network candidates are evaluated.
    boxes = []
    def partition(cells, depth):
        lower = cells.min(axis=0)
        upper = cells.max(axis=0)
        if depth == 0 or np.all(lower == upper):
            boxes.append((lower, upper+1))
            return
        axis = int(np.argmax((upper-lower)*step))
        coordinates = np.sort(cells[:, axis])
        cut = int(coordinates[(len(coordinates)-1)//2]) + 1
        cut = min(cut, int(upper[axis]))
        left = cells[:, axis] < cut
        partition(cells[left], depth-1)
        partition(cells[~left], depth-1)

    partition(np.argwhere(occupied), 6)

    W0 = np.zeros((64, 3), dtype=np.float64)
    b0 = np.zeros(64, dtype=np.float64)
    W1 = np.zeros((64, 64), dtype=np.float64)
    b1 = np.zeros(64, dtype=np.float64)
    W2 = np.zeros((1, 64), dtype=np.float64)
    b2 = np.array([-0.5], dtype=np.float64)

    # On the query domain, ReLU(x_a+0.6) = x_a+0.6.
    for axis in range(3):
        W0[axis, axis] = 1.0
        b0[axis] = 0.6
    knot_units = []
    cursor = 3
    for axis in range(3):
        units = np.arange(cursor, cursor+len(edges[axis]))
        W0[units, axis] = 1.0
        b0[units] = -edges[axis]
        knot_units.append(units)
        cursor += len(units)
    assert cursor == 64

    epsilon = 0.04 * float(np.min(step))
    inverse_epsilon = 1.0/epsilon
    for row, (lower, upper) in enumerate(boxes):
        L = np.array([edges[a][lower[a]] for a in range(3)])
        # dist(x,[L,U]) = L-x + ReLU(x-L) + ReLU(x-U).
        # Thus this preactivation is 1 - d_L1(x,box)/epsilon.
        W1[row, :3] = inverse_epsilon
        for axis in range(3):
            W1[row, knot_units[axis][lower[axis]]] -= inverse_epsilon
            W1[row, knot_units[axis][upper[axis]]] -= inverse_epsilon
        b1[row] = 1.0 - (float(L.sum())+1.8)*inverse_epsilon
        W2[0, row] = 1.0

    return {
        'layers.0.weight': W0.astype(np.float32),
        'layers.0.bias': b0.astype(np.float32),
        'layers.1.weight': W1.astype(np.float32),
        'layers.1.bias': b1.astype(np.float32),
        'layers.2.weight': W2.astype(np.float32),
        'layers.2.bias': b2.astype(np.float32),
    }
