import numpy as np
from scipy.spatial import cKDTree


def build(points):
    P = np.asarray(points, dtype=np.float64)
    P = P[np.lexsort((P[:, 2], P[:, 1], P[:, 0]))]
    N = len(P)
    tree = cKDTree(P)
    distances = tree.query(P, k=9)[0]
    spacing = max(float(np.median(distances[:, 1])), 1e-6)
    scale = max(float(np.median(distances[:, 8])), spacing)
    epsilon = 0.3 * scale

    # Finite geometric connected-component assembly.
    parent = np.arange(N)
    def root(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for a, b in sorted(tree.query_pairs(4.0 * scale)):
        a, b = root(a), root(b)
        if a != b:
            parent[max(a, b)] = min(a, b)
    labels = np.array([root(i) for i in range(N)])
    groups = [np.flatnonzero(labels == k) for k in np.unique(labels)]

    # If necessary, pack all components into five spatially ordered groups.
    # No points or unsuccessful geometric estimates are discarded.
    if len(groups) > 5:
        Q = P - P.mean(axis=0)
        _, E = np.linalg.eigh(Q.T.dot(Q))
        axis = E[:, -1]
        axis *= 1.0 if axis[np.argmax(np.abs(axis))] >= 0 else -1.0
        centers = np.array([P[g].mean(axis=0) for g in groups])
        order = np.argsort(centers.dot(axis), kind='mergesort')
        groups = [np.concatenate([groups[int(j)] for j in block])
                  for block in np.array_split(order, 5)]
    groups.sort(key=lambda g: (-len(g), int(g.min())))
    m = len(groups)

    geometry = []
    ball_centers, ball_radii = [], []
    margin = 0.5 * spacing
    for ids in groups:
        X = P[ids]
        c = X.mean(axis=0)
        Y = X - c
        # This eigensolve estimates only geometric principal axes.
        _, E = np.linalg.eigh(Y.T.dot(Y) / len(Y))
        u, n = E[:, 2].copy(), E[:, 0].copy()
        u *= 1.0 if u[np.argmax(np.abs(u))] >= 0 else -1.0
        n *= 1.0 if n[np.argmax(np.abs(n))] >= 0 else -1.0
        A = np.column_stack((u, np.cross(n, u), n))
        Q = Y.dot(A)
        lo, hi = Q.min(axis=0), Q.max(axis=0)
        geometry.append((c, A, Q, lo, hi))
        ball_centers.append(c + A.dot(0.5 * (lo + hi)))
        half = 0.5 * (hi - lo) + margin
        half[2] += 2.0 * epsilon
        ball_radii.append(float(np.linalg.norm(half)))

    gate_width = max(4.0 * spacing, 1e-4)
    if m > 1:
        gap = min(float(np.linalg.norm(ball_centers[i] - ball_centers[j]))
                  - ball_radii[i] - ball_radii[j]
                  for i in range(m) for j in range(i))
        gate_width = min(gate_width, max(1e-6, gap / (8.0 * np.sqrt(3.0))))

    W0 = np.zeros((64, 3), dtype=np.float64)
    B0 = np.zeros(64, dtype=np.float64)
    # Affine-coordinate carriers, positive throughout the query cube.
    W0[:3] = np.eye(3)
    B0[:3] = 0.7
    cursor = 3
    available = 64 - 3 - 10 * m
    counts = np.full(2 * m, available // (2 * m), dtype=int)
    counts[:available % (2 * m)] += 1
    z = 1.0 / np.sqrt(2.0)
    directions = np.array([[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],
                           [z,z,0],[z,-z,0],[-z,z,0],[-z,-z,0],
                           [0,0,1],[0,0,-1]], dtype=np.float64)
    residuals, barriers = [], []

    for component, (c, A, Q, lo, hi) in enumerate(geometry):
        D = np.zeros(64, dtype=np.float64)
        supports = np.max(Q.dot(directions.T), axis=0) + margin
        supports[-2:] += 2.0 * epsilon
        normals = directions.dot(A.T)
        W0[cursor:cursor+10] = normals
        B0[cursor:cursor+10] = -normals.dot(c) - supports
        D[cursor:cursor+10] = 1.0 / gate_width
        cursor += 10

        local_tree = cKDTree(Q[:, :2])
        neighbors = min(24, len(Q))
        def lift(u, v):
            ids = np.atleast_1d(local_tree.query([u, v], k=neighbors)[1])
            V = Q[ids]
            center = V.mean(axis=0)
            T = V - center
            # This eigensolve estimates a local geometric tangent plane.
            _, E = np.linalg.eigh(T.T.dot(T) / len(V))
            normal = E[:, 0]
            if abs(normal[2]) >= 0.2:
                h = center[2] - (normal[0] * (u - center[0])
                                + normal[1] * (v - center[1])) / normal[2]
            else:
                h = center[2]
            return float(np.clip(h, lo[2], hi[2]))

        h0 = lift(0.0, 0.0)
        R = np.zeros(64, dtype=np.float64)
        linear = A[:, 2].copy()
        constant = h0
        for axis in range(2):
            hinge_count = int(counts[2 * component + axis])
            vertices = hinge_count + 2
            left, right = min(float(lo[axis]), -1e-5), max(float(hi[axis]), 1e-5)
            negative_intervals = int(round((vertices - 1) * (-left) / (right - left)))
            negative_intervals = max(1, min(vertices - 2, negative_intervals))
            knots = np.concatenate((
                np.linspace(left, 0.0, negative_intervals + 1)[:-1],
                np.linspace(0.0, right, vertices - negative_intervals)))
            heights = []
            for t in knots:
                if t == 0.0:
                    heights.append(h0)
                elif axis == 0:
                    heights.append(lift(float(t), 0.0))
                else:
                    heights.append(lift(0.0, float(t)))
            heights = np.asarray(heights)
            slopes = np.diff(heights) / np.diff(knots)
            direction = A[:, axis]
            linear -= slopes[0] * direction
            constant -= heights[0] - slopes[0] * knots[0]
            # Exact hinge conversion of the geometric polygonal curve.
            for j in range(1, vertices - 1):
                W0[cursor] = direction
                B0[cursor] = -direction.dot(c) - knots[j]
                R[cursor] = -(slopes[j] - slopes[j-1])
                cursor += 1
        R[:3] = linear
        rb = constant - linear.dot(c) - 0.7 * linear.sum()
        residuals.append((R, float(rb)))
        barriers.append(D)

    # Analytic range enclosure, not sampling or scoring the constructed field.
    radius = 0.6 * np.abs(W0).sum(axis=1)
    amin = np.maximum(0.0, B0 - radius)
    amax = np.maximum(0.0, B0 + radius)
    bound = 0.0
    for R, rb in residuals:
        positive, negative = np.maximum(R, 0.0), np.minimum(R, 0.0)
        lower = rb + positive.dot(amin) + negative.dot(amax)
        upper = rb + positive.dot(amax) + negative.dot(amin)
        bound = max(bound, abs(float(lower)), abs(float(upper)))
    beta = 1.0 + bound

    W1 = np.zeros((64, 64), dtype=np.float64)
    B1 = np.zeros(64, dtype=np.float64)
    W2 = np.zeros((1, 64), dtype=np.float64)
    for i, ((R, rb), D) in enumerate(zip(residuals, barriers)):
        j = 3 * i
        W1[j] = R - beta * D
        B1[j] = rb
        W1[j+1] = -R - beta * D
        B1[j+1] = -rb
        W1[j+2] = -D
        B1[j+2] = 1.0
        W2[0, j:j+3] = [1.0, 1.0, -beta]
    B2 = np.array([beta - epsilon], dtype=np.float64)
    return {'layers.0.weight': W0.astype(np.float32),
            'layers.0.bias': B0.astype(np.float32),
            'layers.1.weight': W1.astype(np.float32),
            'layers.1.bias': B1.astype(np.float32),
            'layers.2.weight': W2.astype(np.float32),
            'layers.2.bias': B2.astype(np.float32)}
