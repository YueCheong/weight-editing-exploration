import numpy as np


def build(points):
    P = np.asarray(points, dtype=np.float64)
    N = len(P)

    # Geometric distances and a fixed-radius connectivity graph.
    dist2 = np.zeros((N, N), dtype=np.float64)
    for axis in range(3):
        delta = P[:, axis, None] - P[None, :, axis]
        dist2 += delta * delta
    del delta
    np.fill_diagonal(dist2, np.inf)
    nearest = np.sqrt(dist2.min(axis=1))
    eighth = np.sqrt(np.partition(dist2, 7, axis=1)[:, 7])
    global_spacing = max(float(np.median(nearest)), 1.0e-5)
    radius = max(3.0 * float(np.median(eighth)), 4.0 * global_spacing)
    seen = np.zeros(N, dtype=bool)
    components = []
    for seed in range(N):
        if seen[seed]:
            continue
        seen[seed] = True
        stack, members = [seed], []
        while stack:
            i = stack.pop()
            members.append(i)
            adjacent = np.flatnonzero((dist2[i] <= radius * radius) & ~seen)
            seen[adjacent] = True
            stack.extend(adjacent.tolist())
        components.append(np.asarray(sorted(members), dtype=np.int64))
    del dist2

    # Fixed architectural budget; every input point remains included.
    if len(components) > 8:
        components = [np.arange(N, dtype=np.int64)]
    C = len(components)
    L = (61 - 5 * C) // 2
    sizes = np.asarray([len(ids) for ids in components], dtype=np.float64)
    quota = (L - C) * sizes / float(N)
    extra = np.floor(quota).astype(np.int64)
    remaining = L - C - int(extra.sum())
    order = np.argsort(-(quota - extra), kind='mergesort')
    extra[order[:remaining]] += 1
    allocation = extra + 1

    W0 = np.zeros((64, 3), dtype=np.float64)
    b0 = np.zeros(64, dtype=np.float64)
    W1 = np.zeros((64, 64), dtype=np.float64)
    b1 = np.zeros(64, dtype=np.float64)
    W2 = np.zeros((1, 64), dtype=np.float64)
    b2 = np.asarray([0.5], dtype=np.float64)
    W0[:3] = np.eye(3)
    b0[:3] = 1.0
    used, patch = 3, 0

    def geometry(ids):
        Q = P[ids]
        center = Q.mean(axis=0)
        Y = Q - center
        values, axes = np.linalg.eigh(Y.T.dot(Y) / float(len(ids)))
        for k in range(3):
            if axes[np.argmax(np.abs(axes[:, k])), k] < 0.0:
                axes[:, k] *= -1.0
        return center, np.maximum(values, 0.0), axes

    def add_plane(normal, offset):
        nonlocal used
        k = used
        used += 1
        W0[k] = normal
        b0[k] = -offset
        return k

    def partition(ids, count, faces):
        nonlocal patch
        center, values, axes = geometry(ids)
        if count > 1:
            direction = axes[:, 2]
            projected = P[ids].dot(direction)
            order = np.argsort(projected, kind='mergesort')
            left_count = count // 2
            split = len(ids) * left_count // count
            split = max(left_count, min(split, len(ids) - (count - left_count)))
            offset = 0.5 * (projected[order[split - 1]] + projected[order[split]])
            k = add_plane(direction, offset)
            partition(ids[order[:split]], left_count, faces + ((k, 1),))
            partition(ids[order[split:]], count - left_count, faces + ((k, -1),))
            return

        normal = axes[:, 0]
        offset = float(normal.dot(center))
        normal_feature = add_plane(normal, offset)
        spacing = max(float(np.median(nearest[ids])), 0.25 * global_spacing, 1.0e-5)
        thickness_scale = max(0.5 * spacing, float(np.sqrt(values[0])))
        margin = 2.0 * spacing

        # D = coefficients @ first_hidden + linear @ x + constant.
        coefficients = np.zeros(64, dtype=np.float64)
        coefficients[normal_feature] = 2.0 / thickness_scale
        linear = -normal / thickness_scale
        constant = offset / thickness_scale
        for k, sense in faces:
            coefficients[k] += 1.0 / margin
            if sense < 0:
                # ReLU(-ell) = ReLU(ell) - ell.
                linear -= W0[k] / margin
                constant -= b0[k] / margin

        # The first three activations equal x + 1 throughout the query cube.
        coefficients[:3] += linear
        W1[patch] = -coefficients
        b1[patch] = 1.0 - constant + float(linear.sum())
        W2[0, patch] = -1.0
        patch += 1

    for ids, count in zip(components, allocation):
        _, _, axes = geometry(ids)
        faces = []
        for axis in range(3):
            direction = axes[:, axis]
            projected = P[ids].dot(direction)
            upper = add_plane(direction, float(projected.max()))
            lower = add_plane(-direction, -float(projected.min()))
            faces.extend(((upper, 1), (lower, 1)))
        partition(ids, int(count), tuple(faces))

    return {
        'layers.0.weight': W0.astype(np.float32),
        'layers.0.bias': b0.astype(np.float32),
        'layers.1.weight': W1.astype(np.float32),
        'layers.1.bias': b1.astype(np.float32),
        'layers.2.weight': W2.astype(np.float32),
        'layers.2.bias': b2.astype(np.float32)
    }
