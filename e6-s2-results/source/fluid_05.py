import numpy as np


def build(points):
    p = np.asarray(points, dtype=np.float64)

    def geometry(q):
        center = q.mean(axis=0)
        z = q - center
        values, frame = np.linalg.eigh(z.T.dot(z) / float(len(q)))
        values = np.maximum(values, 0.0)
        for j in range(3):
            k = int(np.argmax(np.abs(frame[:, j])))
            if frame[k, j] < 0.0:
                frame[:, j] *= -1.0
        return center, values, frame

    splits = []
    leaves = []

    def partition(ids, budget, path):
        center, values, frame = geometry(p[ids])
        if budget == 1:
            # Tangential area estimate divided by sample count.
            area = 12.0 * np.sqrt(values[1] * values[2])
            spacing = max(1e-5, float(np.sqrt(area / len(ids))))
            thickness = max(1e-5, 0.2 * spacing +
                            0.25 * float(np.sqrt(values[0])))
            slack = max(1e-5, 0.75 * spacing)
            leaves.append((center, frame[:, 0].copy(),
                           thickness, slack, path))
            return
        direction = frame[:, 2].copy()
        projection = p[ids].dot(direction)
        order = np.argsort(projection, kind='mergesort')
        left_budget = budget // 2
        k = len(ids) * left_budget // budget
        cut = 0.5 * (projection[order[k - 1]] + projection[order[k]])
        index = len(splits)
        splits.append((direction, float(cut)))
        partition(ids[order[:k]], left_budget,
                  path + ((index, False),))
        partition(ids[order[k:]], budget - left_budget,
                  path + ((index, True),))

    partition(np.arange(len(p)), 28, ())
    _, _, frame = geometry(p)
    W0 = np.zeros((64, 3), dtype=np.float64)
    b0 = np.zeros(64, dtype=np.float64)
    W1 = np.zeros((64, 64), dtype=np.float64)
    b1 = np.zeros(64, dtype=np.float64)
    W2 = np.zeros((1, 64), dtype=np.float64)
    b2 = np.array([0.5], dtype=np.float64)

    # ReLU(x_j + 0.6) transmits x_j + 0.6 throughout the query cube.
    W0[:3] = np.eye(3)
    b0[:3] = 0.6
    for j in range(3):
        direction = frame[:, j]
        projection = p.dot(direction)
        upper, lower = 3 + 2 * j, 4 + 2 * j
        W0[upper] = direction
        b0[upper] = -projection.max()
        W0[lower] = -direction
        b0[lower] = projection.min()

    for j, (direction, cut) in enumerate(splits):
        W0[9 + j] = direction
        b0[9 + j] = -cut

    normal_start = 9 + len(splits)
    for i, (center, normal, thickness, slack, path) in enumerate(leaves):
        j = normal_start + i
        plane_bias = -float(normal.dot(center))
        W0[j] = normal
        b0[j] = plane_bias
        W1[i, j] = -1.0 / thickness
        linear = normal / (2.0 * thickness)
        offset = 1.0 + plane_bias / (2.0 * thickness)
        gate_scale = 1.0 / (2.0 * slack)
        W1[i, 3:9] = -gate_scale
        for split_index, right in path:
            direction, cut = splits[split_index]
            W1[i, 9 + split_index] -= gate_scale
            if right:
                linear += gate_scale * direction
                offset -= gate_scale * cut
        W1[i, :3] = linear
        b1[i] = offset - 0.6 * linear.sum()
        W2[0, i] = -1.0

    return {
        'layers.0.weight': W0.astype(np.float32),
        'layers.0.bias': b0.astype(np.float32),
        'layers.1.weight': W1.astype(np.float32),
        'layers.1.bias': b1.astype(np.float32),
        'layers.2.weight': W2.astype(np.float32),
        'layers.2.bias': b2.astype(np.float32)
    }
