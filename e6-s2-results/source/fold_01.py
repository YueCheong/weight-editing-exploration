import numpy as np
from scipy.spatial import cKDTree


def build(points):
    p = np.asarray(points, dtype=np.float64)
    tree = cKDTree(p)
    spacing = max(float(np.median(tree.query(p, k=2)[0][:, 1])), 1.0e-5)
    margin = 0.5 * spacing

    def frame(q):
        c = q.mean(axis=0)
        d = q - c
        _, v = np.linalg.eigh(d.T.dot(d) / float(len(q)))
        pivots = v[np.argmax(np.abs(v), axis=0), np.arange(3)]
        v *= np.where(pivots < 0.0, -1.0, 1.0)[None, :]
        return c, v

    w0 = np.zeros((64, 3), dtype=np.float64)
    b0 = np.zeros(64, dtype=np.float64)
    w1 = np.zeros((64, 64), dtype=np.float64)
    b1 = np.zeros(64, dtype=np.float64)
    w2 = np.zeros((1, 64), dtype=np.float64)
    b2 = np.array([0.5], dtype=np.float64)
    w0[:3] = np.eye(3)
    b0[:3] = 1.0
    used = 3
    output_count = 0

    def feature(a, b):
        nonlocal used
        j = used
        w0[j] = a
        b0[j] = b
        used += 1
        return j

    axes = frame(p)[1][:, ::-1]
    projected = p.dot(axes)
    dims = (5, 3, 3)
    bins = np.zeros((len(p), 3), dtype=np.int64)
    knot_features = []
    for a, count in enumerate(dims):
        knots = np.linspace(projected[:, a].min() - margin,
                            projected[:, a].max() + margin, count + 1)
        knot_features.append([feature(axes[:, a], -float(t)) for t in knots])
        bins[:, a] = np.clip(np.searchsorted(knots, projected[:, a], side='right') - 1,
                             0, count - 1)
    labels = (bins[:, 0] * 3 + bins[:, 1]) * 3 + bins[:, 2]
    occupied = np.unique(labels)
    groups = [np.flatnonzero(labels == label) for label in occupied]
    split_count = (64 - used - len(groups)) // 2
    masses = np.array([max(len(ids) - 8, 0) for ids in groups], dtype=np.int64)
    total_mass = int(masses.sum())

    def assemble(ids, parts, constraints):
        nonlocal output_count
        q = p[ids]
        center, basis = frame(q)
        if parts > 1:
            left_parts = parts // 2
            cut_index = len(ids) * left_parts // parts
            axis = basis[:, 2]
            positions = (q - center).dot(axis)
            order = np.argsort(positions, kind='mergesort')
            cut = float(center.dot(axis) + 0.5 *
                        (positions[order[cut_index - 1]] + positions[order[cut_index]]))
            j = feature(axis, -cut)
            assemble(ids[order[:cut_index]], left_parts, constraints + [(j, 1)])
            assemble(ids[order[cut_index:]], parts - left_parts, constraints + [(j, -1)])
            return

        normal = basis[:, 0]
        if len(ids) < 8:
            neighbors = tree.query(center, k=16)[1]
            normal = frame(p[neighbors])[1][:, 0]
        perpendicular = (q - center).dot(normal)
        spread = float(np.sqrt(np.mean(perpendicular * perpendicular)))
        scale = 0.5 * (spacing + spread)
        offset = -float(normal.dot(center))
        j = feature(normal, offset)
        row = w1[output_count]
        row[j] = -2.0 / scale
        row[:3] = normal / scale
        bias = 1.0 + (offset - normal.sum()) / scale
        for index, side in constraints:
            row[index] -= 1.0 / margin
            if side < 0:
                row[:3] += w0[index] / margin
                bias += (b0[index] - w0[index].sum()) / margin
        b1[output_count] = bias
        w2[0, output_count] = -1.0
        output_count += 1

    cumulative_mass = 0
    assigned_splits = 0
    for label, ids, mass in zip(occupied, groups, masses):
        cumulative_mass += int(mass)
        allocation_end = split_count * cumulative_mass // total_mass
        parts = 1 + allocation_end - assigned_splits
        assigned_splits = allocation_end
        cell = (int(label) // 9, (int(label) // 3) % 3, int(label) % 3)
        constraints = []
        for a, index in enumerate(cell):
            constraints.append((knot_features[a][index], -1))
            constraints.append((knot_features[a][index + 1], 1))
        assemble(ids, parts, constraints)

    return {
        'layers.0.weight': w0.astype(np.float32),
        'layers.0.bias': b0.astype(np.float32),
        'layers.1.weight': w1.astype(np.float32),
        'layers.1.bias': b1.astype(np.float32),
        'layers.2.weight': w2.astype(np.float32),
        'layers.2.bias': b2.astype(np.float32)
    }
