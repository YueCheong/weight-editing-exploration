import numpy as np


def build(points):
    p = np.asarray(points, dtype=np.float64)
    center = p.mean(axis=0)
    q = p - center
    _, vectors = np.linalg.eigh(q.T.dot(q))
    frame = vectors[:, ::-1].copy()
    for a in range(3):
        if frame[np.argmax(np.abs(frame[:, a])), a] < 0:
            frame[:, a] *= -1
    projected = q.dot(frame)
    shift = center.dot(frame)
    lower = projected.min(axis=0)
    upper = np.maximum(projected.max(axis=0), lower + 1e-7)
    grids = [np.linspace(lower[a], upper[a], count)
             for a, count in enumerate((8, 7, 4))]
    ix = np.clip(np.searchsorted(grids[0], projected[:, 0], side='right') - 1, 0, 6)
    iy = np.clip(np.searchsorted(grids[1], projected[:, 1], side='right') - 1, 0, 5)

    # Pairwise distances estimate sampling spacing, not neural coefficients.
    squared = np.sum(p * p, axis=1)
    distances = squared[:, None] + squared[None, :] - 2.0 * p.dot(p.T)
    np.maximum(distances, 0.0, out=distances)
    np.fill_diagonal(distances, np.inf)
    nearest = np.sqrt(distances.min(axis=1))
    del distances
    positive = nearest[nearest > 1e-10]
    spacing = float(np.median(positive)) if positive.size else 1e-3

    w0 = np.zeros((64, 3), dtype=np.float64)
    b0 = np.zeros(64, dtype=np.float64)
    w1 = np.zeros((64, 64), dtype=np.float64)
    b1 = np.zeros(64, dtype=np.float64)
    w2 = np.zeros((1, 64), dtype=np.float64)
    b2 = np.array([0.5], dtype=np.float64)
    relay_bias = 0.625
    w0[:3] = np.eye(3)
    b0[:3] = relay_bias
    columns = []
    cursor = 3
    for a in range(3):
        cols = np.arange(cursor, cursor + len(grids[a]))
        columns.append(cols)
        w0[cols] = frame[:, a]
        b0[cols] = -shift[a] - grids[a]
        cursor += len(cols)

    patches = []
    for i in range(7):
        for j in range(6):
            ids = np.flatnonzero((ix == i) & (iy == j))
            if ids.size == 0:
                continue
            cell = p[ids]
            centroid = cell.mean(axis=0)
            sample = cell
            if ids.size < 8:
                order = np.argsort(np.sum((p - centroid) ** 2, axis=1), kind='mergesort')
                sample = p[order[:min(24, len(p))]]
            local = sample - sample.mean(axis=0)
            _, axes = np.linalg.eigh(local.T.dot(local))
            normal = axes[:, 0].copy()
            if normal[np.argmax(np.abs(normal))] < 0:
                normal *= -1
            offset = float(normal.dot(centroid))
            residual = cell.dot(normal) - offset
            local_spacing = max(0.5 * spacing, float(np.median(nearest[ids])))
            thickness = max(local_spacing, float(np.sqrt(np.mean(residual ** 2))), 1e-6)
            zl = int(np.clip(np.searchsorted(grids[2], projected[ids, 2].min(), side='right') - 1, 0, 2))
            zh = int(np.clip(np.searchsorted(grids[2], projected[ids, 2].max(), side='left'), zl + 1, 3))
            widths = np.array([grids[0][i + 1] - grids[0][i],
                               grids[1][j + 1] - grids[1][j],
                               (upper[2] - lower[2]) / 3.0])
            margins = np.maximum(1.5 * local_spacing, 0.08 * widths)
            normal_column = cursor
            w0[cursor] = normal
            b0[cursor] = -offset
            cursor += 1
            patches.append((normal, offset, thickness, margins,
                            (i, j, zl), (i + 1, j + 1, zh), normal_column))

    # Supporting half-spaces restrict extrapolation of projected boundary cells.
    cap_columns = np.arange(cursor, 64)
    count = len(cap_columns)
    for k, col in enumerate(cap_columns):
        angle = 2.0 * np.pi * (k + 0.5) / count
        direction = np.cos(angle) * frame[:, 0] + np.sin(angle) * frame[:, 1]
        w0[col] = direction
        b0[col] = -np.max(p.dot(direction))

    for row, patch in enumerate(patches):
        normal, offset, thickness, margins, lows, highs, normal_column = patch
        affine = normal / thickness
        constant = 1.0 - offset / thickness
        w1[row, normal_column] = -2.0 / thickness
        for a in range(3):
            scale = 1.0 / margins[a]
            lo, hi = lows[a], highs[a]
            w1[row, columns[a][lo]] -= scale
            w1[row, columns[a][hi]] -= scale
            affine = affine + scale * frame[:, a]
            constant -= scale * (shift[a] + grids[a][lo])
        w1[row, cap_columns] = -1.0 / np.sqrt(margins[0] * margins[1])
        w1[row, :3] = affine
        b1[row] = constant - relay_bias * np.sum(affine)
        w2[0, row] = -1.0

    return {
        'layers.0.weight': w0.astype(np.float32),
        'layers.0.bias': b0.astype(np.float32),
        'layers.1.weight': w1.astype(np.float32),
        'layers.1.bias': b1.astype(np.float32),
        'layers.2.weight': w2.astype(np.float32),
        'layers.2.bias': b2.astype(np.float32)
    }
