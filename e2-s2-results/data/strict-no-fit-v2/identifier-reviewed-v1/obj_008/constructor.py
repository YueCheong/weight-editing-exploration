import numpy as np
from scipy.ndimage import binary_closing, binary_fill_holes, binary_erosion, label, gaussian_filter, map_coordinates


def _sample(a, u, v):
    return map_coordinates(a, np.asarray([v, u]), order=1, mode='constant', cval=0.0, prefilter=False)


def _weighted_median(values, weights, fallback):
    order = np.argsort(values, axis=0)
    sv = np.take_along_axis(values, order, axis=0)
    ww = np.broadcast_to(weights[:, :, None], values.shape)
    sw = np.take_along_axis(ww, order, axis=0)
    cumulative = np.cumsum(sw, axis=0)
    half = 0.5 * np.sum(sw, axis=0)
    index = np.sum(cumulative < half[None, :, :], axis=0)
    index = np.minimum(index, values.shape[0] - 1)
    result = np.take_along_axis(sv, index[None, :, :], axis=0)[0]
    result[np.sum(weights, axis=0) <= 1e-12] = fallback
    return result


def _support_directions():
    directions = []
    for x in (-1, 0, 1):
        for y in (-1, 0, 1):
            for z in (-1, 0, 1):
                if x != 0 or y != 0 or z != 0:
                    directions.append([x, y, z])
    for zero_axis in range(3):
        a, b = [j for j in range(3) if j != zero_axis]
        for sa in (-1, 1):
            for sb in (-1, 1):
                for swap in (False, True):
                    n = np.zeros(3)
                    n[a] = sa * (1 if swap else 2)
                    n[b] = sb * (2 if swap else 1)
                    directions.append(n)
    for major in (0, 2):
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    n = np.asarray([sx, sy, sz], dtype=np.float64)
                    n[major] *= 2
                    directions.append(n)
    directions = np.asarray(directions, dtype=np.float64)
    return directions / np.sqrt(np.sum(directions * directions, axis=1))[:, None]


def build(images, cameras, intrinsics):
    images = np.asarray(images)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    V, H, W, C = images.shape
    if V < 1 or (H, W, C) != (400, 400, 3):
        raise ValueError('Expected nonempty images with shape (V,400,400,3).')

    masks = np.empty((V, H, W), dtype=np.float32)
    lower = np.full(3, -np.inf)
    upper = np.full(3, np.inf)
    foreground_colors = []
    structure = np.ones((3, 3), dtype=bool)

    # Border statistics handle either white or black compositing.
    for k in range(V):
        im = images[k].astype(np.float32)
        border = np.concatenate((im[:3].reshape(-1, 3), im[-3:].reshape(-1, 3), im[:, :3].reshape(-1, 3), im[:, -3:].reshape(-1, 3)), axis=0)
        background = np.median(border, axis=0)
        mask = np.max(np.abs(im - background), axis=2) > 10.0
        mask = binary_closing(mask, structure=structure)
        components, count = label(mask)
        if count == 0:
            raise ValueError('No foreground component was found.')
        sizes = np.bincount(components.ravel())
        sizes[0] = 0
        mask = binary_fill_holes(components == int(np.argmax(sizes)))
        masks[k] = mask.astype(np.float32)
        foreground_colors.append(np.median(im[mask][::17], axis=0) / 255.0)
        yy, xx = np.nonzero(mask)
        us = (float(xx.min()) - 1.0, float(xx.max()) + 1.0)
        vs = (float(yy.min()) - 1.0, float(yy.max()) + 1.0)
        R = cameras[k, :3, :3]
        t = cameras[k, :3, 3]
        K = intrinsics[k]
        corners = []
        for u in us:
            for v in vs:
                ray = R @ np.asarray([(u - K[0, 2]) / K[0, 0], -(v - K[1, 2]) / K[1, 1], -1.0])
                for depth in (2.0, 6.0):
                    corners.append(t + depth * ray)
        corners = np.asarray(corners)
        lower = np.maximum(lower, corners.min(axis=0))
        upper = np.minimum(upper, corners.max(axis=0))

    if np.any(upper <= lower):
        raise ValueError('The foreground frustum bounds have no intersection.')
    fallback = np.median(np.asarray(foreground_colors), axis=0)

    # Fixed-resolution visual-hull carving; no candidate model is rendered.
    resolution = 192
    voxel_step = (upper - lower) / resolution
    axes = [lower[a] + (np.arange(resolution) + 0.5) * voxel_step[a] for a in range(3)]
    survivors = []
    for z0 in range(0, resolution, 8):
        grid = np.meshgrid(axes[0], axes[1], axes[2][z0:z0 + 8], indexing='ij')
        p = np.stack(grid, axis=-1).reshape(-1, 3)
        for k in range(V):
            if len(p) == 0:
                break
            R = cameras[k, :3, :3]
            t = cameras[k, :3, 3]
            K = intrinsics[k]
            pc = p @ R - t @ R
            depth = -pc[:, 2]
            denom = np.maximum(depth, 1e-12)
            u = K[0, 0] * pc[:, 0] / denom + K[0, 2]
            v = -K[1, 1] * pc[:, 1] / denom + K[1, 2]
            valid = (depth >= 2.0) & (depth <= 6.0) & (u >= 0.0) & (u <= W - 1) & (v >= 0.0) & (v <= H - 1)
            indices = np.flatnonzero(valid)
            if len(indices) == 0:
                p = p[:0]
                break
            inside = _sample(masks[k], u[indices], v[indices]) >= 0.5
            p = p[indices[inside]]
        if len(p):
            survivors.append(p)
    if not survivors:
        raise ValueError('The silhouette intersection contains no grid cells.')
    occupied = np.concatenate(survivors, axis=0)
    lo = occupied.min(axis=0) - 0.5 * voxel_step
    hi = occupied.max(axis=0) + 0.5 * voxel_step
    span = hi - lo
    normals = _support_directions()
    supports = np.empty(len(normals), dtype=np.float64)
    for j, n in enumerate(normals):
        supports[j] = np.max(occupied[:, 0] * n[0] + occupied[:, 1] * n[1] + occupied[:, 2] * n[2]) + 0.5 * np.sum(np.abs(n) * voxel_step)
    del occupied, survivors

    # Allocate precisely the requested parameter dictionary.
    out = {}
    for layer, inputs in enumerate((63, 128, 128, 128)):
        out['pts_linears.%d.weight' % layer] = np.zeros((128, inputs), dtype=np.float32)
        out['pts_linears.%d.bias' % layer] = np.zeros(128, dtype=np.float32)
    out['alpha_linear.weight'] = np.zeros((1, 128), dtype=np.float32)
    out['alpha_linear.bias'] = np.zeros(1, dtype=np.float32)
    out['feature_linear.weight'] = np.eye(128, dtype=np.float32)
    out['feature_linear.bias'] = np.zeros(128, dtype=np.float32)
    out['views_linears.0.weight'] = np.zeros((64, 155), dtype=np.float32)
    out['views_linears.0.bias'] = np.zeros(64, dtype=np.float32)
    out['rgb_linear.weight'] = np.zeros((3, 64), dtype=np.float32)
    out['rgb_linear.bias'] = np.zeros(3, dtype=np.float32)
    A = [out['pts_linears.%d.weight' % j] for j in range(4)]
    B = [out['pts_linears.%d.bias' % j] for j in range(4)]

    counts = np.asarray([6, 10, 4], dtype=np.int64)
    spacing = span / (counts - 1)
    pairs = ((0, 1), (1, 2), (0, 2))
    axis_hinges = {}
    diagonal_hinges = {}
    cursor = 3
    for a in range(3):
        A[0][a, a] = 10.0 / spacing[a]
        B[0][a] = 1.0 - lo[a] / spacing[a]
        for i in range(int(counts[a])):
            axis_hinges[(a, i)] = cursor
            A[0][cursor, a] = 10.0 / spacing[a]
            B[0][cursor] = -lo[a] / spacing[a] - i
            cursor += 1
    for a, b in pairs:
        for difference in range(1 - int(counts[b]), int(counts[a])):
            diagonal_hinges[(a, b, difference)] = cursor
            A[0][cursor, a] = 10.0 / spacing[a]
            A[0][cursor, b] = -10.0 / spacing[b]
            B[0][cursor] = -lo[a] / spacing[a] + lo[b] / spacing[b] - difference
            cursor += 1

    density_hinges = []
    epsilon = max(1e-5, 0.75 * float(np.min(voxel_step)))
    for n, support in zip(normals, supports):
        density_hinges.append(cursor)
        A[0][cursor, :3] = 10.0 * n
        B[0][cursor] = -support + epsilon
        cursor += 1
    assert cursor <= 128

    # A triangular-grid nodal hat is
    # ReLU(1+a-ReLU(a)-ReLU(b)-ReLU(a-b)).
    pair_nodes = {}
    node_count = 0
    for a, b in pairs:
        ids = []
        for i in range(int(counts[a])):
            for j in range(int(counts[b])):
                row = node_count
                A[1][row, a] = 1.0
                B[1][row] = -float(i)
                A[1][row, axis_hinges[(a, i)]] = -1.0
                A[1][row, axis_hinges[(b, j)]] = -1.0
                A[1][row, diagonal_hinges[(a, b, i - j)]] = -1.0
                ids.append(row)
                node_count += 1
        pair_nodes[(a, b)] = np.asarray(ids, dtype=np.int64)
    assert node_count == 124
    for a in range(3):
        A[1][124 + a, a] = 1.0
    A[1][127, density_hinges] = -1.0 / epsilon
    B[1][127] = 1.0

    query_points = []
    query_normals = []
    face_slices = []
    face_nodes = []
    faces = []
    for axis in range(3):
        a, b = [j for j in range(3) if j != axis]
        for sign in (-1, 1):
            start = len(query_points)
            normal = np.zeros(3)
            normal[axis] = sign
            for i in range(int(counts[a])):
                for j in range(int(counts[b])):
                    point = lo.copy()
                    point[axis] = hi[axis] if sign > 0 else lo[axis]
                    point[a] = lo[a] + i * spacing[a]
                    point[b] = lo[b] + j * spacing[b]
                    for tangent in (a, b):
                        margin = 0.01 * span[tangent] + 0.5 * voxel_step[tangent]
                        point[tangent] = np.clip(point[tangent], lo[tangent] + margin, hi[tangent] - margin)
                    query_points.append(point)
                    query_normals.append(normal.copy())
            face_slices.append(slice(start, len(query_points)))
            face_nodes.append(pair_nodes[(a, b)])
            faces.append((axis, sign))
    query_points = np.asarray(query_points)
    query_normals = np.asarray(query_normals)
    Q = len(query_points)
    values = np.zeros((V, Q, 3), dtype=np.float64)
    weights = np.zeros((V, Q), dtype=np.float64)
    bright_directions = []
    bright_colors = []
    bright_views = 0
    center = 0.5 * (lo + hi)

    for k in range(V):
        R = cameras[k, :3, :3]
        t = cameras[k, :3, 3]
        K = intrinsics[k]
        raw = images[k]
        im = raw.astype(np.float32) / 255.0
        distance = np.sqrt(np.sum((t - center) ** 2))
        focal = 0.5 * (K[0, 0] + K[1, 1])
        blur_sigma = max(1.25, 0.22 * float(np.min(spacing)) * focal / max(distance, 1e-6))
        coverage_image = gaussian_filter(masks[k], blur_sigma, mode='constant', cval=0.0)
        numerator = gaussian_filter(im * masks[k, :, :, None], (blur_sigma, blur_sigma, 0.0), mode='constant', cval=0.0)
        pc = query_points @ R - t @ R
        depth = -pc[:, 2]
        u = K[0, 0] * pc[:, 0] / np.maximum(depth, 1e-12) + K[0, 2]
        v = -K[1, 1] * pc[:, 1] / np.maximum(depth, 1e-12) + K[1, 2]
        coverage = _sample(coverage_image, u, v)
        for channel in range(3):
            values[k, :, channel] = _sample(numerator[:, :, channel], u, v) / np.maximum(coverage, 1e-8)
        toward_camera = t - query_points
        cosine = np.sum(toward_camera * query_normals, axis=1) / np.sqrt(np.sum(toward_camera ** 2, axis=1))
        valid = (cosine > 0.15) & (coverage > 0.1) & (depth >= 2.0) & (depth <= 6.0)
        weights[k] = np.where(valid, np.maximum(cosine, 0.0) ** 6 * np.minimum(1.0, coverage / 0.8), 0.0)

        # Direct observations of very bright, interior top-surface pixels.
        if t[2] > hi[2]:
            interior = binary_erosion(masks[k] > 0.5, iterations=2)
            selected = interior[::3, ::3] & (np.min(raw[::3, ::3], axis=2) > 235)
            vv, uu = np.nonzero(selected)
            uu = uu * 3
            vv = vv * 3
            if len(uu):
                local = np.column_stack(((uu - K[0, 2]) / K[0, 0], -(vv - K[1, 2]) / K[1, 1], -np.ones(len(uu))))
                rays = local @ R.T
                parameter = (hi[2] - t[2]) / np.minimum(rays[:, 2], -1e-12)
                surface = t + parameter[:, None] * rays
                keep = (rays[:, 2] < -1e-6) & (parameter >= 2.0) & (parameter <= 6.0)
                for a in (0, 1):
                    keep &= (surface[:, a] > lo[a] + 0.02 * span[a]) & (surface[:, a] < hi[a] - 0.02 * span[a])
                if np.any(keep):
                    r = rays[keep]
                    bright_directions.append(r / np.sqrt(np.sum(r * r, axis=1))[:, None])
                    bright_colors.append(raw[vv[keep], uu[keep]].astype(np.float64) / 255.0)
                    bright_views += 1

    colors = np.clip(_weighted_median(values, weights, fallback), 0.025, 0.975)
    logits = np.log(colors / (1.0 - colors))
    base_logit = np.median(logits, axis=0)
    for f in range(6):
        coefficients = logits[face_slices[f]] - base_logit
        ids = face_nodes[f]
        for channel in range(3):
            row = 6 * f + 2 * channel
            A[2][row, ids] = coefficients[:, channel]
            A[2][row + 1, ids] = -coefficients[:, channel]
            A[3][row, row] = 1.0
            A[3][row + 1, row + 1] = 1.0

    # Compare distances to the six box faces analytically. The nearest face
    # supplies the local interpolated radiance, including within the solid.
    depth_coefficients = []
    depth_biases = []
    for axis, sign in faces:
        coefficient = np.zeros(3)
        if sign > 0:
            coefficient[axis] = -spacing[axis]
            bias = spacing[axis] * counts[axis]
        else:
            coefficient[axis] = spacing[axis]
            bias = -spacing[axis]
        depth_coefficients.append(coefficient)
        depth_biases.append(bias)
    transition = max(1e-5, float(np.min(voxel_step)))
    row = 36
    for f in range(6):
        for g in range(6):
            if f == g:
                continue
            A[2][row, 124:127] = (depth_coefficients[f] - depth_coefficients[g]) / transition
            B[2][row] = (depth_biases[f] - depth_biases[g]) / transition
            A[3][36 + f, row] = 1.0
            row += 1
    assert row == 66
    A[2][66, 127] = 1.0
    A[3][42, 66] = 1.0
    out['alpha_linear.weight'][0, 42] = 180.0 / max(float(np.min(span)), 1e-5)

    view_weight = out['views_linears.0.weight']
    view_bias = out['views_linears.0.bias']
    rgb_weight = out['rgb_linear.weight']
    out['rgb_linear.bias'][:] = base_logit
    for f in range(6):
        for channel in range(3):
            for negative in (0, 1):
                j = 6 * f + 2 * channel + negative
                view_weight[j, j] = 1.0
                view_weight[j, 36 + f] = -8.0
                rgb_weight[channel, j] = -1.0 if negative else 1.0

    if bright_views >= 3 and bright_directions:
        directions = np.concatenate(bright_directions, axis=0)
        observations = np.concatenate(bright_colors, axis=0)
        if len(directions) >= 32:
            mean = np.mean(directions, axis=0)
            mean /= max(float(np.sqrt(np.sum(mean * mean))), 1e-12)
            cutoff = float(np.clip(np.quantile(directions @ mean, 0.10) - 0.002, 0.92, 0.998))
            peak = np.clip(np.median(observations, axis=0), 0.025, 0.995)
            top_logit = np.median(logits[face_slices[5]], axis=0)
            amplitude = np.clip(np.log(peak / (1.0 - peak)) - top_logit, 0.0, 5.0)
            view_weight[36, 128:131] = mean / (1.0 - cutoff)
            view_weight[36, 41] = -8.0
            view_bias[36] = -cutoff / (1.0 - cutoff)
            rgb_weight[:, 36] = amplitude

    assert sum(a.size for a in out.values()) == 84548
    return out
