import numpy as np
from scipy import ndimage


def _empty_state():
    state = {}
    for i in range(4):
        name = 'pts_linears.' + str(i)
        state[name + '.weight'] = np.zeros((128, 63 if i == 0 else 128), dtype=np.float32)
        state[name + '.bias'] = np.zeros(128, dtype=np.float32)
    for name, rows, cols in [('alpha_linear', 1, 128), ('feature_linear', 128, 128), ('views_linears.0', 64, 155), ('rgb_linear', 3, 64)]:
        state[name + '.weight'] = np.zeros((rows, cols), dtype=np.float32)
        state[name + '.bias'] = np.zeros(rows, dtype=np.float32)
    return state


def _project(points, camera, intrinsic):
    # Row-vector form of R.T @ (point - translation).
    pc = (points - camera[:3, 3]) @ camera[:3, :3]
    depth = -pc[:, 2]
    denominator = np.where(np.abs(depth) > 1e-10, depth, 1e-10)
    u = intrinsic[0, 0] * pc[:, 0] / denominator + intrinsic[0, 2]
    v = intrinsic[1, 2] - intrinsic[1, 1] * pc[:, 1] / denominator
    return u, v, depth


def _sample_rgb(image, u, v):
    x = np.floor(u).astype(np.int64)
    y = np.floor(v).astype(np.int64)
    dx = (u - x)[:, None]
    dy = (v - y)[:, None]
    a = image[y, x].astype(np.float64)
    b = image[y, x + 1].astype(np.float64)
    c = image[y + 1, x].astype(np.float64)
    d = image[y + 1, x + 1].astype(np.float64)
    return ((1.0 - dy) * ((1.0 - dx) * a + dx * b) + dy * ((1.0 - dx) * c + dx * d)) / 255.0


def _carve(lower, upper, resolution, outside, cameras, intrinsics, height, width):
    pitch = float(np.max(upper - lower)) / float(resolution)
    shape = np.maximum(1, np.ceil((upper - lower) / pitch).astype(np.int64))
    shape_tuple = tuple(int(x) for x in shape)
    indices = np.indices(shape_tuple, dtype=np.int32).reshape(3, -1).T
    points = lower[None, :] + (indices.astype(np.float64) + 0.5) * pitch
    del indices
    original_indices = np.arange(len(points), dtype=np.int64)
    for view in range(len(cameras)):
        if len(points) == 0:
            break
        keep = np.zeros(len(points), dtype=bool)
        for start in range(0, len(points), 131072):
            end = min(start + 131072, len(points))
            u, v, depth = _project(points[start:end], cameras[view], intrinsics[view])
            valid = (depth >= 2.0) & (depth <= 6.0) & (u >= 0.0) & (u <= width - 1.0) & (v >= 0.0) & (v <= height - 1.0)
            distance = ndimage.map_coordinates(outside[view], np.vstack((v, u)), order=1, mode='constant', cval=1000000.0, prefilter=False)
            keep[start:end] = valid & (distance <= 0.65)
        points = points[keep]
        original_indices = original_indices[keep]
    occupied = np.zeros(int(np.prod(shape)), dtype=bool)
    occupied[original_indices] = True
    return occupied.reshape(shape_tuple), lower.copy(), pitch


def _partition(indices, boundary_flags):
    # Fixed-depth spatial partitioning, with additional sampling mass at the boundary.
    mass = 1.0 + 6.0 * boundary_flags.astype(np.float64)
    groups = [np.arange(len(indices), dtype=np.int64)]
    for depth in range(7):
        children = []
        for ids in groups:
            coordinates = indices[ids]
            lower = coordinates.min(axis=0)
            upper = coordinates.max(axis=0)
            axis = int(np.argmax(upper - lower))
            extent = int(upper[axis] - lower[axis])
            if extent == 0:
                children.append(ids)
                continue
            values = coordinates[:, axis] - lower[axis]
            histogram = np.bincount(values, weights=mass[ids], minlength=extent + 1)
            cut = int(np.searchsorted(np.cumsum(histogram), 0.5 * histogram.sum()))
            cut = min(max(cut, 0), extent - 1)
            left = values <= cut
            children.append(ids[left])
            children.append(ids[~left])
        groups = children
    return groups


def _add_cosine(row, level, axis, coefficient, center):
    frequency = float(2 ** level)
    phase = frequency * center / 10.0
    row[3 + 6 * level + axis] += coefficient * np.sin(phase)
    row[6 + 6 * level + axis] += coefficient * np.cos(phase)


def _cell_row(center, radius):
    # Each axis contributes a nonnegative trigonometric distance.
    # 64(1-cos t)-20(1-cos 2t)+(1-cos 4t)
    # equals 8(1-cos t)^3(3+cos t), giving a rounded sixth-power box.
    row = np.zeros(63, dtype=np.float64)
    bias = 1.0
    guard = 0.08
    for axis in range(3):
        r = float(radius[axis])
        level = int(np.clip(np.floor(np.log2(10.0 / r)), 0, 7))
        t = (2.0 ** level) * r / 10.0
        if t >= 0.5:
            x = 2.0 * np.sin(0.5 * t) ** 2
            denominator = 8.0 * x ** 3 * (4.0 - x)
            a = (1.0 - guard) / denominator
            bias -= 45.0 * a
            _add_cosine(row, level, axis, 64.0 * a, center[axis])
            _add_cosine(row, level + 1, axis, -20.0 * a, center[axis])
            _add_cosine(row, level + 2, axis, a, center[axis])
        else:
            # A fourth-power expression avoids cancellation for very thin cells.
            level = int(np.clip(np.floor(np.log2(10.0 / r)), 0, 8))
            t = (2.0 ** level) * r / 10.0
            x = 2.0 * np.sin(0.5 * t) ** 2
            a = (1.0 - guard) / (x * x)
            bias -= 1.5 * a
            _add_cosine(row, level, axis, 2.0 * a, center[axis])
            _add_cosine(row, level + 1, axis, -0.5 * a, center[axis])
        # The long-period term suppresses repeated lobes in the camera ray domain.
        denominator = 2.0 * np.sin(0.1 * r) ** 2
        b = guard / denominator
        bias -= b
        _add_cosine(row, 1, axis, b, center[axis])
    return row, bias


def build(images, cameras, intrinsics):
    images = np.asarray(images, dtype=np.uint8)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    state = _empty_state()
    if images.ndim != 4 or images.shape[-1] != 3:
        raise ValueError('Expected images with shape (V,H,W,3).')
    views, height, width, channels = images.shape
    if cameras.shape != (views, 4, 4) or intrinsics.shape != (views, 3, 3):
        raise ValueError('Camera and intrinsic arrays must match image order.')
    if views == 0:
        return state

    masks = np.min(images, axis=-1) < 248
    lower = np.full(3, -np.inf, dtype=np.float64)
    upper = np.full(3, np.inf, dtype=np.float64)
    outside = []
    for view in range(views):
        yy, xx = np.nonzero(masks[view])
        if len(xx) == 0:
            return state
        u0, u1 = float(xx.min()) - 1.0, float(xx.max()) + 1.0
        v0, v1 = float(yy.min()) - 1.0, float(yy.max()) + 1.0
        uv = np.array([[u0, v0], [u0, v1], [u1, v0], [u1, v1]], dtype=np.float64)
        k = intrinsics[view]
        rays = np.column_stack(((uv[:, 0] - k[0, 2]) / k[0, 0], -(uv[:, 1] - k[1, 2]) / k[1, 1], -np.ones(4)))
        rays = rays @ cameras[view, :3, :3].T
        origin = cameras[view, :3, 3]
        corners = np.concatenate((origin + 2.0 * rays, origin + 6.0 * rays), axis=0)
        lower = np.maximum(lower, corners.min(axis=0))
        upper = np.minimum(upper, corners.max(axis=0))
        outside.append(ndimage.distance_transform_edt(~masks[view]).astype(np.float32))
    if np.any(upper <= lower):
        return state

    coarse, coarse_origin, coarse_pitch = _carve(lower, upper, 64, outside, cameras, intrinsics, height, width)
    coarse_indices = np.argwhere(coarse)
    if len(coarse_indices) == 0:
        return state
    coarse_points = coarse_origin + (coarse_indices + 0.5) * coarse_pitch
    fine_lower = np.maximum(lower, coarse_points.min(axis=0) - 2.0 * coarse_pitch)
    fine_upper = np.minimum(upper, coarse_points.max(axis=0) + 2.0 * coarse_pitch)
    occupied, origin, pitch = _carve(fine_lower, fine_upper, 160, outside, cameras, intrinsics, height, width)
    del outside, coarse, coarse_indices, coarse_points
    indices = np.argwhere(occupied)
    if len(indices) == 0:
        return state

    boundary = occupied & ~ndimage.binary_erosion(occupied, border_value=0)
    is_boundary = boundary[tuple(indices.T)]
    groups = _partition(indices, is_boundary)
    count = len(groups)
    centers = np.empty((count, 3), dtype=np.float64)
    radii = np.empty((count, 3), dtype=np.float64)
    labels = np.empty(len(indices), dtype=np.int32)
    for cell, ids in enumerate(groups):
        a = indices[ids].min(axis=0)
        b = indices[ids].max(axis=0)
        centers[cell] = origin + 0.5 * (a + b + 1.0) * pitch
        radii[cell] = np.maximum(0.58 * (b - a + 1.0) * pitch, 1.5 * pitch)
        labels[ids] = cell

    boundary_ids = np.flatnonzero(is_boundary)
    boundary_indices = indices[boundary_ids]
    points = origin + (boundary_indices + 0.5) * pitch
    point_labels = labels[boundary_ids]
    smoothed = ndimage.gaussian_filter(occupied.astype(np.float32), sigma=1.0)
    normals = np.empty_like(points)
    for axis in range(3):
        gradient = ndimage.sobel(smoothed, axis=axis, mode='constant')
        normals[:, axis] = -gradient[tuple(boundary_indices.T)]
    normals /= np.maximum(np.sqrt(np.sum(normals * normals, axis=1, keepdims=True)), 1e-12)
    del smoothed, gradient

    directions = cameras[:, :3, 2].copy()
    directions /= np.maximum(np.sqrt(np.sum(directions * directions, axis=1, keepdims=True)), 1e-12)
    dots = np.clip(directions @ directions.T, -1.0, 1.0)
    camera_weight = 1.0 / np.sum(np.exp((dots - 1.0) / 0.06), axis=1)
    color_sum = np.zeros((count, 3), dtype=np.float64)
    color_mass = np.zeros(count, dtype=np.float64)
    base_sum = np.zeros(3, dtype=np.float64)

    for view in range(views):
        base_sum += camera_weight[view] * images[view][masks[view]].mean(axis=0) / 255.0
        u, v, depth = _project(points, cameras[view], intrinsics[view])
        valid = (depth > 0.0) & (u >= 0.0) & (u < width - 1.0) & (v >= 0.0) & (v < height - 1.0)
        ids = np.flatnonzero(valid)
        if len(ids) == 0:
            continue
        px = np.floor(u[ids] + 0.5).astype(np.int64)
        py = np.floor(v[ids] + 0.5).astype(np.int64)
        zbuffer = np.full(height * width, np.inf, dtype=np.float64)
        np.minimum.at(zbuffer, py * width + px, depth[ids])
        zbuffer = ndimage.minimum_filter(zbuffer.reshape(height, width), size=3, mode='constant', cval=np.inf)
        toward_camera = cameras[view, :3, 3] - points[ids]
        toward_camera /= np.maximum(np.sqrt(np.sum(toward_camera * toward_camera, axis=1, keepdims=True)), 1e-12)
        facing = np.clip(np.sum(normals[ids] * toward_camera, axis=1), 0.0, 1.0)
        inside = ndimage.distance_transform_edt(masks[view])
        visible = (depth[ids] <= zbuffer[py, px] + 2.5 * pitch) & (inside[py, px] > 1.2) & (facing > 0.03)
        selected = ids[visible]
        if len(selected) == 0:
            continue
        weights = camera_weight[view] * facing[visible] ** 3
        rgb = _sample_rgb(images[view], u[selected], v[selected])
        cell_ids = point_labels[selected]
        color_mass += np.bincount(cell_ids, weights=weights, minlength=count)
        for channel in range(3):
            color_sum[:, channel] += np.bincount(cell_ids, weights=weights * rgb[:, channel], minlength=count)

    base = np.clip(base_sum / camera_weight.sum(), 0.015, 0.985)
    colors = np.tile(base, (count, 1))
    observed = color_mass > 1e-10
    colors[observed] = color_sum[observed] / color_mass[observed, None]
    known = np.flatnonzero(observed)
    if len(known):
        for cell in np.flatnonzero(~observed):
            distance2 = np.sum((centers[known] - centers[cell]) ** 2, axis=1)
            colors[cell] = colors[known[int(np.argmin(distance2))]]
    colors = np.clip(colors, 0.015, 0.985)

    # Layers 0--2 produce analytically clipped cell occupancy gates.
    for cell in range(count):
        row, bias = _cell_row(centers[cell], radii[cell])
        state['pts_linears.0.weight'][cell] = row
        state['pts_linears.0.bias'][cell] = bias
        state['pts_linears.1.weight'][cell, cell] = -8.0
        state['pts_linears.1.bias'][cell] = 1.0
        state['pts_linears.2.weight'][cell, cell] = -1.0
        state['pts_linears.2.bias'][cell] = 1.0

    density = 8.0 / np.maximum(np.min(radii, axis=1), pitch)
    relative_density = density / np.median(density)
    overlaps = np.all(np.abs(centers[:, None, :] - centers[None, :, :]) <= radii[:, None, :] + radii[None, :, :], axis=2)
    overlap_bound = float(np.max(np.sum(overlaps * relative_density[None, :], axis=1)))

    # Fixed interpolation of log(x), not a regression or linear solve.
    # log(sum density*color) - log(sum density*(1-color)) yields a color logit.
    epsilon = 0.03
    low = epsilon * float(min(base.min(), (1.0 - base).min()))
    high = epsilon + max(overlap_bound, 1.0)
    knots = np.geomspace(low, high, 21)
    slopes = np.diff(np.log(knots)) / np.diff(knots)
    log_coefficients = np.concatenate(([slopes[0]], np.diff(slopes)))
    for channel in range(3):
        for complement in range(2):
            signal = relative_density * (colors[:, channel] if complement == 0 else 1.0 - colors[:, channel])
            prior = epsilon * (base[channel] if complement == 0 else 1.0 - base[channel])
            first = (2 * channel + complement) * 20
            for j in range(20):
                row_index = first + j
                state['pts_linears.3.weight'][row_index, :count] = signal
                state['pts_linears.3.bias'][row_index] = prior - (0.0 if j == 0 else knots[j])
            sign = 1.0 if complement == 0 else -1.0
            state['feature_linear.weight'][channel, first:first + 20] = sign * log_coefficients
            # Both logarithms have the same constant intercept, which cancels.

    state['pts_linears.3.weight'][120, :count] = density
    state['alpha_linear.weight'][0, 120] = 1.0
    for channel in range(3):
        state['views_linears.0.weight'][channel, channel] = 1.0
        state['views_linears.0.weight'][channel + 3, channel] = -1.0
        state['rgb_linear.weight'][channel, channel] = 1.0
        state['rgb_linear.weight'][channel, channel + 3] = -1.0
    return state
