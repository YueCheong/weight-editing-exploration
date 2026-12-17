import numpy as np
import scipy.ndimage as ndi
import math


def _interp(x, xp, values):
    values = np.asarray(values, dtype=np.float64)
    flat = values.reshape(len(xp), -1)
    out = np.empty((len(x), flat.shape[1]), dtype=np.float64)
    for j in range(flat.shape[1]):
        out[:, j] = np.interp(x, xp, flat[:, j])
    return out.reshape((len(x),) + values.shape[1:])


def _locations(z, values, count, uniform):
    # Fixed quantiles of axial length and measured total variation.
    f = np.asarray(values).reshape(len(z), -1)
    variation = np.mean(np.abs(np.diff(f, axis=0)), axis=1)
    length = np.diff(z) / (z[-1] - z[0])
    if variation.sum() > 1e-12:
        mass = uniform * length + (1.0 - uniform) * variation / variation.sum()
    else:
        mass = length
    cumulative = np.concatenate(([0.0], np.cumsum(mass)))
    cumulative /= cumulative[-1]
    return np.interp(np.linspace(0.0, 1.0, count), cumulative, z)


def _hinge_coefficients(knots, values):
    # f(z) = values[0] + sum_j c[j] ReLU(z-knots[j]).
    # This is the explicit identity for linear interpolation with constant tails.
    slopes = np.diff(values) / np.diff(knots)
    c = np.empty(len(knots), dtype=np.float64)
    c[0] = slopes[0]
    c[1:-1] = np.diff(slopes)
    c[-1] = -slopes[-1]
    return c


def _grid_values(volume, points, lower, spacing):
    points = np.asarray(points, dtype=np.float64)
    coordinates = ((points - lower) / spacing).reshape(-1, 3).T
    out = ndi.map_coordinates(volume, coordinates, order=0,
                              mode='constant', cval=0, prefilter=False)
    return out.reshape(points.shape[:-1])


def _carve(lower, upper, dimensions, signed_masks, cameras, intrinsics):
    axes = [np.linspace(lower[j], upper[j], dimensions[j]) for j in range(3)]
    points = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1, 3)
    active = np.arange(len(points), dtype=np.int64)
    for i in range(len(cameras)):
        R = cameras[i, :3, :3]
        t = cameras[i, :3, 3]
        K = intrinsics[i]
        kept = []
        for begin in range(0, len(active), 65536):
            ids = active[begin:begin + 65536]
            pc = (points[ids] - t) @ R
            depth = -pc[:, 2]
            denominator = np.maximum(depth, 1e-8)
            u = K[0, 0] * pc[:, 0] / denominator + K[0, 2]
            v = K[1, 2] - K[1, 1] * pc[:, 1] / denominator
            distance = ndi.map_coordinates(signed_masks[i], [v, u], order=1,
                                          mode='constant', cval=-1000.0,
                                          prefilter=False)
            good = (depth >= 2.0) & (depth <= 6.0) & (distance >= -0.35)
            if np.any(good):
                kept.append(ids[good])
        if not kept:
            raise ValueError('The supplied silhouettes have no sampled common volume.')
        active = np.concatenate(kept)
    occupied = np.zeros(len(points), dtype=np.uint8)
    occupied[active] = 1
    return occupied.reshape(tuple(dimensions)), axes


def _surface_colors(points, normals, images, cameras, intrinsics,
                    signed_masks, occupied, lower, spacing, extent, fallback):
    count = len(points)
    observations = np.zeros((len(images), count, 3), dtype=np.float64)
    weights = np.zeros((len(images), count), dtype=np.float64)
    loose_weights = np.zeros_like(weights)
    first_step = max(2.2 * float(np.max(spacing)), 0.008 * extent)
    steps = np.concatenate((np.linspace(first_step, 0.10 * extent, 10),
                            np.linspace(0.12 * extent, extent, 28)))
    for i in range(len(images)):
        R = cameras[i, :3, :3]
        t = cameras[i, :3, 3]
        K = intrinsics[i]
        pc = (points - t) @ R
        depth = -pc[:, 2]
        denominator = np.maximum(depth, 1e-8)
        u = K[0, 0] * pc[:, 0] / denominator + K[0, 2]
        v = K[1, 2] - K[1, 1] * pc[:, 1] / denominator
        distance = ndi.map_coordinates(signed_masks[i], [v, u], order=1,
                                      mode='constant', cval=-1000.0,
                                      prefilter=False)
        toward_camera = t - points
        toward_camera /= np.maximum(np.sqrt(np.sum(toward_camera ** 2, axis=1,
                                                    keepdims=True)), 1e-12)
        front = np.maximum(np.sum(normals * toward_camera, axis=1), 0.0)
        valid_depth = (depth >= 2.0) & (depth <= 6.0)
        loose_weights[i] = front ** 4 * (distance > -0.1) * valid_depth
        w = front ** 4 * (distance > 1.0) * valid_depth
        ids = np.flatnonzero(w > 1e-8)
        if len(ids):
            outward = (points[ids, None, :] +
                       toward_camera[ids, None, :] * steps[None, :, None])
            blocked = np.any(_grid_values(occupied, outward, lower, spacing) > 0,
                             axis=1)
            w[ids[blocked]] = 0.0
        weights[i] = w
        smoothed = ndi.gaussian_filter(images[i].astype(np.float32) / 255.0,
                                       sigma=(0.65, 0.65, 0.0), mode='nearest')
        for c in range(3):
            observations[i, :, c] = ndi.map_coordinates(
                smoothed[:, :, c], [v, u], order=1, mode='constant',
                cval=1.0, prefilter=False)
    result = np.empty((count, 3), dtype=np.float64)
    for j in range(count):
        w = weights[:, j]
        if w.sum() < 1e-10:
            w = loose_weights[:, j]
        if w.sum() < 1e-10:
            result[j] = fallback
        else:
            result[j] = np.sum(observations[:, j] * w[:, None], axis=0) / w.sum()
    return np.clip(result, 0.01, 0.99)


def build(images, cameras, intrinsics):
    images = np.asarray(images, dtype=np.uint8)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    if images.ndim != 4 or images.shape[1:] != (400, 400, 3):
        raise ValueError('Expected images of shape (V,400,400,3).')
    if cameras.shape != (len(images), 4, 4):
        raise ValueError('Unexpected camera shape.')
    if intrinsics.shape != (len(images), 3, 3):
        raise ValueError('Unexpected intrinsics shape.')

    signed_masks = []
    bounding_lowers = []
    bounding_uppers = []
    foreground_samples = []
    for i in range(len(images)):
        mask = np.min(images[i], axis=2) < 245
        mask = ndi.binary_closing(mask, structure=np.ones((3, 3), dtype=bool))
        labels, number = ndi.label(mask)
        if number == 0:
            raise ValueError('An image has no foreground.')
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        mask = ndi.binary_fill_holes(labels == int(np.argmax(sizes)))
        signed = (ndi.distance_transform_edt(mask) -
                  ndi.distance_transform_edt(~mask)).astype(np.float32)
        signed_masks.append(signed)
        foreground_samples.append(images[i][signed > 2.0][::8])
        yy, xx = np.nonzero(mask)
        us = [float(xx.min()) - 1.0, float(xx.max()) + 1.0]
        vs = [float(yy.min()) - 1.0, float(yy.max()) + 1.0]
        K = intrinsics[i]
        rays = np.array([[(u - K[0, 2]) / K[0, 0],
                          -(v - K[1, 2]) / K[1, 1], -1.0]
                         for u in us for v in vs], dtype=np.float64)
        directions = rays @ cameras[i, :3, :3].T
        corners = (cameras[i, :3, 3] +
                   directions[:, None, :] * np.array([2.0, 6.0])[None, :, None])
        corners = corners.reshape(-1, 3)
        bounding_lowers.append(corners.min(axis=0))
        bounding_uppers.append(corners.max(axis=0))
    fallback = np.median(np.concatenate(foreground_samples, axis=0), axis=0) / 255.0
    initial_lower = np.max(bounding_lowers, axis=0)
    initial_upper = np.min(bounding_uppers, axis=0)
    if np.any(initial_upper <= initial_lower):
        raise ValueError('Inconsistent geometric bounds.')

    coarse, coarse_axes = _carve(initial_lower, initial_upper, (56, 56, 112),
                                 signed_masks, cameras, intrinsics)
    indices = np.nonzero(coarse)
    coarse_step = np.array([a[1] - a[0] for a in coarse_axes])
    lower = np.array([coarse_axes[j][indices[j].min()] for j in range(3)])
    upper = np.array([coarse_axes[j][indices[j].max()] for j in range(3)])
    lower = np.maximum(initial_lower, lower - 2.0 * coarse_step)
    upper = np.minimum(initial_upper, upper + 2.0 * coarse_step)
    occupied, axes = _carve(lower, upper, (96, 96, 256),
                            signed_masks, cameras, intrinsics)
    labels, number = ndi.label(occupied)
    if number > 1:
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        occupied = (labels == int(np.argmax(sizes))).astype(np.uint8)
    del labels, coarse
    spacing = np.array([a[1] - a[0] for a in axes])
    lower = np.array([a[0] for a in axes])
    upper = np.array([a[-1] for a in axes])

    counts = occupied.sum(axis=(0, 1)).astype(np.float64)
    valid_z = counts >= 4.0
    if np.count_nonzero(valid_z) < 8:
        raise ValueError('Insufficient occupied horizontal sections.')
    raw_z = axes[2][valid_z]
    x_mass = occupied.sum(axis=1).astype(np.float64)
    y_mass = occupied.sum(axis=0).astype(np.float64)
    center_x = np.sum(x_mass * axes[0][:, None], axis=0)[valid_z] / counts[valid_z]
    center_y = np.sum(y_mass * axes[1][:, None], axis=0)[valid_z] / counts[valid_z]
    radius = np.sqrt(counts[valid_z] * spacing[0] * spacing[1] / math.pi)
    center_x = ndi.gaussian_filter1d(ndi.median_filter(center_x, size=5), 0.8)
    center_y = ndi.gaussian_filter1d(ndi.median_filter(center_y, size=5), 0.8)
    radius = ndi.gaussian_filter1d(ndi.median_filter(radius, size=3), 0.65)
    z_lower = raw_z[0] - 0.5 * spacing[2]
    z_upper = raw_z[-1] + 0.5 * spacing[2]
    height = z_upper - z_lower
    section_z = np.concatenate(([z_lower], raw_z, [z_upper]))
    section_r = np.concatenate(([0.0], radius, [0.0]))
    section_x = np.concatenate(([center_x[0]], center_x, [center_x[-1]]))
    section_y = np.concatenate(([center_y[0]], center_y, [center_y[-1]]))
    geometry_z = _locations(section_z, section_r, 48, 0.62)
    geometry_r = np.interp(geometry_z, section_z, section_r)
    geometry_x = np.interp(geometry_z, section_z, section_x)
    geometry_y = np.interp(geometry_z, section_z, section_y)
    middle = (raw_z > z_lower + 0.15 * height) & (raw_z < z_upper - 0.15 * height)
    center = np.array([np.median(center_x[middle]), np.median(center_y[middle])])

    top_indices = np.max(np.where(occupied > 0,
                                 np.arange(occupied.shape[2])[None, None, :], -1),
                         axis=2)
    has_top = top_indices >= 0
    top_heights = axes[2][np.maximum(top_indices, 0)] + 0.5 * spacing[2]
    nearest = ndi.distance_transform_edt(~has_top, return_distances=False,
                                        return_indices=True)
    top_heights = top_heights[tuple(nearest)]
    top_center = np.array([np.interp(z_upper - 0.08 * height, raw_z, center_x),
                           np.interp(z_upper - 0.08 * height, raw_z, center_y)])
    top_radius = float(np.max(radius[raw_z > z_upper - 0.25 * height]))
    xx, yy = np.meshgrid(axes[0], axes[1], indexing='ij')
    core = (((xx - top_center[0]) ** 2 + (yy - top_center[1]) ** 2 <
             (0.6 * top_radius) ** 2) & has_top)
    top_level = float(np.median(top_heights[core])) if np.any(core) else z_upper
    gate_end = float(np.clip(top_level - 0.004 * height,
                             z_lower + 0.75 * height, z_upper - 0.001 * height))
    gate_start = gate_end - 0.025 * height

    angles = np.arange(8, dtype=np.float64) * (2.0 * math.pi / 8.0)
    normals_xy = np.stack((np.cos(angles), np.sin(angles)), axis=1)
    tangents_xy = np.stack((-np.sin(angles), np.cos(angles)), axis=1)
    dense_z = np.linspace(z_lower + 0.012 * height, gate_start, 64)
    radial_bound = 1.1 * max(math.hypot(x - center[0], y - center[1])
                             for x in [lower[0], upper[0]]
                             for y in [lower[1], upper[1]])
    radial_steps = np.linspace(0.0, radial_bound, 192)
    radial_grid = np.empty((64, 8, 192, 3), dtype=np.float64)
    radial_grid[:, :, :, :2] = (center[None, None, None, :] +
                                normals_xy[None, :, None, :] *
                                radial_steps[None, None, :, None])
    radial_grid[:, :, :, 2] = dense_z[:, None, None]
    radial_inside = _grid_values(occupied, radial_grid, lower, spacing) > 0
    last = np.max(np.where(radial_inside, np.arange(192)[None, None, :], -1), axis=2)
    distances = (last.astype(np.float64) + 0.5) * (radial_steps[1] - radial_steps[0])
    fallback_radii = np.interp(dense_z, geometry_z, geometry_r)[:, None]
    distances = np.where(last >= 0, distances, fallback_radii)
    side_points = np.empty((64, 8, 3), dtype=np.float64)
    side_points[:, :, :2] = center + distances[:, :, None] * normals_xy[None, :, :]
    side_points[:, :, 2] = dense_z[:, None]
    side_normals = np.zeros_like(side_points)
    side_normals[:, :, :2] = normals_xy[None, :, :]

    top_x = np.linspace(top_center[0] - top_radius, top_center[0] + top_radius, 5)
    top_y = np.linspace(top_center[1] - top_radius, top_center[1] + top_radius, 5)
    top_step = float(top_x[1] - top_x[0])
    top_points = np.zeros((25, 3), dtype=np.float64)
    for i in range(5):
        for j in range(5):
            delta = np.array([top_x[i], top_y[j]]) - top_center
            distance = math.sqrt(float(np.sum(delta ** 2)))
            if distance > 0.92 * top_radius:
                delta *= 0.92 * top_radius / distance
            top_points[5 * i + j, :2] = top_center + delta
    top_coordinates = ((top_points[:, :2] - lower[:2]) / spacing[:2]).T
    top_points[:, 2] = ndi.map_coordinates(top_heights, top_coordinates, order=1,
                                         mode='nearest', prefilter=False)
    top_normals = np.zeros((25, 3), dtype=np.float64)
    top_normals[:, 2] = 1.0
    all_points = np.concatenate((side_points.reshape(-1, 3), top_points), axis=0)
    all_normals = np.concatenate((side_normals.reshape(-1, 3), top_normals), axis=0)
    extent = math.sqrt(float(np.sum((upper - lower) ** 2)))
    colors = _surface_colors(all_points, all_normals, images, cameras, intrinsics,
                              signed_masks, occupied, lower, spacing, extent, fallback)
    side_colors = colors[:512].reshape(64, 8, 3)
    side_colors = ndi.gaussian_filter1d(side_colors, 0.65, axis=0, mode='nearest')
    side_logits = np.log(side_colors / (1.0 - side_colors))
    top_colors = colors[512:]
    top_logits = np.log(top_colors / (1.0 - top_colors))
    color_z = _locations(dense_z, side_logits, 8, 0.45)
    node_logits = _interp(color_z, dense_z, side_logits)
    color_r = np.interp(color_z, dense_z, distances.mean(axis=1))
    color_r = np.maximum(color_r, 4.0 * max(spacing[0], spacing[1]))
    axial_logits = node_logits.mean(axis=1)
    angular_delta = node_logits - axial_logits[:, None, :]
    top_in_disk = np.array([(top_x[i] - top_center[0]) ** 2 +
                            (top_y[j] - top_center[1]) ** 2 <= top_radius ** 2 * 1.001
                            for i in range(5) for j in range(5)])
    top_mean = top_logits[top_in_disk].mean(axis=0)
    top_delta = top_logits - top_mean

    state = {}
    for layer, width in enumerate([63, 128, 128, 128]):
        state['pts_linears.%d.weight' % layer] = np.zeros((128, width), dtype=np.float64)
        state['pts_linears.%d.bias' % layer] = np.zeros(128, dtype=np.float64)
    for name, shape in [('alpha_linear.weight', (1, 128)),
                        ('alpha_linear.bias', (1,)),
                        ('feature_linear.weight', (128, 128)),
                        ('feature_linear.bias', (128,)),
                        ('views_linears.0.weight', (64, 155)),
                        ('views_linears.0.bias', (64,)),
                        ('rgb_linear.weight', (3, 64)),
                        ('rgb_linear.bias', (3,))]:
        state[name] = np.zeros(shape, dtype=np.float64)
    W = [state['pts_linears.%d.weight' % i] for i in range(4)]
    b = [state['pts_linears.%d.bias' % i] for i in range(4)]
    used = [0, 0, 0, 0]

    def put0(vector, bias):
        index = used[0]
        if index >= 128:
            raise ValueError('First-layer capacity exceeded.')
        used[0] += 1
        W[0][index, :3] = 10.0 * np.asarray(vector)
        b[0][index] = bias
        return index

    def put(layer, coefficients, bias=0.0):
        index = used[layer]
        if index >= 128:
            raise ValueError('Layer capacity exceeded.')
        used[layer] += 1
        W[layer][index] = coefficients
        b[layer][index] = bias
        return index

    def unit(index):
        result = np.zeros(128, dtype=np.float64)
        result[index] = 1.0
        return result

    shift = 16.0
    offset = 12.0
    raw0 = [put0([1.0, 0.0, 0.0], shift),
            put0([0.0, 1.0, 0.0], shift),
            put0([0.0, 0.0, 1.0], shift)]
    E0 = np.stack([unit(i) for i in raw0])
    geometry_h = [put0([0.0, 0.0, 1.0], -z) for z in geometry_z]
    color_h = [put0([0.0, 0.0, 1.0], -z) for z in color_z]
    tangent_h = []
    for k in range(4):
        t = tangents_xy[k]
        tangent_h.append(put0([t[0], t[1], 0.0], -float(t @ center)))
    facing_h = []
    for n in normals_xy:
        facing_h.append(put0([-n[0], -n[1], 0.0], float(n @ center)))
    top_specs = []
    for i in range(5):
        top_specs.append((('x', i), np.array([1.0 / top_step, 0.0, 0.0]),
                          -top_x[i] / top_step))
    for j in range(5):
        top_specs.append((('y', j), np.array([0.0, 1.0 / top_step, 0.0]),
                          -top_y[j] / top_step))
    for difference in range(-4, 5):
        top_specs.append((('d', difference),
                          np.array([1.0 / top_step, -1.0 / top_step, 0.0]),
                          -(top_x[0] - top_y[0]) / top_step - difference))
    top_h = {}
    for key, vector, bias in top_specs:
        top_h[key] = put0(vector, bias)
    gate_h0 = put0([0.0, 0.0, 1.0], -gate_start)
    gate_h1 = put0([0.0, 0.0, 1.0], -gate_end)
    gate_expression = (unit(gate_h0) - unit(gate_h1)) / (gate_end - gate_start)

    cx_expression = np.zeros(128)
    cy_expression = np.zeros(128)
    radius_expression = np.zeros(128)
    cx_expression[geometry_h] = _hinge_coefficients(geometry_z, geometry_x)
    cy_expression[geometry_h] = _hinge_coefficients(geometry_z, geometry_y)
    radius_expression[geometry_h] = _hinge_coefficients(geometry_z, geometry_r)
    norm_nodes = []
    for angle in np.arange(16) * (2.0 * math.pi / 16.0):
        nx, ny = math.cos(angle), math.sin(angle)
        expression = nx * (E0[0] - cx_expression) + ny * (E0[1] - cy_expression)
        bias = -nx * (shift + geometry_x[0]) - ny * (shift + geometry_y[0])
        norm_nodes.append(put(1, expression, bias))
    radius_node = put(1, radius_expression, 1.0 + geometry_r[0])
    outside_node = put(1, unit(geometry_h[0]) + unit(geometry_h[-1]) - E0[2],
                       shift + geometry_z[0])
    abs_tangent = []
    for k in range(4):
        t = tangents_xy[k]
        expression = 2.0 * unit(tangent_h[k]) - t[0] * E0[0] - t[1] * E0[1]
        bias = shift * (t[0] + t[1]) + float(t @ center)
        abs_tangent.append(put(1, expression, bias))
    left_width = np.concatenate(([color_z[1] - color_z[0]], np.diff(color_z)))
    right_width = np.concatenate((np.diff(color_z), [color_z[-1] - color_z[-2]]))
    left_rate = 1.0 / left_width
    right_rate = 1.0 / right_width
    abs_vertical = []
    for j in range(8):
        expression = -left_rate[j] * E0[2]
        expression = expression + (left_rate[j] + right_rate[j]) * unit(color_h[j])
        abs_vertical.append(put(1, expression, left_rate[j] * (shift + color_z[j])))
    facing_nodes = [put(1, unit(i)) for i in facing_h]
    diagonal_nodes = np.empty((8, 8), dtype=np.int64)
    angular_scale = color_r * math.sin(math.pi / 4.0)
    for j in range(8):
        vertical_expression = (left_rate[j] * E0[2] +
                               (right_rate[j] - left_rate[j]) * unit(color_h[j]))
        vertical_bias = -left_rate[j] * (shift + color_z[j])
        for k in range(8):
            t = tangents_xy[k]
            angular_expression = (t[0] * E0[0] + t[1] * E0[1]) / angular_scale[j]
            angular_bias = -(shift * (t[0] + t[1]) + float(t @ center)) / angular_scale[j]
            diagonal_nodes[j, k] = put(1, angular_expression - vertical_expression,
                                        angular_bias - vertical_bias)
    raw1 = [put(1, unit(i)) for i in raw0]
    E1 = np.stack([unit(i) for i in raw1])
    baseline1 = []
    for c in range(3):
        expression = np.zeros(128)
        expression[color_h] = _hinge_coefficients(color_z, axial_logits[:, c])
        expression += (top_mean[c] - axial_logits[-1, c]) * gate_expression
        baseline1.append(put(1, expression, offset + axial_logits[0, c]))
    top_absolute = {}
    for key, vector, bias in top_specs:
        expression = 2.0 * unit(top_h[key]) - vector @ E0
        top_absolute[key] = put(1, expression, shift * vector.sum() - bias)
    gate1 = put(1, gate_expression)

    expression = unit(radius_node) - 4.0 * unit(outside_node)
    for i in norm_nodes:
        expression -= (math.pi / 16.0) * unit(i)
    density2 = put(2, expression, -1.0 - 0.0004)
    side2 = np.empty((8, 8), dtype=np.int64)
    for j in range(8):
        a = right_rate[j]
        c = left_rate[j]
        kappa = (a - c) / (a + c)
        lam = 2.0 * a * c / (a + c)
        vertical_expression = kappa * unit(abs_vertical[j]) + lam * E1[2]
        vertical_bias = -lam * (shift + color_z[j])
        for k in range(8):
            t = tangents_xy[k]
            angular_expression = (t[0] * E1[0] + t[1] * E1[1]) / angular_scale[j]
            angular_bias = -(shift * (t[0] + t[1]) + float(t @ center)) / angular_scale[j]
            expression = (-unit(int(diagonal_nodes[j, k]))
                          - 0.5 / angular_scale[j] * unit(abs_tangent[k % 4])
                          - 0.5 * unit(abs_vertical[j])
                          + 0.5 * angular_expression - 0.5 * vertical_expression
                          - 4.0 / color_r[j] * unit(facing_nodes[k]))
            side2[j, k] = put(2, expression,
                              1.0 + 0.5 * angular_bias - 0.5 * vertical_bias)
    top2 = []
    for i in range(5):
        for j in range(5):
            expression = -0.5 * (unit(top_absolute[('x', i)]) +
                                 unit(top_absolute[('y', j)]) +
                                 unit(top_absolute[('d', i - j)]))
            top2.append(put(2, expression, 1.0))
    baseline2 = [put(2, unit(i)) for i in baseline1]
    gate2 = put(2, unit(gate1))

    density3a = put(3, unit(density2))
    density3b = put(3, unit(density2), -0.012)
    side3 = [put(3, unit(int(i)) - unit(gate2)) for i in side2.ravel()]
    top3 = [put(3, unit(i) + unit(gate2), -1.0) for i in top2]
    baseline3 = [put(3, unit(i)) for i in baseline2]
    state['alpha_linear.weight'][0, density3a] = 18000.0
    state['alpha_linear.weight'][0, density3b] = -18000.0
    angular_delta = angular_delta.reshape(64, 3)
    for c in range(3):
        state['feature_linear.weight'][c, baseline3[c]] = 1.0
        state['feature_linear.weight'][c, side3] = angular_delta[:, c]
        state['feature_linear.weight'][c, top3] = top_delta[:, c]
        state['feature_linear.bias'][c] = -offset
        state['views_linears.0.weight'][c, c] = 1.0
        state['views_linears.0.weight'][c + 3, c] = -1.0
        state['rgb_linear.weight'][c, c] = 1.0
        state['rgb_linear.weight'][c, c + 3] = -1.0
    # Direction channels and unused channels remain exactly zero.
    result = {key: value.astype(np.float32) for key, value in state.items()}
    if sum(value.size for value in result.values()) != 84548:
        raise ValueError('Incorrect parameter count.')
    if not all(np.all(np.isfinite(value)) for value in result.values()):
        raise ValueError('Nonfinite constructed weights.')
    return result
