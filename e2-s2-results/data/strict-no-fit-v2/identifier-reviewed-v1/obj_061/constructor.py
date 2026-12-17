import numpy as np
from scipy import ndimage as ndi


def _empty_weights():
    w = {}
    for i in range(4):
        w['pts_linears.%d.weight' % i] = np.zeros((128, 63 if i == 0 else 128), np.float32)
        w['pts_linears.%d.bias' % i] = np.zeros(128, np.float32)
    for name, ni, no in [('alpha_linear', 128, 1), ('feature_linear', 128, 128), ('views_linears.0', 155, 64), ('rgb_linear', 64, 3)]:
        w[name + '.weight'] = np.zeros((no, ni), np.float32)
        w[name + '.bias'] = np.zeros(no, np.float32)
    return w


def _silhouettes(images):
    masks, carving_masks, distances, samples = [], [], [], []
    for im in images:
        a = im.astype(np.float32)
        border = np.concatenate((a[0], a[-1], a[:, 0], a[:, -1]), axis=0)
        bg = np.median(border, axis=0)
        noise = np.max(np.abs(border - bg), axis=1)
        threshold = max(8.0, float(np.percentile(noise, 99)) + 4.0)
        mask = np.max(np.abs(a - bg), axis=2) > threshold
        mask = ndi.binary_closing(mask, structure=np.ones((3, 3), bool))
        labels, count = ndi.label(mask)
        if count:
            sizes = np.bincount(labels.ravel())
            sizes[0] = 0
            mask = labels == int(np.argmax(sizes))
            mask = ndi.binary_fill_holes(mask)
        masks.append(mask)
        carving_masks.append(ndi.binary_dilation(mask, iterations=1))
        distances.append(ndi.distance_transform_edt(mask).astype(np.float32))
        if np.any(mask):
            samples.append(a[mask][::37] / 255.0)
    fallback = np.median(np.concatenate(samples, axis=0), axis=0) if samples else np.full(3, 0.4)
    return masks, carving_masks, distances, fallback


def _frustum_bounds(masks, cameras, intrinsics):
    lower = np.full(3, -np.inf)
    upper = np.full(3, np.inf)
    for mask, cam, k in zip(masks, cameras, intrinsics):
        yy, xx = np.nonzero(mask)
        if len(xx) == 0:
            continue
        us = [float(xx.min()) - 1.5, float(xx.max()) + 1.5]
        vs = [float(yy.min()) - 1.5, float(yy.max()) + 1.5]
        rays = np.array([[(u - k[0, 2]) / k[0, 0], -(v - k[1, 2]) / k[1, 1], -1.0] for v in vs for u in us])
        rays = rays @ cam[:3, :3].T
        corners = np.concatenate((cam[:3, 3] + 2.0 * rays, cam[:3, 3] + 6.0 * rays), axis=0)
        lower = np.maximum(lower, corners.min(axis=0))
        upper = np.minimum(upper, corners.max(axis=0))
    return lower, upper


def _carve(axes, cameras, intrinsics, masks):
    shape = tuple(len(a) for a in axes)
    total = int(np.prod(shape))
    points = np.empty((total, 3), np.float64)
    for j in range(3):
        sh = [1, 1, 1]
        sh[j] = shape[j]
        points[:, j] = np.broadcast_to(axes[j].reshape(sh), shape).reshape(-1)
    live = np.arange(total)
    for cam, k, mask in zip(cameras, intrinsics, masks):
        if live.size == 0:
            break
        local = (points[live] - cam[:3, 3]) @ cam[:3, :3]
        depth = -local[:, 2]
        safe_depth = np.maximum(depth, 1e-8)
        u = k[0, 0] * local[:, 0] / safe_depth + k[0, 2]
        v = k[1, 2] - k[1, 1] * local[:, 1] / safe_depth
        height, width = mask.shape
        good = (depth >= 2.0 - 1e-4) & (depth <= 6.0 + 1e-4)
        good &= (u >= -0.5) & (u < width - 0.5) & (v >= -0.5) & (v < height - 0.5)
        ix = np.floor(np.clip(u, 0, width - 1) + 0.5).astype(np.int32)
        iy = np.floor(np.clip(v, 0, height - 1) + 0.5).astype(np.int32)
        good &= mask[iy, ix]
        live = live[good]
    occupied = np.zeros(total, bool)
    occupied[live] = True
    return occupied.reshape(shape), points[live]


def _surface_colors(surface, sign, valid, axis_u, axis_v, normal_axis, u_axis, v_axis, images, cameras, intrinsics, distances, fallback):
    dv = float(axis_v[1] - axis_v[0])
    du = float(axis_u[1] - axis_u[0])
    smooth = ndi.gaussian_filter(surface, 1.0, mode='nearest')
    grad_v, grad_u = np.gradient(smooth, dv, du)
    uu, vv = np.meshgrid(axis_u, axis_v)
    points = np.empty((surface.size, 3), np.float64)
    points[:, normal_axis] = surface.ravel()
    points[:, u_axis] = uu.ravel()
    points[:, v_axis] = vv.ravel()
    normals = np.empty_like(points)
    normals[:, normal_axis] = sign
    normals[:, u_axis] = -sign * grad_u.ravel()
    normals[:, v_axis] = -sign * grad_v.ravel()
    normals /= np.maximum(np.sqrt(np.sum(normals * normals, axis=1, keepdims=True)), 1e-12)
    accum = np.zeros((len(points), 3), np.float64)
    mass = np.zeros(len(points), np.float64)
    foreground = valid.ravel()
    for im, cam, k, distance in zip(images, cameras, intrinsics, distances):
        to_camera = cam[:3, 3] - points
        length = np.sqrt(np.sum(to_camera * to_camera, axis=1))
        facing = np.sum(normals * to_camera, axis=1) / np.maximum(length, 1e-12)
        local = (points - cam[:3, 3]) @ cam[:3, :3]
        depth = -local[:, 2]
        safe_depth = np.maximum(depth, 1e-8)
        px = k[0, 0] * local[:, 0] / safe_depth + k[0, 2]
        py = k[1, 2] - k[1, 1] * local[:, 1] / safe_depth
        height, width = im.shape[:2]
        usable = foreground & (depth > 0) & (facing > 0)
        usable &= sign * to_camera[:, normal_axis] > 0
        usable &= (px >= 1) & (px <= width - 2) & (py >= 1) & (py <= height - 2)
        coords = np.vstack((py, px))
        edge_distance = ndi.map_coordinates(distance, coords, order=1, mode='constant', cval=0.0, prefilter=False)
        weight = np.maximum(facing, 0.0) ** 10
        weight *= np.clip((edge_distance - 1.0) / 2.0, 0.0, 1.0)
        weight *= usable
        if not np.any(weight > 0):
            continue
        for channel in range(3):
            values = ndi.map_coordinates(im[:, :, channel].astype(np.float32) / 255.0, coords, order=1, mode='nearest', prefilter=False)
            accum[:, channel] += weight * values
        mass += weight
    good = (mass > 1e-10).reshape(surface.shape)
    color = (accum / np.maximum(mass[:, None], 1e-10)).reshape(surface.shape + (3,))
    if np.any(good):
        nearest = ndi.distance_transform_edt(~good, return_distances=False, return_indices=True)
        color[~good] = color[nearest[0][~good], nearest[1][~good]]
    else:
        color[:] = fallback
    return np.clip(color, 0.02, 0.98)


def _edge_knots(axis, low, high, energy, count, edge_count, anchors):
    # Image-gradient nonmaximum suppression; no model is scored.
    span = float(high - low)
    step = float(axis[1] - axis[0])
    positions = 0.5 * (axis[1:] + axis[:-1])
    energy = ndi.gaussian_filter1d(np.asarray(energy, np.float64), 0.65, mode='nearest')
    interior = (positions > low + 0.11 * span) & (positions < high - 0.11 * span)
    window = max(3, int(round(0.07 * len(axis))))
    peaks = energy >= ndi.maximum_filter1d(energy, size=window, mode='nearest')
    floor = max(0.004, 2.0 * float(np.median(energy[interior]))) if np.any(interior) else np.inf
    indices = np.flatnonzero(interior & peaks & (energy > floor))
    indices = indices[np.argsort(-energy[indices], kind='stable')]
    edges = []
    for index in indices:
        position = float(positions[index])
        if all(abs(position - other) >= 0.10 * span for other in edges):
            edges.append(position)
        if len(edges) == edge_count:
            break
    knots = [float(low), float(high)]
    knots.extend(float(low + a * span) for a in anchors)
    half_width = max(0.8 * step, 0.006 * span)
    for edge in edges:
        knots.extend([edge - half_width, edge + half_width])
    knots.sort()
    merged = []
    for value in knots:
        if not merged or value - merged[-1] > 0.002 * span:
            merged.append(value)
    # Complete a fixed-size interpolation mesh by bisecting its largest gaps.
    while len(merged) < count:
        gaps = np.diff(merged)
        j = int(np.argmax(gaps))
        merged.insert(j + 1, 0.5 * (merged[j] + merged[j + 1]))
    return np.asarray(merged, np.float64)


def build(images, cameras, intrinsics):
    images = np.asarray(images)
    cameras = np.asarray(cameras, np.float64)
    intrinsics = np.asarray(intrinsics, np.float64)
    result = _empty_weights()
    masks, carving_masks, distances, fallback = _silhouettes(images)
    lower, upper = _frustum_bounds(masks, cameras, intrinsics)
    if not np.all(np.isfinite(lower)) or not np.all(np.isfinite(upper)) or np.any(upper <= lower):
        return result

    # Fixed coarse-to-fine silhouette intersection, without photometric scoring.
    coarse_axes = [np.linspace(lower[j], upper[j], 56) for j in range(3)]
    coarse_volume, coarse_points = _carve(coarse_axes, cameras, intrinsics, carving_masks)
    if len(coarse_points) == 0:
        return result
    coarse_step = (upper - lower) / 55.0
    actual_lower = coarse_points.min(axis=0)
    actual_upper = coarse_points.max(axis=0)
    order = np.argsort(actual_upper - actual_lower)
    normal_axis, v_axis, u_axis = int(order[0]), int(order[1]), int(order[2])
    fine_lower = np.maximum(lower, actual_lower - 2.0 * coarse_step)
    fine_upper = np.minimum(upper, actual_upper + 2.0 * coarse_step)
    sizes = [0, 0, 0]
    sizes[normal_axis], sizes[u_axis], sizes[v_axis] = 121, 161, 129
    axes = [np.linspace(fine_lower[j], fine_upper[j], sizes[j]) for j in range(3)]
    del coarse_volume, coarse_points
    volume, fine_points = _carve(axes, cameras, intrinsics, carving_masks)
    if len(fine_points) == 0:
        return result
    del fine_points
    columns = np.transpose(volume, (v_axis, u_axis, normal_axis))
    valid = np.any(columns, axis=2)
    if not np.any(valid):
        return result
    axis_x, axis_u, axis_v = axes[normal_axis], axes[u_axis], axes[v_axis]
    dx, du, dv = float(axis_x[1] - axis_x[0]), float(axis_u[1] - axis_u[0]), float(axis_v[1] - axis_v[0])
    first = np.argmax(columns, axis=2)
    last = len(axis_x) - 1 - np.argmax(columns[:, :, ::-1], axis=2)
    bottom = axis_x[first] - 0.5 * dx
    top = axis_x[last] + 0.5 * dx
    middle = 0.5 * (top + bottom)
    half = 0.5 * (top - bottom)
    outside_distance, nearest = ndi.distance_transform_edt(~valid, sampling=(dv, du), return_indices=True)
    middle[~valid] = middle[nearest[0][~valid], nearest[1][~valid]]
    half[~valid] = -2.0 * outside_distance[~valid] - 0.5 * dx
    middle = ndi.gaussian_filter(middle, 0.6, mode='nearest')
    half = ndi.gaussian_filter(half, 0.6, mode='nearest')
    top, bottom = middle + half, middle - half
    del volume, columns

    colors_top = _surface_colors(top, 1.0, valid, axis_u, axis_v, normal_axis, u_axis, v_axis, images, cameras, intrinsics, distances, fallback)
    colors_bottom = _surface_colors(bottom, -1.0, valid, axis_u, axis_v, normal_axis, u_axis, v_axis, images, cameras, intrinsics, distances, fallback)

    rows, cols = np.nonzero(valid)
    low_u = max(float(axis_u[0]), float(axis_u[cols.min()] - du))
    high_u = min(float(axis_u[-1]), float(axis_u[cols.max()] + du))
    low_v = max(float(axis_v[0]), float(axis_v[rows.min()] - dv))
    high_v = min(float(axis_v[-1]), float(axis_v[rows.max()] + dv))
    core = valid & (half > 0.04 * float(np.max(half)))
    diff_u = np.maximum(np.mean(np.abs(np.diff(colors_top, axis=1)), axis=2), np.mean(np.abs(np.diff(colors_bottom, axis=1)), axis=2))
    diff_v = np.maximum(np.mean(np.abs(np.diff(colors_top, axis=0)), axis=2), np.mean(np.abs(np.diff(colors_bottom, axis=0)), axis=2))
    good_u = core[:, 1:] & core[:, :-1]
    good_v = core[1:] & core[:-1]
    energy_u = np.sum(diff_u * good_u, axis=0) / np.maximum(np.sum(good_u, axis=0), 1)
    energy_v = np.sum(diff_v * good_v, axis=1) / np.maximum(np.sum(good_v, axis=1), 1)
    knots_u = _edge_knots(axis_u, low_u, high_u, energy_u, 13, 4, [0.14, 0.5, 0.86])
    knots_v = _edge_knots(axis_v, low_v, high_v, energy_v, 9, 3, [0.5])
    mesh_u, mesh_v = np.meshgrid(knots_u, knots_v)
    coordinates = np.vstack(((mesh_v.ravel() - axis_v[0]) / dv, (mesh_u.ravel() - axis_u[0]) / du))

    def sample_map(a):
        return ndi.map_coordinates(a, coordinates, order=1, mode='nearest', prefilter=False)

    center_x = 0.5 * float(axis_x[0] + axis_x[-1])
    top_nodes = sample_map(top) - center_x
    bottom_nodes = sample_map(bottom) - center_x
    top_rgb = np.stack([sample_map(colors_top[:, :, c]) for c in range(3)], axis=1)
    bottom_rgb = np.stack([sample_map(colors_bottom[:, :, c]) for c in range(3)], axis=1)

    def logit(a):
        a = np.clip(a, 0.02, 0.98)
        return np.log(a / (1.0 - a))

    top_logits, bottom_logits = logit(top_rgb), logit(bottom_rgb)
    top_base = logit(np.median(colors_top[valid], axis=0))
    bottom_base = logit(np.median(colors_bottom[valid], axis=0))

    w0, b0 = result['pts_linears.0.weight'], result['pts_linears.0.bias']
    w1, b1 = result['pts_linears.1.weight'], result['pts_linears.1.bias']
    w2, b2 = result['pts_linears.2.weight'], result['pts_linears.2.bias']
    w3, b3 = result['pts_linears.3.weight'], result['pts_linears.3.bias']
    cursor = 0

    def first_hinge(axis, coefficient, bias):
        nonlocal cursor
        index = cursor
        cursor += 1
        # Position encoding starts with world XYZ divided by ten.
        w0[index, axis] = 10.0 * coefficient
        b0[index] = bias
        return index

    def warp(knots, axis):
        coefficients = np.zeros(128, np.float64)
        slopes = 1.0 / np.diff(knots)
        p = first_hinge(axis, 1.0, -float(knots[0]))
        n = first_hinge(axis, -1.0, float(knots[0]))
        coefficients[p], coefficients[n] = slopes[0], -slopes[0]
        for j in range(1, len(knots) - 1):
            h = first_hinge(axis, 1.0, -float(knots[j]))
            coefficients[h] = slopes[j] - slopes[j - 1]
        return coefficients

    warp_u = warp(knots_u, u_axis)
    warp_v = warp(knots_v, v_axis)
    x_positive = first_hinge(normal_axis, 1.0, -center_x)
    x_negative = first_hinge(normal_axis, -1.0, center_x)
    second_cursor = 0

    def absolute_pair(coefficients, threshold):
        nonlocal second_cursor
        p, n = second_cursor, second_cursor + 1
        second_cursor += 2
        w1[p], w1[n] = coefficients, -coefficients
        b1[p], b1[n] = -threshold, threshold
        return p, n

    nu, nv = len(knots_u), len(knots_v)
    abs_u = [absolute_pair(warp_u, float(i)) for i in range(nu)]
    abs_v = [absolute_pair(warp_v, float(j)) for j in range(nv)]
    abs_diagonal = {k: absolute_pair(warp_u - warp_v, float(k)) for k in range(-(nv - 1), nu)}
    x2p, x2n = second_cursor, second_cursor + 1
    w1[x2p, x_positive] = 1.0
    w1[x2n, x_negative] = 1.0

    # On a triangular lattice, these hexagonal hats form a partition of unity.
    # phi_ij = ReLU(1 - (|U-i| + |V-j| + |U-V-i+j|)/2).
    for j in range(nv):
        for i in range(nu):
            row = j * nu + i
            for pair in (abs_u[i], abs_v[j], abs_diagonal[i - j]):
                for column in pair:
                    w2[row, column] -= 0.5
            b2[row] = 1.0
    node_count = nu * nv
    x3p, x3n = node_count, node_count + 1
    w2[x3p, x2p] = 1.0
    w2[x3n, x2n] = 1.0

    # Cross the two surfaces outside the mesh so density has bounded support.
    extent = float(axis_x[-1] - axis_x[0])
    negative_half = 0.5 * extent + du + dv
    w3[0, :node_count] = -(top_nodes + negative_half)
    w3[0, x3p], w3[0, x3n] = 1.0, -1.0
    b3[0] = negative_half
    w3[1, :node_count] = bottom_nodes - negative_half
    w3[1, x3p], w3[1, x3n] = -1.0, 1.0
    b3[1] = negative_half
    transition = max(0.7 * dx, 1e-6)
    sigma = 180.0 / max(extent, 1e-3)
    result['alpha_linear.weight'][0, 0:2] = -sigma / transition
    result['alpha_linear.bias'][0] = sigma

    offset = 6.0
    for c in range(3):
        w3[2 + c, :node_count] = top_logits[:, c] - top_base[c]
        b3[2 + c] = offset + top_base[c]
        w3[5 + c, :node_count] = bottom_logits[:, c] - bottom_base[c]
        b3[5 + c] = offset + bottom_base[c]
    midpoint_nodes = 0.5 * (top_nodes + bottom_nodes)
    w3[8, :node_count] = -midpoint_nodes
    w3[8, x3p], w3[8, x3n] = 1.0, -1.0
    w3[9, :node_count] = midpoint_nodes
    w3[9, x3p], w3[9, x3n] = -1.0, 1.0

    for i in range(10):
        result['feature_linear.weight'][i, i] = 1.0
    view_w = result['views_linears.0.weight']
    rgb_w = result['rgb_linear.weight']
    gate = 400.0 / max(extent, 1e-3)
    # Lb + ReLU(Lf-Lb+a) - ReLU(a) selects the appropriate surface logit.
    # Direction channels remain zero: observed shading is stored spatially.
    for c in range(3):
        view_w[c, 5 + c] = 1.0
        view_w[3 + c, 2 + c] = 1.0
        view_w[3 + c, 5 + c] = -1.0
        view_w[3 + c, 8], view_w[3 + c, 9] = gate, -gate
        rgb_w[c, c] = 1.0
        rgb_w[c, 3 + c] = 1.0
        rgb_w[c, 6] = -1.0
    view_w[6, 8], view_w[6, 9] = gate, -gate
    result['rgb_linear.bias'][:] = -offset
    return result
