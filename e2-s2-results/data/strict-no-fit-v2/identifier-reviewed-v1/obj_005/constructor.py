import numpy as np
from scipy import ndimage


def _logit(c):
    c = np.clip(np.asarray(c, dtype=np.float64), 0.025, 0.975)
    return np.log(c / (1.0 - c))


def _hinge_coefficients(knots, values):
    # Exact fixed linear interpolation, constant beyond both endpoints.
    slopes = np.diff(values) / np.diff(knots)
    coefficients = np.empty(len(knots), dtype=np.float64)
    coefficients[0] = slopes[0]
    coefficients[1:-1] = slopes[1:] - slopes[:-1]
    coefficients[-1] = -slopes[-1]
    return float(values[0]), coefficients


def _frustum_bounds(masks, cameras, intrinsics):
    lower = np.full(3, -np.inf)
    upper = np.full(3, np.inf)
    for mask, camera, K in zip(masks, cameras, intrinsics):
        rows, cols = np.nonzero(mask)
        if len(rows) == 0:
            raise ValueError('An input image has no detectable foreground.')
        us = [float(cols.min()) - 1.5, float(cols.max()) + 1.5]
        vs = [float(rows.min()) - 1.5, float(rows.max()) + 1.5]
        rays = []
        for u in us:
            for v in vs:
                rays.append([(u - K[0, 2]) / K[0, 0],
                             -(v - K[1, 2]) / K[1, 1], -1.0])
        rays = np.asarray(rays) @ camera[:3, :3].T
        endpoints = np.concatenate([camera[:3, 3] + 2.0 * rays,
                                    camera[:3, 3] + 6.0 * rays], axis=0)
        lower = np.maximum(lower, endpoints.min(axis=0))
        upper = np.minimum(upper, endpoints.max(axis=0))
    if np.any(upper <= lower):
        raise ValueError('The supplied foreground frusta do not overlap.')
    return lower, upper


def _carve(axes, distances, cameras, intrinsics):
    # Finite intersection of silhouette cones, not photometric matching.
    shape = tuple(len(a) for a in axes)
    points = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1, 3)
    active = np.arange(len(points), dtype=np.int64)
    for distance, camera, K in zip(distances, cameras, intrinsics):
        keep = np.zeros(len(active), dtype=bool)
        for start in range(0, len(active), 65536):
            stop = min(start + 65536, len(active))
            p = (points[active[start:stop]] - camera[:3, 3]) @ camera[:3, :3]
            depth = -p[:, 2]
            denominator = np.maximum(depth, 1e-9)
            u = K[0, 2] + K[0, 0] * p[:, 0] / denominator
            v = K[1, 2] - K[1, 1] * p[:, 1] / denominator
            inside = ndimage.map_coordinates(distance, [v, u], order=1,
                                             mode='constant', cval=-1000.0,
                                             prefilter=False)
            keep[start:stop] = ((depth >= 2.0) & (depth <= 6.0) &
                                (inside >= -0.35))
        active = active[keep]
        if len(active) == 0:
            break
    occupied = np.zeros(len(points), dtype=bool)
    occupied[active] = True
    return points[active], occupied.reshape(shape)


def _pit_center(images, masks, distances, cameras, intrinsics,
                top_views, prior_xy, prior_radius, plane_z):
    # A localized dark image feature near the geometric arc center.
    estimates = []
    height, width = images.shape[1:3]
    vv, uu = np.mgrid[:height, :width]
    for view in top_views:
        camera = cameras[view]
        K = intrinsics[view]
        R = camera[:3, :3]
        t = camera[:3, 3]
        a = (uu - K[0, 2]) / K[0, 0]
        b = -(vv - K[1, 2]) / K[1, 1]
        dz = a * R[2, 0] + b * R[2, 1] - R[2, 2]
        ray_parameter = (plane_z - t[2]) / dz
        wx = t[0] + ray_parameter * (a * R[0, 0] + b * R[0, 1] - R[0, 2])
        wy = t[1] + ray_parameter * (a * R[1, 0] + b * R[1, 1] - R[1, 2])
        valid = ((distances[view] > 9.0) &
                 ((wx - prior_xy[0]) ** 2 + (wy - prior_xy[1]) ** 2
                  < (0.28 * prior_radius) ** 2))
        if not np.any(valid):
            continue
        rgb = images[view].astype(np.float64) / 255.0
        gray = rgb @ np.array([0.2126, 0.7152, 0.0722])
        middle = float(np.median(gray[masks[view]]))
        gray = np.where(masks[view], gray, middle)
        small = ndimage.gaussian_filter(gray, 1.4, mode='nearest')
        broad = ndimage.gaussian_filter(gray, 6.0, mode='nearest')
        score = np.maximum(broad - small, 0.0)
        score *= 0.25 + np.clip((middle - small) / max(middle, 0.1), 0.0, 1.0)
        score = np.where(valid, score, -1.0)
        row, col = np.unravel_index(int(np.argmax(score)), score.shape)
        if score[row, col] <= 0.0:
            continue
        r0, r1 = max(0, row - 3), min(height, row + 4)
        c0, c1 = max(0, col - 3), min(width, col + 4)
        weights = np.maximum(score[r0:r1, c0:c1], 0.0) ** 2
        total = float(weights.sum())
        u = float((weights * uu[r0:r1, c0:c1]).sum() / total)
        v = float((weights * vv[r0:r1, c0:c1]).sum() / total)
        direction = R @ np.array([(u - K[0, 2]) / K[0, 0],
                                  -(v - K[1, 2]) / K[1, 1], -1.0])
        point = t + ((plane_z - t[2]) / direction[2]) * direction
        estimates.append(point[:2])
    if estimates:
        return np.median(np.asarray(estimates), axis=0)
    return np.asarray(prior_xy, dtype=np.float64)


def _radial_bounds(radii, upper, lower, footprint, spacing, radius_knots):
    interior = ndimage.distance_transform_edt(footprint, sampling=spacing)
    usable = footprint & (interior >= 1.5 * max(spacing))
    if not np.any(usable):
        usable = footprint
    r = radii[usable]
    high = upper[usable]
    low = lower[usable]
    step = radius_knots[1] - radius_knots[0]
    bins = np.clip(np.floor(r / step + 0.5).astype(np.int64),
                   0, len(radius_knots) - 1)
    high_values = np.full(len(radius_knots), np.nan)
    low_values = np.full(len(radius_knots), np.nan)
    for i in range(len(radius_knots)):
        take = bins == i
        if np.any(take):
            high_values[i] = np.quantile(high[take], 0.35)
            low_values[i] = np.quantile(low[take], 0.35)
    known = np.isfinite(high_values)
    high_values = np.interp(radius_knots, radius_knots[known], high_values[known])
    low_values = np.interp(radius_knots, radius_knots[known], low_values[known])
    high_values = ndimage.median_filter(high_values, size=3, mode='nearest')
    low_values = ndimage.median_filter(low_values, size=3, mode='nearest')
    return high_values, low_values


def _sample_top_colors(points, images, masks, cameras, intrinsics, views):
    sampled = []
    references = []
    for view in views:
        safe = ndimage.binary_erosion(masks[view], iterations=2)
        if not np.any(safe):
            safe = masks[view]
        nearest = ndimage.distance_transform_edt(~safe, return_distances=False,
                                               return_indices=True)
        rgb = images[view].astype(np.float64) / 255.0
        references.append(np.median(rgb[safe], axis=0))
        extended = rgb[nearest[0], nearest[1]]
        extended = ndimage.gaussian_filter(extended, sigma=(0.65, 0.65, 0.0),
                                          mode='nearest')
        camera = cameras[view]
        K = intrinsics[view]
        p = (points - camera[:3, 3]) @ camera[:3, :3]
        depth = np.maximum(-p[:, 2], 1e-9)
        u = K[0, 2] + K[0, 0] * p[:, 0] / depth
        v = K[1, 2] - K[1, 1] * p[:, 1] / depth
        color = np.stack([ndimage.map_coordinates(extended[:, :, c], [v, u],
                          order=1, mode='nearest', prefilter=False)
                          for c in range(3)], axis=-1)
        sampled.append(color)
    return np.median(np.asarray(sampled), axis=0), np.median(references, axis=0)


def _edge_colors(images, masks, distances, cameras, side, reference):
    cut_colors = []
    bottom_colors = []
    height = images.shape[1]
    rows = np.arange(height)[:, None]
    for view in range(len(images)):
        elevation = float(cameras[view, 2, 2])
        if elevation >= 0.55:
            continue
        mask = masks[view]
        first = np.argmax(mask, axis=0)
        last = height - 1 - np.argmax(mask[::-1], axis=0)
        span = last - first
        fraction = (rows - first[None, :]) / np.maximum(span[None, :], 1)
        valid_columns = mask.any(axis=0) & (span > 5)
        cut_region = ((distances[view] > 1.5) & valid_columns[None, :] &
                      (fraction > 0.68) & (fraction < 0.97))
        bottom_region = ((distances[view] > 0.75) & valid_columns[None, :] &
                         (fraction > 0.88))
        if -side * cameras[view, 0, 2] > 0.55 and np.any(cut_region):
            cut_colors.append(np.median(images[view][cut_region], axis=0) / 255.0)
        if np.any(bottom_region):
            bottom_colors.append(np.median(images[view][bottom_region], axis=0) / 255.0)
    cut = np.median(cut_colors, axis=0) if cut_colors else reference * 0.60
    bottom = np.median(bottom_colors, axis=0) if bottom_colors else reference * 0.70
    return cut, bottom


def _empty_weights():
    result = {}
    for i in range(4):
        result['pts_linears.%d.weight' % i] = np.zeros((128, 63 if i == 0 else 128),
                                                      dtype=np.float32)
        result['pts_linears.%d.bias' % i] = np.zeros(128, dtype=np.float32)
    for name, shape in [('alpha_linear', (1, 128)),
                        ('feature_linear', (128, 128)),
                        ('views_linears.0', (64, 155)),
                        ('rgb_linear', (3, 64))]:
        result[name + '.weight'] = np.zeros(shape, dtype=np.float32)
        result[name + '.bias'] = np.zeros(shape[0], dtype=np.float32)
    return result


def build(images, cameras, intrinsics):
    images = np.asarray(images, dtype=np.uint8)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    masks = [np.min(image, axis=-1) < 244 for image in images]
    distances = [(ndimage.distance_transform_edt(mask) -
                  ndimage.distance_transform_edt(~mask)).astype(np.float32)
                 for mask in masks]

    # Conservative bounds from the actual camera frusta, in original coordinates.
    initial_lower, initial_upper = _frustum_bounds(masks, cameras, intrinsics)
    coarse_axes = [np.linspace(initial_lower[a], initial_upper[a], 65) for a in range(3)]
    coarse_points, unused = _carve(coarse_axes, distances, cameras, intrinsics)
    if len(coarse_points) == 0:
        raise ValueError('No common occupied point was found on the coarse silhouette grid.')
    coarse_step = (initial_upper - initial_lower) / 64.0
    lower = np.maximum(initial_lower, coarse_points.min(axis=0) - 2.0 * coarse_step)
    upper = np.minimum(initial_upper, coarse_points.max(axis=0) + 2.0 * coarse_step)
    step = float(np.max(upper - lower)) / 180.0
    counts = np.maximum(25, np.minimum(193, np.ceil((upper - lower) / step).astype(int) + 1))
    axes = [np.linspace(lower[a], upper[a], int(counts[a])) for a in range(3)]
    points, occupied = _carve(axes, distances, cameras, intrinsics)
    if len(points) == 0:
        raise ValueError('No common occupied point was found on the fine silhouette grid.')
    del points, coarse_points, unused
    x_axis, y_axis, z_axis = axes
    dx, dy, dz = [float(a[1] - a[0]) for a in axes]
    footprint = occupied.any(axis=2)
    first_z = np.argmax(occupied, axis=2)
    last_z = len(z_axis) - 1 - np.argmax(occupied[:, :, ::-1], axis=2)
    low_map = z_axis[first_z] - 0.5 * dz
    high_map = z_axis[last_z] + 0.5 * dz
    xx, yy = np.meshgrid(x_axis, y_axis, indexing='ij')

    valid_rows = np.flatnonzero(footprint.any(axis=0))
    row_y = y_axis[valid_rows]
    left_values = np.empty(len(valid_rows))
    right_values = np.empty(len(valid_rows))
    for k, j in enumerate(valid_rows):
        indices = np.flatnonzero(footprint[:, j])
        left_values[k] = x_axis[indices[0]] - 0.5 * dx
        right_values[k] = x_axis[indices[-1]] + 0.5 * dx
    y_min = float(row_y[0] - 0.5 * dy)
    y_max = float(row_y[-1] + 0.5 * dy)
    prior_y = 0.5 * (y_min + y_max)
    tips = footprint & ((yy <= row_y[0] + 2.0 * dy) |
                        (yy >= row_y[-1] - 2.0 * dy))
    prior_x = float(np.median(xx[tips]))
    prior_radius = 0.5 * (y_max - y_min)
    plane_z = float(np.quantile(high_map[footprint], 0.70))
    top_views = np.argsort(-cameras[:, 2, 2], kind='stable')[:min(4, len(images))]
    center = _pit_center(images, masks, distances, cameras, intrinsics,
                         top_views, np.array([prior_x, prior_y]), prior_radius, plane_z)
    cx, cy = float(center[0]), float(center[1])
    side = 1.0 if float(np.mean(xx[footprint])) >= cx else -1.0
    radii = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    radius_max = float(np.max(radii[footprint]) + 2.0 * max(dx, dy))

    ns, nb = 44, 57
    radius_knots = np.linspace(0.0, radius_max, ns)
    squared_knots = radius_knots ** 2
    top_height, bottom_height = _radial_bounds(radii, high_map, low_map,
                                              footprint, (dx, dy), radius_knots)
    top_height = np.maximum(top_height, bottom_height + max(1.5 * dz, 0.012 * radius_max))
    shape_y = prior_y + prior_radius * np.sin(np.linspace(-0.5 * np.pi, 0.5 * np.pi, nb))
    extended_y = np.concatenate([[y_min], row_y, [y_max]])
    tip0 = 0.5 * (left_values[0] + right_values[0])
    tip1 = 0.5 * (left_values[-1] + right_values[-1])
    shape_left = np.interp(shape_y, extended_y, np.concatenate([[tip0], left_values, [tip1]]))
    shape_right = np.interp(shape_y, extended_y, np.concatenate([[tip0], right_values, [tip1]]))

    # Triangular cardinal interpolation in radius and world Y.
    nr, ny = 21, 7
    radial_step = radius_max / (nr - 1)
    color_y_step = 2.0 * radius_max / (ny - 1)
    nodes = []
    sample_points = []
    for i in range(nr):
        r = i * radial_step
        for j in range(ny):
            offset_y = -radius_max + j * color_y_step
            if abs(offset_y) > r + radial_step + color_y_step + 1e-10:
                continue
            local_y = float(np.clip(offset_y, -r, r))
            sample_y = float(np.clip(cy + local_y, row_y[0], row_y[-1]))
            sample_x = cx + side * np.sqrt(max(0.0, r * r - local_y * local_y))
            left = float(np.interp(sample_y, row_y, left_values))
            right = float(np.interp(sample_y, row_y, right_values))
            margin = min(0.3 * dx, 0.25 * (right - left))
            sample_x = float(np.clip(sample_x, left + margin, right - margin))
            sample_z = float(np.interp(r * r, squared_knots, top_height))
            nodes.append((i, j))
            sample_points.append([sample_x, sample_y, sample_z])
    colors, reference = _sample_top_colors(np.asarray(sample_points), images, masks,
                                           cameras, intrinsics, top_views)
    cut_color, bottom_color = _edge_colors(images, masks, distances, cameras, side, reference)
    color_logits = _logit(colors)
    cut_delta = _logit(cut_color) - _logit(reference)
    bottom_delta = _logit(bottom_color) - _logit(reference)

    result = _empty_weights()
    W0 = result['pts_linears.0.weight']
    b0 = result['pts_linears.0.bias']
    W1 = result['pts_linears.1.weight']
    b1 = result['pts_linears.1.bias']
    W2 = result['pts_linears.2.weight']
    b2 = result['pts_linears.2.bias']
    W3 = result['pts_linears.3.weight']
    b3 = result['pts_linears.3.bias']

    # The frequency-2 encoding gives a bounded, accurate local squared radius:
    # 2/a^2 * (2 - cos(a*(X-cx)) - cos(a*(Y-cy))), a=2/10.
    a = 0.2
    factor = 2.0 / (a * a)
    radial_row = np.zeros(63)
    radial_row[9] = -factor * np.sin(a * cx)
    radial_row[10] = -factor * np.sin(a * cy)
    radial_row[12] = -factor * np.cos(a * cx)
    radial_row[13] = -factor * np.cos(a * cy)
    for k in range(ns):
        W0[k] = radial_row
        b0[k] = 2.0 * factor - squared_knots[k]
    for k in range(nb):
        W0[ns + k, 1] = 10.0
        b0[ns + k] = -shape_y[k]
    coordinate_start = ns + nb
    for axis in range(3):
        W0[coordinate_start + 2 * axis, axis] = 10.0
        W0[coordinate_start + 2 * axis + 1, axis] = -10.0
    vx = np.zeros(128)
    vy = np.zeros(128)
    vz = np.zeros(128)
    for axis, vector in enumerate([vx, vy, vz]):
        vector[coordinate_start + 2 * axis] = 1.0
        vector[coordinate_start + 2 * axis + 1] = -1.0

    r_const, r_coeff = _hinge_coefficients(squared_knots, radius_knots)
    t_const, t_coeff = _hinge_coefficients(squared_knots, top_height)
    b_const, b_coeff = _hinge_coefficients(squared_knots, bottom_height)
    l_const, l_coeff = _hinge_coefficients(shape_y, shape_left)
    u_const, u_coeff = _hinge_coefficients(shape_y, shape_right)
    top_row = np.zeros(128)
    bottom_row = np.zeros(128)
    left_row = np.zeros(128)
    right_row = np.zeros(128)
    top_row[:ns] = t_coeff
    bottom_row[:ns] = b_coeff
    left_row[ns:ns + nb] = l_coeff
    right_row[ns:ns + nb] = u_coeff
    W1[0, :ns] = r_coeff
    b1[0] = r_const
    W1[1, coordinate_start + 2] = 1.0
    W1[2, coordinate_start + 3] = 1.0
    W1[3] = left_row - vx
    b1[3] = l_const
    W1[4] = vx - right_row
    b1[4] = -u_const
    W1[5] = -vy
    b1[5] = y_min
    W1[6] = vy
    b1[6] = -y_max
    W1[7] = vz - top_row
    b1[7] = -t_const
    W1[8] = bottom_row - vz
    b1[8] = b_const
    if side > 0:
        W1[9] = vx - left_row
        b1[9] = -l_const
    else:
        W1[9] = right_row - vx
        b1[9] = u_const
    shade_height = max(0.018 * radius_max, 1.5 * dz)
    bottom_band = max(0.025 * radius_max, 2.0 * dz)
    W1[10] = (vz - top_row) / shade_height
    b1[10] = 1.0 - t_const / shade_height
    W1[11] = (bottom_row - vz) / bottom_band
    b1[11] = 1.0 + b_const / bottom_band

    radial_coordinate = np.zeros(128)
    radial_coordinate[0] = 1.0 / radial_step
    y_coordinate = np.zeros(128)
    y_coordinate[1] = 1.0 / color_y_step
    y_coordinate[2] = -1.0 / color_y_step
    y_bias = (radius_max - cy) / color_y_step
    radial_hinges, y_hinges, diagonal_hinges = {}, {}, {}
    next_row = 0
    for i in range(nr):
        W2[next_row] = radial_coordinate
        b2[next_row] = -float(i)
        W2[next_row + 1] = -radial_coordinate
        b2[next_row + 1] = float(i)
        radial_hinges[i] = (next_row, next_row + 1)
        next_row += 2
    for j in range(ny):
        W2[next_row] = y_coordinate
        b2[next_row] = y_bias - j
        W2[next_row + 1] = -y_coordinate
        b2[next_row + 1] = j - y_bias
        y_hinges[j] = (next_row, next_row + 1)
        next_row += 2
    for k in range(-(ny - 1), nr):
        W2[next_row] = radial_coordinate - y_coordinate
        b2[next_row] = -y_bias - k
        W2[next_row + 1] = -radial_coordinate + y_coordinate
        b2[next_row + 1] = y_bias + k
        diagonal_hinges[k] = (next_row, next_row + 1)
        next_row += 2
    density_row = next_row
    cut_row = next_row + 1
    bottom_row_index = next_row + 2
    bottom_excess_row = next_row + 3
    boundary_width = max(0.003 * radius_max, 0.35 * max(dx, dy, dz))
    W2[density_row, 3:9] = -200.0 / boundary_width
    b2[density_row] = 200.0
    W2[cut_row, 9] = -1.0 / max(0.025 * radius_max, 2.5 * max(dx, dy))
    W2[cut_row, 10] = -1.0
    b2[cut_row] = 1.0
    W2[bottom_row_index, 11] = 1.0
    W2[bottom_excess_row, 11] = 1.0
    b2[bottom_excess_row] = -1.0

    # Hexagonal tents form a partition of unity on a fixed triangular grid.
    for n, (i, j) in enumerate(nodes):
        for index in radial_hinges[i] + y_hinges[j] + diagonal_hinges[i - j]:
            W3[n, index] = -0.5
        b3[n] = 1.0
    count = len(nodes)
    W3[count, density_row] = 1.0
    W3[count + 1, cut_row] = 1.0
    W3[count + 2, bottom_row_index] = 1.0
    W3[count + 2, bottom_excess_row] = -1.0
    W3[count + 2, cut_row] = -1.0
    result['alpha_linear.weight'][0, count] = 1.0
    feature = result['feature_linear.weight']
    feature[:3, :count] = color_logits.T
    feature[:3, count + 1] = cut_delta
    feature[:3, count + 2] = bottom_delta

    # Pass signed color logits through the required view-layer ReLU.
    view = result['views_linears.0.weight']
    view[:3, :3] = np.eye(3, dtype=np.float32)
    view[3:6, :3] = -np.eye(3, dtype=np.float32)
    rgb = result['rgb_linear.weight']
    rgb[:, :3] = np.eye(3, dtype=np.float32)
    rgb[:, 3:6] = -np.eye(3, dtype=np.float32)
    return result
