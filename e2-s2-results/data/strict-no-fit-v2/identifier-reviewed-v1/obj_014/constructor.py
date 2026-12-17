import numpy as np
from scipy.ndimage import binary_fill_holes, binary_closing, binary_dilation
from scipy.ndimage import gaussian_filter, map_coordinates, maximum_filter1d


def _frustum(camera, intrinsic, box):
    u0, u1, v0, v1 = box
    uv = np.array([[u0, v0], [u0, v1], [u1, v0], [u1, v1]], dtype=np.float64)
    rays = np.column_stack(((uv[:, 0] - intrinsic[0, 2]) / intrinsic[0, 0],
                            -(uv[:, 1] - intrinsic[1, 2]) / intrinsic[1, 1],
                            -np.ones(4)))
    rays = rays @ camera[:3, :3].T
    return np.concatenate((camera[:3, 3] + 2.0 * rays,
                           camera[:3, 3] + 6.0 * rays), axis=0)


def _carve(lo, hi, counts, masks, cameras, intrinsics):
    axes = [np.linspace(lo[k], hi[k], counts[k]) for k in range(3)]
    step = np.array([a[1] - a[0] for a in axes])
    grid = np.empty(tuple(counts) + (3,), dtype=np.float64)
    grid[..., 0] = axes[0][:, None, None]
    grid[..., 1] = axes[1][None, :, None]
    grid[..., 2] = axes[2][None, None, :]
    points = grid.reshape(-1, 3)
    alive = np.arange(len(points), dtype=np.int64)
    height, width = masks[0].shape
    for mask, camera, intrinsic in zip(masks, cameras, intrinsics):
        if len(alive) == 0:
            raise ValueError('Silhouette intersection is empty.')
        # Row-vector equivalent of R.T @ (world_point - translation).
        pc = (points[alive] - camera[:3, 3]) @ camera[:3, :3]
        depth = -pc[:, 2]
        denominator = np.maximum(depth, 1e-9)
        u = np.rint(intrinsic[0, 0] * pc[:, 0] / denominator + intrinsic[0, 2]).astype(np.int64)
        v = np.rint(-intrinsic[1, 1] * pc[:, 1] / denominator + intrinsic[1, 2]).astype(np.int64)
        good = ((depth >= 2.0) & (depth <= 6.0) &
                (u >= 0) & (u < width) & (v >= 0) & (v < height))
        good &= mask[np.clip(v, 0, height - 1), np.clip(u, 0, width - 1)]
        alive = alive[good]
    if len(alive) == 0:
        raise ValueError('Silhouette intersection is empty.')
    return points[alive], alive, axes, step


def _hinge_coefficients(knots, values):
    # Exact coefficients of clamped linear interpolation, not a solve.
    slopes = np.diff(values, axis=0) / np.diff(knots)[:, None]
    coefficients = np.empty_like(values, dtype=np.float64)
    coefficients[0] = slopes[0]
    coefficients[1:-1] = slopes[1:] - slopes[:-1]
    coefficients[-1] = -slopes[-1]
    return values[0].copy(), coefficients


def _sample_colors(images, masks, cameras, intrinsics, points, normals):
    count = len(points)
    numerator = np.zeros((count, 3), dtype=np.float64)
    denominator = np.zeros(count, dtype=np.float64)
    loose_numerator = np.zeros((count, 3), dtype=np.float64)
    loose_denominator = np.zeros(count, dtype=np.float64)
    total_color = np.zeros(3, dtype=np.float64)
    total_count = 0
    height, width = images.shape[1:3]
    for image, mask, camera, intrinsic in zip(images, masks, cameras, intrinsics):
        rgb = image.astype(np.float32) / 255.0
        total_color += rgb[mask].sum(axis=0, dtype=np.float64)
        total_count += int(mask.sum())
        mass = gaussian_filter(mask.astype(np.float32), 2.2, mode='nearest')
        filtered = gaussian_filter(rgb * mask[..., None], (2.2, 2.2, 0.0), mode='nearest')
        filtered /= np.maximum(mass[..., None], 1e-6)
        pc = (points - camera[:3, 3]) @ camera[:3, :3]
        depth = -pc[:, 2]
        safe_depth = np.maximum(depth, 1e-9)
        u = intrinsic[0, 0] * pc[:, 0] / safe_depth + intrinsic[0, 2]
        v = -intrinsic[1, 1] * pc[:, 1] / safe_depth + intrinsic[1, 2]
        valid = ((depth >= 2.0) & (depth <= 6.0) &
                 (u >= 1.0) & (u <= width - 2.0) &
                 (v >= 1.0) & (v <= height - 2.0))
        coordinates = np.vstack((np.clip(v, 0, height - 1), np.clip(u, 0, width - 1)))
        foreground = map_coordinates(mask.astype(np.float32), coordinates, order=1, prefilter=False)
        coverage = map_coordinates(mass, coordinates, order=1, prefilter=False)
        valid &= (foreground > 0.95) & (coverage > 0.65)
        sampled = np.column_stack([map_coordinates(filtered[..., c], coordinates,
                                                   order=1, prefilter=False) for c in range(3)])
        toward_camera = camera[:3, 3] - points
        toward_camera /= np.maximum(np.sqrt(np.sum(toward_camera ** 2, axis=1))[:, None], 1e-12)
        facing = np.maximum(np.sum(normals * toward_camera, axis=1), 0.0)
        weight = valid * facing ** 12 / np.maximum(depth ** 2, 1e-6)
        loose_weight = valid * facing ** 2
        numerator += weight[:, None] * sampled
        denominator += weight
        loose_numerator += loose_weight[:, None] * sampled
        loose_denominator += loose_weight
    fallback = total_color / max(total_count, 1)
    result = np.tile(fallback, (count, 1))
    usable = loose_denominator > 1e-12
    result[usable] = loose_numerator[usable] / loose_denominator[usable, None]
    usable = denominator > 1e-12
    result[usable] = numerator[usable] / denominator[usable, None]
    return np.clip(result, 0.012, 0.988)


def build(images, cameras, intrinsics):
    images = np.asarray(images)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    if images.ndim != 4 or images.shape[1:] != (400, 400, 3):
        raise ValueError('Expected images with shape (V,400,400,3).')
    if cameras.shape != (len(images), 4, 4) or intrinsics.shape != (len(images), 3, 3):
        raise ValueError('Camera arrays do not match images.')

    masks = []
    carving_masks = []
    lower = np.full(3, -np.inf)
    upper = np.full(3, np.inf)
    coordinate_bound = 1.0
    for image, camera, intrinsic in zip(images, cameras, intrinsics):
        mask = np.any(image < 250, axis=2)
        mask = binary_fill_holes(binary_closing(mask, iterations=1))
        if not np.any(mask):
            raise ValueError('An image has no foreground.')
        carving_mask = binary_dilation(mask, iterations=1)
        masks.append(mask)
        carving_masks.append(carving_mask)
        rows, columns = np.nonzero(carving_mask)
        box = (float(columns.min()) - 0.5, float(columns.max()) + 0.5,
               float(rows.min()) - 0.5, float(rows.max()) + 0.5)
        vertices = _frustum(camera, intrinsic, box)
        lower = np.maximum(lower, vertices.min(axis=0))
        upper = np.minimum(upper, vertices.max(axis=0))
        full_vertices = _frustum(camera, intrinsic, (0.0, 400.0, 0.0, 400.0))
        coordinate_bound = max(coordinate_bound, float(np.max(np.abs(full_vertices))) + 1.0)
    if np.any(lower >= upper):
        raise ValueError('Camera foreground bounds do not intersect.')

    # Two prescribed geometric resolutions; neither uses photometric scoring.
    coarse, _, _, coarse_step = _carve(lower, upper, (40, 40, 40),
                                       carving_masks, cameras, intrinsics)
    refined_lower = np.maximum(lower, coarse.min(axis=0) - 2.0 * coarse_step)
    refined_upper = np.minimum(upper, coarse.max(axis=0) + 2.0 * coarse_step)
    del coarse
    counts = (128, 128, 144)
    points, indices, axes, step = _carve(refined_lower, refined_upper, counts,
                                        carving_masks, cameras, intrinsics)
    pmin = points.min(axis=0)
    pmax = points.max(axis=0)
    center = 0.5 * (pmin[:2] + pmax[:2])
    half_extent = np.maximum(0.5 * (pmax[:2] - pmin[:2]), 1e-6)

    column_top = np.full(counts[0] * counts[1], -np.inf)
    np.maximum.at(column_top, indices // counts[2], points[:, 2])
    column_x = np.repeat(axes[0], counts[1])
    column_y = np.tile(axes[1], counts[0])
    central = (((column_x - center[0]) / half_extent[0]) ** 2 +
               ((column_y - center[1]) / half_extent[1]) ** 2 < 0.35 ** 2)
    central &= np.isfinite(column_top)
    if np.any(central):
        top = float(np.median(column_top[central]) + 0.5 * step[2])
    else:
        top = float(np.quantile(points[:, 2], 0.995))
    bottom = float(np.quantile(points[:, 2], 0.02) - 0.5 * step[2])
    height = top - bottom
    if height <= 0:
        raise ValueError('Degenerate geometric bounds.')
    scale = float(max(pmax[0] - pmin[0], pmax[1] - pmin[1], height))

    plane_count = 16
    angles = 2.0 * np.pi * np.arange(plane_count) / plane_count
    plane_normals = np.column_stack((np.cos(angles), np.sin(angles)))
    slice_support = np.full((counts[2], plane_count), -np.inf)
    slice_indices = indices % counts[2]
    for j, normal in enumerate(plane_normals):
        values = points[:, 0] * normal[0] + points[:, 1] * normal[1]
        np.maximum.at(slice_support[:, j], slice_indices, values)
        slice_support[:, j] += 0.5 * (abs(normal[0]) * step[0] + abs(normal[1]) * step[1])
    slice_support = maximum_filter1d(slice_support, size=3, axis=0, mode='nearest')
    for j in range(plane_count):
        valid = np.isfinite(slice_support[:, j])
        slice_support[:, j] = np.interp(axes[2], axes[2][valid], slice_support[valid, j])
    fractions = np.concatenate((np.linspace(0.0, 0.88, 16),
                                np.array([0.90, 0.92, 0.94, 0.96, 0.97,
                                          0.98, 0.985, 0.99, 0.995, 1.0])))
    z_knots = bottom + height * fractions
    support = np.column_stack([np.interp(z_knots, axes[2], slice_support[:, j])
                               for j in range(plane_count)])
    cap_slices = np.abs(axes[2] - top) <= 1.5 * step[2]
    if np.any(cap_slices):
        cap_support = slice_support[cap_slices].max(axis=0)
    else:
        cap_support = support[-1].copy()
    upper_band = z_knots >= top - 1.5 * step[2]
    support[upper_band] = np.maximum(support[upper_band], cap_support)
    cap_support = support[-1].copy()
    del points, indices, slice_indices, column_top, slice_support

    top_rows = 18
    side_rows = 18
    x_knots = np.linspace(-cap_support[8], cap_support[0], 25)
    y_edges = np.linspace(-cap_support[12], cap_support[4], top_rows + 1)
    y_centers = 0.5 * (y_edges[:-1] + y_edges[1:])
    angular_step = 2.0 * np.pi / side_rows
    radial_cap = cap_support - plane_normals @ center
    top_radius = float(np.median(radial_cap))
    if np.min(radial_cap) <= 0:
        raise ValueError('The geometric center lies outside the cap bounds.')

    sample_points = []
    sample_normals = []
    offsets = (-1.0 / 3.0, 0.0, 1.0 / 3.0)
    for row, y_center in enumerate(y_centers):
        row_width = y_edges[row + 1] - y_edges[row]
        for x in x_knots:
            for offset in offsets:
                xy = np.array([x, y_center + offset * row_width])
                delta = xy - center
                projections = plane_normals @ delta
                positive = projections > 1e-12
                fraction = 1.0
                if np.any(positive):
                    fraction = min(1.0, float(np.min(0.997 * radial_cap[positive] / projections[positive])))
                xy = center + fraction * delta
                sample_points.append([xy[0], xy[1], top])
                sample_normals.append([0.0, 0.0, 1.0])
    top_sample_count = len(sample_points)
    for row in range(side_rows):
        theta_center = (row + 0.5) * angular_step
        for z in z_knots:
            sample_z = float(np.clip(z, bottom + 0.004 * height, top - 0.012 * height))
            boundary = np.array([np.interp(sample_z, z_knots, support[:, j])
                                 for j in range(plane_count)])
            radial_bounds = boundary - plane_normals @ center
            for offset in offsets:
                theta = theta_center + offset * angular_step
                direction = np.array([np.cos(theta), np.sin(theta)])
                projection = plane_normals @ direction
                positive = projection > 1e-10
                radius = float(np.min(radial_bounds[positive] / projection[positive]))
                radius = max(radius - 0.003 * scale, 0.0)
                xy = center + radius * direction
                sample_points.append([xy[0], xy[1], sample_z])
                sample_normals.append([direction[0], direction[1], 0.0])
    sample_points = np.asarray(sample_points, dtype=np.float64)
    sample_normals = np.asarray(sample_normals, dtype=np.float64)
    colors = _sample_colors(images, masks, cameras, intrinsics, sample_points, sample_normals)
    top_colors = colors[:top_sample_count].reshape(top_rows, len(x_knots), 3, 3).mean(axis=2)
    side_colors = colors[top_sample_count:].reshape(side_rows, len(z_knots), 3, 3).mean(axis=2)
    offset_logit = 5.0
    top_values = np.log(top_colors / (1.0 - top_colors)) + offset_logit
    side_values = np.log(side_colors / (1.0 - side_colors)) + offset_logit

    weights = {}
    for layer in range(4):
        input_width = 63 if layer == 0 else 128
        weights['pts_linears.%d.weight' % layer] = np.zeros((128, input_width), dtype=np.float32)
        weights['pts_linears.%d.bias' % layer] = np.zeros(128, dtype=np.float32)
    for name, output_width, input_width in [('alpha_linear', 1, 128),
                                           ('feature_linear', 128, 128),
                                           ('views_linears.0', 64, 155),
                                           ('rgb_linear', 3, 64)]:
        weights[name + '.weight'] = np.zeros((output_width, input_width), dtype=np.float32)
        weights[name + '.bias'] = np.zeros(output_width, dtype=np.float32)
    w0 = weights['pts_linears.0.weight']
    b0 = weights['pts_linears.0.bias']
    w1 = weights['pts_linears.1.weight']
    b1 = weights['pts_linears.1.bias']
    w2 = weights['pts_linears.2.weight']
    b2 = weights['pts_linears.2.bias']
    w3 = weights['pts_linears.3.weight']

    # Only the raw XYZ/10 channels are needed. Multiplication by ten
    # implements world-coordinate affine functions without moving the scene.
    def affine_first(index, normal, bias):
        w0[index, :3] = 10.0 * np.asarray(normal)
        b0[index] = bias

    cursor = 0
    raw_indices = []
    for axis in range(3):
        normal = np.zeros(3)
        normal[axis] = 1.0
        affine_first(cursor, normal, coordinate_bound)
        raw_indices.append(cursor)
        cursor += 1
    x_indices = []
    for knot in x_knots:
        affine_first(cursor, [1.0, 0.0, 0.0], -knot)
        x_indices.append(cursor)
        cursor += 1
    z_indices = []
    for knot in z_knots:
        affine_first(cursor, [0.0, 0.0, 1.0], -knot)
        z_indices.append(cursor)
        cursor += 1
    y_positive, y_negative = [], []
    for edge in y_edges:
        affine_first(cursor, [0.0, 1.0, 0.0], -edge)
        y_positive.append(cursor)
        cursor += 1
        affine_first(cursor, [0.0, -1.0, 0.0], edge)
        y_negative.append(cursor)
        cursor += 1
    angle_positive, angle_negative = [], []
    for row in range(side_rows):
        theta = row * angular_step
        normal = np.array([-np.sin(theta), np.cos(theta)])
        affine_first(cursor, [normal[0], normal[1], 0.0], -float(normal @ center))
        angle_positive.append(cursor)
        cursor += 1
        affine_first(cursor, [-normal[0], -normal[1], 0.0], float(normal @ center))
        angle_negative.append(cursor)
        cursor += 1
    assert cursor == 128

    # Horizontal support inequalities and two height inequalities.
    support_base, support_coefficients = _hinge_coefficients(z_knots, support)
    for j, normal in enumerate(plane_normals):
        w1[j, raw_indices[0]] = normal[0]
        w1[j, raw_indices[1]] = normal[1]
        w1[j, z_indices] = -support_coefficients[:, j]
        b1[j] = -support_base[j] - coordinate_bound * normal.sum()
    w1[16, raw_indices[2]] = -1.0
    b1[16] = bottom + coordinate_bound
    w1[17, raw_indices[2]] = 1.0
    b1[17] = -top - coordinate_bound

    # A polygonal radial norm separates cap appearance from wall appearance
    # throughout the opaque volume, including samples behind the surface.
    radial_factor = np.pi / (2.0 * side_rows)
    cap_slope = 0.8
    angle_indices = angle_positive + angle_negative
    w1[18, raw_indices[2]] = 1.0
    w1[18, angle_indices] = -cap_slope * radial_factor
    b1[18] = cap_slope * top_radius - top - coordinate_bound
    w1[19] = -w1[18]
    b1[19] = -b1[18]

    gate_scale = 12000.0 / scale
    top_units = []
    side_units = []
    cursor = 20
    for row in range(top_rows):
        base, coefficients = _hinge_coefficients(x_knots, top_values[row])
        units = []
        for channel in range(3):
            w1[cursor, x_indices] = coefficients[:, channel]
            w1[cursor, y_negative[row]] -= gate_scale
            w1[cursor, y_positive[row + 1]] -= gate_scale
            b1[cursor] = base[channel]
            units.append(cursor)
            cursor += 1
        top_units.append(units)
    for row in range(side_rows):
        base, coefficients = _hinge_coefficients(z_knots, side_values[row])
        units = []
        for channel in range(3):
            w1[cursor, z_indices] = coefficients[:, channel]
            w1[cursor, angle_negative[row]] -= gate_scale
            w1[cursor, angle_positive[(row + 1) % side_rows]] -= gate_scale
            b1[cursor] = base[channel]
            units.append(cursor)
            cursor += 1
        side_units.append(units)
    assert cursor == 128

    sigma = 240.0 / scale
    boundary_width = 0.002 * scale
    w2[0, :18] = -sigma / boundary_width
    b2[0] = sigma
    for channel in range(3):
        w2[1 + channel, [units[channel] for units in top_units]] = 1.0
        w2[4 + channel, [units[channel] for units in side_units]] = 1.0
    w2[7, 18] = 1.0
    w2[8, 19] = 1.0
    w3[0, 0] = 1.0
    for channel in range(3):
        w3[1 + channel, 1 + channel] = 1.0
        w3[1 + channel, 8] = -gate_scale
        w3[4 + channel, 4 + channel] = 1.0
        w3[4 + channel, 7] = -gate_scale

    weights['alpha_linear.weight'][0, 0] = 1.0
    weights['feature_linear.weight'][:7, :7] = np.eye(7, dtype=np.float32)
    for channel in range(3):
        weights['views_linears.0.weight'][channel, 1 + channel] = 1.0
        weights['views_linears.0.weight'][channel, 4 + channel] = 1.0
        weights['rgb_linear.weight'][channel, channel] = 1.0
    weights['rgb_linear.bias'][:] = -offset_logit
    # Direction channels remain zero: this construction is view independent.
    assert sum(array.size for array in weights.values()) == 84548
    if not all(np.all(np.isfinite(array)) for array in weights.values()):
        raise ValueError('Nonfinite analytic construction.')
    return weights
