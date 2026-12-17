import numpy as np
from scipy.ndimage import binary_closing, binary_fill_holes, binary_dilation, binary_erosion, label, gaussian_filter1d, median_filter


def _make_masks(images):
    masks = []
    interiors = []
    structure = np.ones((3, 3), dtype=bool)
    for image in images:
        m = np.min(image, axis=2) < 248
        m = binary_closing(m, structure=structure)
        components, count = label(m)
        if count == 0:
            raise ValueError('An input image has no detectable foreground.')
        sizes = np.bincount(components.ravel())
        sizes[0] = 0
        m = binary_fill_holes(components == np.argmax(sizes))
        interiors.append(binary_erosion(m, structure=structure, iterations=2))
        masks.append(binary_dilation(m, structure=structure, iterations=1))
    return np.asarray(masks), np.asarray(interiors)


def _frustum_bounds(masks, cameras, intrinsics):
    lower = np.full(3, -np.inf)
    upper = np.full(3, np.inf)
    for m, camera, intrinsic in zip(masks, cameras, intrinsics):
        ys, xs = np.nonzero(m)
        us = [float(xs.min()) - 1.0, float(xs.max()) + 1.0]
        vs = [float(ys.min()) - 1.0, float(ys.max()) + 1.0]
        corners = []
        for depth in (2.0, 6.0):
            for u in us:
                for v in vs:
                    ray = np.array([(u - intrinsic[0, 2]) / intrinsic[0, 0],
                                    -(v - intrinsic[1, 2]) / intrinsic[1, 1], -1.0])
                    corners.append(camera[:3, 3] + depth * (camera[:3, :3] @ ray))
        corners = np.asarray(corners)
        lower = np.maximum(lower, corners.min(axis=0))
        upper = np.minimum(upper, corners.max(axis=0))
    if np.any(upper <= lower):
        raise ValueError('Foreground frusta have no common bounding box.')
    return lower, upper


def _carve(lower, upper, shape, masks, cameras, intrinsics):
    shape = np.asarray(shape, dtype=np.int64)
    step = (upper - lower) / shape
    lattice = np.indices(tuple(shape), dtype=np.float64).reshape(3, -1).T
    points = lower + (lattice + 0.5) * step
    del lattice
    height, width = masks.shape[1:]
    order = np.argsort(np.abs(cameras[:, 2, 2]), kind='stable')
    for view in order:
        camera = cameras[view]
        intrinsic = intrinsics[view]
        local = (points - camera[:3, 3]) @ camera[:3, :3]
        depth = -local[:, 2]
        safe_depth = np.maximum(depth, 1e-9)
        u = intrinsic[0, 0] * local[:, 0] / safe_depth + intrinsic[0, 2]
        v = intrinsic[1, 2] - intrinsic[1, 1] * local[:, 1] / safe_depth
        valid = ((depth >= 2.0) & (depth <= 6.0) &
                 (u >= 0.0) & (u < width - 0.5) &
                 (v >= 0.0) & (v < height - 0.5))
        ids = np.flatnonzero(valid)
        ui = np.floor(u[ids] + 0.5).astype(np.int64)
        vi = np.floor(v[ids] + 0.5).astype(np.int64)
        ids = ids[masks[view, vi, ui]]
        points = points[ids]
        if len(points) == 0:
            raise ValueError('Silhouette intersection is empty at the construction resolution.')
    return points, step


def _hinge_coefficients(knots, values):
    values = np.asarray(values, dtype=np.float64)
    slopes = np.diff(values, axis=0) / np.diff(knots)[:, None]
    coefficients = np.zeros_like(values)
    coefficients[0] = slopes[0]
    coefficients[1:-1] = slopes[1:] - slopes[:-1]
    coefficients[-1] = -slopes[-1]
    return coefficients


def _surface_points(angles, heights, center, normals, knots, supports):
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    interpolated = np.column_stack([
        np.interp(heights, knots, supports[:, k])
        for k in range(len(normals))
    ])
    denominator = directions @ normals.T
    numerator = interpolated - center @ normals.T
    radii = np.where(denominator > 1e-8,
                     numerator / np.maximum(denominator, 1e-8), np.inf)
    facets = np.argmin(radii, axis=1)
    radius = radii[np.arange(len(angles)), facets]
    points = np.column_stack((center + radius[:, None] * directions, heights))
    interval = np.searchsorted(knots, heights, side='right') - 1
    interior = (interval >= 0) & (interval < len(knots) - 1)
    interval = np.clip(interval, 0, len(knots) - 2)
    slopes = np.diff(supports, axis=0) / np.diff(knots)[:, None]
    vertical = np.zeros(len(angles))
    vertical[interior] = -slopes[interval[interior], facets[interior]]
    surface_normals = np.column_stack((normals[facets], vertical))
    surface_normals /= np.sqrt(np.sum(surface_normals ** 2, axis=1))[:, None]
    return points, surface_normals


def _project_colors(points, normals, images, cameras, intrinsics, interiors, fallback):
    count = len(points)
    sums = np.zeros((count, 3), dtype=np.float64)
    totals = np.zeros(count, dtype=np.float64)
    height, width = images.shape[1:3]
    for view in range(len(images)):
        camera = cameras[view]
        intrinsic = intrinsics[view]
        to_camera = camera[:3, 3] - points
        lengths = np.sqrt(np.sum(to_camera ** 2, axis=1))
        facing = np.sum(normals * to_camera, axis=1) / np.maximum(lengths, 1e-9)
        weights = np.maximum(facing, 0.0) ** 8
        local = (points - camera[:3, 3]) @ camera[:3, :3]
        depth = -local[:, 2]
        u = intrinsic[0, 0] * local[:, 0] / np.maximum(depth, 1e-9) + intrinsic[0, 2]
        v = intrinsic[1, 2] - intrinsic[1, 1] * local[:, 1] / np.maximum(depth, 1e-9)
        valid = ((weights > 1e-8) & (depth > 0.0) &
                 (u >= 0.0) & (u < width - 1.0) &
                 (v >= 0.0) & (v < height - 1.0))
        ids = np.flatnonzero(valid)
        if len(ids) == 0:
            continue
        x = np.floor(u[ids]).astype(np.int64)
        y = np.floor(v[ids]).astype(np.int64)
        a = (u[ids] - x)[:, None]
        b = (v[ids] - y)[:, None]
        im = images[view]
        rgb = ((1.0 - a) * (1.0 - b) * im[y, x].astype(np.float64) +
               a * (1.0 - b) * im[y, x + 1].astype(np.float64) +
               (1.0 - a) * b * im[y + 1, x].astype(np.float64) +
               a * b * im[y + 1, x + 1].astype(np.float64)) / 255.0
        good = interiors[view, y, x] & (np.min(rgb, axis=1) < 0.985)
        ids = ids[good]
        rgb = rgb[good]
        weight = weights[ids]
        sums[ids] += weight[:, None] * rgb
        totals[ids] += weight
    result = np.tile(fallback, (count, 1))
    valid = totals > 1e-12
    result[valid] = sums[valid] / totals[valid, None]
    return result


def build(images, cameras, intrinsics):
    images = np.asarray(images, dtype=np.uint8)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    if images.ndim != 4 or images.shape[1:] != (400, 400, 3):
        raise ValueError('Expected images with shape (V,400,400,3).')
    if cameras.shape != (len(images), 4, 4) or intrinsics.shape != (len(images), 3, 3):
        raise ValueError('Camera arrays do not match the images.')

    masks, interiors = _make_masks(images)
    samples = images[:, ::8, ::8][interiors[:, ::8, ::8]]
    if len(samples) == 0:
        samples = images[:, ::8, ::8][masks[:, ::8, ::8]]
    fallback = np.median(samples.astype(np.float64), axis=0) / 255.0
    lower, upper = _frustum_bounds(masks, cameras, intrinsics)
    coarse, coarse_step = _carve(lower, upper, (40, 40, 48), masks, cameras, intrinsics)
    fine_lower = np.maximum(lower, coarse.min(axis=0) - 1.5 * coarse_step)
    fine_upper = np.minimum(upper, coarse.max(axis=0) + 1.5 * coarse_step)
    del coarse
    points, step = _carve(fine_lower, fine_upper, (112, 112, 176), masks, cameras, intrinsics)

    zlow = float(points[:, 2].min() - 0.5 * step[2])
    zhigh = float(points[:, 2].max() + 0.5 * step[2])
    object_height = zhigh - zlow
    if object_height <= 1e-6:
        raise ValueError('Degenerate reconstructed height.')
    center = 0.5 * (points[:, :2].min(axis=0) + points[:, :2].max(axis=0))
    plane_count = 32
    profile_count = 25
    plane_angles = 2.0 * np.pi * np.arange(plane_count) / plane_count
    normals = np.column_stack((np.cos(plane_angles), np.sin(plane_angles)))
    profile_knots = zlow + (np.arange(profile_count) + 0.5) * object_height / profile_count
    groups = np.clip(((points[:, 2] - zlow) * profile_count / object_height).astype(np.int64),
                     0, profile_count - 1)
    supports = np.full((profile_count, plane_count), np.nan)
    for j in range(profile_count):
        section = points[groups == j, :2]
        if len(section):
            supports[j] = np.max(section @ normals.T, axis=0)
    available = np.flatnonzero(np.isfinite(supports[:, 0]))
    for j in range(profile_count):
        if not np.isfinite(supports[j, 0]):
            supports[j] = supports[available[np.argmin(np.abs(available - j))]]
    supports += 0.5 * (np.abs(normals[:, 0]) * step[0] + np.abs(normals[:, 1]) * step[1])
    supports = median_filter(supports, size=(3, 1), mode='nearest')
    supports = np.maximum(supports, center @ normals.T + min(step[0], step[1]))
    del points, groups

    angular_count = 12
    height_count = 10
    dense_height_count = 128
    angular_subsamples = 4
    side_top = zhigh - max(4.0 * step[2], 0.030 * object_height)
    top_end = zhigh - max(2.0 * step[2], 0.014 * object_height)
    side_top = max(side_top, zlow + 0.8 * object_height)
    top_end = max(top_end, side_top + 0.005 * object_height)
    dense_z = zlow + (np.arange(dense_height_count) + 0.5) * (side_top - zlow) / dense_height_count
    dense_theta = 2.0 * np.pi * (np.arange(angular_count * angular_subsamples) + 0.5) / (angular_count * angular_subsamples)
    angles = np.tile(dense_theta, dense_height_count)
    heights = np.repeat(dense_z, len(dense_theta))
    surface, surface_normals = _surface_points(angles, heights, center, normals, profile_knots, supports)
    sampled_colors = _project_colors(surface, surface_normals, images, cameras, intrinsics, interiors, fallback)
    color_rows = sampled_colors.reshape(dense_height_count, angular_count, angular_subsamples, 3).mean(axis=2)

    smoothed = gaussian_filter1d(color_rows, 1.0, axis=0, mode='nearest')
    edge = np.zeros(dense_height_count)
    edge[1:] = np.mean(np.abs(np.diff(smoothed, axis=0)), axis=(1, 2))
    edge = gaussian_filter1d(edge, 1.5, mode='nearest')
    mass = 0.65 + 0.35 * edge / max(float(edge.mean()), 1e-8)
    cumulative = np.concatenate(([0.0], np.cumsum(mass)))
    edges = np.interp(np.linspace(0.0, cumulative[-1], height_count + 1), cumulative,
                      np.linspace(zlow, side_top, dense_height_count + 1))
    centers_z = 0.5 * (edges[:-1] + edges[1:])
    cell_colors = np.empty((height_count, angular_count, 3))
    for j in range(height_count):
        selected = (dense_z >= edges[j]) & (dense_z < edges[j + 1])
        if np.any(selected):
            cell_colors[j] = color_rows[selected].mean(axis=0)
        else:
            cell_colors[j] = color_rows[np.argmin(np.abs(dense_z - centers_z[j]))]

    top_radius = float(np.min(supports[-1] - center @ normals.T))
    top_axis = np.linspace(-0.65, 0.65, 9)
    tx, ty = np.meshgrid(top_axis, top_axis, indexing='ij')
    selected = tx * tx + ty * ty <= 0.65 ** 2
    top_points = np.column_stack((center[0] + top_radius * tx[selected],
                                  center[1] + top_radius * ty[selected],
                                  np.full(np.count_nonzero(selected), zhigh)))
    top_normals = np.tile(np.array([0.0, 0.0, 1.0]), (len(top_points), 1))
    top_samples = _project_colors(top_points, top_normals, images, cameras, intrinsics, interiors, fallback)
    top_color = np.mean(top_samples, axis=0)

    cell_colors = np.clip(cell_colors, 0.025, 0.975)
    logits = np.log(cell_colors / (1.0 - cell_colors))
    top_color = np.clip(top_color, 0.025, 0.975)
    top_logit = np.log(top_color / (1.0 - top_color))
    row_means = logits.mean(axis=1)
    row_widths = np.diff(edges)
    angular_means = np.sum(logits * row_widths[:, None, None], axis=0) / np.sum(row_widths)
    overall_mean = np.sum(row_means * row_widths[:, None], axis=0) / np.sum(row_widths)
    cell_adjustments = logits - row_means[:, None, :] - angular_means[None, :, :] + overall_mean
    base_knots = np.concatenate((centers_z, [side_top, top_end]))
    base_values = np.concatenate((row_means, row_means[-1:], top_logit[None, :]), axis=0)
    base_coefficients = _hinge_coefficients(base_knots, base_values)
    support_coefficients = _hinge_coefficients(profile_knots, supports)

    weights = [np.zeros((128, 63), dtype=np.float64)]
    weights += [np.zeros((128, 128), dtype=np.float64) for _ in range(3)]
    biases = [np.zeros(128, dtype=np.float64) for _ in range(4)]
    used = [0, 0, 0, 0]

    def unit(layer, entries, bias=0.0):
        index = used[layer]
        if index >= 128:
            raise ValueError('Analytic construction exceeded a hidden-layer width.')
        used[layer] += 1
        for column, value in entries.items():
            weights[layer][index, column] = value
        biases[layer][index] = bias
        return index

    # The first three input channels are world XYZ divided by ten.
    xp = unit(0, {0: 10.0})
    xm = unit(0, {0: -10.0})
    yp = unit(0, {1: 10.0})
    ym = unit(0, {1: -10.0})
    profile_hinges = [unit(0, {2: 10.0}, -float(z)) for z in profile_knots]
    epsilon = max(0.65 * float(np.min(step)), 0.003 * object_height)
    lower_violation = unit(0, {2: -10.0 / epsilon}, (zlow + 0.5 * epsilon) / epsilon)
    upper_violation = unit(0, {2: 10.0 / epsilon}, (-zhigh + 0.5 * epsilon) / epsilon)

    radius_statistic = float(np.median(supports - center @ normals.T))
    angular_blend = max(0.1 * 2.0 * np.sin(np.pi / angular_count) * radius_statistic, 1e-5)
    angle_lower = []
    angle_upper = []
    for k in range(angular_count):
        theta = 2.0 * np.pi * k / angular_count
        boundary_normal = np.array([-np.sin(theta), np.cos(theta)])
        shift = float(boundary_normal @ center) / angular_blend
        angle_lower.append(unit(0, {0: -10.0 * boundary_normal[0] / angular_blend,
                                    1: -10.0 * boundary_normal[1] / angular_blend}, 0.5 + shift))
        angle_upper.append(unit(0, {0: 10.0 * boundary_normal[0] / angular_blend,
                                    1: 10.0 * boundary_normal[1] / angular_blend}, 0.5 - shift))

    height_lower = []
    height_upper = []
    for j, z in enumerate(edges):
        left_width = row_widths[max(j - 1, 0)]
        right_width = row_widths[min(j, height_count - 1)]
        blend = 0.16 * min(left_width, right_width)
        if j == height_count:
            blend = min(blend, 1.25 * (top_end - side_top))
        blend = max(float(blend), 1e-6)
        height_lower.append(unit(0, {2: -10.0 / blend}, 0.5 + z / blend))
        height_upper.append(unit(0, {2: 10.0 / blend}, 0.5 - z / blend))
    top_penalty = unit(0, {2: 10.0 / (top_end - side_top)}, -side_top / (top_end - side_top))
    base_hinges = [unit(0, {2: 10.0}, -float(z)) for z in base_knots]

    geometry_units = []
    for k, normal in enumerate(normals):
        entries = {xp: normal[0] / epsilon, xm: -normal[0] / epsilon,
                   yp: normal[1] / epsilon, ym: -normal[1] / epsilon}
        for j, node in enumerate(profile_hinges):
            entries[node] = -support_coefficients[j, k] / epsilon
        geometry_units.append(unit(1, entries, (-supports[0, k] + 0.5 * epsilon) / epsilon))
    vertical_units = [unit(1, {lower_violation: 1.0}), unit(1, {upper_violation: 1.0})]
    carried_angle_lower = [unit(1, {node: 1.0}) for node in angle_lower]
    carried_angle_upper = [unit(1, {node: 1.0}) for node in angle_upper]
    carried_height_lower = [unit(1, {node: 1.0}) for node in height_lower]
    carried_height_upper = [unit(1, {node: 1.0}) for node in height_upper]
    angular_hats = []
    for k in range(angular_count):
        angular_hats.append(unit(1, {angle_lower[k]: -1.0,
                                    angle_upper[(k + 1) % angular_count]: -1.0,
                                    top_penalty: -1.0}, 1.0))
    offset = 32.0
    base_units = []
    for channel in range(3):
        entries = {node: base_coefficients[j, channel] for j, node in enumerate(base_hinges)}
        base_units.append(unit(1, entries, offset + base_values[0, channel]))

    patch_units = np.empty((height_count, angular_count), dtype=np.int64)
    for j in range(height_count):
        for k in range(angular_count):
            patch_units[j, k] = unit(2, {
                carried_angle_lower[k]: -1.0,
                carried_angle_upper[(k + 1) % angular_count]: -1.0,
                carried_height_lower[j]: -1.0,
                carried_height_upper[j + 1]: -1.0}, 1.0)
    background_units = []
    for channel in range(3):
        entries = {base_units[channel]: 1.0}
        for k, node in enumerate(angular_hats):
            entries[node] = angular_means[k, channel] - overall_mean[channel]
        background_units.append(unit(2, entries))
    density_unit = unit(2, {node: -1.0 for node in geometry_units + vertical_units}, 1.0)

    final_color_units = []
    for channel in range(3):
        entries = {background_units[channel]: 1.0}
        for j in range(height_count):
            for k in range(angular_count):
                entries[int(patch_units[j, k])] = cell_adjustments[j, k, channel]
        final_color_units.append(unit(3, entries))
    final_density_unit = unit(3, {density_unit: 1.0})

    result = {}
    for layer in range(4):
        result['pts_linears.' + str(layer) + '.weight'] = weights[layer].astype(np.float32)
        result['pts_linears.' + str(layer) + '.bias'] = biases[layer].astype(np.float32)
    alpha_weight = np.zeros((1, 128), dtype=np.float32)
    alpha_weight[0, final_density_unit] = 320.0 / object_height
    result['alpha_linear.weight'] = alpha_weight
    result['alpha_linear.bias'] = np.zeros(1, dtype=np.float32)
    feature_weight = np.zeros((128, 128), dtype=np.float32)
    for channel, node in enumerate(final_color_units):
        feature_weight[channel, node] = 1.0
    result['feature_linear.weight'] = feature_weight
    result['feature_linear.bias'] = np.zeros(128, dtype=np.float32)
    view_weight = np.zeros((64, 155), dtype=np.float32)
    for channel in range(3):
        view_weight[channel, channel] = 1.0
    result['views_linears.0.weight'] = view_weight
    result['views_linears.0.bias'] = np.zeros(64, dtype=np.float32)
    rgb_weight = np.zeros((3, 64), dtype=np.float32)
    for channel in range(3):
        rgb_weight[channel, channel] = 1.0
    result['rgb_linear.weight'] = rgb_weight
    result['rgb_linear.bias'] = np.full(3, -offset, dtype=np.float32)
    if sum(array.size for array in result.values()) != 84548:
        raise ValueError('Incorrect parameter count.')
    if not all(np.all(np.isfinite(array)) for array in result.values()):
        raise ValueError('Nonfinite constructed parameter.')
    return result
