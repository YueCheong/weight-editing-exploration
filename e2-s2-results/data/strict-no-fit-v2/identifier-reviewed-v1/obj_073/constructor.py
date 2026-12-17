import numpy as np
import scipy.ndimage as ndi
from scipy.spatial import cKDTree


def _project(points, camera, intrinsic):
    rotation = camera[:3, :3]
    local = points @ rotation
    local -= camera[:3, 3] @ rotation
    depth = -local[:, 2]
    denominator = np.maximum(depth, 1.0e-9)
    u = intrinsic[0, 0] * local[:, 0] / denominator + intrinsic[0, 2]
    v = intrinsic[1, 2] - intrinsic[1, 1] * local[:, 1] / denominator
    return u, v, depth


def _masks_and_domain(images, cameras, intrinsics):
    count, height, width, _ = images.shape
    masks = np.empty((count, height, width), dtype=bool)
    lower = np.full(3, -np.inf, dtype=np.float64)
    upper = np.full(3, np.inf, dtype=np.float64)
    average = np.zeros(3, dtype=np.float64)
    structure = np.ones((3, 3), dtype=bool)
    for view in range(count):
        mask = np.min(images[view], axis=2) < 250
        mask = ndi.binary_closing(mask, structure=structure)
        labels, number = ndi.label(mask)
        if number == 0:
            raise ValueError('An input image has no detectable foreground.')
        populations = np.bincount(labels.ravel())
        populations[0] = 0
        mask = labels == int(np.argmax(populations))
        masks[view] = mask
        sampled = images[view, ::4, ::4][mask[::4, ::4]]
        if len(sampled):
            average += sampled.astype(np.float64).mean(axis=0) / 255.0
        else:
            average += images[view][mask].astype(np.float64).mean(axis=0) / 255.0
        rows, columns = np.nonzero(mask)
        left = max(0.0, float(columns.min()) - 2.0)
        right = min(float(width - 1), float(columns.max()) + 2.0)
        top = max(0.0, float(rows.min()) - 2.0)
        bottom = min(float(height - 1), float(rows.max()) + 2.0)
        camera = cameras[view]
        intrinsic = intrinsics[view]
        corners = []
        for depth in (2.0, 6.0):
            for u in (left, right):
                for v in (top, bottom):
                    ray = np.array([(u - intrinsic[0, 2]) / intrinsic[0, 0],
                                    -(v - intrinsic[1, 2]) / intrinsic[1, 1],
                                    -1.0], dtype=np.float64)
                    corners.append(camera[:3, 3] + depth * (camera[:3, :3] @ ray))
        corners = np.asarray(corners)
        lower = np.maximum(lower, corners.min(axis=0))
        upper = np.minimum(upper, corners.max(axis=0))
    if not np.all(np.isfinite(lower)) or not np.all(upper > lower):
        raise ValueError('The silhouette frusta have no valid bounding domain.')
    return masks, lower, upper, average / float(count)


def _visual_hull(masks, cameras, intrinsics, lower, upper):
    resolution = 144
    shape = (resolution, resolution, resolution)
    spacing = (upper - lower) / float(resolution)
    axes = [lower[a] + (np.arange(resolution, dtype=np.float64) + 0.5) * spacing[a]
            for a in range(3)]
    total = resolution ** 3
    points = np.empty((total, 3), dtype=np.float64)
    points[:, 0] = np.repeat(axes[0], resolution * resolution)
    points[:, 1] = np.tile(np.repeat(axes[1], resolution), resolution)
    points[:, 2] = np.tile(axes[2], resolution * resolution)
    identifiers = np.arange(total, dtype=np.int32)
    height, width = masks.shape[1:]
    for view in range(len(masks)):
        u, v, depth = _project(points, cameras[view], intrinsics[view])
        x = np.clip(np.rint(u), 0, width - 1).astype(np.int32)
        y = np.clip(np.rint(v), 0, height - 1).astype(np.int32)
        inside = ((depth >= 2.0) & (depth <= 6.0) &
                  (u >= 0.0) & (u <= width - 1) &
                  (v >= 0.0) & (v <= height - 1))
        expanded = ndi.binary_dilation(masks[view], structure=np.ones((3, 3), dtype=bool))
        keep = inside & expanded[y, x]
        points = points[keep]
        identifiers = identifiers[keep]
        if len(points) == 0:
            raise ValueError('Silhouette intersection is empty.')
    volume = np.zeros(total, dtype=bool)
    volume[identifiers] = True
    volume = volume.reshape(shape)
    del points, identifiers
    interior = ndi.binary_erosion(volume, structure=np.ones((3, 3, 3), dtype=bool),
                                  border_value=0)
    boundary = volume & ~interior
    indices = np.argwhere(boundary)
    points = lower[None, :] + (indices.astype(np.float64) + 0.5) * spacing[None, :]
    smooth = ndi.gaussian_filter(volume.astype(np.float32), sigma=1.1)
    gradients = np.gradient(smooth, float(spacing[0]), float(spacing[1]), float(spacing[2]))
    address = tuple(indices.T)
    normals = np.stack([-gradient[address] for gradient in gradients], axis=1).astype(np.float64)
    lengths = np.sqrt(np.sum(normals * normals, axis=1))
    normals /= np.maximum(lengths[:, None], 1.0e-12)
    distances = ndi.distance_transform_edt(volume, sampling=tuple(spacing))
    center_index = np.array(np.unravel_index(int(np.argmax(distances)), shape), dtype=np.float64)
    core_center = lower + (center_index + 0.5) * spacing
    core_radius = 0.88 * max(float(distances.max()) - 0.5 * float(np.sqrt(np.sum(spacing ** 2))),
                             0.5 * float(spacing.min()))
    return points, normals, spacing, core_center, core_radius


def _surface_colors(points, normals, images, cameras, intrinsics, masks, spacing, fallback):
    count = len(points)
    accumulated = np.zeros((count, 3), dtype=np.float64)
    weights = np.zeros(count, dtype=np.float64)
    height, width = images.shape[1:3]
    direction_bins = np.rint(cameras[:, :3, 2] * 8.0).astype(np.int32)
    _, inverse, populations = np.unique(direction_bins, axis=0, return_inverse=True, return_counts=True)
    view_weights = 1.0 / populations[inverse].astype(np.float64)
    maximum_spacing = float(spacing.max())
    for view in range(len(images)):
        u, v, depth = _project(points, cameras[view], intrinsics[view])
        x = np.clip(np.rint(u), 0, width - 1).astype(np.int32)
        y = np.clip(np.rint(v), 0, height - 1).astype(np.int32)
        valid = ((depth > 0.0) & (u >= 0.0) & (u <= width - 1) &
                 (v >= 0.0) & (v <= height - 1))
        if not np.any(valid):
            continue
        nearest = np.full((height, width), np.inf, dtype=np.float64)
        np.minimum.at(nearest, (y[valid], x[valid]), depth[valid])
        focal = max(float(intrinsics[view, 0, 0]), float(intrinsics[view, 1, 1]))
        radius = int(np.ceil(0.6 * focal * maximum_spacing / float(np.median(depth[valid]))))
        radius = min(4, max(1, radius))
        nearest = ndi.minimum_filter(nearest, size=2 * radius + 1, mode='constant', cval=np.inf)
        visible = valid & (depth <= nearest[y, x] + 1.8 * maximum_spacing)
        toward_camera = cameras[view, :3, 3][None, :] - points
        toward_camera /= np.maximum(np.sqrt(np.sum(toward_camera ** 2, axis=1))[:, None], 1.0e-12)
        facing = np.clip(np.sum(normals * toward_camera, axis=1), 0.0, 1.0)
        coordinates = np.stack([v, u], axis=0)
        foreground_distance = ndi.distance_transform_edt(masks[view])
        margin = ndi.map_coordinates(foreground_distance, coordinates, order=1,
                                     mode='constant', cval=0.0, prefilter=False)
        weight = visible.astype(np.float64) * facing ** 3
        weight *= np.clip((margin - 0.5) / 2.0, 0.0, 1.0) * view_weights[view]
        picture = ndi.gaussian_filter(images[view].astype(np.float32) / 255.0,
                                      sigma=(0.55, 0.55, 0.0))
        for channel in range(3):
            sampled = ndi.map_coordinates(picture[:, :, channel], coordinates, order=1,
                                          mode='nearest', prefilter=False)
            accumulated[:, channel] += weight * sampled
        weights += weight
    known = weights > 1.0e-7
    colors = np.empty((count, 3), dtype=np.float64)
    if np.any(known):
        colors[known] = accumulated[known] / weights[known, None]
        if np.any(~known):
            known_indices = np.flatnonzero(known)
            tree = cKDTree(points[known])
            _, neighbors = tree.query(points[~known], k=1)
            colors[~known] = colors[known_indices[neighbors]]
    else:
        colors[:] = fallback
    return np.clip(colors, 0.015, 0.985)


def _color_bins(colors):
    red, green, blue = colors.T
    maximum = colors.max(axis=1)
    minimum = colors.min(axis=1)
    chroma = maximum - minimum
    denominator = np.maximum(chroma, 1.0e-9)
    dominant = np.argmax(colors, axis=1)
    hue = np.zeros(len(colors), dtype=np.float64)
    selected = dominant == 0
    hue[selected] = ((green[selected] - blue[selected]) / denominator[selected]) % 6.0
    selected = dominant == 1
    hue[selected] = (blue[selected] - red[selected]) / denominator[selected] + 2.0
    selected = dominant == 2
    hue[selected] = (red[selected] - green[selected]) / denominator[selected] + 4.0
    hue_bin = np.floor(hue + 0.5).astype(np.int32) % 6
    luminance = colors @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)
    neutral_bin = np.searchsorted(np.array([0.38, 0.66]), luminance).astype(np.int32)
    neutral = (chroma < 0.12) | (chroma / np.maximum(maximum, 1.0e-9) < 0.18)
    labels = 3 + 2 * hue_bin + (luminance >= 0.45).astype(np.int32)
    labels[neutral] = neutral_bin[neutral]
    populations = np.bincount(labels, minlength=15)
    rare = populations[labels] < max(16, int(0.002 * len(colors)))
    labels[rare] = neutral_bin[rare]
    return labels


def _surface_primitives(points, normals, colors, spacing, budget):
    labels = _color_bins(colors)
    groups = [np.flatnonzero(labels == label) for label in np.unique(labels)]
    populations = np.array([len(group) for group in groups], dtype=np.int64)
    capacity = min(int(budget), len(points))
    remaining = capacity - len(groups)
    available = populations - 1
    quotas = available.astype(np.float64) * (float(remaining) / max(1, int(available.sum())))
    allocations = 1 + np.floor(quotas).astype(np.int64)
    remainder = capacity - int(allocations.sum())
    fractional_order = np.argsort(-(quotas - np.floor(quotas)), kind='mergesort')
    allocations[fractional_order[:remainder]] += 1
    thickness = 2.4 * float(spacing.max())
    minimum_radius = max(0.03, 1.1 * float(spacing.max()))
    primitives = []

    def subdivide(indices, leaves):
        if leaves == 1:
            surface = points[indices]
            inner = surface - thickness * normals[indices]
            lower = np.minimum(surface.min(axis=0), inner.min(axis=0)) - 0.3 * spacing
            upper = np.maximum(surface.max(axis=0), inner.max(axis=0)) + 0.3 * spacing
            center = 0.5 * (lower + upper)
            radii = 0.5 * (upper - lower)
            extension = np.maximum(minimum_radius - radii, 0.0)
            mean_normal = normals[indices].mean(axis=0)
            inward_sign = np.where(np.abs(mean_normal) > 0.5, np.sign(mean_normal), 0.0)
            center -= extension * inward_sign
            radii += extension
            radii *= 1.22
            color = colors[indices].mean(axis=0)
            primitives.append((center, radii, color, False))
            return
        extent = points[indices].max(axis=0) - points[indices].min(axis=0)
        axis = int(np.argmax(extent))
        order = np.argsort(points[indices, axis], kind='mergesort')
        ordered = indices[order]
        left_leaves = leaves // 2
        right_leaves = leaves - left_leaves
        cut = (len(indices) * left_leaves) // leaves
        cut = max(left_leaves, min(len(indices) - right_leaves, cut))
        subdivide(ordered[:cut], left_leaves)
        subdivide(ordered[cut:], right_leaves)

    for group, allocation in zip(groups, allocations):
        subdivide(group, int(allocation))
    return primitives, thickness


def _empty_parameters():
    parameters = {}
    for layer in range(4):
        width = 63 if layer == 0 else 128
        parameters['pts_linears.%d.weight' % layer] = np.zeros((128, width), dtype=np.float64)
        parameters['pts_linears.%d.bias' % layer] = np.zeros(128, dtype=np.float64)
    for name, output_width, input_width in (
            ('alpha_linear', 1, 128),
            ('feature_linear', 128, 128),
            ('views_linears.0', 64, 155),
            ('rgb_linear', 3, 64)):
        parameters[name + '.weight'] = np.zeros((output_width, input_width), dtype=np.float64)
        parameters[name + '.bias'] = np.zeros(output_width, dtype=np.float64)
    return parameters


def _shifted_cosine(row, axis, level, center, coefficient):
    frequency = float(2 ** level)
    phase = frequency * float(center) / 10.0
    row[3 + 6 * level + axis] += coefficient * np.sin(phase)
    row[6 + 6 * level + axis] += coefficient * np.cos(phase)


def _compile(primitives, spacing, thickness):
    parameters = _empty_parameters()
    count = len(primitives)
    first_weight = parameters['pts_linears.0.weight']
    first_bias = parameters['pts_linears.0.bias']
    centers = np.stack([primitive[0] for primitive in primitives])
    radii_array = np.stack([primitive[1] for primitive in primitives])
    colors = np.stack([primitive[2] for primitive in primitives])
    for index, (center, radii, color, sphere) in enumerate(primitives):
        first_bias[index] = 1.0
        for axis in range(3):
            radius = float(radii[axis])
            low_denominator = 2.0 * np.sin(0.05 * radius) ** 2
            if sphere:
                coefficient = 1.0 / max(low_denominator, 1.0e-14)
                first_bias[index] -= coefficient
                _shifted_cosine(first_weight[index], axis, 0, center[axis], coefficient)
            else:
                level = int(np.ceil(np.log2(0.42 / (0.1 * radius))))
                level = min(7, max(0, level))
                angle = float(2 ** level) * radius / 10.0
                cosine = np.cos(angle)
                one_minus_cosine = 2.0 * np.sin(0.5 * angle) ** 2
                denominator = 8.0 * one_minus_cosine ** 3 * (3.0 + cosine)
                coefficient = 0.96 / max(denominator, 1.0e-14)
                # 45 - 64 cos(t) + 20 cos(2t) - cos(4t)
                # equals 8 (1-cos(t))^3 (3+cos(t)).
                first_bias[index] -= 45.0 * coefficient
                _shifted_cosine(first_weight[index], axis, level, center[axis], 64.0 * coefficient)
                _shifted_cosine(first_weight[index], axis, level + 1, center[axis], -20.0 * coefficient)
                _shifted_cosine(first_weight[index], axis, level + 2, center[axis], coefficient)
                broad_coefficient = 0.04 / max(low_denominator, 1.0e-14)
                first_bias[index] -= broad_coefficient
                _shifted_cosine(first_weight[index], axis, 0, center[axis], broad_coefficient)
    lower = np.min(centers - radii_array, axis=0) - 2.0 * spacing
    upper = np.max(centers + radii_array, axis=0) + 2.0 * spacing
    for axis in range(3):
        left = count + 2 * axis
        right = left + 1
        first_weight[left, axis] = -10.0
        first_bias[left] = lower[axis]
        first_weight[right, axis] = 10.0
        first_bias[right] = -upper[axis]
    second_weight = parameters['pts_linears.1.weight']
    second_bias = parameters['pts_linears.1.bias']
    third_weight = parameters['pts_linears.2.weight']
    third_bias = parameters['pts_linears.2.bias']
    fourth_weight = parameters['pts_linears.3.weight']
    fourth_bias = parameters['pts_linears.3.bias']
    diagonal = np.arange(count)
    second_weight[diagonal, diagonal] = -16.0
    second_weight[:count, count:count + 6] = 10000.0
    second_bias[:count] = 1.0
    third_weight[diagonal, diagonal] = -1.0
    third_bias[:count] = 1.0
    fourth_weight[diagonal, diagonal] = 1.0
    fourth_bias[:count] = -0.97
    fourth_weight[count, :count] = 1.0
    for channel in range(3):
        fourth_weight[count + 1 + channel, :count] = colors[:, channel]
    density = 8.0 / max(float(thickness), 1.0e-5)
    parameters['alpha_linear.weight'][0, :count] = density / 0.03
    for component in range(4):
        parameters['feature_linear.weight'][component, count + component] = 1.0
    # The feature vector starts with W, C_red, C_green, C_blue.
    # log(C) - log(W-C) is the logit of the normalized color C/W.
    # The following coefficients interpolate a fixed analytic function;
    # they are unrelated to any image fitting or residual calculation.
    view_weight = parameters['views_linears.0.weight']
    view_bias = parameters['views_linears.0.bias']
    rgb_weight = parameters['rgb_linear.weight']
    neuron = 0
    for channel, number_of_knots in enumerate((10, 11, 11)):
        knots = np.geomspace(0.012, 12.0, number_of_knots)
        slopes = np.diff(np.log(knots)) / np.diff(knots)
        coefficients = np.empty(number_of_knots, dtype=np.float64)
        coefficients[0] = slopes[0]
        coefficients[1:-1] = np.diff(slopes)
        coefficients[-1] = -slopes[-1]
        for complement in (False, True):
            sign = -1.0 if complement else 1.0
            for knot, coefficient in zip(knots, coefficients):
                if complement:
                    view_weight[neuron, 0] = 1.0
                    view_weight[neuron, channel + 1] = -1.0
                else:
                    view_weight[neuron, channel + 1] = 1.0
                view_bias[neuron] = -knot
                rgb_weight[channel, neuron] = sign * coefficient
                neuron += 1
    return {name: value.astype(np.float32) for name, value in parameters.items()}


def build(images, cameras, intrinsics):
    images = np.asarray(images)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    if images.ndim != 4 or images.shape[1:] != (400, 400, 3):
        raise ValueError('Expected images with shape (V,400,400,3).')
    if len(images) == 0 or cameras.shape != (len(images), 4, 4) or intrinsics.shape != (len(images), 3, 3):
        raise ValueError('Camera or intrinsic array shape is inconsistent.')
    masks, lower, upper, fallback = _masks_and_domain(images, cameras, intrinsics)
    points, normals, spacing, core_center, core_radius = _visual_hull(
        masks, cameras, intrinsics, lower, upper)
    colors = _surface_colors(points, normals, images, cameras, intrinsics, masks, spacing, fallback)
    primitives, thickness = _surface_primitives(points, normals, colors, spacing, 119)
    primitives.append((core_center, np.full(3, core_radius, dtype=np.float64),
                       colors.mean(axis=0), True))
    return _compile(primitives, spacing, thickness)
