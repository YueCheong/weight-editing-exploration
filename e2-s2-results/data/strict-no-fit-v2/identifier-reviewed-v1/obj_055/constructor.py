import numpy as np
import scipy.ndimage as ndi


def _project(points, camera, intrinsic):
    p = (points - camera[:3, 3]) @ camera[:3, :3]
    depth = -p[:, 2]
    safe = np.maximum(depth, 1.0e-12)
    u = intrinsic[0, 0] * p[:, 0] / safe + intrinsic[0, 2]
    v = intrinsic[1, 2] - intrinsic[1, 1] * p[:, 1] / safe
    return u, v, depth


def _visual_hull(masks, fields, cameras, intrinsics):
    lower = np.full(3, -np.inf)
    upper = np.full(3, np.inf)
    for mask, camera, intrinsic in zip(masks, cameras, intrinsics):
        vv, uu = np.nonzero(mask)
        if len(uu) == 0:
            raise ValueError('An input image has no foreground.')
        us = (float(uu.min()) - 2.0, float(uu.max()) + 2.0)
        vs = (float(vv.min()) - 2.0, float(vv.max()) + 2.0)
        local = []
        for depth in (2.0, 6.0):
            for v in vs:
                for u in us:
                    local.append(((u - intrinsic[0, 2]) * depth / intrinsic[0, 0],
                                  -(v - intrinsic[1, 2]) * depth / intrinsic[1, 1],
                                  -depth))
        world = np.asarray(local) @ camera[:3, :3].T + camera[:3, 3]
        lower = np.maximum(lower, world.min(axis=0))
        upper = np.minimum(upper, world.max(axis=0))
    if np.any(upper <= lower):
        raise ValueError('The silhouette frustum bounds do not intersect.')
    lower -= 1.0e-5
    upper += 1.0e-5
    nominal_step = float(np.max(upper - lower)) / 176.0
    sizes = np.maximum(3, np.ceil((upper - lower) / nominal_step).astype(int) + 1)
    axes = [np.linspace(lower[j], upper[j], int(sizes[j])) for j in range(3)]
    spacing = np.array([a[1] - a[0] for a in axes])
    step = float(spacing.max())
    shape = tuple(int(n) for n in sizes)
    points = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1, 3)
    active = np.arange(len(points), dtype=np.int64)
    for field, camera, intrinsic in zip(fields, cameras, intrinsics):
        keep = np.empty(len(active), dtype=bool)
        for start in range(0, len(active), 131072):
            stop = min(start + 131072, len(active))
            u, v, depth = _project(points[active[start:stop]], camera, intrinsic)
            signed = ndi.map_coordinates(field, np.vstack((v, u)), order=1,
                                         mode='constant', cval=-1000.0, prefilter=False)
            keep[start:stop] = (signed >= 0.35) & (depth >= 2.0) & (depth <= 6.0)
        active = active[keep]
        if len(active) == 0:
            raise ValueError('The silhouette intersection is empty.')
    occupied = np.zeros(shape, dtype=bool)
    occupied.reshape(-1)[active] = True
    angles = np.arange(30, dtype=np.float64) * (2.0 * np.pi / 30.0)
    normals = np.column_stack((np.cos(angles), np.sin(angles)))
    levels = np.flatnonzero(occupied.any(axis=(0, 1)))
    supports = np.empty((len(levels), 30))
    centers = np.empty((len(levels), 2))
    padding = 0.5 * (np.abs(normals[:, 0]) * spacing[0]
                     + np.abs(normals[:, 1]) * spacing[1])
    for j, iz in enumerate(levels):
        ix, iy = np.nonzero(occupied[:, :, iz])
        xy = np.column_stack((axes[0][ix], axes[1][iy]))
        supports[j] = (xy @ normals.T).max(axis=0) + padding
        centers[j] = xy.mean(axis=0)
    supports = ndi.gaussian_filter1d(supports, 0.7, axis=0, mode='nearest')
    centers = ndi.gaussian_filter1d(centers, 0.7, axis=0, mode='nearest')
    source_z = axes[2][levels]
    z = np.linspace(source_z[0] - 0.5 * spacing[2],
                    source_z[-1] + 0.5 * spacing[2], 96)
    h = np.column_stack([np.interp(z, source_z, supports[:, j]) for j in range(30)])
    c = np.column_stack([np.interp(z, source_z, centers[:, j]) for j in range(2)])
    boundary = occupied & ~ndi.binary_erosion(occupied, border_value=0)
    surface = points[np.flatnonzero(boundary.reshape(-1))].copy()
    return z, h, c, normals, surface, step


def _section_node(height, angle, z, h, centers, normals, step):
    j = int(np.clip(np.searchsorted(z, height, side='right') - 1, 0, len(z) - 2))
    t = (height - z[j]) / (z[j + 1] - z[j])
    support = (1.0 - t) * h[j] + t * h[j + 1]
    center = (1.0 - t) * centers[j] + t * centers[j + 1]
    derivative = (h[j + 1] - h[j]) / (z[j + 1] - z[j])
    direction = np.array((np.cos(angle), np.sin(angle)))
    denominator = normals @ direction
    positive = denominator > 1.0e-9
    radius = np.min((support[positive] - normals[positive] @ center)
                    / denominator[positive])
    radius = max(float(radius), 1.0e-5)
    xy = center + radius * direction
    gaps = support - normals @ xy
    weights = np.maximum(0.0, 1.0 - gaps / (3.0 * step))
    normal = np.array((np.dot(weights, normals[:, 0]),
                       np.dot(weights, normals[:, 1]),
                       -np.dot(weights, derivative)))
    normal /= max(float(np.sqrt(np.dot(normal, normal))), 1.0e-12)
    return np.array((xy[0], xy[1], height)), normal, radius


def _anchors(z, h, centers, normals, step):
    fractions = np.array((0.035, 0.14, 0.26, 0.38, 0.50,
                          0.62, 0.74, 0.85, 0.94, 0.985))
    counts = (6, 12, 14, 14, 14, 14, 12, 10, 8, 6)
    heights = z[0] + fractions * (z[-1] - z[0])
    positions, directions, radii = [], [], []
    ring_radii = []
    for i, (height, count) in enumerate(zip(heights, counts)):
        previous = z[0] if i == 0 else heights[i - 1]
        following = z[-1] if i == len(heights) - 1 else heights[i + 1]
        rr = []
        for j in range(count):
            angle = 2.0 * np.pi * (j + 0.5 * (i % 2)) / count
            p, normal, radius = _section_node(height, angle, z, h, centers, normals, step)
            before = _section_node(previous, angle, z, h, centers, normals, step)[0]
            after = _section_node(following, angle, z, h, centers, normals, step)[0]
            chord = 2.0 * radius * np.sin(np.pi / count)
            shift_before = np.sqrt(np.sum((p[:2] - before[:2]) ** 2))
            shift_after = np.sqrt(np.sum((p[:2] - after[:2]) ** 2))
            horizontal = max(1.30 * chord, 1.25 * shift_before,
                             1.25 * shift_after, 3.0 * step)
            vertical = max(1.30 * (height - previous),
                           1.30 * (following - height), 3.0 * step)
            positions.append(p)
            directions.append(normal)
            radii.append((horizontal, horizontal, vertical))
            rr.append(radius)
        ring_radii.append(rr)
    for end, sign, ring in ((0, -1.0, 0), (-1, 1.0, -1)):
        positions.append(np.array((centers[end, 0], centers[end, 1], z[end])))
        directions.append(np.array((0.0, 0.0, sign)))
        horizontal = max(1.25 * float(np.mean(ring_radii[ring])), 3.0 * step)
        vertical = max(1.2 * abs(z[end] - heights[ring]), 3.0 * step)
        radii.append((horizontal, horizontal, vertical))
    return np.asarray(positions), np.asarray(directions), np.asarray(radii)


def _sample_colors(images, masks, fields, cameras, intrinsics,
                   positions, normals, surface, step, fallback):
    count = len(positions)
    color_sum = np.zeros((count, 3))
    weight_sum = np.zeros(count)
    height, width = images.shape[1:3]
    for image, mask, field, camera, intrinsic in zip(images, masks, fields, cameras, intrinsics):
        su, sv, sd = _project(surface, camera, intrinsic)
        iu = np.floor(su + 0.5).astype(np.int64)
        iv = np.floor(sv + 0.5).astype(np.int64)
        inside = (iu >= 0) & (iu < width) & (iv >= 0) & (iv < height) & (sd > 0.0)
        depth_buffer = np.full(height * width, np.inf, dtype=np.float64)
        np.minimum.at(depth_buffer, iv[inside] * width + iu[inside], sd[inside])
        depth_buffer = ndi.minimum_filter(depth_buffer.reshape(height, width), size=3,
                                          mode='constant', cval=np.inf)
        depth_buffer = np.where(np.isfinite(depth_buffer), depth_buffer, 1.0e5)
        u, v, depth = _project(positions, camera, intrinsic)
        coordinates = np.vstack((v, u))
        front = ndi.map_coordinates(depth_buffer, coordinates, order=1,
                                    mode='constant', cval=1.0e5, prefilter=False)
        interior = ndi.map_coordinates(field, coordinates, order=1,
                                       mode='constant', cval=-1000.0, prefilter=False)
        to_camera = camera[:3, 3] - positions
        to_camera /= np.maximum(np.sqrt(np.sum(to_camera * to_camera, axis=1))[:, None], 1.0e-12)
        incidence = np.maximum(np.sum(normals * to_camera, axis=1), 0.0)
        weights = incidence ** 4
        weights *= (interior > 1.25) & (depth > 0.0) & (depth <= front + 4.0 * step)
        mask_float = mask.astype(np.float64)
        denominator = ndi.gaussian_filter(mask_float, 1.6, mode='constant', cval=0.0)
        numerator = ndi.gaussian_filter(image.astype(np.float64) / 255.0 * mask_float[:, :, None],
                                        sigma=(1.6, 1.6, 0.0), mode='constant', cval=0.0)
        smoothed = numerator / np.maximum(denominator[:, :, None], 1.0e-12)
        samples = np.column_stack([
            ndi.map_coordinates(smoothed[:, :, channel], coordinates, order=1,
                                mode='constant', cval=0.0, prefilter=False)
            for channel in range(3)])
        color_sum += weights[:, None] * samples
        weight_sum += weights
    good = weight_sum > 1.0e-10
    colors = np.tile(fallback, (count, 1))
    colors[good] = color_sum[good] / weight_sum[good, None]
    known = np.flatnonzero(good)
    if len(known):
        for i in np.flatnonzero(~good):
            distances = np.sum((positions[known] - positions[i]) ** 2, axis=1)
            order = np.argsort(distances, kind='stable')[:4]
            weights = 1.0 / np.maximum(distances[order], step * step)
            colors[i] = np.sum(colors[known[order]] * weights[:, None], axis=0) / weights.sum()
    return np.clip(colors, 0.025, 0.975)


def _kernel_coefficients(center, radius):
    # Frequency 8 of q=XYZ/10 has world angular frequency 0.8.
    frequency = 0.8
    a = 2.0 / (frequency * frequency * radius * radius)
    sine = a * np.sin(frequency * center)
    cosine = a * np.cos(frequency * center)
    bias = 1.0 - float(a.sum())
    return sine, cosine, bias


def build(images, cameras, intrinsics):
    images = np.asarray(images, dtype=np.uint8)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    masks, fields = [], []
    rgb_total = np.zeros(3)
    pixel_total = 0
    for image in images:
        mask = ndi.binary_fill_holes(np.min(image, axis=2) < 245)
        masks.append(mask)
        fields.append((ndi.distance_transform_edt(mask)
                       - ndi.distance_transform_edt(~mask)).astype(np.float32))
        rgb_total += image[mask].astype(np.float64).sum(axis=0)
        pixel_total += int(mask.sum())
    if pixel_total == 0:
        raise ValueError('No foreground pixels were found.')
    fallback = np.clip(rgb_total / (255.0 * pixel_total), 0.025, 0.975)
    z, support, centers, plane_normals, surface, step = _visual_hull(
        masks, fields, cameras, intrinsics)
    positions, surface_normals, radii = _anchors(z, support, centers, plane_normals, step)
    colors = _sample_colors(images, masks, fields, cameras, intrinsics,
                            positions, surface_normals, surface, step, fallback)

    weights = [np.zeros((128, 63), dtype=np.float64)]
    weights += [np.zeros((128, 128), dtype=np.float64) for _ in range(3)]
    biases = [np.zeros(128, dtype=np.float64) for _ in range(4)]
    w0, w1, w2, w3 = weights
    b0, b1, b2, b3 = biases

    # First layer: 96 vertical hinges, a lower bound, signed XY,
    # six shifted trigonometric channels, and 21 spatial kernels.
    for j in range(96):
        w0[j, 2] = 10.0
        b0[j] = -z[j]
    w0[96, 2] = -10.0
    b0[96] = z[0]
    w0[97, 0], w0[98, 0] = 10.0, -10.0
    w0[99, 1], w0[100, 1] = 10.0, -10.0
    for j in range(3):
        w0[101 + j, 21 + j] = 1.0
        w0[104 + j, 24 + j] = 1.0
        b0[101 + j] = 1.0
        b0[104 + j] = 1.0
    for i in range(21):
        sine, cosine, bias = _kernel_coefficients(positions[i], radii[i])
        w0[107 + i, 21:24] = sine
        w0[107 + i, 24:27] = cosine
        b0[107 + i] = bias

    # Second layer: polygon violations and the remaining 91 kernels.
    for i in range(30):
        slopes = np.diff(support[:, i]) / np.diff(z)
        hinge_coefficients = np.concatenate(([slopes[0]], np.diff(slopes), [-slopes[-1]]))
        w1[i, :96] = -hinge_coefficients
        w1[i, 97] = plane_normals[i, 0]
        w1[i, 98] = -plane_normals[i, 0]
        w1[i, 99] = plane_normals[i, 1]
        w1[i, 100] = -plane_normals[i, 1]
        b1[i] = -support[0, i]
    w1[30, 96] = 1.0
    w1[30, 95] = 1.0
    for i in range(21, 112):
        row = 31 + i - 21
        sine, cosine, bias = _kernel_coefficients(positions[i], radii[i])
        w1[row, 101:104] = sine
        w1[row, 104:107] = cosine
        b1[row] = bias - float(sine.sum() + cosine.sum())

    # Six positive accumulators: RGB numerators and their complements.
    values = np.concatenate((colors, 1.0 - colors), axis=1)
    base_values = np.concatenate((fallback, 1.0 - fallback))
    baseline_weight = 0.02
    for channel in range(6):
        w1[122 + channel, 107:128] = values[:21, channel]
        b1[122 + channel] = baseline_weight * base_values[channel]
        w2[1 + channel, 122 + channel] = 1.0
        w2[1 + channel, 31:122] = values[21:, channel]

    transition = 0.7 * step
    w2[0, :31] = -1.0 / transition
    b2[0] = 1.0
    w3[0, 0] = 1.0

    # Fixed log interpolation. No coefficients are inferred by regression.
    log_lower = baseline_weight * float(base_values.min())
    log_upper = baseline_weight + float(values.sum(axis=0).max())
    knots = np.geomspace(log_lower, log_upper, 21)
    middle = np.sqrt(knots[7:16] * knots[8:17])
    all_knots = np.sort(np.concatenate((knots, middle)))
    slopes = np.diff(np.log(all_knots)) / np.diff(all_knots)
    log_coefficients = np.concatenate(([slopes[0]], np.diff(slopes), [-slopes[-1]]))
    coarse_coefficients = log_coefficients[np.searchsorted(all_knots, knots)]
    middle_coefficients = log_coefficients[np.searchsorted(all_knots, middle)]
    for channel in range(6):
        for j in range(21):
            row = 1 + 21 * channel + j
            w3[row, 1 + channel] = 1.0
            b3[row] = -knots[j]

    feature_weight = np.zeros((128, 128), dtype=np.float64)
    feature_bias = np.zeros(128, dtype=np.float64)
    for j in range(126):
        feature_weight[j, j + 1] = 1.0
    view_weight = np.zeros((64, 155), dtype=np.float64)
    view_bias = np.zeros(64, dtype=np.float64)
    rgb_weight = np.zeros((3, 64), dtype=np.float64)
    rgb_bias = np.zeros(3, dtype=np.float64)
    for channel in range(6):
        start = 21 * channel
        view_weight[channel, start:start + 21] = coarse_coefficients
        # Missing intermediate log coefficients are negative, so this
        # shifted partial sum stays positive through the view-layer ReLU.
        view_bias[channel] = 12.0 + np.log(knots[0])
        rgb_channel = channel % 3
        sign = 1.0 if channel < 3 else -1.0
        rgb_weight[rgb_channel, channel] = sign
        for j in range(9):
            row = 6 + 9 * channel + j
            view_weight[row, start] = 1.0
            view_bias[row] = knots[0] - middle[j]
            rgb_weight[rgb_channel, row] = sign * middle_coefficients[j]
    # Direction-encoding columns are deliberately zero: appearance is spatial.
    alpha_weight = np.zeros((1, 128), dtype=np.float64)
    alpha_weight[0, 0] = 2.0 / step
    alpha_bias = np.zeros(1, dtype=np.float64)

    result = {}
    for i in range(4):
        result['pts_linears.%d.weight' % i] = weights[i].astype(np.float32)
        result['pts_linears.%d.bias' % i] = biases[i].astype(np.float32)
    result['alpha_linear.weight'] = alpha_weight.astype(np.float32)
    result['alpha_linear.bias'] = alpha_bias.astype(np.float32)
    result['feature_linear.weight'] = feature_weight.astype(np.float32)
    result['feature_linear.bias'] = feature_bias.astype(np.float32)
    result['views_linears.0.weight'] = view_weight.astype(np.float32)
    result['views_linears.0.bias'] = view_bias.astype(np.float32)
    result['rgb_linear.weight'] = rgb_weight.astype(np.float32)
    result['rgb_linear.bias'] = rgb_bias.astype(np.float32)
    return result
