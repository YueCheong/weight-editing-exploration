import numpy as np
from scipy import ndimage


def _empty_state():
    state = {}
    for i, width in enumerate((63, 128, 128, 128)):
        state['pts_linears.%d.weight' % i] = np.zeros((128, width), np.float32)
        state['pts_linears.%d.bias' % i] = np.zeros(128, np.float32)
    for name, out_dim, in_dim in (
        ('alpha_linear', 1, 128),
        ('feature_linear', 128, 128),
        ('views_linears.0', 64, 155),
        ('rgb_linear', 3, 64),
    ):
        state[name + '.weight'] = np.zeros((out_dim, in_dim), np.float32)
        state[name + '.bias'] = np.zeros(out_dim, np.float32)
    return state


def _bilinear(array, u, v):
    height, width = array.shape[:2]
    u = np.clip(u, 0.0, width - 1.000001)
    v = np.clip(v, 0.0, height - 1.000001)
    x = np.floor(u).astype(np.int64)
    y = np.floor(v).astype(np.int64)
    a = u - x
    b = v - y
    if array.ndim == 3:
        a = a[:, None]
        b = b[:, None]
    return ((1.0 - a) * (1.0 - b) * array[y, x]
            + a * (1.0 - b) * array[y, x + 1]
            + (1.0 - a) * b * array[y + 1, x]
            + a * b * array[y + 1, x + 1])


def _project(points, camera, intrinsic):
    # For row vectors this is the supplied rigid rotation transpose operation.
    local = (points - camera[:3, 3]) @ camera[:3, :3]
    depth = -local[:, 2]
    safe = np.maximum(depth, 1.0e-10)
    u = intrinsic[0, 0] * local[:, 0] / safe + intrinsic[0, 2]
    v = intrinsic[1, 2] - intrinsic[1, 1] * local[:, 1] / safe
    return u, v, depth


def _grid(lower, upper, step):
    counts = np.maximum(1, np.ceil((upper - lower) / step).astype(np.int64))
    coordinates = [lower[j] + (np.arange(counts[j]) + 0.5) * step
                   for j in range(3)]
    mesh = np.meshgrid(*coordinates, indexing='ij')
    points = np.column_stack([part.ravel() for part in mesh])
    return points, coordinates, tuple(int(n) for n in counts)


def _carve(points, step, cameras, intrinsics, distances, cell_margin):
    active = np.arange(len(points), dtype=np.int64)
    for camera, intrinsic, distance in zip(cameras, intrinsics, distances):
        if len(active) == 0:
            break
        u, v, depth = _project(points[active], camera, intrinsic)
        height, width = distance.shape
        safe = np.maximum(depth, 1.0e-6)
        angular = (np.abs((u - intrinsic[0, 2]) / intrinsic[0, 0])
                   + np.abs((v - intrinsic[1, 2]) / intrinsic[1, 1]))
        padding = (0.8 + cell_margin * step
                   * max(intrinsic[0, 0], intrinsic[1, 1])
                   * (1.0 + 0.5 * angular) / safe)
        good = ((u >= 0.0) & (u <= width - 1)
                & (v >= 0.0) & (v <= height - 1)
                & (depth >= 2.0 - cell_margin * step)
                & (depth <= 6.0 + cell_margin * step))
        good &= _bilinear(distance, u, v) >= -padding
        active = active[good]
    result = np.zeros(len(points), dtype=bool)
    result[active] = True
    return result


def _frustum_bounds(masks, cameras, intrinsics):
    lower = np.full(3, -np.inf)
    upper = np.full(3, np.inf)
    for mask, camera, intrinsic in zip(masks, cameras, intrinsics):
        yy, xx = np.nonzero(mask)
        if len(xx) == 0:
            continue
        us = (float(xx.min()) - 1.0, float(xx.max()) + 1.0)
        vs = (float(yy.min()) - 1.0, float(yy.max()) + 1.0)
        rays = np.array([[(u - intrinsic[0, 2]) / intrinsic[0, 0],
                          -(v - intrinsic[1, 2]) / intrinsic[1, 1], -1.0]
                         for u in us for v in vs], dtype=np.float64)
        corners = np.concatenate((2.0 * rays, 6.0 * rays), axis=0)
        corners = corners @ camera[:3, :3].T + camera[:3, 3]
        lower = np.maximum(lower, corners.min(axis=0))
        upper = np.minimum(upper, corners.max(axis=0))
    return lower, upper


def _surface_colors(volume, coordinates, axes, step,
                    images, cameras, intrinsics, distances, fallback):
    thin, transverse, longitudinal = axes
    ordered = np.transpose(volume, axes)
    footprint = ordered.any(axis=0)
    rr, cc = np.nonzero(footprint)
    count = len(rr)
    low_indices = ordered.argmax(axis=0)
    high_indices = ordered.shape[0] - 1 - ordered[::-1].argmax(axis=0)
    low = coordinates[thin][low_indices]
    high = coordinates[thin][high_indices]
    nearest = ndimage.distance_transform_edt(
        ~footprint, return_distances=False, return_indices=True)

    point_groups = []
    normal_groups = []
    for face, sign in ((high, 1.0), (low, -1.0)):
        filled = face[nearest[0], nearest[1]]
        smooth = ndimage.gaussian_filter(filled, 1.0, mode='nearest')
        gradient_y, gradient_z = np.gradient(smooth, step, step)
        points = np.zeros((count, 3), np.float64)
        points[:, thin] = face[rr, cc]
        points[:, transverse] = coordinates[transverse][rr]
        points[:, longitudinal] = coordinates[longitudinal][cc]
        normals = np.zeros_like(points)
        normals[:, thin] = sign
        normals[:, transverse] = -sign * gradient_y[rr, cc]
        normals[:, longitudinal] = -sign * gradient_z[rr, cc]
        normals /= np.maximum(np.sqrt((normals * normals).sum(axis=1)),
                              1.0e-12)[:, None]
        point_groups.append(points)
        normal_groups.append(normals)
    points = np.concatenate(point_groups, axis=0)
    normals = np.concatenate(normal_groups, axis=0)
    signs = np.concatenate((np.ones(count), -np.ones(count)))

    boundary = volume & ~ndimage.binary_erosion(
        volume, structure=ndimage.generate_binary_structure(3, 1),
        border_value=0)
    indices = np.nonzero(boundary)
    boundary_points = np.column_stack(
        [coordinates[j][indices[j]] for j in range(3)])
    total = np.zeros((2 * count, 3), np.float64)
    weights = np.zeros(2 * count, np.float64)
    alternate = np.zeros_like(total)
    alternate_weights = np.zeros_like(weights)

    for image, camera, intrinsic, distance in zip(
            images, cameras, intrinsics, distances):
        height, width = image.shape[:2]
        bu, bv, bz = _project(boundary_points, camera, intrinsic)
        good = ((bu >= 0.0) & (bu <= width - 1)
                & (bv >= 0.0) & (bv <= height - 1) & (bz > 0.0))
        ix = np.rint(bu[good]).astype(np.int64)
        iy = np.rint(bv[good]).astype(np.int64)
        front_depth = np.full(height * width, np.inf, np.float64)
        np.minimum.at(front_depth, iy * width + ix, bz[good])
        front_depth = ndimage.minimum_filter(
            front_depth.reshape(height, width), size=3,
            mode='constant', cval=np.inf)

        u, v, depth = _project(points, camera, intrinsic)
        inside = ((u >= 0.0) & (u <= width - 1)
                  & (v >= 0.0) & (v <= height - 1) & (depth > 0.0))
        sd = _bilinear(distance, u, v)
        inside &= sd > 0.25
        px = np.clip(np.rint(u), 0, width - 1).astype(np.int64)
        py = np.clip(np.rint(v), 0, height - 1).astype(np.int64)
        visible = depth <= front_depth[py, px] + 3.5 * step
        toward_camera = camera[:3, 3] - points
        toward_camera /= np.maximum(
            np.sqrt((toward_camera * toward_camera).sum(axis=1)),
            1.0e-12)[:, None]
        facing = np.maximum((normals * toward_camera).sum(axis=1), 0.0)
        w = (facing ** 4) * inside * visible * np.clip((sd - 0.4) / 2.0, 0.0, 1.0)
        pixel_colors = _bilinear(image, u, v) / 255.0
        total += w[:, None] * pixel_colors
        weights += w
        aw = (np.maximum(signs * toward_camera[:, thin], 0.0) ** 2
              * inside * np.clip(sd, 0.0, 1.0))
        alternate += aw[:, None] * pixel_colors
        alternate_weights += aw

    colors = np.broadcast_to(fallback, total.shape).copy()
    good = alternate_weights > 1.0e-12
    colors[good] = alternate[good] / alternate_weights[good, None]
    good = weights > 1.0e-12
    colors[good] = total[good] / weights[good, None]
    maps = []
    for side in range(2):
        color_map = np.zeros(footprint.shape + (3,), np.float64)
        color_map[rr, cc] = colors[side * count:(side + 1) * count]
        color_map = color_map[nearest[0], nearest[1]]
        color_map = ndimage.gaussian_filter(
            color_map, sigma=(0.65, 0.65, 0.0), mode='nearest')
        maps.append(color_map)

    column_mass = footprint.sum(axis=0)
    center_profile = (((low + high) * 0.5 * footprint).sum(axis=0)
                      / np.maximum(column_mass, 1))
    occupied_columns = np.flatnonzero(column_mass > 0)
    center_profile = np.interp(np.arange(len(center_profile)),
                               occupied_columns, center_profile[occupied_columns])
    center_profile = ndimage.gaussian_filter1d(center_profile, 1.0, mode='nearest')
    thickness = float(np.median((high - low + step)[footprint]))
    return footprint, maps, center_profile, thickness


def _quantile_coordinates(coordinates, masses, count):
    masses = np.maximum(np.asarray(masses, np.float64), 0.0)
    if masses.sum() <= 0.0:
        masses = np.ones_like(masses)
    cumulative = (np.cumsum(masses) - 0.5 * masses) / masses.sum()
    return np.interp(np.linspace(0.0, 1.0, count), cumulative, coordinates)


def _texture_knots(footprint, maps, y_coordinates, z_coordinates, step):
    ny, nz = 7, 9
    y_lower, y_upper = y_coordinates[0] - 0.5 * step, y_coordinates[-1] + 0.5 * step
    z_lower, z_upper = z_coordinates[0] - 0.5 * step, z_coordinates[-1] + 0.5 * step
    uniform_y = np.linspace(y_lower, y_upper, ny)
    mass = footprint.sum(axis=1).astype(np.float64)
    mass = 0.7 * mass + 0.3 * max(float(mass.mean()), 1.0)
    y_knots = (0.55 * uniform_y
               + 0.45 * _quantile_coordinates(y_coordinates, mass, ny))
    y_knots[0], y_knots[-1] = y_lower, y_upper

    pairs = footprint[:, 1:] & footprint[:, :-1]
    variation = np.zeros(len(z_coordinates) - 1, np.float64)
    for color_map in maps:
        smooth = ndimage.gaussian_filter(
            color_map, sigma=(1.0, 1.2, 0.0), mode='nearest')
        differences = np.mean(np.abs(smooth[:, 1:] - smooth[:, :-1]), axis=2)
        variation += 0.5 * (differences * pairs).sum(axis=0) / np.maximum(pairs.sum(axis=0), 1)
    variation = np.r_[variation[0], variation]
    variation = ndimage.gaussian_filter1d(variation, 1.0, mode='nearest')
    probability = np.full(len(z_coordinates), 0.65 / len(z_coordinates))
    if variation.sum() > 1.0e-12:
        probability += 0.35 * variation / variation.sum()
    else:
        probability += 0.35 / len(z_coordinates)
    uniform_z = np.linspace(z_lower, z_upper, nz)
    z_knots = (0.12 * uniform_z
               + 0.88 * _quantile_coordinates(z_coordinates, probability, nz))
    z_knots[0], z_knots[-1] = z_lower, z_upper
    return y_knots, z_knots


def _primitives(volume, coordinates, axes, step):
    thin, transverse, longitudinal = axes
    ordered = np.transpose(volume, axes)
    footprint = ordered.any(axis=0)
    xc, yc, zc = [coordinates[j] for j in axes]
    lower_z = zc[0] - 0.5 * step
    upper_z = zc[-1] + 0.5 * step
    bands = 52
    spacing = (upper_z - lower_z) / bands
    result = []
    for band in range(bands):
        z = lower_z + (band + 0.5) * spacing
        iz = int(np.clip(np.rint((z - zc[0]) / step), 0, len(zc) - 1))
        occupied_y = footprint[:, iz]
        changes = np.diff(np.r_[False, occupied_y, False].astype(np.int8))
        starts = np.flatnonzero(changes == 1)
        stops = np.flatnonzero(changes == -1)
        runs = [(int(a), int(b)) for a, b in zip(starts, stops)]
        if len(runs) > 2:
            runs = sorted(sorted(runs, key=lambda run: (-(run[1] - run[0]), run[0]))[:2])
        for a, b in runs:
            occupied_x = np.nonzero(ordered[:, a:b, iz])[0]
            if len(occupied_x) == 0:
                continue
            x_min, x_max = xc[occupied_x.min()], xc[occupied_x.max()]
            center = np.zeros(3, np.float64)
            radius = np.zeros(3, np.float64)
            center[thin] = 0.5 * (x_min + x_max)
            center[transverse] = 0.5 * (yc[a] + yc[b - 1])
            center[longitudinal] = z
            radius[thin] = max(0.55 * step, 0.515 * (x_max - x_min + step))
            radius[transverse] = max(0.55 * step, 0.515 * (yc[b - 1] - yc[a] + step))
            vertical = footprint[a:b].any(axis=0)
            before = np.flatnonzero(~vertical[:iz])
            after = np.flatnonzero(~vertical[iz + 1:])
            first = int(before[-1] + 1) if len(before) else 0
            last = int(iz + 1 + after[0]) if len(after) else len(zc)
            low_z = zc[first] - 0.5 * step
            high_z = zc[last - 1] + 0.5 * step
            radius[longitudinal] = max(
                0.6 * step, min(2.0 * spacing, z - low_z, high_z - z))
            result.append((center, radius))
    return result


def _warp_basis(weight, bias, start, axis, knots):
    coefficients = np.zeros(128, np.float64)
    slopes = 1.0 / np.diff(knots)
    weight[start, axis] = 10.0
    bias[start] = -knots[0]
    weight[start + 1, axis] = -10.0
    bias[start + 1] = knots[0]
    coefficients[start] = slopes[0]
    coefficients[start + 1] = -slopes[0]
    for j in range(1, len(knots) - 1):
        row = start + j + 1
        weight[row, axis] = 10.0
        bias[row] = -knots[j]
        coefficients[row] = slopes[j] - slopes[j - 1]
    return coefficients


def _compile(state, primitives, lower, upper, axes, step,
             y_knots, z_knots, node_colors, profile_values, thickness):
    thin, transverse, longitudinal = axes
    w0 = state['pts_linears.0.weight']
    b0 = state['pts_linears.0.bias']
    w1 = state['pts_linears.1.weight']
    b1 = state['pts_linears.1.bias']
    w2 = state['pts_linears.2.weight']
    b2 = state['pts_linears.2.bias']
    w3 = state['pts_linears.3.weight']
    span = upper - lower
    frequencies = (2.0 ** np.arange(10)) / 10.0
    levels = []
    for axis in range(3):
        admissible = np.flatnonzero(frequencies * span[axis] <= 2.4)
        levels.append(int(admissible[-1]) if len(admissible) else 0)

    for row, (center, radius) in enumerate(primitives):
        constant = 1.0
        for axis in range(3):
            level = levels[axis]
            frequency = frequencies[level]
            amplitude = 1.0 / max(1.0 - np.cos(frequency * radius[axis]), 1.0e-10)
            phase = frequency * center[axis]
            sine_channel = 3 + 6 * level + axis
            cosine_channel = sine_channel + 3
            w0[row, sine_channel] = amplitude * np.sin(phase)
            w0[row, cosine_channel] = amplitude * np.cos(phase)
            constant -= amplitude
        b0[row] = constant

    # Six world-coordinate ramps suppress periodic replicas outside the hull bounds.
    for axis in range(3):
        row = 104 + 2 * axis
        w0[row, axis] = -10.0
        b0[row] = lower[axis]
        w0[row + 1, axis] = 10.0
        b0[row + 1] = -upper[axis]
    density_scale = 2000.0
    w1[0, :len(primitives)] = density_scale
    w1[0, 104:110] = -density_scale * max(len(primitives), 1) * 8.0 / step

    a_coefficients = _warp_basis(w0, b0, 110, transverse, y_knots)
    b_coefficients = _warp_basis(w0, b0, 117, longitudinal, z_knots)
    thin_origin = 0.5 * (lower[thin] + upper[thin])
    w0[126, thin], b0[126] = 10.0, -thin_origin
    w0[127, thin], b0[127] = -10.0, thin_origin

    a_rows = np.arange(1, 8)
    b_rows = np.arange(8, 17)
    diagonal_rows = np.arange(17, 32)
    for i, row in enumerate(a_rows):
        w1[row] = a_coefficients
        b1[row] = -float(i)
    for j, row in enumerate(b_rows):
        w1[row] = b_coefficients
        b1[row] = -float(j)
    for k, row in enumerate(diagonal_rows):
        w1[row] = a_coefficients + b_coefficients
        b1[row] = -float(k)
    w1[32] = -a_coefficients - b_coefficients

    # A directly interpolated midplane selects the two observed surface colors.
    profile_slopes = np.diff(profile_values) / np.diff(z_knots)
    profile_coefficients = np.zeros(128, np.float64)
    profile_coefficients[117] = profile_slopes[0]
    profile_coefficients[118] = -profile_slopes[0]
    for j in range(1, len(z_knots) - 1):
        profile_coefficients[118 + j] = profile_slopes[j] - profile_slopes[j - 1]
    transition = max(1.5 * step, 0.18 * thickness)
    side_coefficients = -profile_coefficients / transition
    side_coefficients[126] += 1.0 / transition
    side_coefficients[127] -= 1.0 / transition
    side_bias = 0.5 + (thin_origin - profile_values[0]) / transition
    w1[33] = side_coefficients
    w1[34] = side_coefficients
    b1[33], b1[34] = side_bias, side_bias - 1.0

    w2[0, 0] = 1.0
    for i in range(7):
        for j in range(9):
            row = 1 + i * 9 + j
            # Exact triangular nodal hat on the warped rectangular grid.
            w2[row, diagonal_rows[0]] += 1.0
            w2[row, 32] -= 1.0
            w2[row, a_rows[i]] -= 1.0
            w2[row, b_rows[j]] -= 1.0
            w2[row, diagonal_rows[i + j]] -= 1.0
            b2[row] = 1.0 - i - j
    w2[64, 33] = 1.0
    w2[64, 34] = -1.0

    w3[0, 0] = 1.0
    feature = state['feature_linear.weight']
    positive_colors = np.clip(node_colors[0], 0.015, 0.985)
    negative_colors = np.clip(node_colors[1], 0.015, 0.985)
    positive_logits = np.log(positive_colors / (1.0 - positive_colors))
    negative_logits = np.log(negative_colors / (1.0 - negative_colors))
    for node in range(63):
        direct, remainder = 1 + 2 * node, 2 + 2 * node
        w3[direct, 1 + node] = 1.0
        w3[remainder, 1 + node] = 1.0
        w3[remainder, 64] = -1.0
        feature[:3, direct] = positive_logits[node]
        feature[:3, remainder] = negative_logits[node] - positive_logits[node]
    state['alpha_linear.weight'][0, 0] = 1.0
    view = state['views_linears.0.weight']
    rgb = state['rgb_linear.weight']
    for channel in range(3):
        view[channel, channel] = 1.0
        view[channel + 3, channel] = -1.0
        rgb[channel, channel] = 1.0
        rgb[channel, channel + 3] = -1.0
    return state


def build(images, cameras, intrinsics):
    images = np.asarray(images, dtype=np.uint8)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    state = _empty_state()
    masks = []
    distances = []
    samples = []
    for image in images:
        mask = np.min(image, axis=2) < 248
        mask = ndimage.binary_closing(mask, structure=np.ones((3, 3), dtype=bool))
        masks.append(mask)
        distances.append((ndimage.distance_transform_edt(mask)
                          - ndimage.distance_transform_edt(~mask)).astype(np.float32))
        if mask.any():
            samples.append(image[mask][::16])
    if not samples:
        return state
    fallback = np.median(np.concatenate(samples, axis=0), axis=0) / 255.0
    lower, upper = _frustum_bounds(masks, cameras, intrinsics)
    if not np.all(np.isfinite(lower + upper)) or np.any(upper <= lower):
        return state

    coarse_step = float(np.max(upper - lower) / 128.0)
    coarse_points, coarse_coordinates, coarse_shape = _grid(lower, upper, coarse_step)
    coarse_keep = _carve(coarse_points, coarse_step, cameras, intrinsics, distances, 0.95)
    if not coarse_keep.any():
        return state
    retained = coarse_points[coarse_keep]
    fine_lower = np.maximum(lower, retained.min(axis=0) - 2.0 * coarse_step)
    fine_upper = np.minimum(upper, retained.max(axis=0) + 2.0 * coarse_step)
    del coarse_points, coarse_keep, retained
    step = float(np.max(fine_upper - fine_lower) / 320.0)
    points, coordinates, shape = _grid(fine_lower, fine_upper, step)
    keep = _carve(points, step, cameras, intrinsics, distances, 0.10)
    if not keep.any():
        return state
    volume = keep.reshape(shape)
    occupied_indices = np.nonzero(volume)
    slices = tuple(slice(int(index.min()), int(index.max()) + 1)
                   for index in occupied_indices)
    volume = volume[slices].copy()
    coordinates = [coordinates[j][slices[j]] for j in range(3)]
    del points, keep, occupied_indices
    if any(len(coordinate) < 2 for coordinate in coordinates):
        return state
    lower = np.array([coordinate[0] - 0.5 * step for coordinate in coordinates])
    upper = np.array([coordinate[-1] + 0.5 * step for coordinate in coordinates])
    sorted_axes = np.argsort(upper - lower, kind='stable')
    axes = tuple(int(axis) for axis in sorted_axes)
    thin, transverse, longitudinal = axes

    footprint, color_maps, center_profile, thickness = _surface_colors(
        volume, coordinates, axes, step, images, cameras, intrinsics, distances, fallback)
    y_knots, z_knots = _texture_knots(
        footprint, color_maps, coordinates[transverse], coordinates[longitudinal], step)
    yy, zz = np.meshgrid(y_knots, z_knots, indexing='ij')
    texture_u = (zz.ravel() - coordinates[longitudinal][0]) / step
    texture_v = (yy.ravel() - coordinates[transverse][0]) / step
    node_colors = [_bilinear(color_map, texture_u, texture_v) for color_map in color_maps]
    profile_values = np.interp(z_knots, coordinates[longitudinal], center_profile)
    primitives = _primitives(volume, coordinates, axes, step)
    if not primitives:
        return state
    return _compile(state, primitives, lower, upper, axes, step,
                    y_knots, z_knots, node_colors, profile_values, thickness)
