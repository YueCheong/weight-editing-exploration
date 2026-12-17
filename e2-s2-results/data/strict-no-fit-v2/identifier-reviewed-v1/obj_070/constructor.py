import numpy as np
from scipy import ndimage


def _empty_state():
    state = {}
    for i, n in enumerate((63, 128, 128, 128)):
        state['pts_linears.%d.weight' % i] = np.zeros((128, n), np.float32)
        state['pts_linears.%d.bias' % i] = np.zeros(128, np.float32)
    for name, shape in (
        ('alpha_linear', (1, 128)),
        ('feature_linear', (128, 128)),
        ('views_linears.0', (64, 155)),
        ('rgb_linear', (3, 64)),
    ):
        state[name + '.weight'] = np.zeros(shape, np.float32)
        state[name + '.bias'] = np.zeros(shape[0], np.float32)
    return state


def _largest_component(mask):
    labels, count = ndimage.label(mask)
    if count == 0:
        return mask.copy()
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return labels == int(np.argmax(sizes))


def _project(points, camera, intrinsic):
    # For row vectors, this is the supplied rigid rotation transpose operation.
    local = (points - camera[:3, 3]) @ camera[:3, :3]
    depth = -local[:, 2]
    denominator = np.maximum(depth, 1.e-12)
    u = intrinsic[0, 0] * local[:, 0] / denominator + intrinsic[0, 2]
    v = intrinsic[1, 2] - intrinsic[1, 1] * local[:, 1] / denominator
    return u, v, depth


def _grid_points(axes, flat_indices):
    ny, nz = len(axes[1]), len(axes[2])
    ix = flat_indices // (ny * nz)
    iy = (flat_indices // nz) % ny
    iz = flat_indices % nz
    points = np.column_stack((axes[0][ix], axes[1][iy], axes[2][iz]))
    return points, iz


def _carve(lo, hi, resolution, fields, cameras, intrinsics):
    span = hi - lo
    spacing = float(np.max(span)) / (resolution - 1)
    counts = np.ceil(span / spacing).astype(np.int64) + 1
    counts = np.clip(counts, 24, resolution)
    axes = [np.linspace(lo[k], hi[k], int(counts[k])) for k in range(3)]
    shape = tuple(int(n) for n in counts)
    indices = np.arange(int(np.prod(counts)), dtype=np.int64)
    points, unused = _grid_points(axes, indices)
    active = indices
    for field, camera, intrinsic in zip(fields, cameras, intrinsics):
        if active.size == 0:
            break
        u, v, depth = _project(points[active], camera, intrinsic)
        distance = ndimage.map_coordinates(
            field, [v, u], order=1, mode='constant',
            cval=-1000.0, prefilter=False
        )
        keep = (depth >= 2.0) & (depth <= 6.0) & (distance >= -0.25)
        active = active[keep]
    occupancy = np.zeros(int(np.prod(counts)), dtype=bool)
    occupancy[active] = True
    occupancy = _largest_component(occupancy.reshape(shape))
    return axes, occupancy


def _hull2(points):
    points = np.unique(np.asarray(points, np.float64), axis=0)
    if len(points) < 3:
        return points
    points = points[np.lexsort((points[:, 1], points[:, 0]))]
    def cross(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    lower = []
    for p in points:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0.0:
            lower.pop()
        lower.append(p)
    upper = []
    for p in points[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0.0:
            upper.pop()
        upper.append(p)
    return np.asarray(lower[:-1] + upper[:-1])


def _cross_section_axes(axes, occupancy, occupied_z):
    first, last = int(occupied_z[0]), int(occupied_z[-1])
    margin = (last - first) // 6
    footprint = np.any(occupancy[:, :, first + margin:last - margin + 1], axis=2)
    ix, iy = np.nonzero(footprint)
    hull = _hull2(np.column_stack((axes[0][ix], axes[1][iy])))
    theta = 0.0
    if len(hull) >= 3:
        edges = np.roll(hull, -1, axis=0) - hull
        lengths = np.sqrt(np.sum(edges * edges, axis=1))
        angles = np.arctan2(-edges[:, 0], edges[:, 1])
        a = float(np.sum(lengths * np.cos(4.0 * angles)))
        b = float(np.sum(lengths * np.sin(4.0 * angles)))
        if a * a + b * b > 1.e-16:
            theta = 0.25 * np.arctan2(b, a)
    axis0 = np.array([np.cos(theta), np.sin(theta), 0.0])
    axis1 = np.array([-np.sin(theta), np.cos(theta), 0.0])
    return theta, axis0, axis1


def _surface_colors(points, normals, steps, images, fields, cameras, intrinsics, fallback):
    total = np.zeros((len(points), 3), np.float64)
    weight = np.zeros(len(points), np.float64)
    height, width = images.shape[1:3]
    tolerance = 2.5 * float(np.sqrt(np.sum(steps * steps)))
    for image, field, camera, intrinsic in zip(images, fields, cameras, intrinsics):
        u, v, depth = _project(points, camera, intrinsic)
        valid = (depth > 0.0) & (u >= 0.0) & (u <= width - 1) & (v >= 0.0) & (v <= height - 1)
        ids = np.flatnonzero(valid)
        if ids.size == 0:
            continue
        iu = np.rint(u[ids]).astype(np.int64)
        iv = np.rint(v[ids]).astype(np.int64)
        # A geometric visibility buffer, never an evaluation of the network.
        zbuffer = np.full(height * width, np.inf, np.float64)
        np.minimum.at(zbuffer, iv * width + iu, depth[ids])
        zbuffer = ndimage.minimum_filter(
            zbuffer.reshape(height, width), size=3, mode='constant', cval=np.inf
        )
        toward_camera = camera[:3, 3] - points[ids]
        toward_camera /= np.maximum(
            np.sqrt(np.sum(toward_camera * toward_camera, axis=1))[:, None], 1.e-12
        )
        facing = np.sum(normals[ids] * toward_camera, axis=1)
        distance = ndimage.map_coordinates(
            field, [v[ids], u[ids]], order=1, mode='constant',
            cval=-1000.0, prefilter=False
        )
        visible = (facing > 0.2) & (distance > 1.1)
        visible &= depth[ids] <= zbuffer[iv, iu] + tolerance
        selected = ids[visible]
        if selected.size == 0:
            continue
        sample_weight = facing[visible] ** 4 * np.clip(distance[visible] / 3.0, 0.0, 1.0)
        floating_image = image.astype(np.float32) / 255.0
        samples = np.column_stack([
            ndimage.map_coordinates(
                floating_image[:, :, channel], [v[selected], u[selected]],
                order=1, mode='nearest', prefilter=False
            ) for channel in range(3)
        ])
        total[selected] += samples * sample_weight[:, None]
        weight[selected] += sample_weight
    colors = np.tile(fallback, (len(points), 1))
    good = weight > 1.e-10
    colors[good] = total[good] / weight[good, None]
    return np.clip(colors, 0.025, 0.975), np.minimum(weight, 1.0)


def _logit(rgb):
    rgb = np.clip(rgb, 0.025, 0.975)
    return np.log(rgb / (1.0 - rgb))


def _observed_profile(coordinates, colors, weights, knots, fallback):
    result = np.tile(fallback, (len(knots), 1))
    available = np.zeros(len(knots), dtype=bool)
    bandwidth = max(1.e-9, 1.15 * float(np.median(np.diff(knots))))
    for k, knot in enumerate(knots):
        local_weight = weights * np.maximum(0.0, 1.0 - np.abs(coordinates - knot) / bandwidth)
        denominator = float(np.sum(local_weight))
        if denominator > 1.e-10:
            result[k] = np.sum(colors * local_weight[:, None], axis=0) / denominator
            available[k] = True
    if np.any(available):
        for channel in range(3):
            result[:, channel] = np.interp(knots, knots[available], result[available, channel])
    return _logit(result)


def _coordinate_coeff(vector):
    result = np.zeros(128, np.float64)
    result[0:6:2] = vector
    result[1:6:2] = -vector
    return result


def _interpolation_coeff(knots, values, indices):
    # Exact fixed linear interpolation, constant outside the knot interval.
    slopes = np.diff(values) / np.diff(knots)
    changes = np.concatenate((slopes[:1], np.diff(slopes), -slopes[-1:]))
    result = np.zeros(128, np.float64)
    result[np.asarray(indices, dtype=np.int64)] = changes
    return result, float(values[0])


def build(images, cameras, intrinsics):
    images = np.asarray(images)
    cameras = np.asarray(cameras, np.float64)
    intrinsics = np.asarray(intrinsics, np.float64)
    state = _empty_state()
    masks, fields = [], []
    color_sum = np.zeros(3, np.float64)
    color_count = 0
    lo = np.full(3, -np.inf)
    hi = np.full(3, np.inf)
    for image, camera, intrinsic in zip(images, cameras, intrinsics):
        mask = _largest_component(np.min(image, axis=2) < 247)
        mask = ndimage.binary_fill_holes(mask)
        if not np.any(mask):
            return state
        masks.append(mask)
        fields.append((ndimage.distance_transform_edt(mask) - ndimage.distance_transform_edt(~mask)).astype(np.float32))
        interior = ndimage.binary_erosion(mask, iterations=2)
        if not np.any(interior):
            interior = mask
        color_sum += np.sum(image[interior], axis=0, dtype=np.float64) / 255.0
        color_count += int(np.count_nonzero(interior))
        vv, uu = np.nonzero(mask)
        us = (float(uu.min()) - 1.0, float(uu.max()) + 1.0)
        vs = (float(vv.min()) - 1.0, float(vv.max()) + 1.0)
        directions = np.array([
            [(u - intrinsic[0, 2]) / intrinsic[0, 0],
             -(v - intrinsic[1, 2]) / intrinsic[1, 1], -1.0]
            for u in us for v in vs
        ]) @ camera[:3, :3].T
        endpoints = np.concatenate((
            camera[:3, 3] + 2.0 * directions,
            camera[:3, 3] + 6.0 * directions
        ), axis=0)
        lo = np.maximum(lo, endpoints.min(axis=0))
        hi = np.minimum(hi, endpoints.max(axis=0))
    if color_count == 0 or not np.all(np.isfinite(lo + hi)) or np.any(hi <= lo):
        return state
    fallback = np.clip(color_sum / color_count, 0.025, 0.975)

    # Two prescribed geometric sampling resolutions; no candidate selection.
    axes, occupancy = _carve(lo, hi, 180, fields, cameras, intrinsics)
    if not np.any(occupancy):
        return state
    for dimension in range(3):
        other = tuple(k for k in range(3) if k != dimension)
        used = np.flatnonzero(np.any(occupancy, axis=other))
        step = axes[dimension][1] - axes[dimension][0]
        lo[dimension] = axes[dimension][used[0]] - 2.0 * step
        hi[dimension] = axes[dimension][used[-1]] + 2.0 * step
    axes, occupancy = _carve(lo, hi, 420, fields, cameras, intrinsics)
    if not np.any(occupancy):
        return state
    steps = np.array([axis[1] - axis[0] for axis in axes])
    occupied_indices = np.flatnonzero(occupancy)
    points, point_z_indices = _grid_points(axes, occupied_indices)
    occupied_z = np.flatnonzero(np.any(occupancy, axis=(0, 1)))
    zlo = float(axes[2][occupied_z[0]] - 0.5 * steps[2])
    zhi = float(axes[2][occupied_z[-1]] + 0.5 * steps[2])
    theta, axis0, axis1 = _cross_section_axes(axes, occupancy, occupied_z)
    angles = theta + np.arange(24) * (2.0 * np.pi / 24.0)
    directions = np.column_stack((np.cos(angles), np.sin(angles), np.zeros(24)))
    geometry_knots = 0.5 * (zlo + zhi) + 0.5 * (zhi - zlo) * np.sin(np.linspace(-0.5 * np.pi, 0.5 * np.pi, 40))
    supports = np.empty((24, len(geometry_knots)), np.float64)
    for j, direction in enumerate(directions):
        row_support = np.full(len(axes[2]), -np.inf)
        np.maximum.at(row_support, point_z_indices, points @ direction)
        available = np.isfinite(row_support)
        row_support = np.interp(axes[2], axes[2][available], row_support[available])
        row_support += 0.45 * float(np.sum(np.abs(direction) * steps))
        supports[j] = np.interp(geometry_knots, axes[2], row_support)
    tangent_axes = (axis0, axis1)
    tangent_knots = []
    for axis in tangent_axes:
        values = points @ axis
        tangent_knots.append(np.linspace(float(values.min()), float(values.max()), 9))
    color_z_knots = np.linspace(zlo, zhi, 18)

    boundary = occupancy & ~ndimage.binary_erosion(occupancy)
    surface_indices = np.flatnonzero(boundary)
    surface_points, unused = _grid_points(axes, surface_indices)
    smoothed = ndimage.gaussian_filter(occupancy.astype(np.float32), 1.0)
    gradients = np.gradient(smoothed, *steps)
    normals = np.column_stack([-g.ravel()[surface_indices] for g in gradients]).astype(np.float64)
    normals /= np.maximum(np.sqrt(np.sum(normals * normals, axis=1))[:, None], 1.e-12)
    del gradients, smoothed, points
    surface_colors, confidence = _surface_colors(
        surface_points, normals, steps, images, fields, cameras, intrinsics, fallback
    )
    side_ids = (0, 6, 12, 18)
    distances = np.empty((len(surface_points), 6), np.float64)
    for i, j in enumerate(side_ids):
        distances[:, i] = surface_points @ directions[j] - np.interp(surface_points[:, 2], geometry_knots, supports[j])
    distances[:, 4] = surface_points[:, 2] - zhi
    distances[:, 5] = zlo - surface_points[:, 2]
    face_assignment = np.argmax(distances, axis=1)
    face_colors = np.tile(fallback, (6, 1))
    for face in range(6):
        chosen = face_assignment == face
        w = confidence[chosen]
        if float(w.sum()) > 1.e-10:
            face_colors[face] = np.sum(surface_colors[chosen] * w[:, None], axis=0) / w.sum()
    face_logits = _logit(face_colors)
    global_logit = _logit(np.mean(face_colors[:4], axis=0))

    W0 = state['pts_linears.0.weight']
    b0 = state['pts_linears.0.bias']
    W1 = state['pts_linears.1.weight']
    b1 = state['pts_linears.1.bias']
    W2 = state['pts_linears.2.weight']
    b2 = state['pts_linears.2.bias']
    W3 = state['pts_linears.3.weight']
    b3 = state['pts_linears.3.bias']
    # Raw XYZ is encoded as XYZ/10. The factor 10 restores world units.
    for dimension in range(3):
        W0[2 * dimension, dimension] = 10.0
        W0[2 * dimension + 1, dimension] = -10.0
    next_neuron = 6
    def add_hinges(vector, knots):
        nonlocal next_neuron
        result = np.arange(next_neuron, next_neuron + len(knots), dtype=np.int64)
        W0[result, :3] = 10.0 * np.asarray(vector)
        b0[result] = -np.asarray(knots)
        next_neuron += len(knots)
        return result
    z_axis = np.array([0.0, 0.0, 1.0])
    geometry_indices = add_hinges(z_axis, geometry_knots)
    color_z_indices = add_hinges(z_axis, color_z_knots)
    tangent_indices = [add_hinges(tangent_axes[k], tangent_knots[k]) for k in range(2)]

    plane_coefficients, plane_biases = [], []
    for j in range(24):
        coefficient, constant = _interpolation_coeff(geometry_knots, supports[j], geometry_indices)
        plane_coefficients.append(_coordinate_coeff(directions[j]) - coefficient)
        plane_biases.append(-constant)
    plane_coefficients.extend((_coordinate_coeff(z_axis), _coordinate_coeff(-z_axis)))
    plane_biases.extend((-zhi, zlo))
    for j in range(26):
        W1[j] = plane_coefficients[j]
        b1[j] = plane_biases[j]

    face_plane_ids = (0, 6, 12, 18, 24, 25)
    transverse_width = min(float(k[-1] - k[0]) for k in tangent_knots)
    blend_width = max(2.0 * float(np.max(steps)), 0.025 * transverse_width, 1.e-5)
    pair_rows = [[] for unused in range(6)]
    row = 26
    for face in range(6):
        a = face_plane_ids[face]
        for other in range(6):
            if other == face:
                continue
            c = face_plane_ids[other]
            W1[row] = (plane_coefficients[c] - plane_coefficients[a]) / blend_width
            b1[row] = (plane_biases[c] - plane_biases[a]) / blend_width + 0.5
            pair_rows[face].append(row)
            row += 1

    residuals = []
    for face in range(4):
        chosen = face_assignment == face
        p = surface_points[chosen]
        rgb = surface_colors[chosen]
        w = confidence[chosen]
        tangent = 1 if face in (0, 2) else 0
        vertical = _observed_profile(p[:, 2], rgb, w, color_z_knots, face_colors[face])
        horizontal = _observed_profile(p @ tangent_axes[tangent], rgb, w, tangent_knots[tangent], face_colors[face])
        specifications = (
            (vertical, color_z_knots, color_z_indices),
            (horizontal, tangent_knots[tangent], tangent_indices[tangent]),
        )
        for profile, knots, indices in specifications:
            deviations = np.clip(profile - face_logits[face], -0.65, 0.65)
            for channel in range(3):
                values = deviations[:, channel]
                bound = max(1.e-4, float(np.max(np.abs(values))))
                coefficient, constant = _interpolation_coeff(knots, values, indices)
                W1[row] = coefficient
                b1[row] = constant + bound
                residuals.append((face, channel, bound, row))
                row += 1

    sigma = 240.0
    edge_width = max(0.75 * float(np.max(steps)), 1.e-5)
    W2[0, :26] = -sigma / edge_width
    b2[0] = sigma
    for face in range(6):
        W2[1 + face, pair_rows[face]] = -1.0
        b2[1 + face] = 1.0
    for k, item in enumerate(residuals):
        W2[7 + k, item[3]] = 1.0

    W3[0, 0] = 1.0
    for face in range(6):
        W3[1 + face, 1 + face] = 1.0
    feature_weight = state['feature_linear.weight']
    feature_bias = state['feature_linear.bias']
    feature_bias[:3] = global_logit
    for face in range(6):
        feature_weight[:3, 1 + face] = face_logits[face] - global_logit

    # A fixed piecewise-linear multiplication circuit for small color variations.
    # It is exact at gate values 0, 1/2, and 1, and uses no learned coefficients.
    for k, (face, channel, bound, unused) in enumerate(residuals):
        source = 7 + k
        gate = 1 + face
        start = 7 + 5 * k
        specifications = ((bound, -bound), (-bound, -bound), (-bound, 0.0), (bound, -2.0 * bound))
        for j, (gate_coefficient, bias) in enumerate(specifications):
            W3[start + j, source] = 1.0
            W3[start + j, gate] = gate_coefficient
            b3[start + j] = bias
        W3[start + 4, source] = 1.0
        feature_weight[channel, start:start + 5] += np.array([0.5, -0.5, -0.5, 0.5, 0.5], np.float32)
        feature_weight[channel, gate] -= bound

    state['alpha_linear.weight'][0, 0] = 1.0
    view_weight = state['views_linears.0.weight']
    rgb_weight = state['rgb_linear.weight']
    for channel in range(3):
        view_weight[2 * channel, channel] = 1.0
        view_weight[2 * channel + 1, channel] = -1.0
        rgb_weight[channel, 2 * channel] = 1.0
        rgb_weight[channel, 2 * channel + 1] = -1.0
    return state
