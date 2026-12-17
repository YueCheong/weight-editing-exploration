import numpy as np
from scipy.ndimage import label, binary_fill_holes, distance_transform_edt, map_coordinates, median_filter, gaussian_filter1d


def _parameters():
    p = {}
    for j in range(4):
        p['pts_linears.%d.weight' % j] = np.zeros((128, 63 if j == 0 else 128), np.float32)
        p['pts_linears.%d.bias' % j] = np.zeros(128, np.float32)
    for name, shape in [('alpha_linear', (1, 128)),
                        ('feature_linear', (128, 128)),
                        ('views_linears.0', (64, 155)),
                        ('rgb_linear', (3, 64))]:
        p[name + '.weight'] = np.zeros(shape, np.float32)
        p[name + '.bias'] = np.zeros(shape[0], np.float32)
    return p


def _hinge_coefficients(values, knots):
    # Explicit coefficients of the endpoint-clamped linear interpolant.
    slopes = np.diff(values) / np.diff(knots)
    coefficients = np.empty(len(values), np.float64)
    coefficients[0] = slopes[0]
    coefficients[1:-1] = np.diff(slopes)
    coefficients[-1] = -slopes[-1]
    return coefficients


def _grid(values, axes):
    nx, ny, nz = [len(v) for v in values]
    indices = np.arange(nx * ny * nz, dtype=np.int64)
    points = np.empty((len(indices), 3), np.float64)
    points[:, axes[0]] = values[0][indices // (ny * nz)]
    points[:, axes[1]] = values[1][(indices // nz) % ny]
    points[:, axes[2]] = values[2][indices % nz]
    return points, indices


def _carve(points, indices, cameras, intrinsics, distances, order, margin, radius):
    for i in order:
        if len(points) == 0:
            break
        # Row-vector form of R.T @ (point - translation).
        camera_points = (points - cameras[i, :3, 3]) @ cameras[i, :3, :3]
        depth = -camera_points[:, 2]
        denominator = np.maximum(depth, 1.0e-8)
        k = intrinsics[i]
        u = k[0, 0] * camera_points[:, 0] / denominator + k[0, 2]
        v = k[1, 2] - k[1, 1] * camera_points[:, 1] / denominator
        sd = map_coordinates(distances[i], [v, u], order=1,
                             mode='constant', cval=-10000.0, prefilter=False)
        allowance = margin + radius * max(k[0, 0], k[1, 1]) / denominator
        keep = (depth > 0.0) & (sd >= -allowance)
        points = points[keep]
        indices = indices[keep]
    return points, indices


def _sample_face(images, cameras, intrinsics, distances, view_order,
                 axes, yedges, zknots, hy, hz, hcenter, half_thickness,
                 pixel_size, columns, side, fallback):
    a, b, c = axes
    boundaries = np.linspace(yedges[0], yedges[-1], columns + 1)
    centers = 0.5 * (boundaries[:-1] + boundaries[1:])
    yy, zz = np.meshgrid(centers, zknots, indexing='ij')
    dy = boundaries[1] - boundaries[0]
    dz = zknots[1] - zknots[0]
    ypad = min(0.7 * pixel_size, 0.1 * (yedges[-1] - yedges[0]))
    zpad = min(0.7 * pixel_size, 0.1 * (zknots[-1] - zknots[0]))
    batches = []
    stencil_weights = []
    offsets = [-0.32, 0.0, 0.32]
    weights = [1.0, 2.0, 1.0]
    for j, oy in enumerate(offsets):
        for k, oz in enumerate(offsets):
            y = np.clip(yy + oy * dy, yedges[0] + ypad, yedges[-1] - ypad).ravel()
            z = np.clip(zz + oz * dz, zknots[0] + zpad, zknots[-1] - zpad).ravel()
            x = np.interp(y, yedges, hy) + np.interp(z, zknots, hz) - hcenter
            points = np.empty((len(y), 3), np.float64)
            points[:, a] = x + side * half_thickness
            points[:, b] = y
            points[:, c] = z
            batches.append(points)
            stencil_weights.append(weights[j] * weights[k])
    points = np.concatenate(batches, axis=0)
    accumulated = np.zeros((len(points), 3), np.float64)
    mass = np.zeros(len(points), np.float64)
    for i in view_order:
        toward_camera = cameras[i, :3, 3] - points
        length = np.sqrt(np.sum(toward_camera * toward_camera, axis=1))
        incidence = side * toward_camera[:, a] / np.maximum(length, 1.0e-8)
        if not np.any(incidence > 0.22):
            continue
        pc = (points - cameras[i, :3, 3]) @ cameras[i, :3, :3]
        depth = -pc[:, 2]
        denominator = np.maximum(depth, 1.0e-8)
        k = intrinsics[i]
        u = k[0, 0] * pc[:, 0] / denominator + k[0, 2]
        v = k[1, 2] - k[1, 1] * pc[:, 1] / denominator
        sd = map_coordinates(distances[i], [v, u], order=1,
                             mode='constant', cval=-10000.0, prefilter=False)
        visible = (incidence > 0.22) & (depth > 0.0) & (sd > 1.0)
        if not np.any(visible):
            continue
        w = np.maximum(incidence, 0.0) ** 6 * visible
        im = images[i].astype(np.float32) / 255.0
        for channel in range(3):
            samples = map_coordinates(im[:, :, channel], [v, u], order=1,
                                      mode='nearest', prefilter=False)
            accumulated[:, channel] += w * samples
        mass += w
    sampled = np.broadcast_to(fallback, (len(points), 3)).copy()
    available = mass > 1.0e-12
    sampled[available] = accumulated[available] / mass[available, None]
    sampled = sampled.reshape(9, columns, len(zknots), 3)
    stencil_weights = np.asarray(stencil_weights, np.float64)
    sampled = np.sum(sampled * stencil_weights[:, None, None, None], axis=0)
    sampled /= np.sum(stencil_weights)
    return np.clip(sampled, 0.02, 0.98)


def build(images, cameras, intrinsics):
    images = np.asarray(images, dtype=np.uint8)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    parameters = _parameters()
    count, height, width, channels = images.shape
    if channels != 3 or count == 0:
        return parameters

    distances = []
    areas = np.zeros(count, np.int64)
    image_means = np.zeros((count, 3), np.float64)
    lower = np.full(3, -np.inf)
    upper = np.full(3, np.inf)

    for i in range(count):
        image = images[i].astype(np.float32)
        corners = np.concatenate([
            image[:6, :6].reshape(-1, 3),
            image[:6, -6:].reshape(-1, 3),
            image[-6:, :6].reshape(-1, 3),
            image[-6:, -6:].reshape(-1, 3)], axis=0)
        background = np.median(corners, axis=0)
        mask = np.max(np.abs(image - background), axis=2) > 6.0
        components, number = label(mask)
        if number:
            sizes = np.bincount(components.ravel())
            sizes[0] = 0
            mask = components == int(np.argmax(sizes))
            mask = binary_fill_holes(mask)
        if not np.any(mask):
            distances.append(np.full((height, width), -10000.0, np.float32))
            continue
        sd = distance_transform_edt(mask) - distance_transform_edt(~mask)
        distances.append(sd.astype(np.float32))
        areas[i] = np.count_nonzero(mask)
        interior = sd > 3.0
        if not np.any(interior):
            interior = mask
        image_means[i] = np.mean(image[interior], axis=0) / 255.0
        rows, columns = np.nonzero(mask)
        us = [float(columns.min()) - 1.0, float(columns.max()) + 1.0]
        vs = [float(rows.min()) - 1.0, float(rows.max()) + 1.0]
        k = intrinsics[i]
        rays = np.asarray([[(u - k[0, 2]) / k[0, 0],
                            -(v - k[1, 2]) / k[1, 1], -1.0]
                           for u in us for v in vs], np.float64)
        rays = rays @ cameras[i, :3, :3].T
        vertices = np.concatenate([cameras[i, :3, 3] + 2.0 * rays,
                                   cameras[i, :3, 3] + 6.0 * rays], axis=0)
        lower = np.maximum(lower, vertices.min(axis=0))
        upper = np.minimum(upper, vertices.max(axis=0))

    have_images = np.flatnonzero(areas > 0)
    if len(have_images) == 0 or not np.all(np.isfinite(lower + upper)):
        return parameters
    if np.any(upper <= lower):
        return parameters
    # Ordering changes only the efficiency of geometric intersection.
    order = have_images[np.argsort(areas[have_images], kind='stable')]
    normal_axis = int(np.argmin(upper - lower))
    other_axes = [j for j in range(3) if j != normal_axis]
    axes = (normal_axis, other_axes[0], other_axes[1])
    a, b, c = axes

    coarse_sizes = (49, 81, 81)
    coarse_values = [np.linspace(lower[axis], upper[axis], n)
                     for axis, n in zip(axes, coarse_sizes)]
    coarse_steps = np.asarray([v[1] - v[0] for v in coarse_values])
    points, indices = _grid(coarse_values, axes)
    radius = 0.65 * np.sqrt(np.sum(coarse_steps * coarse_steps))
    coarse_points, coarse_indices = _carve(
        points, indices, cameras, intrinsics, distances, order, 0.8, radius)
    if len(coarse_points) == 0:
        return parameters
    refined_lower = lower.copy()
    refined_upper = upper.copy()
    for j, axis in enumerate(axes):
        refined_lower[axis] = max(lower[axis], coarse_points[:, axis].min() - 1.5 * coarse_steps[j])
        refined_upper[axis] = min(upper[axis], coarse_points[:, axis].max() + 1.5 * coarse_steps[j])
    fine_sizes = (97, 161, 161)
    values = [np.linspace(refined_lower[axis], refined_upper[axis], n)
              for axis, n in zip(axes, fine_sizes)]
    points, indices = _grid(values, axes)
    points, indices = _carve(points, indices, cameras, intrinsics,
                            distances, order, 0.65, 0.0)
    if len(points) == 0:
        points, indices, values = coarse_points, coarse_indices, coarse_values
    xs, ys, zs = values
    nx, ny, nz = len(xs), len(ys), len(zs)
    dx, dy, dz = xs[1] - xs[0], ys[1] - ys[0], zs[1] - zs[0]
    cells = indices % (ny * nz)
    surface_lower = np.full(ny * nz, np.inf)
    surface_upper = np.full(ny * nz, -np.inf)
    np.minimum.at(surface_lower, cells, points[:, a])
    np.maximum.at(surface_upper, cells, points[:, a])
    surface_lower = surface_lower.reshape(ny, nz)
    surface_upper = surface_upper.reshape(ny, nz)
    valid = np.isfinite(surface_lower)
    mid = np.zeros((ny, nz), np.float64)
    mid[valid] = 0.5 * (surface_lower[valid] + surface_upper[valid])
    nearest = distance_transform_edt(~valid, return_distances=False, return_indices=True)
    mid = mid[tuple(nearest)]

    occupied_y = ys[np.any(valid, axis=1)]
    occupied_z = zs[np.any(valid, axis=0)]
    if len(occupied_y) < 2 or len(occupied_z) < 2:
        return parameters
    ymin, ymax = occupied_y[0], occupied_y[-1]
    zmin, zmax = occupied_z[0], occupied_z[-1]
    zcentral = (zs >= zmin + 0.12 * (zmax - zmin)) & (zs <= zmax - 0.12 * (zmax - zmin))
    ycentral = (ys >= ymin + 0.12 * (ymax - ymin)) & (ys <= ymax - 0.12 * (ymax - ymin))
    row_lower = np.min(np.where(valid, ys[:, None], np.inf), axis=0)
    row_upper = np.max(np.where(valid, ys[:, None], -np.inf), axis=0)
    col_lower = np.min(np.where(valid, zs[None, :], np.inf), axis=1)
    col_upper = np.max(np.where(valid, zs[None, :], -np.inf), axis=1)
    good_z = zcentral & np.isfinite(row_lower)
    good_y = ycentral & np.isfinite(col_lower)
    ylo = np.mean(row_lower[good_z]) - 0.5 * dy
    yhi = np.mean(row_upper[good_z]) + 0.5 * dy
    zlo = np.mean(col_lower[good_y]) - 0.5 * dz
    zhi = np.mean(col_upper[good_y]) + 0.5 * dz

    center = np.zeros(3, np.float64)
    center[a] = np.median(mid[valid])
    center[b] = 0.5 * (ylo + yhi)
    center[c] = 0.5 * (zlo + zhi)
    displacement = cameras[:, :3, 3] - center
    camera_distance = np.sqrt(np.sum(displacement * displacement, axis=1))
    focal = 0.5 * (intrinsics[:, 0, 0] + intrinsics[:, 1, 1])
    pixel_size = float(np.median(camera_distance[have_images] / focal[have_images]))
    inner_y = (ys >= ylo + 0.2 * (yhi - ylo)) & (ys <= yhi - 0.2 * (yhi - ylo))
    inner_z = (zs >= zlo + 0.2 * (zhi - zlo)) & (zs <= zhi - 0.2 * (zhi - zlo))
    inner = valid & inner_y[:, None] & inner_z[None, :]
    if not np.any(inner):
        inner = valid
    thicknesses = surface_upper[inner] - surface_lower[inner]
    half_thickness = max(1.25 * dx, 0.5 * float(np.median(thicknesses)) - 0.25 * pixel_size)

    section_y = np.abs(ys - center[b]) <= 0.08 * (yhi - ylo)
    section_z = np.abs(zs - center[c]) <= 0.08 * (zhi - zlo)
    if not np.any(section_y):
        section_y[np.argmin(np.abs(ys - center[b]))] = True
    if not np.any(section_z):
        section_z[np.argmin(np.abs(zs - center[c]))] = True
    curve_y = np.median(mid[:, section_z], axis=1)
    curve_z = np.median(mid[section_y, :], axis=0)
    hcenter = float(np.median(mid[section_y][:, section_z]))
    curve_y = gaussian_filter1d(median_filter(curve_y, size=5, mode='nearest'), 1.0, mode='nearest')
    curve_z = gaussian_filter1d(median_filter(curve_z, size=5, mode='nearest'), 1.0, mode='nearest')
    yedges = np.linspace(ylo, yhi, 33)
    zknots = np.linspace(zlo, zhi, 48)
    hy = np.interp(yedges, ys, curve_y)
    hz = np.interp(zknots, zs, curve_z)

    incidence = displacement[:, a] / np.maximum(camera_distance, 1.0e-8)
    fallback = np.mean(image_means[have_images], axis=0)
    bases = []
    for side in (1.0, -1.0):
        w = np.maximum(side * incidence, 0.0) ** 6 * (areas > 0)
        bases.append(np.sum(image_means * w[:, None], axis=0) / np.sum(w)
                     if np.sum(w) > 1.0e-12 else fallback.copy())
    front = _sample_face(images, cameras, intrinsics, distances, have_images,
                         axes, yedges, zknots, hy, hz, hcenter,
                         half_thickness, pixel_size, 32, 1.0, bases[0])
    back = _sample_face(images, cameras, intrinsics, distances, have_images,
                        axes, yedges, zknots, hy, hz, hcenter,
                        half_thickness, pixel_size, 8, -1.0, bases[1])

    w0 = parameters['pts_linears.0.weight']
    b0 = parameters['pts_linears.0.bias']
    # The network receives XYZ/10: all raw-coordinate slopes include 10.
    for j in range(32):
        w0[2 * j, b] = -10.0
        b0[2 * j] = yedges[j]
        w0[2 * j + 1, b] = 10.0
        b0[2 * j + 1] = -yedges[j + 1]
    for j in range(48):
        w0[64 + j, c] = 10.0
        b0[64 + j] = -zknots[j]
    w0[112, a] = 10.0
    w0[113, a] = -10.0
    w0[114, b] = 10.0
    b0[114] = -yedges[0]
    w0[115, c] = -10.0
    b0[115] = zknots[0]
    iy, iz = np.nonzero(valid)
    hull_y, hull_z = ys[iy], zs[iz]
    angles = [j * np.pi / 8.0 for j in range(1, 16) if j % 4 != 0]
    for j, angle in enumerate(angles):
        nb, nc = np.cos(angle), np.sin(angle)
        support = np.max(nb * hull_y + nc * hull_z)
        support += 0.5 * (abs(nb) * dy + abs(nc) * dz)
        w0[116 + j, b] = 10.0 * nb
        w0[116 + j, c] = 10.0 * nc
        b0[116 + j] = -support

    w1 = parameters['pts_linears.1.weight']
    b1 = parameters['pts_linears.1.bias']
    gate_strength = 200000.0
    for table, start, columns, grouping in [(front, 0, 32, 1), (back, 96, 8, 4)]:
        logits = np.log(table / (1.0 - table))
        for j in range(columns):
            left_gate = 2 * (j * grouping)
            right_gate = 2 * ((j + 1) * grouping - 1) + 1
            for channel in range(3):
                row = start + 3 * j + channel
                w1[row, 64:112] = _hinge_coefficients(logits[j, :, channel], zknots)
                w1[row, left_gate] = -gate_strength
                w1[row, right_gate] = -gate_strength
                b1[row] = 4.0 + logits[j, 0, channel]

    height_weights = np.zeros(128, np.float64)
    cy = _hinge_coefficients(hy, yedges)
    height_weights[114] = cy[0]
    for j in range(1, 33):
        height_weights[2 * j - 1] += cy[j]
    height_weights[64:112] += _hinge_coefficients(hz, zknots)
    height_bias = hy[0] + hz[0] - hcenter
    normal_weights = np.zeros(128, np.float64)
    normal_weights[112] = 1.0
    normal_weights[113] = -1.0
    w1[120] = normal_weights - height_weights
    b1[120] = -height_bias - half_thickness
    w1[121] = height_weights - normal_weights
    b1[121] = height_bias - half_thickness
    boundary_channels = [0, 63, 111, 115] + list(range(116, 128))
    w1[122, boundary_channels] = 1.0

    w2 = parameters['pts_linears.2.weight']
    b2 = parameters['pts_linears.2.bias']
    normal_transition = max(0.5 * pixel_size, dx)
    edge_transition = max(0.3 * pixel_size, 0.15 * min(dy, dz))
    density = 12.0 / (2.0 * half_thickness + normal_transition)
    w2[0, 120] = -density / normal_transition
    w2[0, 121] = -density / normal_transition
    w2[0, 122] = -density / edge_transition
    b2[0] = density
    for channel in range(3):
        w2[1 + channel, 3 * np.arange(32) + channel] = 1.0
        w2[4 + channel, 96 + 3 * np.arange(8) + channel] = 1.0
    w3 = parameters['pts_linears.3.weight']
    for j in range(7):
        w3[j, j] = 1.0
    parameters['alpha_linear.weight'][0, 0] = 1.0

    edge_rgb = np.clip(0.5 * (bases[0] + bases[1]), 0.02, 0.98)
    edge_logits = np.log(edge_rgb / (1.0 - edge_rgb))
    wf = parameters['feature_linear.weight']
    bf = parameters['feature_linear.bias']
    for j in range(6):
        wf[j, j + 1] = 1.0
        bf[j] = -4.0 - edge_logits[j % 3]
    wv = parameters['views_linears.0.weight']
    wr = parameters['rgb_linear.weight']
    # Raw unit-direction channels begin immediately after 128 features.
    direction_channel = 128 + a
    direction_strength = 64.0
    for channel in range(3):
        wv[channel, channel] = 1.0
        wv[channel, direction_channel] = -direction_strength
        wv[3 + channel, 3 + channel] = 1.0
        wv[3 + channel, direction_channel] = direction_strength
        wr[channel, channel] = 1.0
        wr[channel, 3 + channel] = 1.0
        wr[channel, 6] = -1.0
        wr[channel, 7] = -1.0
    wv[6, direction_channel] = -direction_strength
    wv[7, direction_channel] = direction_strength
    parameters['rgb_linear.bias'][:] = edge_logits
    return parameters
