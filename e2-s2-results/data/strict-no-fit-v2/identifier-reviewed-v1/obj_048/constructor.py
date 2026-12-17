import numpy as np
import scipy.ndimage as ndi


def _hull2(points):
    p = np.unique(np.asarray(points, dtype=np.float64), axis=0)
    p = p[np.lexsort((p[:, 1], p[:, 0]))]
    if len(p) < 3:
        return p
    def cross(o, a, b):
        return ((a[0] - o[0]) * (b[1] - o[1])
                - (a[1] - o[1]) * (b[0] - o[0]))
    lower = []
    for x in p:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], x) <= 0:
            lower.pop()
        lower.append(x)
    upper = []
    for x in p[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], x) <= 0:
            upper.pop()
        upper.append(x)
    return np.asarray(lower[:-1] + upper[:-1], dtype=np.float64)


def _section(z, A, B, lower, upper):
    # Successive segment interpolation against geometric halfspaces.
    poly = np.array([[lower[0], lower[1]],
                     [upper[0], lower[1]],
                     [upper[0], upper[1]],
                     [lower[0], upper[1]]], dtype=np.float64)
    bounds = B - A[:, 2] * z
    for n, bound in zip(A[:, :2], bounds):
        d = poly @ n - bound - 1.0e-11
        inside = d <= 0.0
        if np.all(inside):
            continue
        if not np.any(inside):
            return np.empty((0, 2), dtype=np.float64)
        result = []
        previous = poly[-1]
        previous_d = d[-1]
        previous_in = inside[-1]
        for current, current_d, current_in in zip(poly, d, inside):
            if current_in != previous_in:
                fraction = previous_d / (previous_d - current_d)
                result.append(previous + fraction * (current - previous))
            if current_in:
                result.append(current)
            previous = current
            previous_d = current_d
            previous_in = current_in
        poly = np.asarray(result, dtype=np.float64)
    return poly


def _bilinear(a, u, v):
    h, w = a.shape[:2]
    u = float(np.clip(u, 0.0, w - 1.0))
    v = float(np.clip(v, 0.0, h - 1.0))
    x0, y0 = int(np.floor(u)), int(np.floor(v))
    x1, y1 = min(x0 + 1, w - 1), min(y0 + 1, h - 1)
    x, y = u - x0, v - y0
    return ((1.0 - x) * (1.0 - y) * a[y0, x0]
            + x * (1.0 - y) * a[y0, x1]
            + (1.0 - x) * y * a[y1, x0]
            + x * y * a[y1, x1])


def _surface_color(point, normal, camera_data, blurred, distances, fallback):
    total = np.zeros(3, dtype=np.float64)
    mass = 0.0
    for data, im, distance in zip(camera_data, blurred, distances):
        R, origin, fx, fy, cx, cy = data
        to_camera = origin - point
        length = np.sqrt(np.dot(to_camera, to_camera))
        cosine = float(np.dot(normal, to_camera) / max(length, 1.0e-12))
        if cosine <= 0.0:
            continue
        # Row-vector form of R-transpose applied to a world-space vector.
        local = (point - origin) @ R
        depth = -local[2]
        if depth <= 0.0:
            continue
        u = fx * local[0] / depth + cx
        v = cy - fy * local[1] / depth
        if not (0.0 <= u <= im.shape[1] - 1 and
                0.0 <= v <= im.shape[0] - 1):
            continue
        interior = float(_bilinear(distance, u, v))
        if interior <= 0.25:
            continue
        confidence = min(interior / 2.0, 1.0)
        weight = cosine ** 6 * confidence ** 2
        total += weight * _bilinear(im, u, v)
        mass += weight
    if mass <= 1.0e-14:
        return fallback.copy()
    return np.clip(total / mass, 0.015, 0.985)


def _empty_weights():
    result = {}
    for i, input_width in enumerate((63, 128, 128, 128)):
        result['pts_linears.%d.weight' % i] = np.zeros((128, input_width), np.float32)
        result['pts_linears.%d.bias' % i] = np.zeros(128, np.float32)
    result['alpha_linear.weight'] = np.zeros((1, 128), np.float32)
    result['alpha_linear.bias'] = np.zeros(1, np.float32)
    result['feature_linear.weight'] = np.zeros((128, 128), np.float32)
    result['feature_linear.bias'] = np.zeros(128, np.float32)
    result['views_linears.0.weight'] = np.zeros((64, 155), np.float32)
    result['views_linears.0.bias'] = np.zeros(64, np.float32)
    result['rgb_linear.weight'] = np.zeros((3, 64), np.float32)
    result['rgb_linear.bias'] = np.zeros(3, np.float32)
    return result


def build(images, cameras, intrinsics):
    images = np.asarray(images)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    count, height_px, width_px, channels = images.shape
    if channels != 3 or count != len(cameras) or count != len(intrinsics):
        raise ValueError('Inconsistent input dimensions')

    lower = np.full(3, -np.inf, dtype=np.float64)
    upper = np.full(3, np.inf, dtype=np.float64)
    plane_groups = []
    camera_data = []
    blurred = []
    distances = []
    color_sum = np.zeros(3, dtype=np.float64)
    color_count = 0

    for k in range(count):
        im = images[k]
        mask = np.min(im, axis=2) < 250
        labels, components = ndi.label(mask)
        if components == 0:
            raise ValueError('An input image contains no detectable foreground')
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        mask = ndi.binary_fill_holes(labels == int(np.argmax(sizes)))
        rows = np.flatnonzero(np.any(mask, axis=1))
        left = np.argmax(mask[rows], axis=1)
        right = width_px - 1 - np.argmax(mask[rows, ::-1], axis=1)
        boundary = np.vstack((np.column_stack((left, rows)),
                              np.column_stack((right, rows))))
        polygon = _hull2(boundary)
        if len(polygon) < 3:
            raise ValueError('Degenerate foreground silhouette')

        R = cameras[k, :3, :3]
        origin = cameras[k, :3, 3]
        fx, fy = intrinsics[k, 0, 0], intrinsics[k, 1, 1]
        cx, cy = intrinsics[k, 0, 2], intrinsics[k, 1, 2]
        camera_data.append((R, origin, fx, fy, cx, cy))
        normals, offsets = [], []
        for j in range(len(polygon)):
            p = polygon[j]
            edge = polygon[(j + 1) % len(polygon)] - p
            normal_uv = np.array([edge[1], -edge[0]], dtype=np.float64)
            normal_uv /= np.sqrt(np.dot(normal_uv, normal_uv))
            nu, nv = normal_uv
            support = float(np.dot(normal_uv, p))
            support += 0.35 * (abs(nu) + abs(nv))
            normal_world = (nu * fx * R[:, 0] - nv * fy * R[:, 1]
                            + (support - nu * cx - nv * cy) * R[:, 2])
            normal_world /= np.sqrt(np.dot(normal_world, normal_world))
            normals.append(normal_world)
            offsets.append(float(np.dot(normal_world, origin)))
        plane_groups.append((np.asarray(normals), np.asarray(offsets)))

        u0, u1 = float(left.min()) - 1.0, float(right.max()) + 1.0
        v0, v1 = float(rows[0]) - 1.0, float(rows[-1]) + 1.0
        pixels = np.array([[u0, v0], [u0, v1], [u1, v0], [u1, v1]])
        rays = np.column_stack(((pixels[:, 0] - cx) / fx,
                                -(pixels[:, 1] - cy) / fy,
                                -np.ones(4)))
        world_corners = np.concatenate(
            [origin + depth * (rays @ R.T) for depth in (2.0, 6.0)], axis=0)
        lower = np.maximum(lower, world_corners.min(axis=0))
        upper = np.minimum(upper, world_corners.max(axis=0))

        rgb = im.astype(np.float32) / 255.0
        color_sum += np.sum(rgb[mask], axis=0, dtype=np.float64)
        color_count += int(mask.sum())
        foreground = mask.astype(np.float32)
        denominator = ndi.gaussian_filter(foreground, 2.5, mode='constant')
        numerator = ndi.gaussian_filter(rgb * foreground[:, :, None],
                                        (2.5, 2.5, 0.0), mode='constant')
        blurred.append((numerator / np.maximum(denominator[:, :, None], 1.0e-8))
                       .astype(np.float32))
        distances.append(ndi.distance_transform_edt(mask).astype(np.float32))

    if not np.all(upper > lower):
        raise ValueError('Empty intersection of camera-derived bounds')
    lower -= 1.0e-6
    upper += 1.0e-6
    fallback = np.clip(color_sum / max(color_count, 1), 0.015, 0.985)

    # Ordering affects only clipping cost, not the intersection.
    order = np.argsort(np.abs(cameras[:, 2, 2]), kind='stable')
    A = np.concatenate([plane_groups[k][0] for k in order], axis=0)
    B = np.concatenate([plane_groups[k][1] for k in order], axis=0)
    box_normals = np.vstack((np.eye(3), -np.eye(3)))
    A = np.vstack((A, box_normals))
    B = np.concatenate((B, upper, -lower))

    # A fixed geometric scan, with no model evaluation or parameter search.
    scan_z = np.linspace(lower[2], upper[2], 512)
    step_z = scan_z[1] - scan_z[0]
    valid_z = []
    sections = []
    for z in scan_z:
        polygon = _section(float(z), A, B, lower, upper)
        if len(polygon) < 3:
            continue
        area2 = abs(np.sum(polygon[:, 0] * np.roll(polygon[:, 1], -1)
                           - polygon[:, 1] * np.roll(polygon[:, 0], -1)))
        if area2 > 1.0e-12:
            valid_z.append(float(z))
            sections.append(polygon)
    if len(sections) < 2:
        raise ValueError('Silhouette intersection has insufficient extent')
    valid_z = np.asarray(valid_z, dtype=np.float64)
    z0 = max(lower[2], valid_z[0] - 0.5 * step_z)
    z1 = min(upper[2], valid_z[-1] + 0.5 * step_z)
    extent = z1 - z0

    # The transverse frame is obtained from second moments, without a solve.
    # Dot products in this frame are compiled into world-coordinate weights.
    reference = sections[int(0.88 * (len(sections) - 1))]
    centered = reference - reference.mean(axis=0)
    moment = centered.T @ centered / len(centered)
    angle = 0.5 * np.arctan2(2.0 * moment[0, 1], moment[0, 0] - moment[1, 1])
    width_axis = np.array([np.cos(angle), np.sin(angle)])
    front_axis = np.array([width_axis[1], -width_axis[0]])
    if front_axis[0] < 0.0:
        front_axis = -front_axis
        width_axis = -width_axis

    NSIDE, NHEIGHT = 32, 72
    NY, NZ = 5, 18
    theta = 2.0 * np.pi * np.arange(NSIDE) / NSIDE
    radial_normals = (np.cos(theta)[:, None] * front_axis[None, :]
                      + np.sin(theta)[:, None] * width_axis[None, :])
    supports = np.asarray([(p @ radial_normals.T).max(axis=0) for p in sections])
    knots = np.linspace(z0, z1, NHEIGHT)
    H = np.column_stack([np.interp(knots, valid_z, supports[:, j])
                         for j in range(NSIDE)])
    slopes = np.diff(H, axis=0) / np.diff(knots)[:, None]
    differences = np.empty_like(H)
    differences[0] = slopes[0]
    differences[1:-1] = slopes[1:] - slopes[:-1]
    differences[-1] = -slopes[-1]

    padding = extent / 800.0
    y0 = min(float((p @ width_axis).min()) for p in sections) - padding
    y1 = max(float((p @ width_axis).max()) for p in sections) + padding
    dy = (y1 - y0) / (NY - 1)
    dz = extent / (NZ - 1)
    color_y = np.linspace(y0, y1, NY)
    color_z = np.linspace(z0, z1, NZ)
    front_colors = np.empty((NY * NZ, 3), dtype=np.float64)
    back_colors = np.empty_like(front_colors)
    a = A[:, :2] @ front_axis
    b = A[:, :2] @ width_axis
    positive = np.flatnonzero(a > 1.0e-9)
    negative = np.flatnonzero(a < -1.0e-9)

    for j, nominal_z in enumerate(color_z):
        z = float(np.clip(nominal_z, valid_z[0], valid_z[-1]))
        polygon = _section(z, A, B, lower, upper)
        transverse = polygon @ width_axis
        ymin, ymax = float(transverse.min()), float(transverse.max())
        inset = 0.025 * (ymax - ymin)
        for i, nominal_y in enumerate(color_y):
            index = j * NY + i
            y = float(np.clip(nominal_y, ymin + inset, ymax - inset))
            rhs = B - A[:, 2] * z - b * y
            high_index = positive[np.argmin(rhs[positive] / a[positive])]
            low_index = negative[np.argmax(rhs[negative] / a[negative])]
            high = rhs[high_index] / a[high_index]
            low = rhs[low_index] / a[low_index]
            if not np.isfinite(high + low) or high < low - 1.0e-7:
                front_colors[index] = fallback
                back_colors[index] = fallback
                continue
            front_xy = high * front_axis + y * width_axis
            back_xy = low * front_axis + y * width_axis
            front_point = np.array([front_xy[0], front_xy[1], z])
            back_point = np.array([back_xy[0], back_xy[1], z])
            front_colors[index] = _surface_color(
                front_point, A[high_index], camera_data, blurred, distances, fallback)
            back_colors[index] = _surface_color(
                back_point, A[low_index], camera_data, blurred, distances, fallback)

    front_colors = np.clip(front_colors, 0.015, 0.985)
    back_colors = np.clip(back_colors, 0.015, 0.985)
    front_logits = np.log(front_colors / (1.0 - front_colors))
    back_logits = np.log(back_colors / (1.0 - back_colors))

    result = _empty_weights()
    W = [result['pts_linears.%d.weight' % k] for k in range(4)]
    bias = [result['pts_linears.%d.bias' % k] for k in range(4)]

    # Layer 0: signed coordinates and shared hinge functions.
    # Only the raw q=XYZ/10 channels are needed; sinusoidal weights stay zero.
    frame = np.array([[front_axis[0], front_axis[1], 0.0],
                      [width_axis[0], width_axis[1], 0.0],
                      [0.0, 0.0, 1.0]])
    for k in range(3):
        W[0][2 * k, :3] = 10.0 * frame[k]
        W[0][2 * k + 1, :3] = -10.0 * frame[k]
    geometry_hinges = np.arange(6, 6 + NHEIGHT)
    for channel, z in zip(geometry_hinges, knots):
        W[0][channel, 2] = 10.0
        bias[0][channel] = -z
    bottom_hinge = 6 + NHEIGHT
    W[0][bottom_hinge, 2] = -10.0
    bias[0][bottom_hinge] = z0
    start = bottom_hinge + 1
    s_hinges = np.arange(start, start + NY)
    start += NY
    t_hinges = np.arange(start, start + NZ)
    start += NZ
    diagonal_indices = np.arange(-(NZ - 1), NY)
    diagonal_hinges = np.arange(start, start + len(diagonal_indices))
    assert int(diagonal_hinges[-1]) < 128
    s_vector = np.array([width_axis[0] / dy, width_axis[1] / dy, 0.0])
    for i, channel in enumerate(s_hinges):
        W[0][channel, :3] = 10.0 * s_vector
        bias[0][channel] = -y0 / dy - i
    for j, channel in enumerate(t_hinges):
        W[0][channel, 2] = 10.0 / dz
        bias[0][channel] = -z0 / dz - j
    diagonal_vector = s_vector.copy()
    diagonal_vector[2] = -1.0 / dz
    for offset, channel in zip(diagonal_indices, diagonal_hinges):
        W[0][channel, :3] = 10.0 * diagonal_vector
        bias[0][channel] = -y0 / dy + z0 / dz - offset

    # Layer 1: support-bound violations, a front/back gate, and triangular hats.
    for j in range(NSIDE):
        c, s = np.cos(theta[j]), np.sin(theta[j])
        W[1][j, 0:4] = (c, -c, s, -s)
        W[1][j, geometry_hinges] = -differences[:, j]
        bias[1][j] = -H[0, j]
    W[1][32, bottom_hinge] = 1.0
    W[1][33, geometry_hinges[-1]] = 1.0
    W[1][34, 0:2] = (-1.0, 1.0)
    W[1][34, geometry_hinges] = 0.5 * (differences[:, 0] - differences[:, 16])
    bias[1][34] = 0.5 * (H[0, 0] - H[0, 16])
    for j in range(NZ):
        for i in range(NY):
            row = 35 + j * NY + i
            # ReLU(1-(|s-i|+|t-j|+|s-t-i+j|)/2).
            # These hats form the fixed triangular interpolation partition.
            W[1][row, 2] = 1.0 / dy
            W[1][row, 3] = -1.0 / dy
            W[1][row, s_hinges[i]] = -1.0
            W[1][row, t_hinges[j]] = -1.0
            W[1][row, diagonal_hinges[i - j + NZ - 1]] = -1.0
            bias[1][row] = 1.0 - i - y0 / dy

    # Layer 2: bounded density and direct interpolation of observed logits.
    W[2][0, :34] = -1.0 / padding
    bias[2][0] = 1.0
    logit_shift = 6.0
    for c in range(3):
        W[2][1 + c, 35:125] = front_logits[:, c]
        W[2][4 + c, 35:125] = back_logits[:, c]
        bias[2][1 + c] = logit_shift
        bias[2][4 + c] = logit_shift
    W[2][7, 34] = 1.0

    # Layer 3: bounded channelwise selection between the two sampled surfaces.
    W[3][0, 0] = 1.0
    gate_gain = 16000.0 / extent
    for c in range(3):
        W[3][1 + c, 4 + c] = 1.0
        W[3][4 + c, 1 + c] = 1.0
        W[3][4 + c, 7] = -gate_gain
        W[3][7 + c, 4 + c] = 1.0
        W[3][7 + c, 7] = -gate_gain
    result['alpha_linear.weight'][0, 0] = 900.0 / extent

    for c in range(3):
        result['feature_linear.weight'][c, 1 + c] = 1.0
        result['feature_linear.weight'][c, 4 + c] = 1.0
        result['feature_linear.weight'][c, 7 + c] = -1.0
        result['feature_linear.bias'][c] = -logit_shift
        result['views_linears.0.weight'][c, c] = 1.0
        result['views_linears.0.weight'][3 + c, c] = -1.0
        result['rgb_linear.weight'][c, c] = 1.0
        result['rgb_linear.weight'][c, 3 + c] = -1.0

    # The direction inputs remain zero-weighted: the constructed field is diffuse.
    assert sum(value.size for value in result.values()) == 84548
    assert all(value.dtype == np.float32 and np.all(np.isfinite(value))
               for value in result.values())
    return result
