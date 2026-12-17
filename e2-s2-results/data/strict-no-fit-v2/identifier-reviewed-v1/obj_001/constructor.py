import numpy as np
import scipy.ndimage as ndi


def _logit(x):
    x = np.clip(x, 0.006, 0.994)
    return np.log(x) - np.log1p(-x)


def _project(p, camera, intrinsic):
    local = (p - camera[:3, 3]) @ camera[:3, :3]
    depth = -local[:, 2]
    safe = np.where(np.abs(depth) > 1e-10, depth, 1e-10)
    u = intrinsic[0, 0] * local[:, 0] / safe + intrinsic[0, 2]
    v = intrinsic[1, 2] - intrinsic[1, 1] * local[:, 1] / safe
    return u, v, depth


def _sample(a, u, v):
    return ndi.map_coordinates(a, np.array([v, u]), order=1,
                               mode='constant', cval=0.0, prefilter=False)


def _silhouettes(images):
    masks = []
    colors = []
    for im in images:
        mask = np.min(im, axis=2) < 250
        labels, count = ndi.label(mask)
        if count == 0:
            raise ValueError('An input image has no detectable foreground.')
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        mask = labels == int(np.argmax(sizes))
        mask = ndi.binary_fill_holes(mask)
        masks.append(mask)
        colors.append(np.median(im[mask][::8], axis=0) / 255.0)
    return masks, np.median(np.asarray(colors), axis=0)


def _geometry(masks, cameras, intrinsics):
    lower = np.full(3, -np.inf)
    upper = np.full(3, np.inf)
    for mask, camera, intrinsic in zip(masks, cameras, intrinsics):
        vv, uu = np.nonzero(mask)
        us = [float(uu.min()) - 1.0, float(uu.max()) + 1.0]
        vs = [float(vv.min()) - 1.0, float(vv.max()) + 1.0]
        directions = np.array([
            [(u - intrinsic[0, 2]) / intrinsic[0, 0],
             -(v - intrinsic[1, 2]) / intrinsic[1, 1], -1.0]
            for u in us for v in vs
        ]) @ camera[:3, :3].T
        corners = np.concatenate([
            camera[:3, 3] + 2.0 * directions,
            camera[:3, 3] + 6.0 * directions
        ], axis=0)
        lower = np.maximum(lower, corners.min(axis=0))
        upper = np.minimum(upper, corners.max(axis=0))
    if np.any(upper <= lower):
        raise ValueError('Foreground frustum bounds do not intersect.')
    resolution = 144
    step = (upper - lower) / (resolution - 1)
    axes = [np.linspace(lower[j], upper[j], resolution) for j in range(3)]
    points = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1, 3)
    for mask, camera, intrinsic in zip(masks, cameras, intrinsics):
        keep = np.zeros(len(points), dtype=bool)
        mf = mask.astype(np.float32)
        for start in range(0, len(points), 131072):
            stop = min(start + 131072, len(points))
            u, v, depth = _project(points[start:stop], camera, intrinsic)
            keep[start:stop] = ((_sample(mf, u, v) >= 0.5)
                                & (depth >= 2.0) & (depth <= 6.0))
        points = points[keep]
        if len(points) == 0:
            raise ValueError('The silhouette intersection is empty.')
    low = points.min(axis=0) - 0.35 * step
    high = points.max(axis=0) + 0.35 * step
    center = 0.5 * (low + high)
    radii = np.maximum(0.5 * (high - low), step)
    return center, radii


def _charts(images, masks, cameras, intrinsics, center, radii, fallback):
    size = 193
    coordinates = np.linspace(-1.0, 1.0, size)
    yy, zz = np.meshgrid(coordinates, coordinates, indexing='xy')
    disk = yy * yy + zz * zz
    contraction = np.maximum(1.0, np.sqrt(disk) / 0.999999)
    y = yy / contraction
    z = zz / contraction
    x = np.sqrt(np.maximum(0.0, 1.0 - y * y - z * z))
    units = np.stack([
        np.stack([x, y, z], axis=-1),
        np.stack([-x, y, z], axis=-1)
    ], axis=0)
    points = center + units.reshape(-1, 3) * radii
    normals = units.reshape(-1, 3) / radii
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    numerator = np.zeros((len(points), 3), dtype=np.float64)
    denominator = np.zeros(len(points), dtype=np.float64)
    camera_directions = cameras[:, :3, 3] - center
    camera_directions /= np.maximum(
        np.linalg.norm(camera_directions, axis=1, keepdims=True), 1e-12)
    proximity = np.maximum(camera_directions @ camera_directions.T, 0.0)
    camera_weights = 1.0 / np.maximum(np.sum(proximity ** 32, axis=1), 1e-12)
    for index, (im, mask, camera, intrinsic) in enumerate(
            zip(images, masks, cameras, intrinsics)):
        u, v, depth = _project(points, camera, intrinsic)
        toward_camera = camera[:3, 3] - points
        toward_camera /= np.maximum(
            np.linalg.norm(toward_camera, axis=1, keepdims=True), 1e-12)
        facing = np.sum(toward_camera * normals, axis=1)
        interior = ndi.binary_erosion(mask, iterations=1).astype(np.float32)
        valid = ((_sample(interior, u, v) > 0.99)
                 & (depth > 2.0) & (depth < 6.0) & (facing > 0.06))
        weights = np.maximum(facing, 0.0) ** 10
        weights *= valid * camera_weights[index]
        smooth = ndi.gaussian_filter(im.astype(np.float32) / 255.0,
                                     sigma=(0.65, 0.65, 0.0), mode='nearest')
        for channel in range(3):
            numerator[:, channel] += weights * _sample(smooth[:, :, channel], u, v)
        denominator += weights
    known = (denominator > 1e-12).reshape(2, size, size)
    values = (numerator / np.maximum(denominator[:, None], 1e-12)).reshape(
        2, size, size, 3)
    for side in range(2):
        if np.any(known[side]):
            indices = ndi.distance_transform_edt(
                ~known[side], return_distances=False, return_indices=True)
            values[side] = values[side][tuple(indices)]
        else:
            values[side] = fallback
    return np.clip(values, 0.006, 0.994), known, units, disk, coordinates


def _dark_cap(charts, known, units, disk):
    back = charts[1]
    luminance = back @ np.array([0.2126, 0.7152, 0.0722])
    chromatic_dark = ((back[:, :, 1] - back[:, :, 0] > 0.008)
                      | (back[:, :, 2] - back[:, :, 0] > 0.008))
    region = ((luminance < 0.28) & chromatic_dark
              & (disk < 0.82) & known[1])
    region = ndi.binary_closing(region, iterations=1)
    labels, count = ndi.label(region)
    default = (False, np.array([-1.0, 0.0, 0.0]), 0.95, 0.006, np.zeros(3))
    if count == 0:
        return default
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    region = ndi.binary_fill_holes(labels == int(np.argmax(sizes)))
    if np.count_nonzero(region) < 12:
        return default
    unit_points = units[1][region]
    area_weights = 1.0 / np.maximum(np.abs(unit_points[:, 0]), 0.15)
    direction = np.sum(unit_points * area_weights[:, None], axis=0)
    direction /= max(float(np.linalg.norm(direction)), 1e-12)
    pixel_width = 2.0 / (back.shape[0] - 1)
    area = pixel_width * pixel_width * float(np.sum(area_weights))
    if not (0.002 < area < 1.3):
        return default
    cutoff = 1.0 - area / (2.0 * np.pi)
    edge = max(0.004, pixel_width * np.sqrt(max(1.0 - cutoff * cutoff, 0.0)))
    outer = ndi.binary_dilation(region, iterations=6)
    inner = ndi.binary_dilation(region, iterations=2)
    ring = outer & ~inner & (disk < 0.95) & known[1]
    if np.count_nonzero(ring) < 8:
        return default
    spot_color = np.median(back[region], axis=0)
    surrounding_color = np.median(back[ring], axis=0)
    contrast = _logit(spot_color) - _logit(surrounding_color)
    hole = ndi.binary_dilation(region, iterations=3)
    indices = ndi.distance_transform_edt(
        hole, return_distances=False, return_indices=True)
    filled = back[tuple(indices)]
    charts[1, hole] = filled[hole]
    return True, direction, cutoff, edge, contrast


def _knots(chart, disk, coordinates, count, axis, uniform_fraction):
    luminance = chart @ np.array([0.2126, 0.7152, 0.0722])
    smooth = ndi.gaussian_filter(luminance, 1.4, mode='nearest')
    dz, dy = np.gradient(smooth)
    interior = disk < 0.90
    reference = float(np.quantile(smooth[interior], 0.7))
    dark = np.maximum(reference - smooth - 0.08, 0.0)
    importance = (np.abs(dy) + np.abs(dz) + 0.035 * dark) * interior
    histogram = np.sum(importance, axis=0 if axis == 0 else 1)
    if float(histogram.sum()) > 1e-12:
        histogram = histogram / histogram.sum()
    else:
        histogram = np.full_like(histogram, 1.0 / len(histogram))
    density = ((1.0 - uniform_fraction) * histogram
               + uniform_fraction / len(histogram))
    cumulative = np.concatenate([[0.0], np.cumsum(0.5 * (density[:-1] + density[1:]))])
    cumulative /= cumulative[-1]
    result = np.interp(np.linspace(0.0, 1.0, count), cumulative, coordinates)
    result[0], result[-1] = -1.0, 1.0
    return result


def _node_colors(chart, coordinates, horizontal, vertical):
    output = np.empty((len(vertical), len(horizontal), 3), dtype=np.float64)
    pixel = coordinates[1] - coordinates[0]
    for j, z in enumerate(vertical):
        low = vertical[max(j - 1, 0)]
        high = vertical[min(j + 1, len(vertical) - 1)]
        spacing = (high - low) / (2.0 if 0 < j < len(vertical) - 1 else 1.0)
        sz = max(0.24 * spacing, 0.75 * pixel)
        rows = np.flatnonzero(np.abs(coordinates - z) <= 2.5 * sz)
        wz = np.exp(-0.5 * ((coordinates[rows] - z) / sz) ** 2)
        for i, y in enumerate(horizontal):
            low = horizontal[max(i - 1, 0)]
            high = horizontal[min(i + 1, len(horizontal) - 1)]
            spacing = (high - low) / (2.0 if 0 < i < len(horizontal) - 1 else 1.0)
            sy = max(0.24 * spacing, 0.75 * pixel)
            cols = np.flatnonzero(np.abs(coordinates - y) <= 2.5 * sy)
            wy = np.exp(-0.5 * ((coordinates[cols] - y) / sy) ** 2)
            weights = wz[:, None] * wy[None, :]
            patch = chart[rows[:, None], cols[None, :]]
            output[j, i] = np.sum(patch * weights[:, :, None], axis=(0, 1)) / weights.sum()
    return output


def _empty_state():
    result = {}
    for layer in range(4):
        result['pts_linears.%d.weight' % layer] = np.zeros(
            (128, 63 if layer == 0 else 128), dtype=np.float64)
        result['pts_linears.%d.bias' % layer] = np.zeros(128, dtype=np.float64)
    for name, rows, columns in [
            ('alpha_linear', 1, 128), ('feature_linear', 128, 128),
            ('views_linears.0', 64, 155), ('rgb_linear', 3, 64)]:
        result[name + '.weight'] = np.zeros((rows, columns), dtype=np.float64)
        result[name + '.bias'] = np.zeros(rows, dtype=np.float64)
    return result


def build(images, cameras, intrinsics):
    images = np.asarray(images)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    if images.ndim != 4 or images.shape[1:] != (400, 400, 3):
        raise ValueError('Expected images of shape (V,400,400,3).')
    if cameras.shape != (len(images), 4, 4) or intrinsics.shape != (len(images), 3, 3):
        raise ValueError('Camera array shapes do not match the images.')
    masks, fallback = _silhouettes(images)
    center, radii = _geometry(masks, cameras, intrinsics)
    charts, known, units, disk, coordinates = _charts(
        images, masks, cameras, intrinsics, center, radii, fallback)
    cap_present, cap_direction, cap_cutoff, cap_edge, cap_contrast = _dark_cap(
        charts, known, units, disk)
    chart_data = []
    for side, (nx, ny) in enumerate([(12, 8), (7, 4)]):
        fraction_x, fraction_z = (0.45, 0.42) if side == 0 else (0.65, 0.65)
        horizontal = _knots(charts[side], disk, coordinates, nx, 0, fraction_x)
        vertical = _knots(charts[side], disk, coordinates, ny, 1, fraction_z)
        node_logits = _logit(_node_colors(charts[side], coordinates, horizontal, vertical))
        chart_data.append((horizontal, vertical, node_logits))

    state = _empty_state()
    W = [state['pts_linears.%d.weight' % layer] for layer in range(4)]
    B = [state['pts_linears.%d.bias' % layer] for layer in range(4)]

    # A fixed trigonometric stencil approximates the centered squared norm.
    # (5/2 - 8*cos(t)/3 + cos(2*t)/6)/k^2 = x^2 + O(k^4*x^6).
    k = 0.4
    B[0][0] = 1.0
    for axis in range(3):
        scale = 1.0 / (k * k * radii[axis] * radii[axis])
        B[0][0] -= 2.5 * scale
        for level, coefficient in [(2, (8.0 / 3.0) * scale),
                                   (3, -(1.0 / 6.0) * scale)]:
            frequency = float(2 ** level)
            phase = frequency * center[axis] / 10.0
            sin_index = 3 + 6 * level + axis
            cos_index = sin_index + 3
            W[0][0, sin_index] += coefficient * np.sin(phase)
            W[0][0, cos_index] += coefficient * np.cos(phase)

    # Signed world-X coordinate, expressed through two nonnegative channels.
    W[0][1, 0] = 10.0 / radii[0]
    B[0][1] = -center[0] / radii[0]
    W[0][2, 0] = -10.0 / radii[0]
    B[0][2] = center[0] / radii[0]
    W[0][3, :3] = 10.0 * cap_direction / radii
    B[0][3] = 4.0 - np.sum(cap_direction * center / radii)
    first_cursor = 4
    coordinate_vectors = []
    for horizontal, vertical, node_logits in chart_data:
        vectors = []
        for axis, knots in [(1, horizontal), (2, vertical)]:
            slopes = 1.0 / np.diff(knots)
            coefficients = np.empty(len(knots), dtype=np.float64)
            coefficients[0] = slopes[0]
            coefficients[1:-1] = np.diff(slopes)
            coefficients[-1] = -slopes[-1]
            vector = np.zeros(128, dtype=np.float64)
            for knot, coefficient in zip(knots, coefficients):
                row = first_cursor
                first_cursor += 1
                W[0][row, axis] = 10.0 / radii[axis]
                B[0][row] = -center[axis] / radii[axis] - knot
                vector[row] = coefficient
            vectors.append(vector)
        coordinate_vectors.append(vectors)

    # Second hidden layer: shared hinges for triangular interpolation.
    for row in range(3):
        W[1][row, row] = 1.0
    if cap_present:
        for row, extra_bias in [(3, 0.5), (4, -0.5)]:
            W[1][row, 3] = 1.0 / cap_edge
            W[1][row, 0] = 0.5 * cap_cutoff / cap_edge
            B[1][row] = (-4.0 - cap_cutoff) / cap_edge + extra_bias
    second_cursor = 5
    hinge_data = []
    for data, vectors in zip(chart_data, coordinate_vectors):
        horizontal, vertical, node_logits = data
        u_vector, v_vector = vectors
        nx, ny = len(horizontal), len(vertical)
        u_hinges, v_hinges, diagonals = [], [], {}
        for i in range(nx):
            row = second_cursor
            second_cursor += 1
            W[1][row] = u_vector
            B[1][row] = -float(i)
            u_hinges.append(row)
        for j in range(ny):
            row = second_cursor
            second_cursor += 1
            W[1][row] = v_vector
            B[1][row] = -float(j)
            v_hinges.append(row)
        for diagonal in range(-(ny - 1), nx):
            row = second_cursor
            second_cursor += 1
            W[1][row] = u_vector - v_vector
            B[1][row] = -float(diagonal)
            diagonals[diagonal] = row
        u_pass = second_cursor
        second_cursor += 1
        W[1][u_pass] = u_vector
        hinge_data.append((u_hinges, v_hinges, diagonals, u_pass))

    # Third layer: 124 cardinal triangular hats plus four auxiliary channels.
    for row in range(3):
        W[2][row, row] = 1.0
    W[2][3, 3] = 1.0
    W[2][3, 4] = -1.0
    third_cursor = 4
    color_vectors = []
    for data, hinges in zip(chart_data, hinge_data):
        horizontal, vertical, node_logits = data
        u_hinges, v_hinges, diagonals, u_pass = hinges
        vectors = np.zeros((3, 128), dtype=np.float64)
        for j in range(len(vertical)):
            for i in range(len(horizontal)):
                row = third_cursor
                third_cursor += 1
                # hat = ReLU(1+u-i-ReLU(u-i)-ReLU(v-j)-ReLU(u-v-i+j)).
                W[2][row, u_pass] = 1.0
                W[2][row, u_hinges[i]] -= 1.0
                W[2][row, v_hinges[j]] -= 1.0
                W[2][row, diagonals[i - j]] -= 1.0
                B[2][row] = 1.0 - i
                vectors[:, row] = node_logits[j, i]
        color_vectors.append(vectors)

    # Fourth layer selects hemisphere logits with a narrow continuous transition.
    W[3][0, 0] = 1.0
    W[3][1, 3] = 1.0
    gate_scale = 256.0
    for side, vectors in enumerate(color_vectors):
        sign = 1.0 if side == 0 else -1.0
        for channel in range(3):
            positive = 2 + 6 * side + 2 * channel
            negative = positive + 1
            W[3][positive] = vectors[channel]
            W[3][negative] = -vectors[channel]
            for row in [positive, negative]:
                W[3][row, 1] += sign * gate_scale
                W[3][row, 2] -= sign * gate_scale
            state['feature_linear.weight'][channel, positive] += 0.5
            state['feature_linear.weight'][channel, negative] -= 0.5
    state['feature_linear.weight'][:3, 1] = cap_contrast
    state['alpha_linear.weight'][0, 0] = 18000.0 / float(np.min(radii))

    # Exact signed-logit transport through the required view ReLU and RGB head.
    # All direction weights remain zero, giving view-independent radiance.
    for channel in range(3):
        state['views_linears.0.weight'][2 * channel, channel] = 1.0
        state['views_linears.0.weight'][2 * channel + 1, channel] = -1.0
        state['rgb_linear.weight'][channel, 2 * channel] = 1.0
        state['rgb_linear.weight'][channel, 2 * channel + 1] = -1.0
    if first_cursor > 128 or second_cursor > 128 or third_cursor != 128:
        raise RuntimeError('Analytic channel allocation is inconsistent.')
    return {name: np.ascontiguousarray(value, dtype=np.float32)
            for name, value in state.items()}
