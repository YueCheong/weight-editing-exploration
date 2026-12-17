import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull


def _empty_state():
    s = {}
    for i, n in enumerate((63, 128, 128, 128)):
        s['pts_linears.%d.weight' % i] = np.zeros((128, n), np.float32)
        s['pts_linears.%d.bias' % i] = np.zeros(128, np.float32)
    for name, out_dim, in_dim in (
        ('alpha_linear', 1, 128),
        ('feature_linear', 128, 128),
        ('views_linears.0', 64, 155),
        ('rgb_linear', 3, 64),
    ):
        s[name + '.weight'] = np.zeros((out_dim, in_dim), np.float32)
        s[name + '.bias'] = np.zeros(out_dim, np.float32)
    return s


def _constant(value=0.0, n=128):
    a = np.zeros(n + 1, np.float64)
    a[-1] = value
    return a


def _unit(index, n=128):
    a = _constant(0.0, n)
    a[index] = 1.0
    return a


class _Layer:
    def __init__(self, nin):
        self.weight = np.zeros((128, nin), np.float64)
        self.bias = np.zeros(128, np.float64)
        self.count = 0

    def relu(self, expression):
        i = self.count
        if i >= 128:
            raise ValueError('Analytic circuit exceeds layer width')
        self.weight[i] = expression[:-1]
        self.bias[i] = expression[-1]
        self.count += 1
        return _unit(i)


def _signed(layer, expression):
    return layer.relu(expression) - layer.relu(-expression)


def _pwl(knots, values, hinges):
    # Explicit interpolation formula, constant outside the knot interval.
    values = np.asarray(values, np.float64)
    slopes = np.diff(values) / np.diff(knots)
    coefficients = np.empty(len(knots), np.float64)
    coefficients[0] = slopes[0]
    coefficients[1:-1] = np.diff(slopes)
    coefficients[-1] = -slopes[-1]
    result = _constant(values[0])
    for coefficient, hinge in zip(coefficients, hinges):
        result += coefficient * hinge
    return result


def _project(points, camera, intrinsic):
    # Row-vector equivalent of R.T @ (X - t); no matrix inversion.
    p = (points - camera[:3, 3]) @ camera[:3, :3]
    depth = -p[:, 2]
    denominator = np.maximum(depth, 1.0e-12)
    u = intrinsic[0, 0] * p[:, 0] / denominator + intrinsic[0, 2]
    v = intrinsic[1, 2] - intrinsic[1, 1] * p[:, 1] / denominator
    return u, v, depth


def _carve(lower, upper, shape, cameras, intrinsics, distances):
    shape = tuple(int(x) for x in shape)
    step = (upper - lower) / np.asarray(shape, np.float64)
    axes = [lower[a] + (np.arange(shape[a]) + 0.5) * step[a]
            for a in range(3)]
    ids = np.arange(int(np.prod(shape)), dtype=np.int64)
    points = np.empty((len(ids), 3), np.float64)
    points[:, 0] = axes[0][ids // (shape[1] * shape[2])]
    points[:, 1] = axes[1][(ids // shape[2]) % shape[1]]
    points[:, 2] = axes[2][ids % shape[2]]
    for camera, intrinsic, distance in zip(cameras, intrinsics, distances):
        if len(points) == 0:
            break
        u, v, depth = _project(points, camera, intrinsic)
        sd = ndimage.map_coordinates(
            distance, np.vstack((v, u)), order=1,
            mode='constant', cval=-1000.0, prefilter=False)
        keep = (depth >= 2.0) & (depth <= 6.0) & (sd >= -0.35)
        points = points[keep]
        ids = ids[keep]
    return points, ids, step


def _sample_indices(count, maximum):
    if count <= maximum:
        return np.arange(count, dtype=np.int64)
    return np.linspace(0, count - 1, maximum).astype(np.int64)


def _boundary_angle(points, ids, shape, zlo, zhi):
    middle = (points[:, 2] >= zlo + 0.35 * (zhi - zlo))
    middle &= points[:, 2] <= zlo + 0.65 * (zhi - zlo)
    p = points[middle]
    flat_xy = ids[middle] // shape[2]
    if len(p) < 3:
        return 0.0
    _, first = np.unique(flat_xy, return_index=True)
    xy = p[first, :2]
    if len(xy) < 3:
        return 0.0
    try:
        polygon = xy[ConvexHull(xy).vertices]
    except Exception:
        return 0.0
    edges = np.roll(polygon, -1, axis=0) - polygon
    lengths = np.sqrt(np.sum(edges * edges, axis=1))
    angles = np.arctan2(-edges[:, 0], edges[:, 1])
    # Orthogonal face normals agree in the fourth angular moment.
    cosine = np.sum(lengths * np.cos(4.0 * angles))
    sine = np.sum(lengths * np.sin(4.0 * angles))
    return 0.25 * np.arctan2(sine, cosine)


def _observed_colors(images, cameras, intrinsics, distances,
                     points, normals, groups, group_count):
    sums = np.zeros((group_count, 3), np.float64)
    weights = np.zeros(group_count, np.float64)
    for image, camera, intrinsic, distance in zip(
            images, cameras, intrinsics, distances):
        toward_camera = camera[:3, 3] - points
        length = np.sqrt(np.sum(toward_camera * toward_camera, axis=1))
        cosine = np.sum(toward_camera * normals, axis=1) / np.maximum(length, 1.0e-12)
        u, v, depth = _project(points, camera, intrinsic)
        sd = ndimage.map_coordinates(
            distance, np.vstack((v, u)), order=1,
            mode='constant', cval=-1000.0, prefilter=False)
        valid = (cosine > 0.25) & (depth > 0.0) & (sd >= 1.25)
        if not np.any(valid):
            continue
        coordinates = np.vstack((v[valid], u[valid]))
        w = cosine[valid] ** 6
        labels = groups[valid]
        weights += np.bincount(labels, weights=w, minlength=group_count)
        for channel in range(3):
            pixel = ndimage.map_coordinates(
                image[:, :, channel], coordinates, output=np.float64,
                order=1, mode='constant', cval=255.0, prefilter=False) / 255.0
            sums[:, channel] += np.bincount(
                labels, weights=w * pixel, minlength=group_count)
    return sums / np.maximum(weights[:, None], 1.0e-12), weights


def build(images, cameras, intrinsics):
    images = np.asarray(images)
    cameras = np.asarray(cameras, np.float64)
    intrinsics = np.asarray(intrinsics, np.float64)
    state = _empty_state()
    if len(images) == 0:
        return state

    distances = []
    lower = np.full(3, -np.inf)
    upper = np.full(3, np.inf)
    foreground_sum = np.zeros(3, np.float64)
    foreground_count = 0

    for image, camera, intrinsic in zip(images, cameras, intrinsics):
        mask = np.min(image, axis=2) < 243
        labels, count = ndimage.label(mask)
        if count == 0:
            return state
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        mask = labels == int(np.argmax(sizes))
        mask = ndimage.binary_fill_holes(mask)
        distance = (ndimage.distance_transform_edt(mask)
                    - ndimage.distance_transform_edt(~mask)).astype(np.float32)
        distances.append(distance)
        pixels = image[mask].astype(np.float64)
        foreground_sum += pixels.sum(axis=0)
        foreground_count += len(pixels)

        rows, columns = np.nonzero(mask)
        u0, u1 = float(columns.min()) - 1.0, float(columns.max()) + 1.0
        v0, v1 = float(rows.min()) - 1.0, float(rows.max()) + 1.0
        corners = np.array([[u0, v0], [u0, v1], [u1, v0], [u1, v1]])
        rays = np.column_stack((
            (corners[:, 0] - intrinsic[0, 2]) / intrinsic[0, 0],
            -(corners[:, 1] - intrinsic[1, 2]) / intrinsic[1, 1],
            -np.ones(4)))
        rays = rays @ camera[:3, :3].T
        endpoints = np.concatenate((
            camera[:3, 3] + 2.0 * rays,
            camera[:3, 3] + 6.0 * rays), axis=0)
        lower = np.maximum(lower, endpoints.min(axis=0))
        upper = np.minimum(upper, endpoints.max(axis=0))

    fallback = foreground_sum / max(1, foreground_count) / 255.0
    if np.any(upper <= lower):
        return state

    coarse, _, coarse_step = _carve(
        lower, upper, (64, 64, 128), cameras, intrinsics, distances)
    if len(coarse) == 0:
        return state
    refined_lower = np.maximum(lower, coarse.min(axis=0) - 2.0 * coarse_step)
    refined_upper = np.minimum(upper, coarse.max(axis=0) + 2.0 * coarse_step)
    del coarse
    shape = (88, 88, 320)
    points, ids, step = _carve(
        refined_lower, refined_upper, shape, cameras, intrinsics, distances)
    if len(points) == 0:
        return state

    zlo = float(points[:, 2].min() - 0.5 * step[2])
    zhi = float(points[:, 2].max() + 0.5 * step[2])
    if zhi <= zlo:
        return state
    angle = _boundary_angle(points, ids, shape, zlo, zhi)
    angles = angle + np.arange(24) * (2.0 * np.pi / 24.0)
    lateral_normals = np.column_stack((np.cos(angles), np.sin(angles)))
    side_indices = (0, 6, 12, 18)
    side_normals = lateral_normals[list(side_indices)]

    fractions = np.concatenate((
        np.array([0.0, 0.003, 0.008, 0.016, 0.028, 0.045]),
        np.linspace(0.065, 0.935, 37),
        np.array([0.955, 0.972, 0.984, 0.992, 0.997, 1.0])))
    knots = zlo + (zhi - zlo) * fractions
    knot_count = len(knots)
    supports = np.empty((knot_count, 24), np.float64)
    cell_support = 0.5 * (np.abs(lateral_normals[:, 0]) * step[0]
                          + np.abs(lateral_normals[:, 1]) * step[1])

    query_points = []
    query_normals = []
    query_groups = []

    def append_patch(patch, normal, group, maximum=64):
        if len(patch) == 0:
            return
        patch = patch[_sample_indices(len(patch), maximum)].copy()
        query_points.append(patch)
        query_normals.append(np.repeat(np.asarray(normal)[None, :], len(patch), axis=0))
        query_groups.append(np.full(len(patch), group, np.int64))

    for k, z in enumerate(knots):
        left = knots[k] - knots[k - 1] if k else knots[1] - knots[0]
        right = knots[k + 1] - knots[k] if k + 1 < knot_count else knots[-1] - knots[-2]
        radius = max(0.55 * step[2], 0.40 * min(left, right))
        selected = np.abs(points[:, 2] - z) <= radius
        if not np.any(selected):
            nearest_z = points[np.argmin(np.abs(points[:, 2] - z)), 2]
            selected = np.abs(points[:, 2] - nearest_z) <= 0.25 * step[2]
        section = points[selected]
        projected = section[:, :2] @ lateral_normals.T
        supports[k] = projected.max(axis=0) + cell_support

        for face, normal in enumerate(side_normals):
            tangent = np.array([-normal[1], normal[0]])
            transverse = section[:, :2] @ tangent
            q25, q75 = np.quantile(transverse, [0.25, 0.75])
            central = section[(transverse >= q25) & (transverse <= q75)]
            if len(central) == 0:
                central = section
            outward = central[:, :2] @ normal
            cell_width = abs(normal[0]) * step[0] + abs(normal[1]) * step[1]
            thickness = max(1.2 * cell_width, 0.025 * max(q75 - q25, cell_width))
            patch = central[outward >= outward.max() - thickness].copy()
            patch[:, :2] += 0.45 * cell_width * normal
            append_patch(patch, [normal[0], normal[1], 0.0], face * knot_count + k)

    xy_ids = ids // shape[2]
    top = np.full(shape[0] * shape[1], -np.inf)
    bottom = np.full(shape[0] * shape[1], np.inf)
    np.maximum.at(top, xy_ids, points[:, 2])
    np.minimum.at(bottom, xy_ids, points[:, 2])
    valid_columns = np.isfinite(top)
    top_level = float(np.median(top[valid_columns]) + 0.5 * step[2])
    bottom_level = float(np.median(bottom[valid_columns]) - 0.5 * step[2])

    for end in range(2):
        if end == 0:
            selected = points[:, 2] >= top[xy_ids] - 0.25 * step[2]
            normal = np.array([0.0, 0.0, 1.0])
        else:
            selected = points[:, 2] <= bottom[xy_ids] + 0.25 * step[2]
            normal = np.array([0.0, 0.0, -1.0])
        patch = points[selected]
        if len(patch):
            a = patch[:, :2] @ side_normals[0]
            b = patch[:, :2] @ side_normals[1]
            alo, ahi = np.quantile(a, [0.15, 0.85])
            blo, bhi = np.quantile(b, [0.15, 0.85])
            central = (a >= alo) & (a <= ahi) & (b >= blo) & (b <= bhi)
            if np.any(central):
                patch = patch[central]
            patch = patch.copy()
            patch[:, 2] += normal[2] * 0.45 * step[2]
            append_patch(patch, normal, 4 * knot_count + end, maximum=128)

    queries = np.concatenate(query_points, axis=0)
    normals = np.concatenate(query_normals, axis=0)
    groups = np.concatenate(query_groups, axis=0)
    observed, confidence = _observed_colors(
        images, cameras, intrinsics, distances, queries, normals, groups,
        4 * knot_count + 2)

    side_colors = np.empty((4, knot_count, 3), np.float64)
    for face in range(4):
        first = face * knot_count
        values = observed[first:first + knot_count]
        valid = confidence[first:first + knot_count] > 1.0e-10
        for channel in range(3):
            if np.any(valid):
                side_colors[face, :, channel] = np.interp(
                    knots, knots[valid], values[valid, channel])
            else:
                side_colors[face, :, channel] = fallback[channel]

    cap_colors = np.empty((2, 3), np.float64)
    for end in range(2):
        group = 4 * knot_count + end
        if confidence[group] > 1.0e-10:
            cap_colors[end] = observed[group]
        else:
            cap_colors[end] = side_colors[:, -1 if end == 0 else 0, :].mean(axis=0)

    side_colors = np.clip(side_colors, 0.025, 0.975)
    cap_colors = np.clip(cap_colors, 0.025, 0.975)
    side_logits = np.log(side_colors / (1.0 - side_colors))
    cap_logits = np.log(cap_colors / (1.0 - cap_colors))
    base_logits = np.concatenate((side_logits.mean(axis=1), cap_logits), axis=0)
    variations = side_logits - base_logits[:4, None, :]

    # Compile the geometry and interpolation formulas directly into the MLP.
    l0 = _Layer(63)
    raw_coordinates = []
    coordinates = []
    for axis in range(3):
        raw = _constant(0.0, 63)
        raw[axis] = 10.0  # The prescribed encoding supplies XYZ / 10.
        raw_coordinates.append(raw)
        coordinates.append(_signed(l0, raw))
    hinges = []
    for z in knots:
        expression = raw_coordinates[2].copy()
        expression[-1] -= z
        hinges.append(l0.relu(expression))

    support_functions = [_pwl(knots, supports[:, j], hinges) for j in range(24)]
    side_scores = []
    for index in side_indices:
        n = lateral_normals[index]
        side_scores.append(n[0] * coordinates[0] + n[1] * coordinates[1]
                           - support_functions[index])
    scores0 = side_scores + [coordinates[2] - _constant(top_level),
                            _constant(bottom_level) - coordinates[2]]
    variation_functions = []
    for face in range(4):
        for channel in range(3):
            variation_functions.append(_pwl(knots, variations[face, :, channel], hinges))

    l1 = _Layer(128)
    violations = []
    for j, n in enumerate(lateral_normals):
        expression = n[0] * coordinates[0] + n[1] * coordinates[1] - support_functions[j]
        violations.append(l1.relu(expression))
    violations.append(l1.relu(_constant(zlo) - coordinates[2]))
    violations.append(l1.relu(coordinates[2] - _constant(zhi)))
    values1 = [_signed(l1, expression) for expression in variation_functions]
    scores1 = [_signed(l1, expression) for expression in scores0]
    opposing_pairs = ((0, 2), (1, 3), (4, 5))
    maxima1 = [l1.relu(scores0[a] - scores0[b]) + scores1[b]
               for a, b in opposing_pairs]

    l2 = _Layer(128)
    shell_width = max(0.0015, 0.45 * float(np.min(step)))
    violation_sum = np.zeros(129, np.float64)
    for expression in violations:
        violation_sum += expression
    density2 = l2.relu(_constant(1.0) - violation_sum / shell_width)
    values2 = [_signed(l2, expression) for expression in values1]
    scores2 = [_signed(l2, expression) for expression in scores1]
    maxima2 = [_signed(l2, expression) for expression in maxima1]
    other_axes = ((1, 2), (0, 2), (0, 1))
    other_maxima2 = [l2.relu(maxima1[b] - maxima1[c]) + maxima2[c]
                     for b, c in other_axes]

    l3 = _Layer(128)
    density3 = l3.relu(density2)
    values3 = [_signed(l3, expression) for expression in values2]
    transition = max(0.003, float(np.min(step[:2])))
    face_axes = (0, 1, 0, 1, 2, 2)
    gates3 = []
    for face, axis in enumerate(face_axes):
        margin = scores2[face] - other_maxima2[axis]
        positive = (margin + _constant(transition)) / (2.0 * transition)
        negative = (margin - _constant(transition)) / (2.0 * transition)
        gates3.append(l3.relu(positive) - l3.relu(negative))

    for index, layer in enumerate((l0, l1, l2, l3)):
        state['pts_linears.%d.weight' % index] = layer.weight.astype(np.float32)
        state['pts_linears.%d.bias' % index] = layer.bias.astype(np.float32)
    state['alpha_linear.weight'][0] = (180.0 * density3[:-1]).astype(np.float32)
    state['alpha_linear.bias'][0] = np.float32(180.0 * density3[-1])

    feature_weight = state['feature_linear.weight']
    feature_bias = state['feature_linear.bias']
    for index, expression in enumerate(gates3 + values3):
        feature_weight[index] = expression[:-1].astype(np.float32)
        feature_bias[index] = np.float32(expression[-1])

    view_weight = state['views_linears.0.weight']
    view_bias = state['views_linears.0.bias']
    rgb_weight = state['rgb_linear.weight']
    common = base_logits.mean(axis=0)
    state['rgb_linear.bias'][:] = common.astype(np.float32)
    for face in range(6):
        view_weight[face, face] = 1.0
        rgb_weight[:, face] = (base_logits[face] - common).astype(np.float32)

    # At a face interior the gate equals one, reproducing its sampled
    # piecewise-linear logits. Variations fade continuously at face seams.
    for index in range(12):
        face, channel = divmod(index, 3)
        bound = float(np.max(np.abs(variations[face, :, channel]))) + 0.001
        positive_row = 6 + 2 * index
        negative_row = positive_row + 1
        view_weight[positive_row, 6 + index] = 1.0
        view_weight[negative_row, 6 + index] = -1.0
        view_weight[positive_row, face] = bound
        view_weight[negative_row, face] = bound
        view_bias[positive_row] = -bound
        view_bias[negative_row] = -bound
        rgb_weight[channel, positive_row] = 1.0
        rgb_weight[channel, negative_row] = -1.0

    # Unused positional frequencies and direction inputs retain zero weights.
    return state
