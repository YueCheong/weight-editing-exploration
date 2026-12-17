import numpy as np
import scipy.ndimage as ndi


def _parameters(base):
    out = {}
    for i in range(4):
        n = 63 if i == 0 else 128
        out['pts_linears.%d.weight' % i] = np.zeros((128, n), np.float64)
        out['pts_linears.%d.bias' % i] = np.zeros(128, np.float64)
    out['alpha_linear.weight'] = np.zeros((1, 128), np.float64)
    out['alpha_linear.bias'] = np.zeros(1, np.float64)
    out['feature_linear.weight'] = np.zeros((128, 128), np.float64)
    out['feature_linear.bias'] = np.zeros(128, np.float64)
    out['views_linears.0.weight'] = np.zeros((64, 155), np.float64)
    out['views_linears.0.bias'] = np.zeros(64, np.float64)
    out['rgb_linear.weight'] = np.zeros((3, 64), np.float64)
    out['rgb_linear.bias'] = np.log(base / (1.0 - base))
    return out


def _finish(parameters):
    return {name: np.asarray(value, dtype=np.float32)
            for name, value in parameters.items()}


def _segment(images):
    records = []
    medians = []
    structure = np.ones((3, 3), bool)
    for i in range(len(images)):
        im = images[i]
        border = np.concatenate((im[:4].reshape(-1, 3),
                                 im[-4:].reshape(-1, 3),
                                 im[:, :4].reshape(-1, 3),
                                 im[:, -4:].reshape(-1, 3)), axis=0)
        bg = np.median(border, axis=0)
        difference = np.max(np.abs(im.astype(np.float32) - bg), axis=2)
        mask = ndi.binary_closing(difference > 9.0, structure=structure)
        labels, count = ndi.label(mask, structure=structure)
        if count == 0:
            continue
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        keep = sizes >= max(12, int(0.002 * sizes.max()))
        keep[0] = False
        mask = keep[labels]
        if not mask.any():
            continue
        holes = ndi.binary_fill_holes(mask) & ~mask
        hole_labels, hole_count = ndi.label(holes)
        if hole_count:
            hole_sizes = np.bincount(hole_labels.ravel())
            small = hole_sizes <= 512
            small[0] = False
            mask = mask | small[hole_labels]
        inside = ndi.distance_transform_edt(mask).astype(np.float32)
        outside = ndi.distance_transform_edt(~mask).astype(np.float32)
        signed = inside - outside
        records.append((i, mask, inside, signed))
        medians.append(np.median(im[mask].astype(np.float64) / 255.0, axis=0))
    if medians:
        base = np.clip(np.median(np.asarray(medians), axis=0), 0.03, 0.97)
    else:
        base = np.full(3, 0.8, np.float64)
    return records, base


def _bounds(records, cameras, intrinsics):
    lows = []
    highs = []
    for i, mask, inside, signed in records:
        vv, uu = np.nonzero(mask)
        u0, u1 = float(uu.min()) - 2.0, float(uu.max()) + 2.0
        v0, v1 = float(vv.min()) - 2.0, float(vv.max()) + 2.0
        uv = np.array([[u0, v0], [u0, v1], [u1, v0], [u1, v1]])
        K = intrinsics[i]
        rays = np.column_stack(((uv[:, 0] - K[0, 2]) / K[0, 0],
                                -(uv[:, 1] - K[1, 2]) / K[1, 1],
                                -np.ones(4)))
        rotation = cameras[i, :3, :3]
        origin = cameras[i, :3, 3]
        directions = rays @ rotation.T
        vertices = np.concatenate((origin + 2.0 * directions,
                                   origin + 6.0 * directions), axis=0)
        lows.append(vertices.min(axis=0))
        highs.append(vertices.max(axis=0))
    lo = np.max(np.asarray(lows), axis=0)
    hi = np.min(np.asarray(highs), axis=0)
    if np.any(hi <= lo):
        lo = np.min(np.asarray(lows), axis=0)
        hi = np.max(np.asarray(highs), axis=0)
    padding = 0.015 * (hi - lo) + 0.01
    return lo - padding, hi + padding


def _grid(lo, hi, resolution):
    step = float(np.max(hi - lo)) / float(resolution)
    step = max(step, 1e-5)
    shape = tuple(np.maximum(3, np.ceil((hi - lo) / step).astype(np.int64)))
    indices = np.indices(shape, dtype=np.float32).reshape(3, -1).T
    points = lo[None, :] + (indices.astype(np.float64) + 0.5) * step
    return points, shape, step


def _project(points, camera, intrinsic):
    # For row vectors, multiplication by R is the rigid inverse rotation.
    local = (points - camera[:3, 3]) @ camera[:3, :3]
    depth = -local[:, 2]
    safe = np.maximum(depth, 1e-9)
    u = intrinsic[0, 0] * local[:, 0] / safe + intrinsic[0, 2]
    v = intrinsic[1, 2] - intrinsic[1, 1] * local[:, 1] / safe
    return depth, u, v


def _carve(points, step, records, cameras, intrinsics):
    active = np.arange(len(points), dtype=np.int64)
    for i, mask, inside, signed in records:
        if len(active) == 0:
            break
        depth, u, v = _project(points[active], cameras[i], intrinsics[i])
        distance = ndi.map_coordinates(signed, [v, u], order=1,
                                       mode='constant', cval=-10000.0,
                                       prefilter=False)
        focal = max(intrinsics[i, 0, 0], intrinsics[i, 1, 1])
        slack = 0.6 + 0.55 * step * focal / np.maximum(depth, 1e-9)
        keep = ((depth >= 2.0) & (depth <= 6.0) &
                (distance >= -slack))
        active = active[keep]
    return active


def _partition(points, step, limit=120):
    def node(ids):
        lo = points[ids].min(axis=0)
        hi = points[ids].max(axis=0)
        score = float(np.prod(hi - lo + step)) if len(ids) > 1 else -1.0
        return [ids, lo, hi, score]

    nodes = [node(np.arange(len(points), dtype=np.int64))]
    while len(nodes) < limit:
        j = max(range(len(nodes)), key=lambda a: nodes[a][3])
        ids, lo, hi, score = nodes[j]
        if score <= 0.0:
            break
        axis = int(np.argmax(hi - lo))
        midpoint = 0.5 * (lo[axis] + hi[axis])
        left = points[ids, axis] <= midpoint
        if left.all() or not left.any():
            nodes[j][3] = -1.0
            continue
        nodes[j] = node(ids[left])
        nodes.append(node(ids[~left]))
    labels = np.empty(len(points), dtype=np.int32)
    for j, entry in enumerate(nodes):
        labels[entry[0]] = j
    return nodes, labels


def _colors(images, records, cameras, intrinsics, occupancy,
            occupied_ids, points, labels, count, step, base):
    boundary = occupancy & ~ndi.binary_erosion(
        occupancy, structure=np.ones((3, 3, 3), bool), border_value=0)
    local_surface = np.flatnonzero(boundary.ravel()[occupied_ids])
    if len(local_surface) == 0:
        return np.repeat(base[None, :], count, axis=0)
    flat_surface = occupied_ids[local_surface]
    surface_points = points[local_surface]
    surface_labels = labels[local_surface]
    smooth = ndi.gaussian_filter(occupancy.astype(np.float32), 1.0)
    gradient = np.gradient(smooth, step)
    normals = np.column_stack([-g.ravel()[flat_surface] for g in gradient])
    normals /= np.maximum(np.sqrt(np.sum(normals * normals, axis=1,
                                        keepdims=True)), 1e-10)
    del gradient, smooth
    view_colors = np.full((len(records), count, 3), np.nan, np.float64)
    height, width = images.shape[1:3]
    for ri, record in enumerate(records):
        i, mask, inside, signed = record
        depth, u, v = _project(surface_points, cameras[i], intrinsics[i])
        valid = ((depth > 0.0) & (u >= 0.0) & (u <= width - 1.0) &
                 (v >= 0.0) & (v <= height - 1.0))
        iu = np.clip(np.rint(u), 0, width - 1).astype(np.int64)
        iv = np.clip(np.rint(v), 0, height - 1).astype(np.int64)
        zbuffer = np.full(height * width, np.inf, np.float64)
        np.minimum.at(zbuffer, iv[valid] * width + iu[valid], depth[valid])
        zbuffer = ndi.minimum_filter(zbuffer.reshape(height, width), size=3,
                                     mode='constant', cval=np.inf)
        toward_camera = cameras[i, :3, 3] - surface_points
        toward_camera /= np.maximum(np.sqrt(np.sum(toward_camera ** 2,
                                                   axis=1, keepdims=True)), 1e-10)
        cosine = np.sum(toward_camera * normals, axis=1)
        interior = ndi.map_coordinates(inside, [v, u], order=1,
                                       mode='constant', cval=0.0,
                                       prefilter=False)
        visible = (valid & (cosine > 0.06) & (interior > 1.25) &
                   (depth <= zbuffer[iv, iu] + 2.0 * step + 0.003))
        selected = np.flatnonzero(visible)
        if len(selected) == 0:
            continue
        weights = cosine[selected].astype(np.float64) ** 2
        region = surface_labels[selected]
        sums = np.bincount(region, weights=weights, minlength=count)
        useful = sums > 1e-5
        im = images[i].astype(np.float32) / 255.0
        for channel in range(3):
            values = ndi.map_coordinates(im[:, :, channel],
                                         [v[selected], u[selected]], order=1,
                                         mode='nearest', prefilter=False)
            totals = np.bincount(region, weights=weights * values,
                                 minlength=count)
            view_colors[ri, useful, channel] = totals[useful] / sums[useful]
    colors = np.repeat(base[None, :], count, axis=0)
    for j in range(count):
        available = np.isfinite(view_colors[:, j, 0])
        if available.any():
            colors[j] = np.median(view_colors[available, j], axis=0)
    return np.clip(colors, 0.015, 0.985)


def _add_cosine(row, axis, level, coefficient, phase):
    # Encoding: raw XYZ/10, then sin and cos triplets at each power of two.
    row[3 + 6 * level + axis] += coefficient * np.sin(phase)
    row[6 + 6 * level + axis] += coefficient * np.cos(phase)


def build(images, cameras, intrinsics):
    images = np.asarray(images, dtype=np.uint8)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    if images.ndim != 4 or images.shape[1:] != (400, 400, 3):
        raise ValueError('Expected images with shape (V,400,400,3).')
    if cameras.shape != (len(images), 4, 4):
        raise ValueError('Invalid camera array shape.')
    if intrinsics.shape != (len(images), 3, 3):
        raise ValueError('Invalid intrinsics array shape.')

    records, base = _segment(images)
    parameters = _parameters(base)
    if not records:
        return _finish(parameters)
    lo, hi = _bounds(records, cameras, intrinsics)

    # Two prescribed geometric sampling resolutions; no rendered candidates.
    coarse, coarse_shape, coarse_step = _grid(lo, hi, 64)
    coarse_ids = _carve(coarse, coarse_step, records, cameras, intrinsics)
    if len(coarse_ids):
        lo = coarse[coarse_ids].min(axis=0) - 2.0 * coarse_step
        hi = coarse[coarse_ids].max(axis=0) + 2.0 * coarse_step
    del coarse, coarse_ids
    grid, shape, step = _grid(lo, hi, 144)
    occupied_ids = _carve(grid, step, records, cameras, intrinsics)
    if len(occupied_ids) == 0:
        return _finish(parameters)
    occupancy = np.zeros(shape, bool)
    occupancy.ravel()[occupied_ids] = True
    points = grid[occupied_ids]
    del grid
    nodes, labels = _partition(points, step, 120)
    count = len(nodes)
    colors = _colors(images, records, cameras, intrinsics, occupancy,
                     occupied_ids, points, labels, count, step, base)

    domain_lo = points.min(axis=0) - step
    domain_hi = points.max(axis=0) + step
    widths = np.maximum(domain_hi - domain_lo, 4.0 * step)
    levels = np.floor(np.log2(20.0 * np.pi / (1.8 * widths))).astype(int)
    levels = np.clip(levels, 0, 8)
    frequencies = np.power(2.0, levels) / 10.0
    W0 = parameters['pts_linears.0.weight']
    b0 = parameters['pts_linears.0.bias']
    sigmas = np.empty(count, np.float64)

    for j, entry in enumerate(nodes):
        ids, cell_lo, cell_hi, score = entry
        center = 0.5 * (cell_lo + cell_hi)
        radius = 0.5 * (cell_hi - cell_lo) + 0.65 * step
        radius = np.maximum(radius, 0.65 * step)
        # Quartic coordinates make broad cells less spherical. Thin axes use
        # quadratic coordinates to avoid cancellation in float32 arithmetic.
        powers = np.where(frequencies * radius >= 0.20, 2, 1)
        denominators = np.maximum(1.0 - np.cos(frequencies * radius), 1e-12)
        farthest_corner = np.abs(points[ids] - center) + 0.5 * step
        terms = ((1.0 - np.cos(farthest_corner * frequencies)) /
                 denominators) ** powers
        bound = 1.04 * max(1.0, float(np.max(np.sum(terms, axis=1))))
        b0[j] = 1.0
        for axis in range(3):
            level = int(levels[axis])
            phase = frequencies[axis] * center[axis]
            coefficient = 1.0 / (bound * denominators[axis] ** powers[axis])
            if powers[axis] == 1:
                b0[j] -= coefficient
                _add_cosine(W0[j], axis, level, coefficient, phase)
            else:
                # (1-cos(t))^2 = 1.5 - 2*cos(t) + 0.5*cos(2*t).
                b0[j] -= 1.5 * coefficient
                _add_cosine(W0[j], axis, level, 2.0 * coefficient, phase)
                _add_cosine(W0[j], axis, level + 1,
                            -0.5 * coefficient, 2.0 * phase)
        sigmas[j] = 10.0 / max(2.0 * float(radius.min()), 0.05)

    # Six world-space planes suppress periodic copies outside the object box.
    for axis in range(3):
        low_channel = 120 + 2 * axis
        high_channel = low_channel + 1
        W0[low_channel, axis] = -10.0
        b0[low_channel] = domain_lo[axis]
        W0[high_channel, axis] = 10.0
        b0[high_channel] = -domain_hi[axis]
    W1 = parameters['pts_linears.1.weight']
    W2 = parameters['pts_linears.2.weight']
    b2 = parameters['pts_linears.2.bias']
    W3 = parameters['pts_linears.3.weight']
    b3 = parameters['pts_linears.3.bias']
    gate_strength = 4096.0 / max(float(widths.max()), 1e-5)
    for j in range(count):
        W1[j, j] = 1.0
        W1[j, 120:126] = -gate_strength
        W2[j, j] = -8.0
        b2[j] = 1.0
        W3[j, j] = -1.0
        b3[j] = 1.0
    # The final trunk channels are min(1, 8 * gated_primitive).
    parameters['alpha_linear.weight'][0, :count] = sigmas

    # Six nonnegative sums encode RGB numerators and their complements.
    feature_weight = parameters['feature_linear.weight']
    feature_bias = parameters['feature_linear.bias']
    feature_weight[:3, :count] = colors.T
    feature_weight[3:6, :count] = (1.0 - colors).T
    feature_bias[:3] = 0.08 * base
    feature_bias[3:6] = 0.08 * (1.0 - base)

    # Explicit secant interpolation of the known logarithm function.
    # sigmoid(log(N)-log(M)) = N/(N+M). No data-dependent solve is used.
    knots = np.array([0.002, 0.008, 0.020, 0.050, 0.120, 0.280,
                      0.650, 1.500, 3.500, 8.000, 24.000], np.float64)
    slopes = np.diff(np.log(knots)) / np.diff(knots)
    hinge_coefficients = np.concatenate((slopes[:1], np.diff(slopes)))
    view_weight = parameters['views_linears.0.weight']
    view_bias = parameters['views_linears.0.bias']
    rgb_weight = parameters['rgb_linear.weight']
    parameters['rgb_linear.bias'][:] = 0.0
    for channel in range(6):
        sign = 1.0 if channel < 3 else -1.0
        for k in range(10):
            hidden = 10 * channel + k
            view_weight[hidden, channel] = 1.0
            view_bias[hidden] = -knots[k]
            rgb_weight[channel % 3, hidden] = sign * hinge_coefficients[k]
    return _finish(parameters)
