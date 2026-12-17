import numpy as np
import scipy.ndimage as ndi


def _weights():
    w = {}
    for i, n in enumerate((63, 128, 128, 128)):
        w['pts_linears.%d.weight' % i] = np.zeros((128, n), np.float32)
        w['pts_linears.%d.bias' % i] = np.zeros(128, np.float32)
    for name, shape in (('alpha_linear', (1, 128)),
                        ('feature_linear', (128, 128)),
                        ('views_linears.0', (64, 155)),
                        ('rgb_linear', (3, 64))):
        w[name + '.weight'] = np.zeros(shape, np.float32)
        w[name + '.bias'] = np.zeros(shape[0], np.float32)
    return w


def _project(p, camera, intrinsic):
    # Row-vector equivalent of R.T @ (p - t), with no inverse.
    local = (p - camera[:3, 3]) @ camera[:3, :3]
    depth = -local[:, 2]
    den = np.maximum(depth, 1.0e-10)
    u = intrinsic[0, 0] * local[:, 0] / den + intrinsic[0, 2]
    v = -intrinsic[1, 1] * local[:, 1] / den + intrinsic[1, 2]
    return u, v, depth


def _prepare(images, cameras, intrinsics):
    fields, samples = [], []
    lower = np.full(3, -np.inf)
    upper = np.full(3, np.inf)
    for image, camera, intrinsic in zip(images, cameras, intrinsics):
        im = image.astype(np.float32)
        border = np.concatenate((im[0], im[-1], im[:, 0], im[:, -1]), axis=0)
        background = np.median(border, axis=0)
        mask = np.max(np.abs(im - background), axis=2) > 10.0
        mask = ndi.binary_closing(mask, structure=np.ones((3, 3), bool))
        labels, count = ndi.label(mask)
        if count == 0:
            return None
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        mask = ndi.binary_fill_holes(labels == np.argmax(sizes))
        signed = ndi.distance_transform_edt(mask) - ndi.distance_transform_edt(~mask)
        fields.append(signed.astype(np.float32))
        samples.append(im[::6, ::6][mask[::6, ::6]])
        vv, uu = np.nonzero(mask)
        us = (max(0.0, float(uu.min()) - 2.0),
              min(float(im.shape[1] - 1), float(uu.max()) + 2.0))
        vs = (max(0.0, float(vv.min()) - 2.0),
              min(float(im.shape[0] - 1), float(vv.max()) + 2.0))
        rays = np.array([[(u - intrinsic[0, 2]) / intrinsic[0, 0],
                          -(v - intrinsic[1, 2]) / intrinsic[1, 1], -1.0]
                         for u in us for v in vs], np.float64)
        rays = rays @ camera[:3, :3].T
        corners = np.concatenate((camera[:3, 3] + 2.0 * rays,
                                  camera[:3, 3] + 6.0 * rays), axis=0)
        lower = np.maximum(lower, corners.min(axis=0))
        upper = np.minimum(upper, corners.max(axis=0))
    fallback = np.median(np.concatenate(samples, axis=0), axis=0) / 255.0
    return fields, lower, upper, fallback


def _carve(lower, upper, resolution, cameras, intrinsics, fields):
    step = float(np.max(upper - lower)) / float(resolution)
    shape = np.maximum(2, np.ceil((upper - lower) / step).astype(np.int64))
    axes = [lower[j] + (np.arange(int(shape[j])) + 0.5) * step for j in range(3)]
    total = int(np.prod(shape))
    alive = np.arange(total, dtype=np.int64)
    stride = int(shape[1] * shape[2])
    nz = int(shape[2])
    for camera, intrinsic, field in zip(cameras, intrinsics, fields):
        if alive.size == 0:
            break
        survivors = []
        for start in range(0, alive.size, 131072):
            ids = alive[start:start + 131072]
            ix = ids // stride
            iy = (ids // nz) % int(shape[1])
            iz = ids % nz
            p = np.column_stack((axes[0][ix], axes[1][iy], axes[2][iz]))
            u, v, depth = _project(p, camera, intrinsic)
            ok = ((depth >= 2.0) & (depth <= 6.0) &
                  (u >= 0.0) & (u <= field.shape[1] - 1) &
                  (v >= 0.0) & (v <= field.shape[0] - 1))
            candidates = np.flatnonzero(ok)
            if candidates.size:
                distance = ndi.map_coordinates(
                    field, np.vstack((v[candidates], u[candidates])),
                    order=1, mode='constant', cval=-10000.0, prefilter=False)
                ok[candidates] = distance >= -0.75
            survivors.append(ids[ok])
        alive = np.concatenate(survivors)
    occupied = np.zeros(total, bool)
    occupied[alive] = True
    return occupied.reshape(tuple(int(n) for n in shape)), axes, step


def _occupied_bounds(occupied, axes, step):
    ids = np.nonzero(occupied)
    lo = np.array([axes[j][ids[j].min()] - 0.5 * step for j in range(3)])
    hi = np.array([axes[j][ids[j].max()] + 0.5 * step for j in range(3)])
    return lo, hi


def _pixel_colors(queries, normals, surface, images, cameras,
                  intrinsics, fields, step, fallback):
    normals = normals / np.maximum(np.sqrt(np.sum(normals * normals, axis=1)), 1.0e-12)[:, None]
    count = len(queries)
    values = np.zeros((len(images), count, 3), np.float32)
    weights = np.zeros((len(images), count), np.float64)
    for vi, (image, camera, intrinsic, field) in enumerate(zip(images, cameras, intrinsics, fields)):
        height, width = image.shape[:2]
        u, v, depth = _project(surface, camera, intrinsic)
        valid = ((depth > 0.0) & (u >= 0.0) & (u < width - 1) &
                 (v >= 0.0) & (v < height - 1))
        ui = np.floor(u[valid] + 0.5).astype(np.int64)
        vv = np.floor(v[valid] + 0.5).astype(np.int64)
        nearest = np.full(height * width, np.inf, np.float32)
        np.minimum.at(nearest, vv * width + ui, depth[valid].astype(np.float32))
        nearest = ndi.minimum_filter(nearest.reshape(height, width), size=5,
                                     mode='constant', cval=np.inf)
        qu, qv, qdepth = _project(queries, camera, intrinsic)
        valid = ((qdepth > 0.0) & (qu >= 0.0) & (qu <= width - 1) &
                 (qv >= 0.0) & (qv <= height - 1))
        su = np.clip(qu, 0.0, width - 1.0)
        sv = np.clip(qv, 0.0, height - 1.0)
        coordinates = np.vstack((sv, su))
        coverage = ndi.map_coordinates(field, coordinates, order=1,
                                       mode='nearest', prefilter=False)
        depth_limit = nearest[np.rint(sv).astype(np.int64), np.rint(su).astype(np.int64)]
        toward_camera = camera[:3, 3] - queries
        toward_camera /= np.maximum(np.sqrt(np.sum(toward_camera ** 2, axis=1)), 1.0e-12)[:, None]
        facing = np.maximum(np.sum(normals * toward_camera, axis=1), 0.0)
        visible = valid & (coverage > 0.0) & (qdepth <= depth_limit + 3.0 * step)
        weights[vi] = visible * facing ** 3 * np.clip(coverage / 2.0, 0.0, 1.0)
        for channel in range(3):
            values[vi, :, channel] = ndi.map_coordinates(
                image[:, :, channel].astype(np.float32), coordinates,
                order=1, mode='nearest', prefilter=False) / 255.0
    result = np.tile(fallback, (count, 1)).astype(np.float64)
    for qi in range(count):
        weight = weights[:, qi]
        total = float(weight.sum())
        if total <= 1.0e-10:
            continue
        for channel in range(3):
            order = np.argsort(values[:, qi, channel], kind='stable')
            cumulative = np.cumsum(weight[order])
            index = min(int(np.searchsorted(cumulative, 0.5 * total)), len(order) - 1)
            result[qi, channel] = values[order[index], qi, channel]
    return np.clip(result, 0.025, 0.975)


def _logit(rgb):
    rgb = np.clip(rgb, 0.025, 0.975)
    return np.log(rgb / (1.0 - rgb))


def build(images, cameras, intrinsics):
    images = np.asarray(images)
    cameras = np.asarray(cameras, np.float64)
    intrinsics = np.asarray(intrinsics, np.float64)
    result = _weights()
    if len(images) == 0:
        return result
    prepared = _prepare(images, cameras, intrinsics)
    if prepared is None:
        return result
    fields, initial_lo, initial_hi, fallback = prepared
    if np.any(initial_hi <= initial_lo):
        return result

    # Fixed coarse geometric localization followed by fixed fine carving.
    coarse, coarse_axes, coarse_step = _carve(
        initial_lo, initial_hi, 64, cameras, intrinsics, fields)
    if not coarse.any():
        return result
    clo, chi = _occupied_bounds(coarse, coarse_axes, coarse_step)
    lo = np.maximum(initial_lo, clo - 3.0 * coarse_step)
    hi = np.minimum(initial_hi, chi + 3.0 * coarse_step)
    occupied, axes, step = _carve(lo, hi, 224, cameras, intrinsics, fields)
    if not occupied.any():
        return result
    world_lo, world_hi = _occupied_bounds(occupied, axes, step)
    span = world_hi - world_lo

    # Choose a coordinate axis for interval descriptions; world coordinates
    # themselves are never transformed or changed.
    a = int(np.argmin(span[:2]))
    b = 1 - a
    occupied = np.transpose(occupied, (a, b, 2))
    ax, by, zz = axes[a], axes[b], axes[2]
    yz = occupied.any(axis=0)
    first = np.argmax(occupied, axis=0)
    last = len(ax) - 1 - np.argmax(occupied[::-1], axis=0)
    lower_x = ax[first] - 0.5 * step
    upper_x = ax[last] + 0.5 * step
    nearest_yz = ndi.distance_transform_edt(~yz, return_distances=False, return_indices=True)
    lower_fill = lower_x[nearest_yz[0], nearest_yz[1]]
    upper_fill = upper_x[nearest_yz[0], nearest_yz[1]]

    # An observed depth discontinuity receives two adjacent interpolation knots.
    thickness = np.zeros(len(zz), np.float64)
    for zi in range(len(zz)):
        column = yz[:, zi]
        if column.any():
            thickness[zi] = np.quantile((upper_x - lower_x)[column, zi], 0.8)
    thickness = ndi.median_filter(thickness, size=3, mode='nearest')
    midpoint_z = 0.5 * (zz[:-1] + zz[1:])
    eligible = ((midpoint_z > world_lo[2] + 0.10 * span[2]) &
                (midpoint_z < world_hi[2] - 0.12 * span[2]))
    if eligible.any():
        edge = int(np.argmax(np.where(eligible, np.abs(np.diff(thickness)), -1.0)))
    else:
        edge = max(0, min(len(zz) - 2, len(zz) // 3))
    split = float(midpoint_z[edge])
    anchors = np.array([zz[edge], zz[edge + 1]])
    regular_z = np.linspace(world_lo[2] - step, world_hi[2] + step, 6)
    regular_z = [v for v in regular_z if np.min(np.abs(anchors - v)) > 0.25 * step]
    zknots = np.unique(np.concatenate((np.asarray(regular_z), anchors)))
    yknots = np.linspace(world_lo[b], world_hi[b], 11)
    ny, nz = len(yknots), len(zknots)
    gy, gz = np.meshgrid(yknots, zknots, indexing='ij')
    sample_coordinates = np.vstack(((gy.ravel() - by[0]) / step,
                                    (gz.ravel() - zz[0]) / step))
    lower_nodes = ndi.map_coordinates(lower_fill, sample_coordinates, order=1,
                                      mode='nearest', prefilter=False)
    upper_nodes = ndi.map_coordinates(upper_fill, sample_coordinates, order=1,
                                      mode='nearest', prefilter=False)

    # A separate, finer outline avoids spending the surface grid on the crest.
    valid_y = yz.any(axis=1)
    low_z = zz[np.argmax(yz, axis=1)] - 0.5 * step
    high_z = zz[len(zz) - 1 - np.argmax(yz[:, ::-1], axis=1)] + 0.5 * step
    outline_knots = np.linspace(world_lo[b], world_hi[b], 64)
    outline_low = np.interp(outline_knots, by[valid_y], low_z[valid_y])
    outline_high = np.interp(outline_knots, by[valid_y], high_z[valid_y])

    upper_region = yz & (zz[None, :] > split + 0.12 * span[2])
    if not upper_region.any():
        upper_region = yz
    back_mid = float(np.median((0.5 * (lower_x + upper_x))[upper_region]))
    front_sign = 1.0 if back_mid < 0.5 * (world_lo[a] + world_hi[a]) else -1.0
    smin = front_sign * back_mid
    smax = max(front_sign * world_lo[a], front_sign * world_hi[a])
    if smax - smin < 2.0 * step:
        smin = min(front_sign * world_lo[a], front_sign * world_hi[a])
    xknots = np.linspace(smin, smax, 3)
    nx = len(xknots)

    # Surface color samples at the interpolation nodes.
    iy = np.clip(np.rint(sample_coordinates[0]).astype(np.int64), 0, len(by) - 1)
    iz = np.clip(np.rint(sample_coordinates[1]).astype(np.int64), 0, len(zz) - 1)
    sy, sz = nearest_yz[0, iy, iz], nearest_yz[1, iy, iz]
    nmain = ny * nz
    upper_points = np.zeros((nmain, 3), np.float64)
    lower_points = np.zeros_like(upper_points)
    upper_points[:, a] = upper_x[sy, sz] - 0.5 * step
    lower_points[:, a] = lower_x[sy, sz] + 0.5 * step
    upper_points[:, b] = lower_points[:, b] = by[sy]
    upper_points[:, 2] = lower_points[:, 2] = zz[sz]
    uy, uz = np.gradient(upper_fill, step, step)
    ly, lz = np.gradient(lower_fill, step, step)
    upper_normals = np.zeros_like(upper_points)
    lower_normals = np.zeros_like(lower_points)
    upper_normals[:, a] = 1.0
    upper_normals[:, b] = -uy[sy, sz]
    upper_normals[:, 2] = -uz[sy, sz]
    lower_normals[:, a] = -1.0
    lower_normals[:, b] = ly[sy, sz]
    lower_normals[:, 2] = lz[sy, sz]
    if front_sign > 0.0:
        front_points, front_normals = upper_points, upper_normals
        back_points, back_normals = lower_points, lower_normals
    else:
        front_points, front_normals = lower_points, lower_normals
        back_points, back_normals = upper_points, upper_normals

    xy = occupied.any(axis=2)
    top_index = len(zz) - 1 - np.argmax(occupied[:, :, ::-1], axis=2)
    top_height = zz[top_index]
    seat_mask = xy & (np.abs(top_height - split) < 0.12 * span[2])
    if not seat_mask.any():
        seat_mask = xy
    nearest_seat = ndi.distance_transform_edt(~seat_mask, return_distances=False, return_indices=True)
    gs, gt = np.meshgrid(xknots, yknots, indexing='ij')
    tx = np.clip(np.rint((front_sign * gs.ravel() - ax[0]) / step).astype(np.int64), 0, len(ax) - 1)
    ty = np.clip(np.rint((gt.ravel() - by[0]) / step).astype(np.int64), 0, len(by) - 1)
    sx, sy_top = nearest_seat[0, tx, ty], nearest_seat[1, tx, ty]
    top_points = np.zeros((nx * ny, 3), np.float64)
    top_points[:, a] = ax[sx]
    top_points[:, b] = by[sy_top]
    top_points[:, 2] = zz[top_index[sx, sy_top]]
    top_normals = np.zeros_like(top_points)
    top_normals[:, 2] = 1.0

    boundary = occupied & ~ndi.binary_erosion(occupied)
    ids = np.nonzero(boundary)
    surface = np.zeros((len(ids[0]), 3), np.float64)
    surface[:, a] = ax[ids[0]]
    surface[:, b] = by[ids[1]]
    surface[:, 2] = zz[ids[2]]
    colors = _pixel_colors(
        np.concatenate((front_points, back_points, top_points)),
        np.concatenate((front_normals, back_normals, top_normals)),
        surface, images, cameras, intrinsics, fields, step, fallback)
    base = _logit(fallback)
    front_color = _logit(colors[:nmain]) - base
    back_color = _logit(colors[nmain:2 * nmain]) - base
    top_color = _logit(colors[2 * nmain:]) - base

    W = [result['pts_linears.%d.weight' % i] for i in range(4)]
    B = [result['pts_linears.%d.bias' % i] for i in range(4)]

    # Layer 1: signed world coordinates and spline hinges. q = XYZ / 10.
    for axis in range(3):
        W[0][2 * axis, axis] = 10.0
        W[0][2 * axis + 1, axis] = -10.0
    first_count = 6
    hinge_cache = {}

    def coordinate(axis, sign=1.0):
        c = np.zeros(128, np.float64)
        c[2 * axis] = sign
        c[2 * axis + 1] = -sign
        return c

    def hinge(axis, sign, knot):
        nonlocal first_count
        key = (int(axis), float(sign), float(knot))
        if key not in hinge_cache:
            index = first_count
            first_count += 1
            if first_count > 128:
                raise ValueError('Analytic layer 1 capacity exceeded')
            W[0][index, axis] = 10.0 * sign
            B[0][index] = -knot
            hinge_cache[key] = index
        return hinge_cache[key]

    def spline(axis, sign, knots, values):
        slopes = np.diff(values) / np.diff(knots)
        c = slopes[0] * coordinate(axis, sign)
        bias = float(values[0] - slopes[0] * knots[0])
        for j in range(1, len(knots) - 1):
            c[hinge(axis, sign, knots[j])] += slopes[j] - slopes[j - 1]
        return c, bias

    cu, bu = spline(b, 1.0, yknots, np.arange(ny, dtype=np.float64))
    cv, bv = spline(2, 1.0, zknots, np.arange(nz, dtype=np.float64))
    cs, bs = spline(a, front_sign, xknots, np.arange(nx, dtype=np.float64))
    ctop, btop = spline(b, 1.0, outline_knots, outline_high)
    cbottom, bbottom = spline(b, 1.0, outline_knots, outline_low)

    # Layer 2: absolute affine coordinates for exact triangular hat functions.
    second_count = 0

    def second(c, bias):
        nonlocal second_count
        index = second_count
        second_count += 1
        if second_count > 128:
            raise ValueError('Analytic layer 2 capacity exceeded')
        W[1][index] = c
        B[1][index] = bias
        return index

    def absolute(c, bias):
        return (second(c, bias), second(-c, -bias))

    au = [absolute(cu, bu - i) for i in range(ny)]
    av = [absolute(cv, bv - j) for j in range(nz)]
    auv = {k: absolute(cu - cv, bu - bv - k) for k in range(-(nz - 1), ny)}
    ass = [absolute(cs, bs - i) for i in range(nx)]
    asu = {k: absolute(cs - cu, bs - bu - k) for k in range(-(ny - 1), nx)}
    coord2 = []
    for j in range(6):
        c = np.zeros(128)
        c[j] = 1.0
        coord2.append(second(c, 0.0))
    outside_top = second(coordinate(2) - ctop, -btop)
    outside_bottom = second(cbottom - coordinate(2), bbottom)

    # Layer 3: a nodal partition of unity and geometric outline violations.
    third_count = 0

    def third(c, bias):
        nonlocal third_count
        index = third_count
        third_count += 1
        if third_count > 128:
            raise ValueError('Analytic layer 3 capacity exceeded')
        W[2][index] = c
        B[2][index] = bias
        return index

    def hat(p, q, r):
        c = np.zeros(128)
        for pair in (p, q, r):
            c[pair[0]] -= 0.5
            c[pair[1]] -= 0.5
        return third(c, 1.0)

    main_hats = [hat(au[i], av[j], auv[i - j]) for i in range(ny) for j in range(nz)]
    top_hats = [hat(ass[i], au[j], asu[i - j]) for i in range(nx) for j in range(ny)]
    coord3 = []
    for old in coord2:
        c = np.zeros(128)
        c[old] = 1.0
        coord3.append(third(c, 0.0))
    c = np.zeros(128)
    c[outside_top] = c[outside_bottom] = 1.0
    outline_violation = third(c, 0.0)

    # Layer 4: interval intersection, interpolated colors, and color-region gates.
    fourth_count = 0

    def fourth(c, bias):
        nonlocal fourth_count
        index = fourth_count
        fourth_count += 1
        if fourth_count > 128:
            raise ValueError('Analytic layer 4 capacity exceeded')
        W[3][index] = c
        B[3][index] = bias
        return index

    def world_coordinate(axis, sign=1.0):
        c = np.zeros(128)
        c[coord3[2 * axis]] = sign
        c[coord3[2 * axis + 1]] = -sign
        return c

    density_terms = []
    c = -world_coordinate(a)
    c[main_hats] += lower_nodes
    density_terms.append(fourth(c, 0.0))
    c = world_coordinate(a)
    c[main_hats] -= upper_nodes
    density_terms.append(fourth(c, 0.0))
    c = np.zeros(128)
    c[outline_violation] = 1.0
    density_terms.append(fourth(c, 0.0))
    density_terms.append(fourth(-world_coordinate(b), world_lo[b]))
    density_terms.append(fourth(world_coordinate(b), -world_hi[b]))

    shift = 8.0

    def color_features(hats, nodal_colors):
        output = []
        for channel in range(3):
            c = np.zeros(128)
            c[hats] = nodal_colors[:, channel]
            output.append(fourth(c, shift))
        return output

    front_features = color_features(main_hats, front_color)
    back_features = color_features(main_hats, back_color)
    top_features = color_features(top_hats, top_color)
    front_penalty = fourth(-world_coordinate(a, front_sign), front_sign * back_mid)
    back_penalty = fourth(world_coordinate(a, front_sign), -front_sign * back_mid)
    band_low = float(zz[edge] - 2.0 * step)
    band_high = float(zz[edge + 1] + 2.0 * step)
    below_penalty = fourth(world_coordinate(2), -band_low)
    above_penalty = fourth(-world_coordinate(2), band_high)
    top_low_penalty = fourth(-world_coordinate(2), band_low)
    top_high_penalty = fourth(world_coordinate(2), -band_high)

    sigma = 200.0
    softness = max(0.6 * step, 0.002)
    result['alpha_linear.bias'][0] = sigma
    result['alpha_linear.weight'][0, density_terms] = -sigma / softness
    result['feature_linear.weight'][:] = np.eye(128, dtype=np.float32)

    # Compact ReLU gates select direct color interpolants. Direction weights
    # remain zero, giving a deterministic view-independent radiance estimate.
    view_w = result['views_linears.0.weight']
    view_b = result['views_linears.0.bias']
    rgb_w = result['rgb_linear.weight']
    result['rgb_linear.bias'][:] = base
    gate_scale = shift / max(0.65 * step, 0.002)
    branches = ((back_features, [back_penalty]),
                (front_features, [front_penalty, below_penalty]),
                (front_features, [front_penalty, above_penalty]),
                (top_features, [front_penalty, top_low_penalty, top_high_penalty]))
    vi = 0
    for features, penalties in branches:
        for channel in range(3):
            view_w[vi, features[channel]] = 1.0
            view_w[vi, penalties] = -gate_scale
            rgb_w[channel, vi] = 1.0
            vi += 1
        view_w[vi, penalties] = -gate_scale
        view_b[vi] = shift
        rgb_w[:, vi] = -1.0
        vi += 1
    return result
