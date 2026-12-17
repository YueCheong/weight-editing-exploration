import numpy as np
import scipy.ndimage as ndi
import math


def _weights():
    p = {}
    for i in range(4):
        p['pts_linears.%d.weight' % i] = np.zeros((128, 63 if i == 0 else 128), dtype=np.float64)
        p['pts_linears.%d.bias' % i] = np.zeros(128, dtype=np.float64)
    for name, shape in [('alpha_linear', (1, 128)), ('feature_linear', (128, 128)), ('views_linears.0', (64, 155)), ('rgb_linear', (3, 64))]:
        p[name + '.weight'] = np.zeros(shape, dtype=np.float64)
        p[name + '.bias'] = np.zeros(shape[0], dtype=np.float64)
    return p


def _finish(p):
    return {k: v.astype(np.float32) for k, v in p.items()}


def _logit(c):
    c = np.clip(c, 0.01, 0.99)
    return np.log(c) - np.log1p(-c)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _grid(lo, hi, step):
    size = np.maximum(1, np.ceil((hi - lo) / step).astype(np.int64))
    axes = [lo[k] + (np.arange(size[k], dtype=np.float64) + 0.5) * step for k in range(3)]
    return np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1, 3)


def _carve(points, cameras, intrinsics, masks):
    h, w = masks.shape[1:]
    for c, k, mask in zip(cameras, intrinsics, masks):
        if len(points) == 0:
            break
        pc = (points - c[:3, 3]) @ c[:3, :3]
        depth = -pc[:, 2]
        safe = np.maximum(depth, 1e-9)
        u = k[0, 0] * pc[:, 0] / safe + k[0, 2]
        v = -k[1, 1] * pc[:, 1] / safe + k[1, 2]
        valid = (depth >= 2.0) & (depth <= 6.0) & (u >= 0.0) & (u <= w - 1) & (v >= 0.0) & (v <= h - 1)
        inside = ndi.map_coordinates(mask, [v, u], order=1, mode='constant', cval=0.0, prefilter=False)
        points = points[valid & (inside >= 0.35)]
    return points


def _surface(axis, sign, ab, frame, normals, offsets):
    free = [j for j in range(3) if j != axis]
    base = ab[:, :1] * frame[free[0]] + ab[:, 1:] * frame[free[1]]
    a = normals @ frame[axis]
    residual = offsets[None, :] - base @ normals.T
    positive = np.flatnonzero(a > 1e-9)
    negative = np.flatnonzero(a < -1e-9)
    flat = np.flatnonzero(np.abs(a) <= 1e-9)
    upper_values = residual[:, positive] / a[positive][None, :]
    lower_values = residual[:, negative] / a[negative][None, :]
    iu = np.argmin(upper_values, axis=1)
    il = np.argmax(lower_values, axis=1)
    rows = np.arange(len(ab))
    upper = upper_values[rows, iu]
    lower = lower_values[rows, il]
    valid = upper >= lower - 1e-8
    if len(flat):
        valid &= np.all(residual[:, flat] >= -1e-8, axis=1)
    if sign > 0:
        coordinate = upper
        normal = normals[positive[iu]]
    else:
        coordinate = lower
        normal = normals[negative[il]]
    points = base + coordinate[:, None] * frame[axis]
    return points, normal, valid


def _observe(points, normals, valid, images, cameras, intrinsics, distances, fallback):
    total = np.zeros((len(points), 3), dtype=np.float64)
    weight_sum = np.zeros(len(points), dtype=np.float64)
    height, width = images.shape[1:3]
    for im, c, k, distance in zip(images, cameras, intrinsics, distances):
        to_camera = c[:3, 3] - points
        length = np.sqrt(np.sum(to_camera * to_camera, axis=1))
        cosine = np.sum(normals * to_camera, axis=1) / np.maximum(length, 1e-9)
        pc = (points - c[:3, 3]) @ c[:3, :3]
        depth = -pc[:, 2]
        safe = np.maximum(depth, 1e-9)
        u = k[0, 0] * pc[:, 0] / safe + k[0, 2]
        v = -k[1, 1] * pc[:, 1] / safe + k[1, 2]
        visible = valid & (cosine > 0.025) & (depth > 0.0) & (u >= 0.0) & (u <= width - 1) & (v >= 0.0) & (v <= height - 1)
        ids = np.flatnonzero(visible)
        if len(ids) == 0:
            continue
        coords = [v[ids], u[ids]]
        interior = ndi.map_coordinates(distance, coords, order=1, mode='constant', cval=0.0, prefilter=False)
        weights = np.maximum(cosine[ids], 0.0) ** 6 * np.clip(interior / 2.0, 0.0, 1.0) ** 2
        color = np.stack([ndi.map_coordinates(im[:, :, j], coords, output=np.float64, order=1, mode='constant', cval=255.0, prefilter=False) for j in range(3)], axis=1) / 255.0
        total[ids] += weights[:, None] * color
        weight_sum[ids] += weights
    good = valid & (weight_sum > 1e-8)
    result = np.broadcast_to(fallback, (len(points), 3)).copy()
    result[good] = total[good] / weight_sum[good, None]
    return result, good


def _sample_patch(patch, x, y, xgrid, ygrid):
    ix = (np.asarray(x) - xgrid[0]) * (len(xgrid) - 1) / (xgrid[-1] - xgrid[0])
    iy = (np.asarray(y) - ygrid[0]) * (len(ygrid) - 1) / (ygrid[-1] - ygrid[0])
    return np.stack([ndi.map_coordinates(patch[:, :, j], [iy, ix], order=1, mode='nearest', prefilter=False) for j in range(3)], axis=-1)


def build(images, cameras, intrinsics):
    images = np.asarray(images, dtype=np.uint8)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    params = _weights()
    masks = []
    distances = []
    foreground_samples = []
    boxes = []
    for im in images:
        mask = np.min(im, axis=2) < 248
        mask = ndi.binary_closing(mask, structure=np.ones((3, 3), dtype=bool))
        mask = ndi.binary_fill_holes(mask)
        labels, count = ndi.label(mask)
        if count:
            sizes = np.bincount(labels.ravel())
            sizes[0] = 0
            mask = labels == np.argmax(sizes)
        yy, xx = np.nonzero(mask)
        if len(xx) == 0:
            return _finish(params)
        boxes.append((xx.min() - 0.5, xx.max() + 0.5, yy.min() - 0.5, yy.max() + 0.5))
        foreground_samples.append(im[mask][::31].astype(np.float64) / 255.0)
        masks.append(mask.astype(np.float32))
        distances.append(ndi.distance_transform_edt(mask).astype(np.float32))
    masks = np.stack(masks)
    fallback = np.median(np.concatenate(foreground_samples, axis=0), axis=0)

    # Intersect conservative world-space bounds of the observed near/far frusta.
    lo = np.full(3, -np.inf)
    hi = np.full(3, np.inf)
    for c, k, box in zip(cameras, intrinsics, boxes):
        x0, x1, y0, y1 = box
        uv = np.array([[x0, y0], [x0, y1], [x1, y0], [x1, y1]], dtype=np.float64)
        rays = np.stack([(uv[:, 0] - k[0, 2]) / k[0, 0], -(uv[:, 1] - k[1, 2]) / k[1, 1], -np.ones(4)], axis=1)
        rays = rays @ c[:3, :3].T
        corners = np.concatenate([c[:3, 3] + 2.0 * rays, c[:3, 3] + 6.0 * rays], axis=0)
        lo = np.maximum(lo, corners.min(axis=0))
        hi = np.minimum(hi, corners.max(axis=0))
    if np.any(hi <= lo):
        return _finish(params)
    coarse_step = float(np.max(hi - lo) / 64.0)
    coarse = _carve(_grid(lo, hi, coarse_step), cameras, intrinsics, masks)
    if len(coarse) == 0:
        return _finish(params)
    fine_lo = np.maximum(lo, coarse.min(axis=0) - 1.5 * coarse_step)
    fine_hi = np.minimum(hi, coarse.max(axis=0) + 1.5 * coarse_step)
    fine_step = float(np.max(fine_hi - fine_lo) / 256.0)
    fine = _carve(_grid(fine_lo, fine_hi, fine_step), cameras, intrinsics, masks)
    points, step = (fine, fine_step) if len(fine) else (coarse, coarse_step)

    # A coordinate frame used only for analytic coefficients; points stay in world space.
    spans = np.ptp(points, axis=0)
    long_index = int(np.argmax(spans))
    remaining = [j for j in range(3) if j != long_index]
    ea = np.eye(3)[remaining[0]]
    eb = np.eye(3)[remaining[1]]
    longitudinal = np.eye(3)[long_index]
    centered = points[:, remaining] - points[:, remaining].mean(axis=0)
    aa = float(np.mean(centered[:, 0] ** 2))
    bb = float(np.mean(centered[:, 1] ** 2))
    ab = float(np.mean(centered[:, 0] * centered[:, 1]))
    angle = 0.5 * math.atan2(2.0 * ab, aa - bb)
    width_axis = math.cos(angle) * ea + math.sin(angle) * eb
    if width_axis[np.argmax(np.abs(width_axis))] < 0.0:
        width_axis = -width_axis
    thickness_axis = np.cross(width_axis, longitudinal)
    thickness_axis /= np.sqrt(np.sum(thickness_axis ** 2))
    frame = np.stack([thickness_axis, width_axis, longitudinal])
    local = points @ frame.T
    pad = 0.5 * step * np.sum(np.abs(frame), axis=1)
    lower = local.min(axis=0) - pad
    upper = local.max(axis=0) + pad
    span = np.maximum(upper - lower, 4.0 * step)
    radius = span / 2.0
    normal_scale = np.array([radius[0], radius[1], min(radius[1], radius[2])])
    normals = []
    for degrees in [-72.0, -42.0, 0.0, 42.0, 72.0]:
        elevation = math.radians(degrees)
        for j in range(12):
            azimuth = 2.0 * math.pi * j / 12.0
            local_normal = np.array([math.cos(elevation) * math.cos(azimuth), math.cos(elevation) * math.sin(azimuth), math.sin(elevation)]) / normal_scale
            normal = local_normal @ frame
            normal /= np.sqrt(np.sum(normal ** 2))
            normals.append(normal)
    normals.extend([longitudinal, -longitudinal])
    normals = np.asarray(normals)
    offsets = np.array([np.max(points @ n) + 0.5 * step * np.sum(np.abs(n)) for n in normals])

    # Side samples define a low-frequency casing color by fixed secant interpolation.
    side_points = []
    side_normals = []
    side_valid = []
    for sign in [-1, 1]:
        values = np.array([[lower[0] + tf * span[0], lower[2] + zf * span[2]] for zf in [0.25, 0.5, 0.75] for tf in [0.25, 0.5, 0.75]])
        sp, sn, sv = _surface(1, sign, values, frame, normals, offsets)
        side_points.append(sp)
        side_normals.append(sn)
        side_valid.append(sv)
    side_color, side_seen = _observe(np.concatenate(side_points), np.concatenate(side_normals), np.concatenate(side_valid), images, cameras, intrinsics, distances, fallback)
    side_color = side_color.reshape(2, 3, 3, 3)
    side_seen = side_seen.reshape(2, 3, 3)
    side_stats = np.empty((2, 3, 3), dtype=np.float64)
    for s in range(2):
        for z in range(3):
            good = side_seen[s, z]
            side_stats[s, z] = np.median(side_color[s, z, good], axis=0) if np.any(good) else fallback
    side_logits = _logit(side_stats)
    lminus = side_logits[0].mean(axis=0)
    lplus = side_logits[1].mean(axis=0)
    base_center = 0.5 * (lminus + lplus)
    base_du = np.clip(lplus - lminus, -1.2, 1.2)
    base_dz = np.clip(2.0 * (side_logits[:, 2].mean(axis=0) - side_logits[:, 0].mean(axis=0)), -1.2, 1.2)

    def base_logits(w, z):
        w = np.asarray(w)
        z = np.asarray(z)
        return base_center + ((w - lower[1]) / span[1] - 0.5)[..., None] * base_du + ((z - lower[2]) / span[2] - 0.5)[..., None] * base_dz

    def make_patch(axis, sign, agrid, bgrid):
        aa, bb = np.meshgrid(agrid, bgrid, indexing='xy')
        values = np.stack([aa.ravel(), bb.ravel()], axis=1)
        pp, nn, valid = _surface(axis, sign, values, frame, normals, offsets)
        colors, seen = _observe(pp, nn, valid, images, cameras, intrinsics, distances, fallback)
        shape = aa.shape
        colors = colors.reshape(shape + (3,))
        seen = seen.reshape(shape)
        valid = valid.reshape(shape)
        if np.any(seen):
            nearest = ndi.distance_transform_edt(~seen, return_distances=False, return_indices=True)
            colors = colors[tuple(nearest)]
        plocal = pp @ frame.T
        basal = _sigmoid(base_logits(plocal[:, 1], plocal[:, 2])).reshape(shape + (3,))
        colors[~valid] = basal[~valid]
        colors = ndi.gaussian_filter(colors, sigma=(0.55, 0.55, 0.0), mode='nearest')
        return colors, valid

    wgrid = np.linspace(lower[1], upper[1], 65)
    zgrid = np.linspace(lower[2], upper[2], 193)
    tgrid = np.linspace(lower[0], upper[0], 33)
    front, front_valid = make_patch(0, 1, wgrid, zgrid)
    back, back_valid = make_patch(0, -1, wgrid, zgrid)
    top, top_valid = make_patch(2, 1, tgrid, wgrid)

    # Fixed cumulative image-gradient quantiles allocate the longitudinal knots.
    def row_variation(color, valid):
        difference = np.mean(np.abs(color[1:, 10:-10] - color[:-1, 10:-10]), axis=2)
        both = valid[1:, 10:-10] & valid[:-1, 10:-10]
        return np.sum(difference * both, axis=1) / np.maximum(np.sum(both, axis=1), 1)

    variation = 0.8 * row_variation(front, front_valid) + 0.2 * row_variation(back, back_valid)
    variation = ndi.gaussian_filter1d(variation, 1.5, mode='nearest')
    mass = np.full(len(variation), 0.7 / len(variation))
    if variation.sum() > 1e-12:
        mass += 0.3 * variation / variation.sum()
    else:
        mass += 0.3 / len(variation)
    cumulative = np.concatenate([[0.0], np.cumsum(mass)])
    cumulative /= cumulative[-1]
    zknots = np.interp(np.linspace(0.0, 1.0, 11), cumulative, zgrid)

    # Each entry supplies one nodal color and one analytic hat function.
    nodes = []
    for j, z in enumerate(zknots):
        for i, w in enumerate(np.linspace(lower[1], upper[1], 7)):
            color = _sample_patch(front, [w], [z], wgrid, zgrid)[0]
            nodes.append(('front', i, j, _logit(color) - base_logits(w, z)))
    back_z = np.interp(np.linspace(0.0, 10.0, 7), np.arange(11, dtype=np.float64), zknots)
    for j, z in enumerate(back_z):
        for i, w in enumerate(np.linspace(lower[1], upper[1], 5)):
            color = _sample_patch(back, [w], [z], wgrid, zgrid)[0]
            nodes.append(('back', i, j, _logit(color) - base_logits(w, z)))
    for j, t in enumerate(np.linspace(lower[0], upper[0], 3)):
        for i, w in enumerate(np.linspace(lower[1], upper[1], 3)):
            color = _sample_patch(top, [t], [w], tgrid, wgrid)[0]
            pp, nn, vv = _surface(2, 1, np.array([[t, w]]), frame, normals, offsets)
            z = float(pp[0] @ frame[2])
            nodes.append(('top', i, j, _logit(color) - base_logits(w, z)))

    w0 = params['pts_linears.0.weight']
    b0 = params['pts_linears.0.bias']
    w1 = params['pts_linears.1.weight']
    b1 = params['pts_linears.1.bias']
    w2 = params['pts_linears.2.weight']
    b2 = params['pts_linears.2.bias']
    w3 = params['pts_linears.3.weight']
    b3 = params['pts_linears.3.bias']
    count0 = 0

    def first(world_vector, bias):
        nonlocal count0
        index = count0
        count0 += 1
        w0[index, :3] = 10.0 * world_vector
        b0[index] = bias
        return index

    epsilon = max(0.65 * step, 1e-5)
    geometry_indices = [first(n / epsilon, -s / epsilon) for n, s in zip(normals, offsets)]
    iu = first(6.0 * frame[1] / span[1], 2.0 - 6.0 * lower[1] / span[1])
    iz = first(frame[2] / span[2], 2.0 - lower[2] / span[2])
    it = first(2.0 * frame[0] / span[0], 2.0 - 2.0 * lower[0] / span[0])
    uform = np.zeros(128)
    uform[iu] = 1.0
    ubias = -2.0
    tform = np.zeros(128)
    tform[it] = 1.0
    tbias = -2.0
    slopes = 1.0 / np.diff(zknots)
    vform = np.zeros(128)
    vform[iz] = slopes[0] * span[2]
    vbias = -2.0 * slopes[0] * span[2]
    for j in range(1, 10):
        index = first(frame[2], -zknots[j])
        vform[index] = slopes[j] - slopes[j - 1]

    thickness_blend = max(0.12 * span[0], step)
    front_cut = lower[0] + 0.68 * span[0]
    back_cut = lower[0] + 0.32 * span[0]
    cap_cut = upper[2] - 0.075 * span[2]
    cap_blend = max(0.012 * span[2], step)
    front_gate0 = first(-frame[0] / thickness_blend, front_cut / thickness_blend)
    back_gate0 = first(frame[0] / thickness_blend, -back_cut / thickness_blend)
    face_cap0 = first(frame[2] / cap_blend, -cap_cut / cap_blend)
    top_gate0 = first(-frame[2] / cap_blend, cap_cut / cap_blend)

    forms = {
        'u': (uform, ubias),
        'v': (vform, vbias),
        't': (tform, tbias),
        'fd': (uform - vform, ubias - vbias),
        'bd': ((2.0 / 3.0) * uform - 0.6 * vform, (2.0 / 3.0) * ubias - 0.6 * vbias),
        'td': (uform / 3.0 - tform, ubias / 3.0 - tbias)
    }
    w1[0, geometry_indices] = -1.0
    b1[0] = 1.0
    w2[0, 0] = 1.0
    w3[0, 0] = 1.0
    count1 = 1
    absolute_cache = {}

    def absolute(name, center):
        nonlocal count1
        key = (name, round(float(center), 10))
        if key not in absolute_cache:
            coefficients, intercept = forms[name]
            positive, negative = count1, count1 + 1
            count1 += 2
            w1[positive] = coefficients
            b1[positive] = intercept - center
            w1[negative] = -coefficients
            b1[negative] = center - intercept
            absolute_cache[key] = (positive, negative)
        return absolute_cache[key]

    # H(a,b) = ReLU(1 - (|a| + |b| + |a-b|)/2).
    # Translated lattice hats form a piecewise-linear partition of unity.
    for index, (kind, i, j, color_delta) in enumerate(nodes, start=1):
        if kind == 'front':
            terms = [('u', i, 1.0), ('v', j, 1.0), ('fd', i - j, 1.0)]
        elif kind == 'back':
            terms = [('u', 1.5 * i, 2.0 / 3.0), ('v', (5.0 / 3.0) * j, 0.6), ('bd', i - j, 1.0)]
        else:
            terms = [('u', 3.0 * i, 1.0 / 3.0), ('t', j, 1.0), ('td', i - j, 1.0)]
        b2[index] = 1.0
        for name, center, scale in terms:
            positive, negative = absolute(name, center)
            w2[index, positive] -= 0.5 * scale
            w2[index, negative] -= 0.5 * scale

    gate1 = {}
    for kind, inputs in [('front', [front_gate0, face_cap0]), ('back', [back_gate0, face_cap0]), ('top', [top_gate0])]:
        gate1[kind] = count1
        w1[count1, inputs] = 1.0
        count1 += 1
    zpass = count1
    count1 += 1
    w1[zpass, iz] = 1.0
    gate2 = {}
    for offset, kind in enumerate(['front', 'back', 'top']):
        index = 1 + len(nodes) + offset
        gate2[kind] = index
        w2[index, gate1[kind]] = 1.0
    for index, (kind, i, j, color_delta) in enumerate(nodes, start=1):
        w3[index, index] = 1.0
        w3[index, gate2[kind]] = -1.0
        params['feature_linear.weight'][:3, index] = color_delta

    positive_u, negative_u = absolute_cache[('u', 0.0)]
    for channel in range(3):
        index = 125 + channel
        w2[index, positive_u] = base_du[channel] / 6.0
        w2[index, negative_u] = -base_du[channel] / 6.0
        w2[index, zpass] = base_dz[channel]
        b2[index] = 10.0 + base_center[channel] - 0.5 * base_du[channel] - 2.5 * base_dz[channel]
        w3[index, index] = 1.0
        params['feature_linear.weight'][channel, index] = 1.0
        params['feature_linear.bias'][channel] = -10.0
        params['views_linears.0.weight'][channel, channel] = 1.0
        params['views_linears.0.weight'][channel + 3, channel] = -1.0
        params['rgb_linear.weight'][channel, channel] = 1.0
        params['rgb_linear.weight'][channel, channel + 3] = -1.0
    params['alpha_linear.weight'][0, 0] = 2.0 / max(step, 1e-5)
    return _finish(params)
