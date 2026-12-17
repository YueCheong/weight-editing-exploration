import numpy as np
from scipy import ndimage


def _foreground(images):
    masks, fields = [], []
    total = np.zeros(3, dtype=np.float64)
    count = 0
    for im in images:
        m = np.min(im, axis=2) < 250
        m = ndimage.binary_closing(m, structure=np.ones((3, 3), dtype=bool))
        lab, number = ndimage.label(m)
        if number:
            sizes = np.bincount(lab.ravel())
            sizes[0] = 0
            m = lab == int(np.argmax(sizes))
        m = ndimage.binary_fill_holes(m)
        if not np.any(m):
            raise ValueError('An input image has no detectable foreground.')
        field = (ndimage.distance_transform_edt(m) -
                 ndimage.distance_transform_edt(~m)).astype(np.float32)
        interior = field > 2.0
        if not np.any(interior):
            interior = m
        values = im[interior].astype(np.float64) / 255.0
        total += values.sum(axis=0)
        count += len(values)
        masks.append(m)
        fields.append(field)
    return masks, fields, total / max(count, 1)


def _frustum_bounds(masks, cameras, intrinsics):
    lower = np.full(3, -np.inf)
    upper = np.full(3, np.inf)
    for m, C, K in zip(masks, cameras, intrinsics):
        yy, xx = np.nonzero(m)
        us = (float(xx.min()) - 1.5, float(xx.max()) + 1.5)
        vs = (float(yy.min()) - 1.5, float(yy.max()) + 1.5)
        vertices = []
        for depth in (2.0, 6.0):
            for u in us:
                for v in vs:
                    ray = np.array([(u - K[0, 2]) / K[0, 0],
                                    -(v - K[1, 2]) / K[1, 1], -1.0])
                    vertices.append(C[:3, 3] + depth * (C[:3, :3] @ ray))
        vertices = np.asarray(vertices)
        lower = np.maximum(lower, vertices.min(axis=0))
        upper = np.minimum(upper, vertices.max(axis=0))
    if np.any(upper <= lower):
        raise ValueError('The foreground frusta have inconsistent bounds.')
    return lower, upper


def _carve(lower, upper, resolution, fields, cameras, intrinsics):
    span = upper - lower
    target = np.max(span) / np.asarray(resolution, dtype=np.float64)
    shape = np.maximum(2, np.ceil(span / target).astype(np.int64))
    spacing = span / shape
    axes = [lower[k] + (np.arange(shape[k]) + 0.5) * spacing[k]
            for k in range(3)]
    points = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1, 3)
    for field, C, K in zip(fields, cameras, intrinsics):
        keep = np.zeros(len(points), dtype=bool)
        for start in range(0, len(points), 160000):
            stop = min(start + 160000, len(points))
            pc = (points[start:stop] - C[:3, 3]) @ C[:3, :3]
            depth = -pc[:, 2]
            safe_depth = np.maximum(depth, 1.0e-12)
            u = K[0, 0] * pc[:, 0] / safe_depth + K[0, 2]
            v = K[1, 2] - K[1, 1] * pc[:, 1] / safe_depth
            distance = ndimage.map_coordinates(
                field, np.vstack((v, u)), order=1,
                mode='constant', cval=-10000.0, prefilter=False)
            keep[start:stop] = ((depth >= 2.0) & (depth <= 6.0) &
                                (distance >= 0.0))
        points = points[keep]
        if len(points) == 0:
            raise ValueError('The fixed silhouette intersection is empty.')
    return points, spacing


def _extrema(values, indices, count):
    lo = np.full(count, np.inf)
    hi = np.full(count, -np.inf)
    np.minimum.at(lo, indices, values)
    np.maximum.at(hi, indices, values)
    return lo, hi


def _geometry(points, spacing):
    xy = points[:, :2] - np.mean(points[:, :2], axis=0)
    xx = np.mean(xy[:, 0] * xy[:, 0])
    yy = np.mean(xy[:, 1] * xy[:, 1])
    xymean = np.mean(xy[:, 0] * xy[:, 1])
    angle = 0.5 * np.arctan2(2.0 * xymean, xx - yy)
    broad = np.array([np.cos(angle), np.sin(angle), 0.0])
    thin = np.array([broad[1], -broad[0], 0.0])
    if thin[0] < 0.0:
        thin = -thin
        broad = -broad
    zs, zi = np.unique(points[:, 2], return_inverse=True)
    if len(zs) < 4:
        raise ValueError('Insufficient occupied height samples.')
    t = points @ thin
    s = points @ broad
    tlo, thi = _extrema(t, zi, len(zs))
    slo, shi = _extrema(s, zi, len(zs))
    centers = ndimage.gaussian_filter1d(0.5 * (tlo + thi), 1.5, mode='nearest')
    padding = 0.5 * float(np.max(spacing))
    normals, offsets = [], []
    fractions = np.array([0.01, 0.09, 0.28, 0.57, 0.86, 0.99])
    levels = zs[0] + fractions * (zs[-1] - zs[0])
    for k in range(16):
        phi = 2.0 * np.pi * k / 16.0
        radial = np.cos(phi) * thin + np.sin(phi) * broad
        values = points @ radial
        _, profile = _extrema(values, zi, len(zs))
        heights = np.interp(levels, zs, profile)
        slopes = np.concatenate(([0.0], np.diff(heights) / np.diff(levels)))
        for slope in slopes:
            n = radial.copy()
            n[2] = -slope
            length = np.sqrt(np.sum(n * n))
            n /= length
            bound = np.max((values - slope * points[:, 2]) / length) + padding
            normals.append(n)
            offsets.append(bound)
    zmin = float(zs[0] - padding)
    zmax = float(zs[-1] + padding)
    normals.extend((np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, -1.0])))
    offsets.extend((zmax, -zmin))
    return {
        'A': np.asarray(normals), 'h': np.asarray(offsets),
        'thin': thin, 'broad': broad, 'zs': zs, 'centers': centers,
        'slo': slo, 'shi': shi,
        'smin': float(s.min() - padding), 'smax': float(s.max() + padding),
        'tspan': float(t.max() - t.min()), 'zmin': zmin, 'zmax': zmax,
        'spacing': spacing
    }


def _surface_queries(geometry, heights):
    A, h = geometry['A'], geometry['h']
    thin, broad = geometry['thin'], geometry['broad']
    zs = geometry['zs']
    dz = geometry['spacing'][2]
    columns = np.linspace(geometry['smin'], geometry['smax'], 3)
    denominator = A @ thin
    positive = np.flatnonzero(denominator > 1.0e-9)
    negative = np.flatnonzero(denominator < -1.0e-9)
    points, normals = [], []
    for side in (1, -1):
        for height in heights:
            z = float(np.clip(height, zs[0] + 0.5 * dz, zs[-1] - 0.5 * dz))
            low_s = float(np.interp(z, zs, geometry['slo']))
            high_s = float(np.interp(z, zs, geometry['shi']))
            width = high_s - low_s
            margin = min(0.4 * width, max(0.025 * width, 0.75 * np.max(geometry['spacing'])))
            for column in columns:
                s = float(np.clip(column, low_s + margin, high_s - margin))
                p0 = broad * s + np.array([0.0, 0.0, z])
                rhs = h - A @ p0
                upper = rhs[positive] / denominator[positive]
                lower = rhs[negative] / denominator[negative]
                iu = int(np.argmin(upper))
                il = int(np.argmax(lower))
                if lower[il] > upper[iu] + 1.0e-7:
                    raise ValueError('A surface section is inconsistent.')
                face = int(positive[iu] if side == 1 else negative[il])
                t = float(upper[iu] if side == 1 else lower[il])
                points.append(p0 + t * thin)
                normals.append(A[face])
    return np.asarray(points), np.asarray(normals)


def _observed_colors(points, normals, images, fields, cameras, intrinsics, fallback):
    total = np.zeros((len(points), 3), dtype=np.float64)
    weights = np.zeros(len(points), dtype=np.float64)
    for im, field, C, K in zip(images, fields, cameras, intrinsics):
        to_camera = C[:3, 3] - points
        lengths = np.sqrt(np.sum(to_camera * to_camera, axis=1))
        facing = np.sum(to_camera * normals, axis=1) / np.maximum(lengths, 1.0e-12)
        pc = (points - C[:3, 3]) @ C[:3, :3]
        depth = -pc[:, 2]
        safe_depth = np.maximum(depth, 1.0e-12)
        u = K[0, 0] * pc[:, 0] / safe_depth + K[0, 2]
        v = K[1, 2] - K[1, 1] * pc[:, 1] / safe_depth
        coordinates = np.vstack((v, u))
        distance = ndimage.map_coordinates(
            field, coordinates, order=1, mode='constant',
            cval=-10000.0, prefilter=False)
        weight = np.maximum(facing, 0.0) ** 6
        weight *= np.clip(distance / 1.5, 0.0, 1.0)
        weight *= (depth >= 2.0) & (depth <= 6.0)
        smoothed = ndimage.gaussian_filter(
            im.astype(np.float32) / 255.0, sigma=(0.65, 0.65, 0.0), mode='nearest')
        colors = np.column_stack([
            ndimage.map_coordinates(smoothed[:, :, channel], coordinates,
                                    order=1, mode='constant', cval=1.0,
                                    prefilter=False)
            for channel in range(3)])
        total += weight[:, None] * colors
        weights += weight
    colors = np.broadcast_to(fallback, total.shape).copy()
    good = weights > 1.0e-10
    colors[good] = total[good] / weights[good, None]
    return np.clip(colors, 0.025, 0.975)


def _spline_expression(knots, values, zslot, hinge_slots, offset):
    slopes = np.diff(values) / np.diff(knots)
    coefficients = np.zeros(128, dtype=np.float64)
    coefficients[zslot] = slopes[0]
    coefficients[hinge_slots] = np.diff(slopes)
    bias = values[0] - slopes[0] * (knots[0] + offset)
    return coefficients, float(bias)


def _logit(values):
    values = np.clip(values, 0.025, 0.975)
    return np.log(values / (1.0 - values))


def build(images, cameras, intrinsics):
    images = np.asarray(images)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    if images.ndim != 4 or images.shape[1:] != (400, 400, 3):
        raise ValueError('Expected images with shape (V,400,400,3).')
    if cameras.shape != (len(images), 4, 4) or intrinsics.shape != (len(images), 3, 3):
        raise ValueError('Camera arrays do not match the images.')

    masks, fields, fallback = _foreground(images)
    lower, upper = _frustum_bounds(masks, cameras, intrinsics)
    coarse, coarse_spacing = _carve(lower, upper, (128, 128, 128),
                                    fields, cameras, intrinsics)
    refined_lower = np.maximum(lower, coarse.min(axis=0) - 2.5 * coarse_spacing)
    refined_upper = np.minimum(upper, coarse.max(axis=0) + 2.5 * coarse_spacing)
    # Retain the full vertical frustum bounds so coarse sampling cannot cut off a thin seal.
    refined_lower[2], refined_upper[2] = lower[2], upper[2]
    points, spacing = _carve(refined_lower, refined_upper, (512, 512, 384),
                             fields, cameras, intrinsics)
    geometry = _geometry(points, spacing)

    dense_heights = np.linspace(geometry['zmin'], geometry['zmax'], 257)
    surface_points, surface_normals = _surface_queries(geometry, dense_heights)
    dense_colors = _observed_colors(surface_points, surface_normals, images,
                                    fields, cameras, intrinsics, fallback)
    dense_colors = dense_colors.reshape(2, 257, 3, 3)
    smooth_profile = ndimage.gaussian_filter1d(dense_colors, 1.0, axis=1, mode='nearest')
    changes = np.mean(np.abs(np.diff(smooth_profile, axis=1)), axis=(0, 2, 3))
    uniform_mass = np.diff(dense_heights) / (dense_heights[-1] - dense_heights[0])
    if np.sum(changes) > 1.0e-12:
        mass = 0.72 * uniform_mass + 0.28 * changes / np.sum(changes)
    else:
        mass = uniform_mass
    cumulative = np.concatenate(([0.0], np.cumsum(mass)))
    knots = np.interp(np.linspace(0.0, cumulative[-1], 21), cumulative, dense_heights)
    colors = np.empty((2, 21, 3, 3), dtype=np.float64)
    for side in range(2):
        for column in range(3):
            for channel in range(3):
                colors[side, :, column, channel] = np.interp(
                    knots, dense_heights, dense_colors[side, :, column, channel])
    center_values = np.interp(knots, geometry['zs'], geometry['centers'])

    result = {}
    for layer in range(4):
        incoming = 63 if layer == 0 else 128
        result['pts_linears.%d.weight' % layer] = np.zeros((128, incoming), dtype=np.float32)
        result['pts_linears.%d.bias' % layer] = np.zeros(128, dtype=np.float32)
    for name, shape in (
        ('alpha_linear.weight', (1, 128)), ('alpha_linear.bias', (1,)),
        ('feature_linear.weight', (128, 128)), ('feature_linear.bias', (128,)),
        ('views_linears.0.weight', (64, 155)), ('views_linears.0.bias', (64,)),
        ('rgb_linear.weight', (3, 64)), ('rgb_linear.bias', (3,))):
        result[name] = np.zeros(shape, dtype=np.float32)

    W0 = result['pts_linears.0.weight']
    b0 = result['pts_linears.0.bias']
    W1 = result['pts_linears.1.weight']
    b1 = result['pts_linears.1.bias']
    W2 = result['pts_linears.2.weight']
    b2 = result['pts_linears.2.bias']
    W3 = result['pts_linears.3.weight']
    A, h = geometry['A'], geometry['h']
    plane_count = len(h)
    W0[:plane_count, :3] = 10.0 * A
    b0[:plane_count] = -h
    hinge_slots = np.arange(plane_count, plane_count + len(knots) - 2)
    for slot, knot in zip(hinge_slots, knots[1:-1]):
        W0[slot, 2] = 10.0
        b0[slot] = -knot
    tslot = plane_count + len(knots) - 2
    sslot, zslot = tslot + 1, tslot + 2
    offset = 16.0 + float(np.max(np.abs(points)))
    for slot, axis in ((tslot, geometry['thin']),
                       (sslot, geometry['broad']),
                       (zslot, np.array([0.0, 0.0, 1.0]))):
        W0[slot, :3] = 10.0 * axis
        b0[slot] = offset

    edge = max(0.5 * float(np.max(spacing)), 0.002)
    W1[0, :plane_count] = -1.0 / edge
    b1[0] = 1.0
    W2[0, 0] = 1.0
    W3[0, 0] = 1.0
    result['alpha_linear.weight'][0, 0] = 320.0

    # u is the broad horizontal coordinate; v is a fixed piecewise-linear height coordinate.
    half_width = 0.5 * (geometry['smax'] - geometry['smin'])
    cu = np.zeros(128, dtype=np.float64)
    cu[sslot] = 1.0 / half_width
    bu = (-geometry['smin'] - offset) / half_width
    cv, bv = _spline_expression(knots, np.arange(21, dtype=np.float64),
                                zslot, hinge_slots, offset)
    cc, bc = _spline_expression(knots, center_values, zslot, hinge_slots, offset)
    ct = np.zeros(128, dtype=np.float64)
    ct[tslot] = 1.0
    difference_coefficients = ct - cc
    difference_bias = -offset - bc

    row = 1
    u_hinges, v_hinges, diagonal_hinges = {}, {}, {}
    for i in range(3):
        u_hinges[i] = row
        W1[row] = cu
        b1[row] = bu - i
        row += 1
    for j in range(21):
        v_hinges[j] = row
        W1[row] = cv
        b1[row] = bv - j
        row += 1
    for k in range(-20, 3):
        diagonal_hinges[k] = row
        W1[row] = cu - cv
        b1[row] = bu - bv - k
        row += 1
    u_pass = row
    W1[row] = cu
    b1[row] = bu + 2.0
    row += 1
    transition = max(float(np.max(spacing)), 0.025 * geometry['tspan'])
    gate_scale = 0.5 / transition
    front_gate, back_gate = row, row + 1
    W1[front_gate] = -gate_scale * difference_coefficients
    b1[front_gate] = 0.5 - gate_scale * difference_bias
    W1[back_gate] = gate_scale * difference_coefficients
    b1[back_gate] = 0.5 + gate_scale * difference_bias

    # Cardinal hats for the fixed diagonal triangulation of the (u,v) lattice.
    # h_ij = ReLU(1 + u - i - ReLU(u-i) - ReLU(v-j) - ReLU(u-v-i+j)).
    for j in range(21):
        for i in range(3):
            index = 3 * j + i
            dest = 1 + index
            W2[dest, u_pass] = 1.0
            W2[dest, u_hinges[i]] = -1.0
            W2[dest, v_hinges[j]] = -1.0
            W2[dest, diagonal_hinges[i - j]] = -1.0
            b2[dest] = -1.0 - i
    W2[64, front_gate] = 1.0
    W2[65, back_gate] = 1.0
    for index in range(63):
        W3[1 + index, 1 + index] = 1.0
        W3[1 + index, 64] = -1.0
        W3[64 + index, 1 + index] = 1.0
        W3[64 + index, 65] = -1.0

    base = _logit(fallback)
    front = _logit(colors[0].reshape(63, 3))
    back = _logit(colors[1].reshape(63, 3))
    feature_weight = result['feature_linear.weight']
    feature_weight[:3, 1:64] = (front - base).T
    feature_weight[:3, 64:127] = (back - base).T
    result['feature_linear.bias'][:3] = base + 8.0
    for channel in range(3):
        result['views_linears.0.weight'][channel, channel] = 1.0
        result['rgb_linear.weight'][channel, channel] = 1.0
    result['rgb_linear.bias'][:] = -8.0
    return result
