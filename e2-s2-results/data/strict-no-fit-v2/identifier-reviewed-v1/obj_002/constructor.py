import numpy as np
import scipy.ndimage as ndi
import math


def _weights():
    w = {}
    for i, n in enumerate((63, 128, 128, 128)):
        w['pts_linears.%d.weight' % i] = np.zeros((128, n), np.float32)
        w['pts_linears.%d.bias' % i] = np.zeros(128, np.float32)
    for name, out_dim, in_dim in (
        ('alpha_linear', 1, 128),
        ('feature_linear', 128, 128),
        ('views_linears.0', 64, 155),
        ('rgb_linear', 3, 64),
    ):
        w[name + '.weight'] = np.zeros((out_dim, in_dim), np.float32)
        w[name + '.bias'] = np.zeros(out_dim, np.float32)
    return w


def _logit(x):
    x = np.clip(np.asarray(x, np.float64), 1.0 / 1024.0, 1023.0 / 1024.0)
    return np.log(x) - np.log1p(-x)


def _prepare(images, cameras, intrinsics):
    views = []
    color_samples = []
    structure = np.ones((3, 3), bool)
    for i in range(len(images)):
        im = images[i]
        border = np.concatenate((im[0], im[-1], im[:, 0], im[:, -1]), axis=0)
        background = np.median(border.astype(np.float64), axis=0)
        delta = np.max(np.abs(im.astype(np.float32) - background), axis=2)
        mask = delta > 3.0
        labels, count = ndi.label(mask, structure=structure)
        if count == 0:
            continue
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        mask = labels == int(np.argmax(sizes))
        mask = ndi.binary_fill_holes(ndi.binary_closing(mask, structure=structure))
        if np.count_nonzero(mask) < 8:
            continue
        distance = ndi.distance_transform_edt(mask).astype(np.float32)
        interior = distance >= 2.0
        sample = im[interior if np.any(interior) else mask]
        stride = max(1, len(sample) // 3000)
        color_samples.append(sample[::stride])
        carve_mask = ndi.binary_dilation(mask, structure=structure)
        views.append({
            'image': im,
            'mask': carve_mask,
            'distance': distance,
            'R': np.asarray(cameras[i, :3, :3], np.float64),
            't': np.asarray(cameras[i, :3, 3], np.float64),
            'K': np.asarray(intrinsics[i], np.float64),
        })
    if color_samples:
        base = np.median(np.concatenate(color_samples, axis=0), axis=0) / 255.0
    else:
        base = np.full(3, 0.3, np.float64)
    return views, base


def _bounds(views):
    lower, upper = [], []
    for view in views:
        ys, xs = np.nonzero(view['mask'])
        k = view['K']
        rays = []
        for u in (float(xs.min()) - 0.5, float(xs.max()) + 0.5):
            for v in (float(ys.min()) - 0.5, float(ys.max()) + 0.5):
                rays.append([(u - k[0, 2]) / k[0, 0],
                             -(v - k[1, 2]) / k[1, 1], -1.0])
        directions = np.asarray(rays) @ view['R'].T
        corners = np.concatenate((view['t'] + 2.0 * directions,
                                  view['t'] + 6.0 * directions), axis=0)
        lower.append(corners.min(axis=0))
        upper.append(corners.max(axis=0))
    # Conservative coordinate bounds for a 90-percent silhouette consensus.
    lo = np.quantile(np.asarray(lower), 0.90, axis=0)
    hi = np.quantile(np.asarray(upper), 0.10, axis=0)
    return lo, hi


def _grid(lo, hi, counts):
    axes = [np.linspace(lo[j], hi[j], int(counts[j])) for j in range(3)]
    return np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1, 3)


def _carve(points, views):
    votes = np.zeros(len(points), np.int32)
    for view in views:
        r, t, k = view['R'], view['t'], view['K']
        height, width = view['mask'].shape
        for start in range(0, len(points), 131072):
            stop = min(start + 131072, len(points))
            p = (points[start:stop] - t) @ r
            depth = -p[:, 2]
            denominator = np.maximum(depth, 1e-9)
            u = k[0, 0] * p[:, 0] / denominator + k[0, 2]
            v = -k[1, 1] * p[:, 1] / denominator + k[1, 2]
            valid = ((depth >= 2.0) & (depth <= 6.0) &
                     (u >= 0.0) & (u <= width - 1.0) &
                     (v >= 0.0) & (v <= height - 1.0))
            ui = np.rint(np.clip(u, 0, width - 1)).astype(np.int32)
            vi = np.rint(np.clip(v, 0, height - 1)).astype(np.int32)
            votes[start:stop] += valid & view['mask'][vi, ui]
    return votes >= int(math.ceil(0.90 * len(views)))


def _profile(body, step):
    axis = int(np.argmax(np.ptp(body, axis=0)))
    cross = [j for j in range(3) if j != axis]
    s0 = float(body[:, axis].min() - 0.5 * step[axis])
    s1 = float(body[:, axis].max() + 0.5 * step[axis])
    knots = np.linspace(s0, s1, 34)
    angles = np.arange(16) * (2.0 * np.pi / 16.0)
    normals2 = np.stack((np.cos(angles), np.sin(angles)), axis=1)
    normals = np.zeros((16, 3), np.float64)
    normals[:, cross] = normals2
    padding = 0.5 * (np.abs(normals) @ step)
    bins = np.clip(np.rint((body[:, axis] - s0) * 33.0 / (s1 - s0)), 0, 33).astype(np.int32)
    bounds = np.zeros((34, 16), np.float64)
    centers = np.zeros((34, 2), np.float64)
    populated = np.zeros(34, bool)
    for j in range(34):
        section = body[bins == j]
        if len(section) == 0:
            continue
        xy = section[:, cross]
        centers[j] = xy.mean(axis=0)
        bounds[j] = (xy @ normals2.T).max(axis=0) + padding
        populated[j] = True
    for j in range(16):
        bounds[:, j] = np.interp(knots, knots[populated], bounds[populated, j])
    for j in range(2):
        centers[:, j] = np.interp(knots, knots[populated], centers[populated, j])
    return axis, cross, knots, normals, bounds, centers


def _surface(axis, cross, knots, normals, bounds, centers):
    angles = np.arange(64) * (2.0 * np.pi / 64.0)
    radial = np.stack((np.cos(angles), np.sin(angles)), axis=1)
    normals2 = normals[:, cross]
    denominator = normals2 @ radial.T
    positions, surface_normals, radial_directions = [], [], []
    for s in np.linspace(knots[0], knots[-1], 67):
        h = np.array([np.interp(s, knots, bounds[:, j]) for j in range(16)])
        center = np.array([np.interp(s, knots, centers[:, j]) for j in range(2)])
        gaps = np.maximum(h - normals2 @ center, 1e-9)
        ratios = np.full((16, 64), np.inf)
        np.divide(gaps[:, None], denominator, out=ratios, where=denominator > 1e-9)
        face = np.argmin(ratios, axis=0)
        radius = ratios[face, np.arange(64)]
        p = np.zeros((64, 3), np.float64)
        p[:, axis] = s
        p[:, cross] = center + 0.998 * radius[:, None] * radial
        segment = int(np.clip(np.searchsorted(knots, s, side='right') - 1, 0, 32))
        slope = (bounds[segment + 1] - bounds[segment]) / (knots[segment + 1] - knots[segment])
        n = normals[face].copy()
        n[:, axis] -= slope[face]
        n /= np.maximum(np.sqrt(np.sum(n * n, axis=1, keepdims=True)), 1e-12)
        positions.append(p)
        surface_normals.append(n)
        radial_directions.append(radial)
    return np.concatenate(positions), np.concatenate(surface_normals), np.concatenate(radial_directions)


def _sample_colors(points, normals, views, base):
    sums = np.zeros((len(points), 3), np.float64)
    totals = np.zeros(len(points), np.float64)
    for view in views:
        to_camera = view['t'] - points
        lengths = np.maximum(np.sqrt(np.sum(to_camera * to_camera, axis=1)), 1e-9)
        facing = np.sum(normals * to_camera, axis=1) / lengths
        camera_points = (points - view['t']) @ view['R']
        depth = -camera_points[:, 2]
        k = view['K']
        denominator = np.maximum(depth, 1e-9)
        u = k[0, 0] * camera_points[:, 0] / denominator + k[0, 2]
        v = -k[1, 1] * camera_points[:, 1] / denominator + k[1, 2]
        height, width = view['mask'].shape
        valid = ((facing > 0.08) & (depth >= 2.0) & (depth <= 6.0) &
                 (u >= 0.0) & (u <= width - 1.0) &
                 (v >= 0.0) & (v <= height - 1.0))
        ids = np.flatnonzero(valid)
        if len(ids) == 0:
            continue
        coordinates = np.stack((v[ids], u[ids]))
        distance = ndi.map_coordinates(view['distance'], coordinates,
                                       order=1, mode='constant', cval=0.0, prefilter=False)
        weight = facing[ids] ** 4 * np.clip(distance / 2.0, 0.0, 1.0)
        weight *= distance > 0.5
        im = view['image'].astype(np.float64) / 255.0
        rgb = np.stack([ndi.map_coordinates(im[:, :, c], coordinates,
                                           order=1, mode='constant', cval=float(base[c]),
                                           prefilter=False) for c in range(3)], axis=1)
        sums[ids] += weight[:, None] * rgb
        totals[ids] += weight
    colors = np.tile(base, (len(points), 1))
    valid = totals > 1e-10
    colors[valid] = sums[valid] / totals[valid, None]
    return colors, valid


def _color_grid(points, radial, colors, valid, axis, cross, knots, step, base):
    # A first brightness moment chooses the transverse sampling coordinate.
    # This is a statistic, not a fitted lighting model.
    moment = np.array([1.0, 0.0])
    if np.any(valid):
        luminance = colors[valid] @ np.array([0.2126, 0.7152, 0.0722])
        candidate = np.mean((luminance - luminance.mean())[:, None] * radial[valid], axis=0)
        length = float(np.sqrt(np.sum(candidate * candidate)))
        if length > 1e-6:
            moment = candidate / length
    direction = np.zeros(3, np.float64)
    direction[cross] = moment
    x = points @ direction
    margin = max(float(step.min()), 1e-6)
    xknots = np.linspace(float(x.min() - margin), float(x.max() + margin), 4)
    scolor = knots[::3]
    ds = float(scolor[1] - scolor[0])
    dx = float(xknots[1] - xknots[0])
    si = np.clip(np.rint((points[:, axis] - scolor[0]) / ds), 0, 11).astype(np.int32)
    xi = np.clip(np.rint((x - xknots[0]) / dx), 0, 3).astype(np.int32)
    indices = (4 * si + xi)[valid]
    counts = np.bincount(indices, minlength=48)
    nodes = np.tile(base, (48, 1))
    populated = counts > 0
    for channel in range(3):
        sums = np.bincount(indices, weights=colors[valid, channel], minlength=48)
        nodes[populated, channel] = sums[populated] / counts[populated]
    # Empty bins use fixed nearest-neighbor interpolation in lattice coordinates.
    known = np.flatnonzero(populated)
    if len(known):
        coordinates = np.stack((np.arange(48) // 4, np.arange(48) % 4), axis=1)
        for index in np.flatnonzero(~populated):
            delta = coordinates[known] - coordinates[index]
            nearest = known[int(np.argmin(np.sum(delta * delta, axis=1)))]
            nodes[index] = nodes[nearest]
    return direction, xknots, nodes


def _compile(axis, knots, normals, bounds, color_direction, xknots, nodes, step, body, base):
    result = _weights()
    a0 = result['pts_linears.0.weight']
    b0 = result['pts_linears.0.bias']
    a1 = result['pts_linears.1.weight']
    b1 = result['pts_linears.1.bias']
    a2 = result['pts_linears.2.weight']
    b2 = result['pts_linears.2.bias']
    a3 = result['pts_linears.3.weight']

    # Position encoding begins with q = world_position / 10.
    for j in range(3):
        a0[2 * j, j] = 10.0
        a0[2 * j + 1, j] = -10.0
    for j in range(34):
        a0[6 + j, axis] = 10.0
        b0[6 + j] = -knots[j]

    slopes = np.diff(bounds, axis=0) / np.diff(knots)[:, None]
    coefficients = np.zeros_like(bounds)
    coefficients[0] = slopes[0]
    coefficients[1:-1] = slopes[1:] - slopes[:-1]
    coefficients[-1] = -slopes[-1]
    for j in range(16):
        a1[j, 0:6:2] = normals[j]
        a1[j, 1:6:2] = -normals[j]
        a1[j, 6:40] = -coefficients[:, j]
        b1[j] = -bounds[0, j]
    a1[16, 2 * axis] = -1.0
    a1[16, 2 * axis + 1] = 1.0
    b1[16] = knots[0]
    a1[17, 2 * axis] = 1.0
    a1[17, 2 * axis + 1] = -1.0
    b1[17] = -knots[-1]

    scolor = knots[::3]
    ds = float(scolor[1] - scolor[0])
    dx = float(xknots[1] - xknots[0])
    for i in range(12):
        a0[40 + i, axis] = -10.0 / ds
        b0[40 + i] = scolor[i] / ds
    for j in range(4):
        plus, minus = 52 + 2 * j, 53 + 2 * j
        a0[plus, :3] = 10.0 * color_direction / dx
        b0[plus] = -xknots[j] / dx
        a0[minus, :3] = -10.0 * color_direction / dx
        b0[minus] = xknots[j] / dx
        a1[114 + 2 * j, plus] = 1.0
        a1[115 + 2 * j, minus] = 1.0

    # Exact nodal hats for a consistently triangulated rectangular lattice:
    # phi(a,b) = ReLU(1 - max(0,a,b) - max(0,-a,-b)).
    for i in range(12):
        for j in range(4):
            index = 4 * i + j
            positive, negative = 18 + 2 * index, 19 + 2 * index
            a1[positive, 6 + 3 * i] = 1.0 / ds
            a1[positive, 52 + 2 * j] = -1.0
            a1[negative, 40 + i] = 1.0
            a1[negative, 53 + 2 * j] = -1.0
            a2[1 + index, positive] = -1.0
            a2[1 + index, negative] = -1.0
            a2[1 + index, 114 + 2 * j] = -1.0
            a2[1 + index, 115 + 2 * j] = -1.0
            b2[1 + index] = 1.0

    epsilon = max(0.5 * float(step.min()), 1e-6)
    a2[0, :18] = -1.0 / epsilon
    b2[0] = 1.0
    ids = np.arange(49)
    a3[ids, ids] = 1.0
    cross = [j for j in range(3) if j != axis]
    thickness = max(float(np.min(np.ptp(body[:, cross], axis=0))), 1e-3)
    result['alpha_linear.weight'][0, 0] = 64.0 / thickness

    ids = np.arange(48)
    result['feature_linear.weight'][ids, ids + 1] = 1.0
    result['views_linears.0.weight'][ids, ids] = 1.0
    base_logit = _logit(base)
    result['rgb_linear.weight'][:, :48] = (_logit(nodes) - base_logit).T
    result['rgb_linear.bias'][:] = base_logit
    return result


def build(images, cameras, intrinsics):
    images = np.asarray(images)
    cameras = np.asarray(cameras, np.float64)
    intrinsics = np.asarray(intrinsics, np.float64)
    if images.ndim != 4 or images.shape[-1] != 3:
        raise ValueError('images must have shape (V,H,W,3)')
    if cameras.shape != (len(images), 4, 4) or intrinsics.shape != (len(images), 3, 3):
        raise ValueError('camera and intrinsic array shapes do not match images')
    views, base = _prepare(images, cameras, intrinsics)
    empty = _weights()
    empty['rgb_linear.bias'][:] = _logit(base)
    if not views:
        return empty
    lo, hi = _bounds(views)
    if np.any(hi <= lo):
        return empty

    # Two predetermined spatial resolutions; no rendered candidates are scored.
    coarse_counts = np.full(3, 56, np.int32)
    coarse_step = (hi - lo) / (coarse_counts - 1)
    coarse_points = _grid(lo, hi, coarse_counts)
    coarse_body = coarse_points[_carve(coarse_points, views)]
    del coarse_points
    if len(coarse_body) == 0:
        return empty
    fine_lo = np.maximum(lo, coarse_body.min(axis=0) - 2.0 * coarse_step)
    fine_hi = np.minimum(hi, coarse_body.max(axis=0) + 2.0 * coarse_step)
    counts = np.full(3, 80, np.int32)
    counts[int(np.argmax(fine_hi - fine_lo))] = 192
    step = (fine_hi - fine_lo) / (counts - 1)
    fine_points = _grid(fine_lo, fine_hi, counts)
    body = fine_points[_carve(fine_points, views)]
    del fine_points
    if len(body) == 0:
        body, step = coarse_body, coarse_step
    if np.any(step <= 0.0):
        return empty

    axis, cross, knots, normals, bounds, centers = _profile(body, step)
    points, surface_normals, radial = _surface(axis, cross, knots, normals, bounds, centers)
    colors, valid = _sample_colors(points, surface_normals, views, base)
    direction, xknots, nodes = _color_grid(points, radial, colors, valid,
                                         axis, cross, knots, step, base)
    return _compile(axis, knots, normals, bounds, direction, xknots,
                    nodes, step, body, base)
