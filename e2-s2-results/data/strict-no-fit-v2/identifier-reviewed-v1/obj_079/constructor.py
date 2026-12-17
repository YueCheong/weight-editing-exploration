import numpy as np
from scipy import ndimage


def _blank():
    w = {}
    for i in range(4):
        n = 63 if i == 0 else 128
        w['pts_linears.%d.weight' % i] = np.zeros((128, n), np.float32)
        w['pts_linears.%d.bias' % i] = np.zeros(128, np.float32)
        if i:
            w['pts_linears.%d.weight' % i][:] = np.eye(128, dtype=np.float32)
    for name, shape in [('alpha_linear', (1, 128)),
                        ('feature_linear', (128, 128)),
                        ('views_linears.0', (64, 155)),
                        ('rgb_linear', (3, 64))]:
        w[name + '.weight'] = np.zeros(shape, np.float32)
        w[name + '.bias'] = np.zeros(shape[0], np.float32)
    return w


def _logit(x):
    x = np.clip(x, 0.005, 0.995)
    return np.log(x) - np.log1p(-x)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _project(points, camera, intrinsic):
    # Row-vector equivalent of R.T @ (point - translation).
    p = (points - camera[:3, 3]) @ camera[:3, :3]
    z = -p[:, 2]
    den = np.maximum(z, 1e-12)
    u = intrinsic[0, 0] * p[:, 0] / den + intrinsic[0, 2]
    v = intrinsic[1, 2] - intrinsic[1, 1] * p[:, 1] / den
    return u, v, z


def _sample(a, u, v, order=1, outside=-10000.0):
    return ndimage.map_coordinates(a, np.stack((v, u)), order=order,
                                  mode='constant', cval=outside,
                                  prefilter=False)


def _grid(lo, hi, resolution):
    step = float(np.max(hi - lo)) / float(resolution)
    shape = np.maximum(1, np.ceil((hi - lo) / step).astype(np.int64))
    axes = [lo[a] + step * (np.arange(shape[a]) + 0.5) for a in range(3)]
    mesh = np.meshgrid(*axes, indexing='ij')
    points = np.stack(mesh, axis=-1).reshape(-1, 3)
    return points, tuple(int(x) for x in shape), step


def _carve(points, cameras, intrinsics, signed_masks, coarse_step=0.0):
    alive = np.arange(len(points), dtype=np.int64)
    for view in range(len(cameras)):
        pieces = []
        for start in range(0, len(alive), 131072):
            ids = alive[start:start + 131072]
            u, v, z = _project(points[ids], cameras[view], intrinsics[view])
            s = _sample(signed_masks[view], u, v)
            margin = 0.35
            if coarse_step > 0.0:
                focal = max(intrinsics[view, 0, 0], intrinsics[view, 1, 1])
                margin = 0.75 + 1.2 * coarse_step * focal / np.maximum(z, 1e-8)
            good = (z >= 2.0) & (z <= 6.0) & (s >= -margin)
            if np.any(good):
                pieces.append(ids[good])
        if not pieces:
            return np.empty(0, dtype=np.int64)
        alive = np.concatenate(pieces)
    return alive


def _frustum_bounds(masks, cameras, intrinsics):
    lo = np.full(3, -np.inf)
    hi = np.full(3, np.inf)
    height, width = masks.shape[1:]
    for view in range(len(cameras)):
        yy, xx = np.nonzero(masks[view])
        if len(xx) == 0:
            return None, None
        left = max(0, int(xx.min()) - 2)
        right = min(width - 1, int(xx.max()) + 2)
        top = max(0, int(yy.min()) - 2)
        bottom = min(height - 1, int(yy.max()) + 2)
        k = intrinsics[view]
        directions = np.array([[(u - k[0, 2]) / k[0, 0],
                                -(v - k[1, 2]) / k[1, 1], -1.0]
                               for u in (left, right)
                               for v in (top, bottom)], dtype=np.float64)
        rays = directions @ cameras[view, :3, :3].T
        vertices = np.concatenate([cameras[view, :3, 3] + depth * rays
                                   for depth in (2.0, 6.0)], axis=0)
        lo = np.maximum(lo, vertices.min(axis=0))
        hi = np.minimum(hi, vertices.max(axis=0))
    return lo, hi


def _medial_balls(occupied, origin, step, limit=122):
    distance = ndimage.distance_transform_edt(occupied).astype(np.float32)
    distance *= step
    ridge = np.zeros(occupied.shape, dtype=bool)
    for axis in range(3):
        maximum = ndimage.maximum_filter1d(distance, 3, axis=axis,
                                          mode='constant', cval=0.0)
        minimum = ndimage.minimum_filter1d(distance, 3, axis=axis,
                                          mode='constant', cval=0.0)
        ridge |= (distance >= maximum) & (distance > minimum)
    ridge &= occupied
    ijk = np.argwhere(ridge)
    if len(ijk) == 0:
        return np.empty((0, 3)), np.empty(0)
    radii = distance[tuple(ijk.T)].astype(np.float64) - 0.5 * step
    radii = np.maximum(radii, 0.6 * step)
    positions = origin + (ijk.astype(np.float64) + 0.5) * step
    order = np.argsort(-radii, kind='stable')
    positions, radii = positions[order], radii[order]
    available = np.ones(len(radii), dtype=bool)
    chosen = []
    # Fixed geometric thinning, without evaluating any neural field.
    for unused in range(limit):
        remaining = np.flatnonzero(available)
        if len(remaining) == 0:
            break
        j = int(remaining[0])
        chosen.append(j)
        delta = positions - positions[j]
        separation = np.sqrt(np.sum(delta * delta, axis=1))
        available &= separation > 0.70 * radii[j]
        available &= separation + radii > 1.01 * radii[j]
    chosen = np.asarray(chosen, dtype=np.int64)
    return positions[chosen], 1.035 * radii[chosen]


def _colors(images, cameras, intrinsics, signed_masks, occupied,
            origin, step, centers, radii, scene_mean, thin_axis):
    views, height, width = images.shape[:3]
    count = len(centers)
    view_logits = np.empty((views, 3), dtype=np.float64)
    incoming = scene_mean[None, :] - cameras[:, :3, 3]
    incoming /= np.maximum(np.sqrt(np.sum(incoming * incoming, axis=1))[:, None], 1e-12)
    directional_coordinate = incoming[:, thin_axis]
    for view in range(views):
        interior = signed_masks[view] > 2.0
        if not np.any(interior):
            interior = signed_masks[view] > 0.0
        pixels = images[view][interior].astype(np.float64) / 255.0
        view_logits[view] = _logit(np.median(pixels, axis=0))
    order = np.argsort(directional_coordinate, kind='stable')
    endpoint_count = min(max(1, views // 2), max(3, views // 8))
    low, high = order[:endpoint_count], order[-endpoint_count:]
    separation = float(np.mean(directional_coordinate[high]) -
                       np.mean(directional_coordinate[low]))
    slope = np.zeros(3, dtype=np.float64)
    if separation > 0.25:
        # Explicit interpolation between two observed endpoint statistics.
        slope = (np.median(view_logits[high], axis=0) -
                 np.median(view_logits[low], axis=0)) / separation
        slope = np.clip(slope, -3.0, 3.0)
    fallback = _sigmoid(np.median(view_logits -
                                  directional_coordinate[:, None] * slope[None, :], axis=0))
    surface = occupied & ~ndimage.binary_erosion(occupied, border_value=0)
    surface_points = origin + (np.argwhere(surface).astype(np.float64) + 0.5) * step
    observations = np.empty((views, count, 3), dtype=np.float64)
    visibility_gap = np.full((views, count), np.inf, dtype=np.float64)
    for view in range(views):
        camera, intrinsic = cameras[view], intrinsics[view]
        u, v, z = _project(surface_points, camera, intrinsic)
        ui, vi = np.rint(u).astype(np.int64), np.rint(v).astype(np.int64)
        inside = (z > 0.0) & (ui >= 0) & (ui < width) & (vi >= 0) & (vi < height)
        depth = np.full(height * width, np.inf, dtype=np.float64)
        np.minimum.at(depth, vi[inside] * width + ui[inside], z[inside])
        depth = ndimage.minimum_filter(depth.reshape(height, width), size=3,
                                       mode='constant', cval=np.inf)
        u, v, z = _project(centers, camera, intrinsic)
        first_depth = _sample(depth, u, v, order=0, outside=np.inf)
        foreground_distance = _sample(signed_masks[view], u, v)
        ray = centers - camera[:3, 3]
        ray_length = np.sqrt(np.sum(ray * ray, axis=1))
        unit_ray = ray / np.maximum(ray_length[:, None], 1e-12)
        ball_front = z * (1.0 - radii / np.maximum(ray_length, 1e-12))
        valid = ((u >= 1.0) & (u <= width - 2.0) &
                 (v >= 1.0) & (v <= height - 2.0) &
                 (z >= 2.0) & (z <= 6.0) &
                 (foreground_distance > 0.65) & np.isfinite(first_depth))
        visibility_gap[view, valid] = np.abs(ball_front[valid] - first_depth[valid])
        pixel = np.empty((count, 3), dtype=np.float64)
        for channel in range(3):
            plane = images[view, :, :, channel].astype(np.float32) / 255.0
            pixel[:, channel] = _sample(plane, u, v, outside=1.0)
        observations[view] = _sigmoid(_logit(pixel) -
                                      unit_ray[:, thin_axis, None] * slope[None, :])
    colors = np.empty((count, 3), dtype=np.float64)
    for j in range(count):
        valid = np.flatnonzero(np.isfinite(visibility_gap[:, j]))
        if len(valid) == 0:
            colors[j] = fallback
            continue
        selected = valid[visibility_gap[valid, j] <= max(2.5 * step, 0.45 * radii[j])]
        if len(selected) == 0:
            ordering = np.argsort(visibility_gap[valid, j], kind='stable')
            selected = valid[ordering[:min(6, len(valid))]]
        colors[j] = np.median(observations[selected, j], axis=0)
    return np.clip(colors, 0.005, 0.995), slope


def _compile(centers, radii, colors, slope, thin_axis, step):
    w = _blank()
    count = len(centers)
    first = w['pts_linears.0.weight']
    bias = w['pts_linears.0.bias']
    # Encoding level 4 has frequency 16 on q = XYZ / 10.
    level = 4
    frequency = 16.0 / 10.0
    sin_start = 3 + 6 * level
    cos_start = sin_start + 3
    for j in range(count):
        amplitude = 2.0 / (frequency * frequency * radii[j] * radii[j])
        phase = frequency * centers[j]
        first[j, sin_start:sin_start + 3] = amplitude * np.sin(phase)
        first[j, cos_start:cos_start + 3] = amplitude * np.cos(phase)
        bias[j] = 1.0 - 3.0 * amplitude
    lower = np.min(centers - 1.10 * radii[:, None], axis=0) - 2.0 * step
    upper = np.max(centers + 1.10 * radii[:, None], axis=0) + 2.0 * step
    for axis in range(3):
        first[122 + 2 * axis, axis] = 10.0
        bias[122 + 2 * axis] = -upper[axis]
        first[123 + 2 * axis, axis] = -10.0
        bias[123 + 2 * axis] = lower[axis]
    w['alpha_linear.weight'][0, :count] = 48.0 / radii
    w['alpha_linear.weight'][0, 122:128] = -1.0e7
    mixture_weight = np.minimum(3.0, np.median(radii) / radii)
    feature = w['feature_linear.weight']
    for channel in range(3):
        feature[2 * channel, :count] = mixture_weight * colors[:, channel]
        feature[2 * channel + 1, :count] = mixture_weight * (1.0 - colors[:, channel])
    # sigmoid(log(sum(c*h)) - log(sum((1-c)*h))) normalizes RGB.
    # These knots and spline coefficients are fixed analytic constants.
    knots = np.array([0.0002, 0.0015, 0.008, 0.03, 0.10,
                      0.30, 0.85, 2.4, 6.8, 20.0], dtype=np.float64)
    segment_slope = np.diff(np.log(knots)) / np.diff(knots)
    hinge_coefficient = np.concatenate(([segment_slope[0]],
                                        np.diff(segment_slope),
                                        [-segment_slope[-1]]))
    view_weight = w['views_linears.0.weight']
    view_bias = w['views_linears.0.bias']
    rgb_weight = w['rgb_linear.weight']
    for term in range(6):
        channel = term // 2
        sign = 1.0 if term % 2 == 0 else -1.0
        for k in range(10):
            row = 10 * term + k
            view_weight[row, term] = 1.0
            view_bias[row] = -knots[k]
            rgb_weight[channel, row] = sign * hinge_coefficient[k]
    view_weight[60, 128 + thin_axis] = 1.0
    view_bias[60] = 1.0
    rgb_weight[:, 60] = slope
    w['rgb_linear.bias'][:] = -slope
    return w


def build(images, cameras, intrinsics):
    images = np.asarray(images, dtype=np.uint8)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    masks = np.min(images, axis=-1) < 248
    if len(images) == 0 or not np.all(np.any(masks, axis=(1, 2))):
        return _blank()
    signed_masks = np.empty(masks.shape, dtype=np.float32)
    for view in range(len(images)):
        signed_masks[view] = (ndimage.distance_transform_edt(masks[view]) -
                              ndimage.distance_transform_edt(~masks[view])).astype(np.float32)
    lo, hi = _frustum_bounds(masks, cameras, intrinsics)
    if lo is None or np.any(hi <= lo):
        return _blank()
    coarse_points, coarse_shape, coarse_step = _grid(lo, hi, 64)
    coarse_ids = _carve(coarse_points, cameras, intrinsics,
                        signed_masks, coarse_step=coarse_step)
    if len(coarse_ids) == 0:
        return _blank()
    lo_fine = np.maximum(lo, coarse_points[coarse_ids].min(axis=0) - 2.0 * coarse_step)
    hi_fine = np.minimum(hi, coarse_points[coarse_ids].max(axis=0) + 2.0 * coarse_step)
    del coarse_points, coarse_ids
    points, shape, step = _grid(lo_fine, hi_fine, 256)
    ids = _carve(points, cameras, intrinsics, signed_masks)
    if len(ids) == 0:
        return _blank()
    scene_mean = np.mean(points[ids], axis=0)
    extent = points[ids].max(axis=0) - points[ids].min(axis=0)
    thin_axis = int(np.argmin(extent))
    occupied = np.zeros(shape, dtype=bool)
    occupied.reshape(-1)[ids] = True
    del points, ids
    centers, radii = _medial_balls(occupied, lo_fine, step, limit=122)
    if len(centers) == 0:
        return _blank()
    colors, slope = _colors(images, cameras, intrinsics, signed_masks,
                            occupied, lo_fine, step, centers, radii,
                            scene_mean, thin_axis)
    return _compile(centers, radii, colors, slope, thin_axis, step)
