import numpy as np
import scipy.ndimage as ndi
from scipy.spatial import cKDTree


def _blank_state():
    s = {}
    for i in range(4):
        prefix = 'pts_linears.%d.' % i
        s[prefix + 'weight'] = np.zeros((128, 63 if i == 0 else 128), dtype=np.float32)
        s[prefix + 'bias'] = np.zeros(128, dtype=np.float32)
    for name, shape in [('alpha_linear', (1, 128)),
                        ('feature_linear', (128, 128)),
                        ('views_linears.0', (64, 155)),
                        ('rgb_linear', (3, 64))]:
        s[name + '.weight'] = np.zeros(shape, dtype=np.float32)
        s[name + '.bias'] = np.zeros(shape[0], dtype=np.float32)
    return s


def _foreground(im):
    border = np.concatenate((im[:6].reshape(-1, 3), im[-6:].reshape(-1, 3),
                             im[:, :6].reshape(-1, 3), im[:, -6:].reshape(-1, 3)), axis=0)
    bg = np.median(border.astype(np.float64), axis=0)
    noise = np.median(np.abs(border.astype(np.float64) - bg))
    difference = np.max(np.abs(im.astype(np.float32) - bg), axis=2)
    m = difference > max(10.0, 6.0 * float(noise))
    labels, count = ndi.label(m)
    if count == 0:
        return m
    sizes = np.bincount(labels.ravel())
    cutoff = max(6, int(0.0003 * sizes[1:].max()))
    keep = sizes >= cutoff
    keep[0] = False
    m = keep[labels]
    m = ndi.binary_closing(m, structure=np.ones((3, 3), dtype=bool))
    return ndi.binary_fill_holes(m)


def _project(p, camera, intrinsic):
    # Row-vector form of R.T @ (p - t); no matrix inversion.
    pc = (p - camera[:3, 3]) @ camera[:3, :3]
    depth = -pc[:, 2]
    safe_depth = np.where(depth > 1e-9, depth, 1.0)
    u = intrinsic[0, 0] * pc[:, 0] / safe_depth + intrinsic[0, 2]
    v = -intrinsic[1, 1] * pc[:, 1] / safe_depth + intrinsic[1, 2]
    return u, v, depth


def _sample(a, u, v):
    height, width = a.shape[:2]
    u = np.clip(u, 0.0, width - 1.0)
    v = np.clip(v, 0.0, height - 1.0)
    x0 = np.floor(u).astype(np.int64)
    y0 = np.floor(v).astype(np.int64)
    x1 = np.minimum(x0 + 1, width - 1)
    y1 = np.minimum(y0 + 1, height - 1)
    dx, dy = u - x0, v - y0
    if a.ndim == 3:
        dx, dy = dx[:, None], dy[:, None]
    return ((1.0 - dx) * (1.0 - dy) * a[y0, x0]
            + dx * (1.0 - dy) * a[y0, x1]
            + (1.0 - dx) * dy * a[y1, x0]
            + dx * dy * a[y1, x1])


def _frustum_bounds(masks, cameras, intrinsics, valid):
    lower = np.full(3, -np.inf)
    upper = np.full(3, np.inf)
    for j in valid:
        yy, xx = np.nonzero(masks[j])
        us = [float(xx.min()) - 2.0, float(xx.max()) + 2.0]
        vs = [float(yy.min()) - 2.0, float(yy.max()) + 2.0]
        k = intrinsics[j]
        rays = np.array([[(u - k[0, 2]) / k[0, 0],
                          -(v - k[1, 2]) / k[1, 1], -1.0]
                         for u in us for v in vs], dtype=np.float64)
        corners = np.concatenate((2.0 * rays, 6.0 * rays), axis=0)
        corners = corners @ cameras[j, :3, :3].T + cameras[j, :3, 3]
        lower = np.maximum(lower, corners.min(axis=0))
        upper = np.minimum(upper, corners.max(axis=0))
    return lower, upper


def _carve(lower, upper, resolution, silhouettes, cameras, intrinsics, valid):
    step = float(np.max(upper - lower)) / float(resolution)
    shape = np.maximum(2, np.ceil((upper - lower) / step).astype(np.int64))
    shape = tuple(int(x) for x in shape)
    ijk = np.indices(shape, dtype=np.int32).reshape(3, -1).T
    points = lower + (ijk.astype(np.float64) + 0.5) * step
    del ijk
    alive = np.arange(len(points), dtype=np.int64)
    for j in valid:
        if len(alive) == 0:
            break
        u, v, depth = _project(points[alive], cameras[j], intrinsics[j])
        x = np.rint(u).astype(np.int64)
        y = np.rint(v).astype(np.int64)
        good = ((depth >= 2.0) & (depth <= 6.0)
                & (x >= 0) & (x < 400) & (y >= 0) & (y < 400))
        candidates = np.flatnonzero(good)
        good[candidates] &= silhouettes[j][y[candidates], x[candidates]]
        alive = alive[good]
    occupied = np.zeros(shape, dtype=bool)
    occupied.ravel()[alive] = True
    return points[alive], alive, occupied, step


def _partition(points, count):
    leaves = []
    def divide(ids, budget):
        if budget <= 1:
            leaves.append(ids)
            return
        extent = np.ptp(points[ids], axis=0)
        axis = int(np.argmax(extent))
        ordered = ids[np.argsort(points[ids, axis], kind='mergesort')]
        left_budget = budget // 2
        cut = (len(ids) * left_budget) // budget
        divide(ordered[:cut], left_budget)
        divide(ordered[cut:], budget - left_budget)
    divide(np.arange(len(points), dtype=np.int64), min(count, len(points)))
    return leaves


def _surface_observations(points, flat_ids, occupied, step, images,
                          masks, cameras, intrinsics, valid, default_color):
    surface = occupied & ~ndi.binary_erosion(
        occupied, structure=np.ones((3, 3, 3), dtype=bool), border_value=0)
    flags = surface.ravel()[flat_ids]
    surface_ids = flat_ids[flags]
    p = points[flags]
    smoothed = ndi.gaussian_filter(occupied.astype(np.float32), sigma=1.0)
    gradients = np.gradient(smoothed)
    normals = -np.stack([g.ravel()[surface_ids] for g in gradients], axis=1).astype(np.float64)
    normals /= np.maximum(np.sqrt(np.sum(normals * normals, axis=1, keepdims=True)), 1e-12)
    del gradients, smoothed, surface

    center = points.mean(axis=0)
    directions = cameras[valid, :3, 3] - center
    directions /= np.maximum(np.sqrt(np.sum(directions * directions, axis=1, keepdims=True)), 1e-12)
    dots = np.clip(directions @ directions.T, -1.0, 1.0)
    angular_weight = 1.0 / np.exp((dots - 1.0) / 0.04).sum(axis=1)
    numerator = np.zeros((len(p), 3), dtype=np.float64)
    denominator = np.zeros(len(p), dtype=np.float64)

    for ordinal, j in enumerate(valid):
        u, v, depth = _project(p, cameras[j], intrinsics[j])
        x = np.rint(u).astype(np.int64)
        y = np.rint(v).astype(np.int64)
        in_frame = ((depth > 0.0) & (u >= 0.0) & (u <= 399.0)
                    & (v >= 0.0) & (v <= 399.0))
        ids = np.flatnonzero(in_frame)
        # Geometric visibility of hull samples, without evaluating the network.
        zbuffer = np.full((400, 400), np.inf, dtype=np.float64)
        np.minimum.at(zbuffer.ravel(), y[ids] * 400 + x[ids], depth[ids])
        zbuffer = ndi.minimum_filter(zbuffer, size=3, mode='constant', cval=np.inf)
        visible = np.zeros(len(p), dtype=bool)
        visible[ids] = depth[ids] <= zbuffer[y[ids], x[ids]] + 2.5 * step
        toward_camera = cameras[j, :3, 3] - p
        lengths = np.sqrt(np.sum(toward_camera * toward_camera, axis=1))
        facing = np.sum(normals * toward_camera, axis=1) / np.maximum(lengths, 1e-12)
        clearance = _sample(ndi.distance_transform_edt(masks[j]), u, v)
        weights = (np.maximum(facing, 0.0) ** 4
                   * np.clip((clearance - 0.5) / 2.0, 0.0, 1.0)
                   * visible * angular_weight[ordinal])
        rgb = _sample(images[j].astype(np.float64) / 255.0, u, v)
        numerator += weights[:, None] * rgb
        denominator += weights

    colors = np.tile(default_color, (len(p), 1))
    known = denominator > 1e-12
    colors[known] = numerator[known] / denominator[known, None]
    if np.any(known) and np.any(~known):
        tree = cKDTree(p[known])
        _, nearest = tree.query(p[~known], k=1)
        colors[~known] = colors[known][nearest]
    return p, flags, normals, colors


def _support_planes(points, step):
    # Fixed directions; offsets are direct geometric support bounds.
    number = 115
    j = np.arange(number, dtype=np.float64) + 0.5
    z = 1.0 - 2.0 * j / number
    radius = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    angle = j * (np.pi * (3.0 - np.sqrt(5.0)))
    sphere = np.column_stack((radius * np.cos(angle), radius * np.sin(angle), z))
    directions = np.concatenate((np.eye(3), -np.eye(3), sphere), axis=0)
    bounds = np.full(len(directions), -np.inf, dtype=np.float64)
    for start in range(0, len(points), 8192):
        bounds = np.maximum(bounds, (points[start:start + 8192] @ directions.T).max(axis=0))
    bounds += 0.5 * step * np.abs(directions).sum(axis=1)
    return directions, bounds


def build(images, cameras, intrinsics):
    images = np.asarray(images)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    if images.ndim != 4 or images.shape[1:] != (400, 400, 3):
        raise ValueError('Expected images with shape (V,400,400,3)')
    views = images.shape[0]
    if cameras.shape != (views, 4, 4) or intrinsics.shape != (views, 3, 3):
        raise ValueError('Camera or intrinsic shape mismatch')
    state = _blank_state()
    masks = [_foreground(im) for im in images]
    valid = np.array([i for i, m in enumerate(masks) if np.count_nonzero(m) >= 16], dtype=np.int64)
    if len(valid) == 0:
        return state
    default_color = np.mean([images[j][masks[j]].mean(axis=0) / 255.0 for j in valid], axis=0)
    silhouettes = [ndi.binary_dilation(m, iterations=1) for m in masks]
    lower, upper = _frustum_bounds(masks, cameras, intrinsics, valid)
    if not np.all(np.isfinite(lower)) or not np.all(np.isfinite(upper)) or np.any(upper <= lower):
        return state

    # Two predetermined geometric sampling resolutions; no model selection.
    coarse, coarse_ids, coarse_volume, coarse_step = _carve(
        lower, upper, 72, silhouettes, cameras, intrinsics, valid)
    del coarse_ids, coarse_volume
    if len(coarse) == 0:
        return state
    fine_lower = np.maximum(lower, coarse.min(axis=0) - 4.0 * coarse_step)
    fine_upper = np.minimum(upper, coarse.max(axis=0) + 4.0 * coarse_step)
    del coarse
    points, flat_ids, occupied, step = _carve(
        fine_lower, fine_upper, 180, silhouettes, cameras, intrinsics, valid)
    if len(points) == 0:
        return state

    leaves = _partition(points, 125)
    number = len(leaves)
    centers = np.empty((number, 3), dtype=np.float64)
    radii = np.empty((number, 3), dtype=np.float64)
    owner = np.empty(len(points), dtype=np.int32)
    for i, ids in enumerate(leaves):
        local = points[ids]
        centers[i] = local.mean(axis=0)
        variance = np.mean((local - centers[i]) ** 2, axis=0)
        radii[i] = np.maximum(1.10 * np.sqrt(5.0 * variance) + 0.6 * step, 1.6 * step)
        owner[ids] = i

    surface_points, flags, normals, surface_colors = _surface_observations(
        points, flat_ids, occupied, step, images, masks, cameras, intrinsics, valid, default_color)
    surface_owner = owner[flags]
    area_weights = 1.0 / np.maximum(np.abs(normals).sum(axis=1), 1.0)
    mass = np.bincount(surface_owner, weights=area_weights, minlength=number)
    colors = np.tile(default_color, (number, 1))
    for channel in range(3):
        total = np.bincount(surface_owner, weights=area_weights * surface_colors[:, channel], minlength=number)
        observed = mass > 0.0
        colors[observed, channel] = total[observed] / mass[observed]
    missing = mass <= 0.0
    if np.any(missing):
        tree = cKDTree(surface_points)
        _, nearest = tree.query(centers[missing], k=1)
        colors[missing] = surface_colors[nearest]
    colors = np.clip(colors, 1.0 / 255.0, 254.0 / 255.0)
    plane_directions, plane_bounds = _support_planes(surface_points, step)

    w0 = state['pts_linears.0.weight']
    b0 = state['pts_linears.0.bias']
    # Frequency 8 in q = XYZ/10 is spatial frequency 0.8.
    # Each activation is relu(1 + sum A*(cos(k*(x-c))-1)).
    frequency_level = 3
    spatial_frequency = 0.8
    sin_start = 3 + 6 * frequency_level
    cos_start = sin_start + 3
    amplitude = 2.0 / (spatial_frequency * radii) ** 2
    phase = spatial_frequency * centers
    w0[:number, sin_start:sin_start + 3] = amplitude * np.sin(phase)
    w0[:number, cos_start:cos_start + 3] = amplitude * np.cos(phase)
    b0[:number] = 1.0 - amplitude.sum(axis=1)
    shifts = np.maximum(2.0, 1.0 + np.maximum(np.abs(points.min(axis=0)), np.abs(points.max(axis=0))))
    for axis in range(3):
        w0[125 + axis, axis] = 10.0
        b0[125 + axis] = shifts[axis]

    w1 = state['pts_linears.1.weight']
    b1 = state['pts_linears.1.bias']
    for channel in range(3):
        w1[2 * channel, :number] = colors[:, channel]
        w1[2 * channel + 1, :number] = 1.0 - colors[:, channel]
    w1[6, :number] = 1.0
    w1[7:128, 125:128] = plane_directions
    b1[7:128] = -plane_bounds - plane_directions @ shifts

    w2 = state['pts_linears.2.weight']
    b2 = state['pts_linears.2.bias']
    # Fixed interpolation of the known logarithm, not fitted coefficients.
    knots = np.geomspace(1e-4, float(max(number, 1)), 21)
    slopes = np.diff(np.log(knots)) / np.diff(knots)
    coefficients = np.empty(21, dtype=np.float64)
    coefficients[0] = slopes[0]
    coefficients[1:-1] = np.diff(slopes)
    coefficients[-1] = -slopes[-1]
    for channel in range(6):
        start = 21 * channel
        w2[start:start + 21, channel] = 1.0
        b2[start:start + 21] = -knots
    w2[126, 6] = 1.0
    w2[126, 7:128] = -12.0 / step

    w3 = state['pts_linears.3.weight']
    for channel in range(6):
        w3[channel, 21 * channel:21 * channel + 21] = coefficients
    w3[6, 126] = 1.0
    state['alpha_linear.weight'][0, 6] = 24.0 / step

    # sigmoid(log(sum h*c) - log(sum h*(1-c))) normalizes color.
    for channel in range(6):
        state['feature_linear.weight'][channel, channel] = 1.0
        state['views_linears.0.weight'][channel, channel] = 1.0
    for channel in range(3):
        state['rgb_linear.weight'][channel, 2 * channel] = 1.0
        state['rgb_linear.weight'][channel, 2 * channel + 1] = -1.0
    return state
