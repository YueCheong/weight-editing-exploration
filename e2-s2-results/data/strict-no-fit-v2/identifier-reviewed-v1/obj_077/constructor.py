import numpy as np
import scipy.ndimage as ndi


def _empty_weights():
    out = {}
    for i, n in enumerate((63, 128, 128, 128)):
        out['pts_linears.%d.weight' % i] = np.zeros((128, n), np.float32)
        out['pts_linears.%d.bias' % i] = np.zeros(128, np.float32)
    for name, rows, cols in (
        ('alpha_linear', 1, 128),
        ('feature_linear', 128, 128),
        ('views_linears.0', 64, 155),
        ('rgb_linear', 3, 64),
    ):
        out[name + '.weight'] = np.zeros((rows, cols), np.float32)
        out[name + '.bias'] = np.zeros(rows, np.float32)
    return out


def _project(points, camera, intrinsic):
    # Row-vector equivalent of R.T @ (point - translation).
    p = (points - camera[:3, 3]) @ camera[:3, :3]
    depth = -p[:, 2]
    denominator = np.maximum(depth, 1.e-12)
    u = intrinsic[0, 0] * p[:, 0] / denominator + intrinsic[0, 2]
    v = intrinsic[1, 2] - intrinsic[1, 1] * p[:, 1] / denominator
    return u, v, depth


def _sample(array, u, v):
    h, w = array.shape[:2]
    u = np.clip(u, 0., w - 1.000001)
    v = np.clip(v, 0., h - 1.000001)
    x = np.floor(u).astype(np.int64)
    y = np.floor(v).astype(np.int64)
    a = u - x
    b = v - y
    if array.ndim == 3:
        a = a[:, None]
        b = b[:, None]
    return ((1. - a) * (1. - b) * array[y, x]
            + a * (1. - b) * array[y, x + 1]
            + (1. - a) * b * array[y + 1, x]
            + a * b * array[y + 1, x + 1])


def _frustum_bounds(masks, cameras, intrinsics):
    lower = np.full(3, -np.inf)
    upper = np.full(3, np.inf)
    for mask, camera, k in zip(masks, cameras, intrinsics):
        yy, xx = np.nonzero(mask)
        if len(xx) == 0:
            return None
        us = (float(xx.min()) - 2., float(xx.max()) + 2.)
        vs = (float(yy.min()) - 2., float(yy.max()) + 2.)
        corners = []
        for depth in (2., 6.):
            for u in us:
                for v in vs:
                    local = np.array([(u - k[0, 2]) / k[0, 0],
                                      -(v - k[1, 2]) / k[1, 1], -1.])
                    corners.append(camera[:3, 3] + depth * (camera[:3, :3] @ local))
        corners = np.asarray(corners)
        lower = np.maximum(lower, corners.min(axis=0))
        upper = np.minimum(upper, corners.max(axis=0))
    if np.any(upper <= lower):
        return None
    return lower, upper


def _carve(lower, upper, step, distances, cameras, intrinsics, order, conservative):
    axes = [np.arange(lower[a] + .5 * step, upper[a], step, dtype=np.float64)
            for a in range(3)]
    if any(len(a) == 0 for a in axes):
        return None, axes
    shape = tuple(len(a) for a in axes)
    grid = np.meshgrid(*axes, indexing='ij')
    points = np.stack(grid, axis=-1).reshape(-1, 3)
    active = np.arange(len(points), dtype=np.int64)
    for j in order:
        if len(active) == 0:
            break
        u, v, depth = _project(points[active], cameras[j], intrinsics[j])
        valid = np.flatnonzero((depth >= 2.) & (depth <= 6.))
        if len(valid) == 0:
            active = active[:0]
            break
        signed_distance = ndi.map_coordinates(
            distances[j], np.vstack((v[valid], u[valid])), order=1,
            mode='constant', cval=-1.e6, prefilter=False)
        tolerance = .65
        if conservative:
            focal = max(intrinsics[j, 0, 0], intrinsics[j, 1, 1])
            tolerance = tolerance + 1.05 * step * focal / depth[valid]
        active = active[valid[signed_distance >= -tolerance]]
    occupied = np.zeros(len(points), dtype=bool)
    occupied[active] = True
    return occupied.reshape(shape), axes


def _partition_profile(occupied, axes, step):
    occupied_indices = np.argwhere(occupied)
    extents = (occupied_indices.max(axis=0) - occupied_indices.min(axis=0) + 1) * step
    thin = int(np.argmin(extents))
    other = [a for a in range(3) if a != thin]
    volume = np.transpose(occupied, other + [thin])
    profile = volume.any(axis=2)
    ij = np.argwhere(profile)
    plane = np.column_stack((axes[other[0]][ij[:, 0]], axes[other[1]][ij[:, 1]]))
    left_index = np.argmax(volume, axis=2)[profile]
    right_index = (volume.shape[2] - 1 - np.argmax(volume[:, :, ::-1], axis=2))[profile]
    left = axes[thin][left_index] - .5 * step
    right = axes[thin][right_index] + .5 * step
    count = min(120, len(plane))
    leaves = []

    def split(ids, budget):
        if budget == 1:
            leaves.append(ids)
            return
        axis = int(np.argmax(np.ptp(plane[ids], axis=0)))
        ids = ids[np.argsort(plane[ids, axis], kind='mergesort')]
        first_budget = budget // 2
        second_budget = budget - first_budget
        cut = len(ids) * first_budget // budget
        cut = max(first_budget, min(cut, len(ids) - second_budget))
        split(ids[:cut], first_budget)
        split(ids[cut:], second_budget)

    split(np.arange(len(plane), dtype=np.int64), count)
    labels = np.full(profile.shape, -1, dtype=np.int32)
    centers = np.zeros((count, 3), np.float64)
    radii = np.zeros((count, 3), np.float64)
    for j, ids in enumerate(leaves):
        p = plane[ids]
        mean = p.mean(axis=0)
        deviation = np.sqrt(np.mean((p - mean) ** 2, axis=0))
        centers[j, other] = mean
        radii[j, other] = np.maximum(2.6 * deviation, 1.25 * step)
        lo = left[ids].min()
        hi = right[ids].max()
        centers[j, thin] = .5 * (lo + hi)
        radii[j, thin] = max(.56 * (hi - lo) + .5 * step, 1.25 * step)
        labels[ij[ids, 0], ij[ids, 1]] = j
    lower = np.array([axes[a][occupied_indices[:, a].min()] for a in range(3)]) - 2. * step
    upper = np.array([axes[a][occupied_indices[:, a].max()] for a in range(3)]) + 2. * step
    return centers, radii, labels, thin, other, lower, upper


def _regional_colors(images, cameras, intrinsics, distances, occupied,
                     axes, step, labels, thin, other, count, fallback):
    surface = occupied & ~ndi.binary_erosion(
        occupied, structure=np.ones((3, 3, 3), dtype=bool), border_value=0)
    indices = np.argwhere(surface)
    points = np.column_stack([axes[a][indices[:, a]] for a in range(3)])
    owners = labels[indices[:, other[0]], indices[:, other[1]]]
    smooth = ndi.gaussian_filter(occupied.astype(np.float32), 1., mode='constant')
    normals = np.zeros_like(points)
    index_tuple = tuple(indices.T)
    for a in range(3):
        if occupied.shape[a] > 1:
            gradient = np.gradient(smooth, axis=a)
            normals[:, a] = -gradient[index_tuple]
    normals /= np.maximum(np.sqrt(np.sum(normals * normals, axis=1, keepdims=True)), 1.e-12)

    camera_directions = cameras[:, :3, 2]
    azimuth = np.arctan2(camera_directions[:, 1], camera_directions[:, 0])
    elevation = np.arcsin(np.clip(camera_directions[:, 2], -1., 1.))
    az_bin = np.clip(np.floor((azimuth + np.pi) * 16. / (2. * np.pi)).astype(int), 0, 15)
    el_bin = np.clip(np.floor((elevation + .5 * np.pi) * 8. / np.pi).astype(int), 0, 7)
    bins = az_bin + 16 * el_bin
    populations = np.bincount(bins, minlength=128)
    view_weights = 1. / populations[bins]
    top_direction = camera_directions.mean(axis=0)
    top_direction[thin] = 0.
    top_length = np.sqrt(np.sum(top_direction ** 2))
    if top_length < 1.e-10:
        top_direction = np.zeros(3)
        top_direction[other[-1]] = 1.
    else:
        top_direction /= top_length

    totals = np.zeros((3, count), np.float64)
    sums = np.zeros((3, count, 3), np.float64)
    pooled_weight = np.zeros(count, np.float64)
    pooled_color = np.zeros((count, 3), np.float64)
    height, width = images.shape[1:3]
    for j in range(len(images)):
        u, v, depth = _project(points, cameras[j], intrinsics[j])
        valid = np.flatnonzero((depth >= 2.) & (depth <= 6.) &
                               (u >= 0.) & (u < width - 1.) &
                               (v >= 0.) & (v < height - 1.))
        if len(valid) == 0:
            continue
        px = np.rint(u[valid]).astype(np.int64)
        py = np.rint(v[valid]).astype(np.int64)
        front = np.full((height, width), np.inf, np.float32)
        np.minimum.at(front, (py, px), depth[valid].astype(np.float32))
        front = ndi.minimum_filter(front, size=3, mode='constant', cval=np.inf)
        valid = valid[depth[valid] <= front[py, px] + 2.25 * step]
        if len(valid) == 0:
            continue
        signed_distance = _sample(distances[j], u[valid], v[valid])
        color = _sample(images[j].astype(np.float32) / 255., u[valid], v[valid])
        to_camera = cameras[j, :3, 3] - points[valid]
        to_camera /= np.maximum(np.sqrt(np.sum(to_camera ** 2, axis=1, keepdims=True)), 1.e-12)
        facing = np.maximum(np.sum(normals[valid] * to_camera, axis=1), 0.)
        weight = facing ** 2 * np.clip((signed_distance - .5) / 2., 0., 1.)
        weight *= view_weights[j]
        weight *= (color.min(axis=1) < .98)
        ids = owners[valid]
        pooled_weight += np.bincount(ids, weights=weight, minlength=count)
        for channel in range(3):
            pooled_color[:, channel] += np.bincount(
                ids, weights=weight * color[:, channel], minlength=count)
        side = to_camera[:, thin]
        angular = (
            np.maximum(side, 0.) ** 4,
            np.maximum(-side, 0.) ** 4,
            np.maximum(to_camera @ top_direction, 0.) ** 4 * np.maximum(1. - side ** 2, 0.) ** 2,
        )
        for endpoint in range(3):
            w = weight * angular[endpoint]
            totals[endpoint] += np.bincount(ids, weights=w, minlength=count)
            for channel in range(3):
                sums[endpoint, :, channel] += np.bincount(
                    ids, weights=w * color[:, channel], minlength=count)
    base = np.tile(fallback, (count, 1))
    good = pooled_weight > 1.e-10
    base[good] = pooled_color[good] / pooled_weight[good, None]
    colors = np.tile(base[None, :, :], (3, 1, 1))
    for endpoint in range(3):
        good = totals[endpoint] > 1.e-10
        colors[endpoint, good] = sums[endpoint, good] / totals[endpoint, good, None]
    return np.clip(colors, .02, .98)


def _compile(centers, radii, colors, thin, lower, upper):
    out = _empty_weights()
    count = len(centers)
    w0 = out['pts_linears.0.weight']
    b0 = out['pts_linears.0.bias']
    # Encoding frequency 16 applied to XYZ/10 is 1.6 radians/world-unit.
    frequency_index = 4
    omega = 1.6
    sin_start = 3 + 6 * frequency_index
    cos_start = sin_start + 3
    for j in range(count):
        coefficient = 1. / (2. * np.sin(.5 * omega * radii[j]) ** 2)
        w0[j, sin_start:sin_start + 3] = coefficient * np.sin(omega * centers[j])
        w0[j, cos_start:cos_start + 3] = coefficient * np.cos(omega * centers[j])
        b0[j] = 1. - coefficient.sum()
    # World-space bounding gates eliminate periodic copies of the cosine bumps.
    for a in range(3):
        w0[120 + 2 * a, a] = 10.
        b0[120 + 2 * a] = -upper[a]
        w0[121 + 2 * a, a] = -10.
        b0[121 + 2 * a] = lower[a]

    w1 = out['pts_linears.1.weight']
    b1 = out['pts_linears.1.bias']
    w2 = out['pts_linears.2.weight']
    b2 = out['pts_linears.2.bias']
    w3 = out['pts_linears.3.weight']
    # Fixed interpolation of log(x + epsilon), using adjacent secant slopes.
    knots = np.array([0., .008, .025, .075, .22, .65, 1.9])
    epsilon = .002
    values = np.log(knots + epsilon)
    slopes = np.diff(values) / np.diff(knots)
    coefficients = np.empty(7)
    coefficients[0] = slopes[0]
    coefficients[1:6] = slopes[1:] - slopes[:-1]
    coefficients[6] = 1. / (knots[-1] + epsilon) - slopes[-1]
    offset = 16.
    for endpoint in range(3):
        for channel in range(3):
            field = 3 * endpoint + channel
            c = colors[endpoint, :, channel]
            for complement in range(2):
                first = (2 * field + complement) * 7
                weights = c if complement == 0 else 1. - c
                for k in range(7):
                    w1[first + k, :count] = weights
                    b1[first + k] = -knots[k]
                sign = 1. if complement == 0 else -1.
                w2[field, first:first + 7] = sign * coefficients
            b2[field] = offset
    # Log(T) - log(S-T) yields the logit of the locally averaged RGB.
    w1[126, :count] = 600.
    w1[126, 120:126] = -1.e6
    w2[9, 126] = 1.
    for j in range(10):
        w3[j, j] = 1.
    out['alpha_linear.weight'][0, 9] = 1.
    for j in range(9):
        out['feature_linear.weight'][j, j] = 1.
        out['feature_linear.bias'][j] = -offset

    # Fixed scalar arithmetic in the viewing layer. Q interpolates ReLU(x)^2.
    # [Q(t+e*A)-Q(t-e*A)]/(4e) approximates A*ReLU(t).
    vw = out['views_linears.0.weight']
    vb = out['views_linears.0.bias']
    rw = out['rgb_linear.weight']
    rb = out['rgb_linear.bias']
    square_knots = np.arange(5, dtype=np.float64) * .3
    square_coefficients = np.array([.3, .6, .6, .6, .6])
    product_epsilon = .125
    row = 0
    for channel in range(3):
        for side in range(2):
            for sign in (1., -1.):
                for k in range(5):
                    vw[row, 3 * side + channel] = sign * product_epsilon
                    vw[row, 6 + channel] = -sign * product_epsilon
                    # Input d points camera-to-scene, so the observer is along -d.
                    vw[row, 128 + thin] = -1. if side == 0 else 1.
                    vb[row] = -square_knots[k]
                    rw[channel, row] = sign * square_coefficients[k] / (4. * product_epsilon)
                    row += 1
        vw[60 + channel, 6 + channel] = 1.
        vb[60 + channel] = offset
        rw[channel, 60 + channel] = 1.
        rb[channel] = -offset
    return out


def build(images, cameras, intrinsics):
    images = np.asarray(images)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    if images.ndim != 4 or images.shape[-1] != 3:
        raise ValueError('Expected images with shape (V,H,W,3).')
    if cameras.shape != (len(images), 4, 4) or intrinsics.shape != (len(images), 3, 3):
        raise ValueError('Camera arrays do not match the images.')
    if len(images) == 0:
        return _empty_weights()
    masks = []
    distances = []
    image_means = []
    for image in images:
        foreground = np.min(image, axis=2) < 247
        if not foreground.any():
            return _empty_weights()
        mask = ndi.binary_fill_holes(foreground)
        masks.append(mask)
        distances.append((ndi.distance_transform_edt(mask)
                          - ndi.distance_transform_edt(~mask)).astype(np.float32))
        image_means.append(image[foreground].astype(np.float64).mean(axis=0) / 255.)
    fallback = np.mean(image_means, axis=0)
    bounds = _frustum_bounds(masks, cameras, intrinsics)
    if bounds is None:
        return _empty_weights()
    lower, upper = bounds
    order = np.argsort(np.array([mask.sum() for mask in masks]), kind='mergesort')
    coarse_step = float(np.max(upper - lower)) / 88.
    coarse, coarse_axes = _carve(lower, upper, coarse_step, distances,
                                  cameras, intrinsics, order, True)
    if coarse is None or not coarse.any():
        return _empty_weights()
    coarse_indices = np.argwhere(coarse)
    refined_lower = np.array([coarse_axes[a][coarse_indices[:, a].min()]
                              for a in range(3)]) - 2. * coarse_step
    refined_upper = np.array([coarse_axes[a][coarse_indices[:, a].max()]
                              for a in range(3)]) + 2. * coarse_step
    lower = np.maximum(lower, refined_lower)
    upper = np.minimum(upper, refined_upper)
    step = float(np.max(upper - lower)) / 192.
    occupied, axes = _carve(lower, upper, step, distances,
                            cameras, intrinsics, order, False)
    if occupied is None or not occupied.any():
        return _empty_weights()
    centers, radii, labels, thin, other, lower, upper = _partition_profile(
        occupied, axes, step)
    colors = _regional_colors(images, cameras, intrinsics, distances,
                               occupied, axes, step, labels, thin, other,
                               len(centers), fallback)
    return _compile(centers, radii, colors, thin, lower, upper)
