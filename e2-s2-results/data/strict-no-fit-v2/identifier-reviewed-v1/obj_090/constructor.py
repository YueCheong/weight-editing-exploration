import numpy as np
import scipy.ndimage as ndi


def _foreground(images):
    masks = np.empty(images.shape[:3], dtype=bool)
    for i in range(len(images)):
        mask = np.min(images[i], axis=-1) < 248
        labels, count = ndi.label(mask)
        if count == 0:
            raise ValueError('An input image has no detectable foreground.')
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        mask = labels == np.argmax(sizes)
        masks[i] = ndi.binary_fill_holes(mask)
    return masks


def _project(points, camera, intrinsic):
    local = (points - camera[:3, 3]) @ camera[:3, :3]
    depth = -local[:, 2]
    safe = np.maximum(depth, 1e-12)
    u = intrinsic[0, 2] + intrinsic[0, 0] * local[:, 0] / safe
    v = intrinsic[1, 2] - intrinsic[1, 1] * local[:, 1] / safe
    return u, v, depth


def _geometry(masks, cameras, intrinsics):
    height, width = masks.shape[1:]
    lower = np.full(3, -np.inf)
    upper = np.full(3, np.inf)
    for mask, camera, intrinsic in zip(masks, cameras, intrinsics):
        yy, xx = np.nonzero(mask)
        us = [float(xx.min()) - 1.0, float(xx.max()) + 1.0]
        vs = [float(yy.min()) - 1.0, float(yy.max()) + 1.0]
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
        raise ValueError('The foreground frustum bounds do not intersect.')
    padding = 0.005 * (upper - lower)
    lower -= padding
    upper += padding
    resolution = 144
    step = (upper - lower) / resolution
    axes = [lower[j] + (np.arange(resolution) + 0.5) * step[j]
            for j in range(3)]
    points = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1, 3)
    for mask, camera, intrinsic in zip(masks, cameras, intrinsics):
        retained = []
        for start in range(0, len(points), 65536):
            block = points[start:start + 65536]
            u, v, depth = _project(block, camera, intrinsic)
            ix = np.floor(u + 0.5).astype(np.int64)
            iy = np.floor(v + 0.5).astype(np.int64)
            valid = ((depth >= 2.0) & (depth <= 6.0) &
                     (ix >= 0) & (ix < width) & (iy >= 0) & (iy < height))
            valid &= mask[np.clip(iy, 0, height - 1), np.clip(ix, 0, width - 1)]
            retained.append(block[valid])
        points = np.concatenate(retained, axis=0)
        if len(points) == 0:
            raise ValueError('The sampled silhouette intersection is empty.')
    center = points.mean(axis=0)
    box_low = points.min(axis=0)
    box_high = points.max(axis=0)
    radii = np.maximum(0.5 * (box_high - box_low), 2.0 * step)
    index = np.arange(114, dtype=np.float64)
    z = 1.0 - 2.0 * (index + 0.5) / 114.0
    angle = index * np.pi * (3.0 - np.sqrt(5.0))
    radial = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    normals = np.column_stack([radial * np.cos(angle), radial * np.sin(angle), z])
    normals = np.concatenate([normals, np.eye(3), -np.eye(3)], axis=0)
    offsets = np.full(120, -np.inf)
    for start in range(0, len(points), 8192):
        values = points[start:start + 8192] @ normals.T
        offsets = np.maximum(offsets, values.max(axis=0))
    offsets += 0.18 * (np.abs(normals) @ step)
    return normals, offsets, center, radii, step, box_low, box_high


def _ray_entries(origin, directions, normals, offsets):
    numerator = offsets - normals @ origin
    denominator = directions @ normals.T
    safe = np.where(np.abs(denominator) > 1e-12, denominator, 1.0)
    parameter = numerator[None, :] / safe
    entering = np.maximum(2.0, np.max(
        np.where(denominator < -1e-12, parameter, -np.inf), axis=1))
    leaving = np.minimum(6.0, np.min(
        np.where(denominator > 1e-12, parameter, np.inf), axis=1))
    parallel_outside = np.any(
        (np.abs(denominator) <= 1e-12) & (numerator[None, :] < 0.0), axis=1)
    valid = (entering <= leaving) & ~parallel_outside & np.isfinite(entering)
    return origin + entering[valid, None] * directions[valid]


def _surface_normals(points, normals, offsets, center, scale):
    slack = offsets[None, :] - points @ normals.T
    weights = np.clip(1.0 - slack / (0.085 * scale), 0.0, 1.0)
    result = weights @ normals
    lengths = np.sqrt(np.sum(result * result, axis=1))
    bad = lengths < 1e-10
    result[bad] = points[bad] - center
    lengths = np.sqrt(np.sum(result * result, axis=1))
    bad = lengths < 1e-10
    result[bad] = np.array([0.0, 0.0, 1.0])
    return result / np.maximum(np.sqrt(np.sum(result * result, axis=1)), 1e-12)[:, None]


def _anchors(images, masks, cameras, intrinsics, normals, offsets,
             center, radii, box_low, box_high):
    scale = float(np.max(radii))
    body_count = 46
    index = np.arange(body_count, dtype=np.float64)
    z = -0.96 + 1.61 * (index + 0.5) / body_count
    angle = index * np.pi * (3.0 - np.sqrt(5.0))
    radial = np.sqrt(1.0 - z * z)
    directions = np.column_stack([radial * np.cos(angle), radial * np.sin(angle), z])
    directions *= radii[None, :]
    denominator = directions @ normals.T
    distance = offsets - normals @ center
    length = np.min(np.where(
        denominator > 1e-12,
        distance[None, :] / np.maximum(denominator, 1e-12), np.inf), axis=1)
    body_points = center + length[:, None] * directions
    camera_vectors = cameras[:, :3, 3] - center
    camera_vectors /= np.maximum(np.sqrt(np.sum(camera_vectors ** 2, axis=1)), 1e-12)[:, None]
    top_views = np.argsort(camera_vectors[:, 2])[-min(12, len(images)):]
    green_points = []
    for view in top_views:
        pixels = images[view].astype(np.float64) / 255.0
        green = (masks[view] & (pixels[:, :, 1] > 0.92 * pixels[:, :, 0]) &
                 (pixels[:, :, 1] > 1.15 * pixels[:, :, 2]) & (pixels[:, :, 1] > 0.08))
        yy, xx = np.nonzero(green)
        if len(xx) == 0:
            continue
        stride = max(1, int(np.ceil(len(xx) / 1200.0)))
        xx = xx[::stride]
        yy = yy[::stride]
        intrinsic = intrinsics[view]
        local = np.column_stack([
            (xx - intrinsic[0, 2]) / intrinsic[0, 0],
            -(yy - intrinsic[1, 2]) / intrinsic[1, 1],
            -np.ones(len(xx))
        ])
        rays = local @ cameras[view, :3, :3].T
        hits = _ray_entries(cameras[view, :3, 3], rays, normals, offsets)
        if len(hits):
            green_points.append(hits)
    if green_points:
        samples = np.concatenate(green_points, axis=0)
        patch_low = np.quantile(samples[:, :2], 0.02, axis=0)
        patch_high = np.quantile(samples[:, :2], 0.98, axis=0)
        pad = 0.08 * (patch_high - patch_low) + 0.025 * scale
        patch_low -= pad
        patch_high += pad
    else:
        patch_low = center[:2] - 0.55 * radii[:2]
        patch_high = center[:2] + 0.55 * radii[:2]
    patch_low = np.maximum(patch_low, box_low[:2])
    patch_high = np.minimum(patch_high, box_high[:2])
    midpoint = 0.5 * (patch_low + patch_high)
    halfwidth = np.maximum(0.5 * (patch_high - patch_low), 0.12 * scale)
    patch_low = midpoint - halfwidth
    patch_high = midpoint + halfwidth
    gx = np.linspace(patch_low[0], patch_high[0], 9)
    gy = np.linspace(patch_low[1], patch_high[1], 9)
    xy = np.stack(np.meshgrid(gx, gy, indexing='ij'), axis=-1).reshape(-1, 2)
    upward = normals[:, 2] > 1e-10
    top_z = np.min((offsets[upward][None, :] - xy @ normals[upward, :2].T) /
                   normals[upward, 2][None, :], axis=1)
    top_points = np.column_stack([xy, top_z])
    valid_top = np.max(top_points @ normals.T - offsets[None, :], axis=1) < 1e-6 * scale
    top_points[~valid_top] = center
    points = np.concatenate([body_points, top_points], axis=0)
    widths = np.empty_like(points)
    widths[:body_count] = 0.59 * radii
    dx = float(gx[1] - gx[0])
    dy = float(gy[1] - gy[0])
    widths[body_count:] = np.array([1.22 * dx, 1.22 * dy, 0.24 * scale])
    amplitudes = np.ones(len(points))
    amplitudes[body_count:] = 10.0 * valid_top
    surface_normals = _surface_normals(points, normals, offsets, center, scale)
    return points, widths, amplitudes, surface_normals, body_count


def _colors(images, masks, cameras, intrinsics, points, surface_normals, center, body_count):
    subsampled = images[:, ::8, ::8, :][masks[:, ::8, ::8]]
    base = np.clip(np.median(subsampled, axis=0) / 255.0, 0.01, 0.99)
    viewing = cameras[:, :3, 3] - center
    viewing /= np.maximum(np.sqrt(np.sum(viewing * viewing, axis=1)), 1e-12)[:, None]
    redundancy = np.exp((np.clip(viewing @ viewing.T, -1.0, 1.0) - 1.0) / 0.025).sum(axis=1)
    total = np.zeros((len(points), 3))
    weight_sum = np.zeros(len(points))
    height, width = images.shape[1:3]
    for i in range(len(images)):
        u, v, depth = _project(points, cameras[i], intrinsics[i])
        valid = ((depth > 0.0) & (u >= 0.0) & (u < width - 1.0) &
                 (v >= 0.0) & (v < height - 1.0))
        x0 = np.floor(np.clip(u, 0.0, width - 2.0)).astype(np.int64)
        y0 = np.floor(np.clip(v, 0.0, height - 2.0)).astype(np.int64)
        a = np.clip(u - x0, 0.0, 1.0)[:, None]
        b = np.clip(v - y0, 0.0, 1.0)[:, None]
        image = images[i]
        rgb = ((1.0 - a) * (1.0 - b) * image[y0, x0] +
               a * (1.0 - b) * image[y0, x0 + 1] +
               (1.0 - a) * b * image[y0 + 1, x0] +
               a * b * image[y0 + 1, x0 + 1]) / 255.0
        distance = ndi.distance_transform_edt(masks[i])
        ix = np.clip(np.floor(u + 0.5).astype(np.int64), 0, width - 1)
        iy = np.clip(np.floor(v + 0.5).astype(np.int64), 0, height - 1)
        confidence = np.clip((distance[iy, ix] - 1.0) / 3.0, 0.0, 1.0)
        toward_camera = cameras[i, :3, 3] - points
        toward_camera /= np.maximum(np.sqrt(np.sum(toward_camera ** 2, axis=1)), 1e-12)[:, None]
        cosine = np.maximum(np.sum(surface_normals * toward_camera, axis=1), 0.0)
        weights = valid * confidence * cosine ** 6 / redundancy[i]
        weights[body_count:] *= max(float(viewing[i, 2]), 0.0) ** 8
        total += weights[:, None] * rgb
        weight_sum += weights
    colors = np.tile(base, (len(points), 1))
    observed = weight_sum > 1e-12
    colors[observed] = total[observed] / weight_sum[observed, None]
    return np.clip(colors, 0.005, 0.995), base


def build(images, cameras, intrinsics):
    images = np.asarray(images)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    if images.ndim != 4 or images.shape[1:] != (400, 400, 3):
        raise ValueError('Expected images with shape (V,400,400,3).')
    if cameras.shape != (len(images), 4, 4) or intrinsics.shape != (len(images), 3, 3):
        raise ValueError('Camera arrays have incompatible shapes.')
    masks = _foreground(images)
    normals, offsets, center, radii, step, box_low, box_high = _geometry(masks, cameras, intrinsics)
    points, widths, amplitudes, surface_normals, body_count = _anchors(
        images, masks, cameras, intrinsics, normals, offsets, center, radii, box_low, box_high)
    colors, base = _colors(images, masks, cameras, intrinsics,
                           points, surface_normals, center, body_count)
    result = {}
    for layer, inputs in enumerate([63, 128, 128, 128]):
        result['pts_linears.%d.weight' % layer] = np.zeros((128, inputs), dtype=np.float32)
        result['pts_linears.%d.bias' % layer] = np.zeros(128, dtype=np.float32)
    for name, outputs, inputs in [('alpha_linear', 1, 128), ('feature_linear', 128, 128),
                                  ('views_linears.0', 64, 155), ('rgb_linear', 3, 64)]:
        result[name + '.weight'] = np.zeros((outputs, inputs), dtype=np.float32)
        result[name + '.bias'] = np.zeros(outputs, dtype=np.float32)
    w0 = result['pts_linears.0.weight']
    b0 = result['pts_linears.0.bias']
    w0[:120, :3] = 10.0 * normals
    b0[:120] = -offsets
    span = float(np.max(box_high - box_low) + 4.0 * np.max(step))
    frequencies = 2.0 ** np.arange(10)
    eligible = np.nonzero((frequencies / 10.0) * span <= 2.7)[0]
    level = int(eligible[-1]) if len(eligible) else 0
    frequency = frequencies[level] / 10.0
    for axis in range(3):
        w0[120 + axis, 3 + 6 * level + axis] = 1.0
        w0[123 + axis, 6 + 6 * level + axis] = 1.0
    b0[120:126] = 1.0
    count = len(points)
    if count != 127:
        raise ValueError('Unexpected anchor count.')
    w1 = result['pts_linears.1.weight']
    b1 = result['pts_linears.1.bias']
    denominator = np.maximum(1.0 - np.cos(frequency * widths), 1e-8)
    sine = np.sin(frequency * points) / denominator
    cosine = np.cos(frequency * points) / denominator
    w1[:count, 120:123] = sine
    w1[:count, 123:126] = cosine
    b1[:count] = 1.0 - np.sum(1.0 / denominator + sine + cosine, axis=1)
    w1[127, :120] = 1.0
    w2 = result['pts_linears.2.weight']
    b2 = result['pts_linears.2.bias']
    w2[:3, :count] = (amplitudes[:, None] * colors).T
    w2[3:6, :count] = (amplitudes[:, None] * (1.0 - colors)).T
    floor_mass = 0.001
    b2[:6] = floor_mass * np.concatenate([base, 1.0 - base])
    w2[6, 127] = 1.0
    lower_log = max(1e-9, 0.5 * floor_mass * float(min(base.min(), (1.0 - base).min())))
    upper_log = float(body_count + 9 * 10.0 + 1.0)
    knots = np.geomspace(lower_log, upper_log, 22)
    slopes = np.diff(np.log(knots)) / np.diff(knots)
    coefficients = np.empty(21)
    coefficients[:-1] = (slopes[1:] - slopes[:-1]) * knots[1:-1]
    coefficients[-1] = -slopes[-1] * knots[-1]
    w3 = result['pts_linears.3.weight']
    b3 = result['pts_linears.3.bias']
    for channel in range(6):
        rows = np.arange(21) + 21 * channel
        w3[rows, channel] = -1.0 / knots[1:]
        b3[rows] = 1.0
    w3[126, 6] = 1.0
    scale = float(np.max(radii))
    density = 160.0 / scale
    tolerance = max(0.45 * float(np.mean(step)), 0.003 * scale)
    result['alpha_linear.weight'][0, 126] = -density / tolerance
    result['alpha_linear.bias'][0] = density
    feature = result['feature_linear.weight']
    view = result['views_linears.0.weight']
    output = result['rgb_linear.weight']
    for channel in range(3):
        feature[channel, 21 * channel:21 * (channel + 1)] = coefficients
        feature[channel, 21 * (channel + 3):21 * (channel + 4)] = -coefficients
        view[2 * channel, channel] = 1.0
        view[2 * channel + 1, channel] = -1.0
        output[channel, 2 * channel] = 1.0
        output[channel, 2 * channel + 1] = -1.0
    assert sum(value.size for value in result.values()) == 84548
    assert all(np.all(np.isfinite(value)) for value in result.values())
    return result
