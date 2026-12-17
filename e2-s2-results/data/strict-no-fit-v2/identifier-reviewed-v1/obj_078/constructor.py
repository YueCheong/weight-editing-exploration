import numpy as np
from scipy import ndimage as ndi


def _empty_weights():
    shapes = {
        'pts_linears.0.weight': (128, 63),
        'pts_linears.0.bias': (128,),
        'pts_linears.1.weight': (128, 128),
        'pts_linears.1.bias': (128,),
        'pts_linears.2.weight': (128, 128),
        'pts_linears.2.bias': (128,),
        'pts_linears.3.weight': (128, 128),
        'pts_linears.3.bias': (128,),
        'alpha_linear.weight': (1, 128),
        'alpha_linear.bias': (1,),
        'feature_linear.weight': (128, 128),
        'feature_linear.bias': (128,),
        'views_linears.0.weight': (64, 155),
        'views_linears.0.bias': (64,),
        'rgb_linear.weight': (3, 64),
        'rgb_linear.bias': (3,),
    }
    return {k: np.zeros(s, dtype=np.float32) for k, s in shapes.items()}


def _project(points, camera, intrinsics):
    p = (points - camera[:3, 3]) @ camera[:3, :3]
    depth = -p[:, 2]
    denominator = np.maximum(depth, 1.0e-12)
    u = intrinsics[0, 0] * p[:, 0] / denominator + intrinsics[0, 2]
    v = intrinsics[1, 2] - intrinsics[1, 1] * p[:, 1] / denominator
    return u, v, depth


def _frustum_bounds(masks, cameras, intrinsics, views):
    lower = np.full(3, -np.inf)
    upper = np.full(3, np.inf)
    for j in views:
        yy, xx = np.nonzero(masks[j])
        us = (float(xx.min()) - 1.0, float(xx.max()) + 1.0)
        vs = (float(yy.min()) - 1.0, float(yy.max()) + 1.0)
        K = intrinsics[j]
        rays = np.array([
            [(u - K[0, 2]) / K[0, 0],
             -(v - K[1, 2]) / K[1, 1], -1.0]
            for u in us for v in vs
        ], dtype=np.float64)
        world_rays = rays @ cameras[j, :3, :3].T
        origin = cameras[j, :3, 3]
        corners = np.concatenate((origin + 2.0 * world_rays,
                                  origin + 6.0 * world_rays), axis=0)
        lower = np.maximum(lower, corners.min(axis=0))
        upper = np.minimum(upper, corners.max(axis=0))
    return lower, upper


def _grid(lower, upper, resolution, max_cells):
    extent = upper - lower
    step = max(float(extent.max()) / float(resolution),
               float(np.prod(extent) / max_cells) ** (1.0 / 3.0),
               1.0e-5)
    shape = tuple(np.maximum(1, np.ceil(extent / step).astype(np.int64)))
    indices = np.indices(shape, dtype=np.int32).reshape(3, -1).T
    points = lower + (indices.astype(np.float64) + 0.5) * step
    return points, shape, step


def _carve(points, shape, masks, cameras, intrinsics, views):
    height, width = masks.shape[1:]
    active = np.arange(len(points), dtype=np.int64)
    for j in views:
        if len(active) == 0:
            break
        u, v, z = _project(points[active], cameras[j], intrinsics[j])
        ix = np.rint(u).astype(np.int64)
        iy = np.rint(v).astype(np.int64)
        valid = ((z >= 2.0) & (z <= 6.0) &
                 (ix >= 0) & (ix < width) &
                 (iy >= 0) & (iy < height))
        keep = np.zeros(len(active), dtype=bool)
        ids = np.flatnonzero(valid)
        keep[ids] = masks[j, iy[ids], ix[ids]]
        active = active[keep]
    occupied = np.zeros(len(points), dtype=bool)
    occupied[active] = True
    return occupied.reshape(shape)


def _partition(points, count, thin_axis):
    leaves = []
    plane_axes = [a for a in range(3) if a != thin_axis]

    def divide(indices, remaining):
        if remaining <= 1 or len(indices) <= 1:
            leaves.append(indices)
            return
        local = points[indices]
        extent = local.max(axis=0) - local.min(axis=0)
        axis = plane_axes[int(np.argmax(extent[plane_axes]))]
        order = np.argsort(local[:, axis], kind='mergesort')
        left_count = remaining // 2
        split = int(round(len(indices) * left_count / float(remaining)))
        split = min(len(indices) - 1, max(1, split))
        ordered = indices[order]
        divide(ordered[:split], left_count)
        divide(ordered[split:], remaining - left_count)

    divide(np.arange(len(points), dtype=np.int64), min(count, len(points)))
    return leaves


def _ellipsoids(points, distances, exterior, step, thin_axis):
    leaves = _partition(points, 120, thin_axis)
    centers = []
    radii = []
    for ids in leaves:
        p = points[ids]
        mass = distances[ids] ** 2 + (0.5 * step) ** 2
        mean = np.sum(p * mass[:, None], axis=0) / mass.sum()
        # Snap to an occupied voxel, including for nonconvex partitions.
        nearest = int(np.argmin(np.sum((p - mean) ** 2, axis=1)))
        center = p[nearest].copy()
        extent = p.max(axis=0) - p.min(axis=0)
        aspect = np.maximum(2.0 * extent, 2.5 * step)
        aspect[thin_axis] = max(0.52 * extent[thin_axis], 2.5 * step)
        # A nearest exterior-point distance in this fixed diagonal metric
        # supplies the geometric radius; there is no parameter fitting.
        minimum = np.inf
        for start in range(0, len(exterior), 65536):
            delta = (exterior[start:start + 65536] - center) / aspect
            minimum = min(minimum, float(np.min(np.sum(delta * delta, axis=1))))
        radius = aspect * np.sqrt(max(minimum, 1.0e-12)) * 1.025
        radius = np.maximum(radius, 1.3 * step)
        centers.append(center)
        radii.append(radius)
    return np.asarray(centers), np.asarray(radii)


def _colors(images, raw_masks, cameras, intrinsics, views,
            centers, radii, surface, step, thin_axis, fallback):
    count = len(centers)
    total = np.zeros((count, 3), dtype=np.float64)
    total_mass = np.zeros(count, dtype=np.float64)
    branch_total = np.zeros((count, 2, 3), dtype=np.float64)
    branch_mass = np.zeros((count, 2), dtype=np.float64)
    height, width = images.shape[1:3]

    for j in views:
        u, v, depth = _project(surface, cameras[j], intrinsics[j])
        ix = np.rint(u).astype(np.int64)
        iy = np.rint(v).astype(np.int64)
        good = ((depth > 0.0) & (ix >= 0) & (ix < width) &
                (iy >= 0) & (iy < height))
        zbuffer = np.full(height * width, np.inf, dtype=np.float64)
        np.minimum.at(zbuffer, iy[good] * width + ix[good], depth[good])
        zbuffer = ndi.minimum_filter(zbuffer.reshape(height, width), size=3,
                                     mode='constant', cval=np.inf)

        u, v, depth = _project(centers, cameras[j], intrinsics[j])
        ix = np.rint(u).astype(np.int64)
        iy = np.rint(v).astype(np.int64)
        valid = ((depth > 0.0) & (ix >= 0) & (ix < width) &
                 (iy >= 0) & (iy < height))
        observed_depth = np.full(count, np.inf, dtype=np.float64)
        ids = np.flatnonzero(valid)
        observed_depth[ids] = zbuffer[iy[ids], ix[ids]]

        direction = centers - cameras[j, :3, 3]
        direction /= np.maximum(np.sqrt(np.sum(direction * direction, axis=1)),
                                1.0e-12)[:, None]
        radial_distance = 1.0 / np.sqrt(np.sum((direction / radii) ** 2, axis=1))
        front = centers - direction * radial_distance[:, None]
        front_depth = _project(front, cameras[j], intrinsics[j])[2]
        metric_normal = -direction / (radii * radii)
        normal_length = np.sqrt(np.sum(metric_normal * metric_normal, axis=1))
        facing = np.sum(metric_normal * (-direction), axis=1) / np.maximum(normal_length, 1.0e-12)

        mask = raw_masks[j].astype(np.float64)
        confidence_image = ndi.gaussian_filter(mask, 0.8, mode='constant')
        premultiplied = images[j].astype(np.float64) * (mask[:, :, None] / 255.0)
        premultiplied = ndi.gaussian_filter(premultiplied, (0.8, 0.8, 0.0),
                                            mode='constant')
        coordinates = np.vstack((v, u))
        confidence = ndi.map_coordinates(confidence_image, coordinates,
                                          order=1, mode='constant', cval=0.0)
        sampled = np.stack([
            ndi.map_coordinates(premultiplied[:, :, c], coordinates,
                                order=1, mode='constant', cval=0.0)
            for c in range(3)
        ], axis=1)
        sampled /= np.maximum(confidence, 1.0e-10)[:, None]
        sampled = np.clip(sampled, 0.0, 1.0)

        visibility = np.zeros(count, dtype=np.float64)
        good = valid & np.isfinite(observed_depth) & (confidence > 0.15)
        ids = np.flatnonzero(good)
        tolerance = np.maximum(3.0 * step, 0.2 * radial_distance[ids])
        gap = np.maximum(front_depth[ids] - observed_depth[ids], 0.0)
        visibility[ids] = (np.exp(-np.minimum((gap / tolerance) ** 2, 80.0)) *
                           facing[ids] ** 2 * confidence[ids] ** 2)
        total += visibility[:, None] * sampled
        total_mass += visibility
        for branch, sign in enumerate((1.0, -1.0)):
            angular = 0.025 + np.maximum(sign * direction[:, thin_axis], 0.0) ** 2
            weight = visibility * angular
            branch_total[:, branch] += weight[:, None] * sampled
            branch_mass[:, branch] += weight

    common = np.tile(fallback, (count, 1))
    valid = total_mass > 1.0e-10
    common[valid] = total[valid] / total_mass[valid, None]
    result = np.repeat(common[:, None, :], 2, axis=1)
    for branch in range(2):
        valid = branch_mass[:, branch] > 1.0e-10
        result[valid, branch] = (branch_total[valid, branch] /
                                 branch_mass[valid, branch, None])
    return np.clip(result, 0.025, 0.975)


def _compile(weights, centers, radii, colors, lower, upper, thin_axis):
    count = len(centers)
    first = weights['pts_linears.0.weight']
    first_bias = weights['pts_linears.0.bias']
    level = 4
    omega = (2.0 ** level) / 10.0
    sine_index = 3 + 6 * level
    cosine_index = sine_index + 3
    for j in range(count):
        coefficients = 2.0 / (omega * omega * radii[j] * radii[j])
        phase = omega * centers[j]
        first[j, sine_index:sine_index + 3] = coefficients * np.sin(phase)
        first[j, cosine_index:cosine_index + 3] = coefficients * np.cos(phase)
        first_bias[j] = 1.0 - coefficients.sum()
    # Six linear guard planes suppress all periodic copies outside the hull box.
    for axis in range(3):
        row = count + 2 * axis
        first[row, axis] = -10.0
        first_bias[row] = lower[axis]
        first[row + 1, axis] = 10.0
        first_bias[row + 1] = -upper[axis]

    second = weights['pts_linears.1.weight']
    second[np.arange(count), np.arange(count)] = 1.0
    second[120, :count] = 1.0
    second[120, count:count + 6] = -100000.0

    # Fixed linear interpolation of log(s + epsilon). Differences of these
    # logarithms turn the final sigmoid into a normalized RGB mixture.
    knots = np.array([0.0, 0.001, 0.003, 0.01, 0.03, 0.1,
                      0.3, 1.0, 3.0, 10.0, 120.0], dtype=np.float64)
    values = np.log(knots + 0.0001)
    slopes = np.diff(values) / np.diff(knots)
    coefficients = np.concatenate((slopes[:1], np.diff(slopes)))
    third = weights['pts_linears.2.weight']
    third_bias = weights['pts_linears.2.bias']
    fourth = weights['pts_linears.3.weight']
    fourth_bias = weights['pts_linears.3.bias']
    offset = 8.0
    for branch in range(2):
        for channel in range(3):
            output = branch * 3 + channel
            for complement in range(2):
                group = 2 * output + complement
                start = group * 10
                observed = colors[:, branch, channel]
                if complement:
                    observed = 1.0 - observed
                third[start:start + 10, :count] = observed[None, :]
                third_bias[start:start + 10] = -knots[:-1]
                sign = -1.0 if complement else 1.0
                fourth[output, start:start + 10] = sign * coefficients
            fourth_bias[output] = offset
    third[120, 120] = 1.0
    fourth[6, 120] = 1.0
    weights['alpha_linear.weight'][0, 6] = 1800.0
    weights['feature_linear.weight'][:] = np.eye(128, dtype=np.float32)

    # Blend the two color logits using the actual camera-to-scene direction.
    # xy = ((x+y)^2 - (x-y)^2)/4; squares use a fixed hinge interpolant.
    view = weights['views_linears.0.weight']
    view_bias = weights['views_linears.0.bias']
    rgb = weights['rgb_linear.weight']
    weights['rgb_linear.bias'][:] = -offset
    scale = 4.0
    spacing = 0.4
    row = 0
    for channel in range(3):
        plus = channel
        minus = 3 + channel
        view[row, plus] = 0.5
        view[row, minus] = 0.5
        rgb[channel, row] = 1.0
        row += 1
        for direction_sign in (1.0, -1.0):
            for absolute_sign in (1.0, -1.0):
                for k in range(5):
                    view[row, plus] = absolute_sign * 0.5 / scale
                    view[row, minus] = -absolute_sign * 0.5 / scale
                    view[row, 128 + thin_axis] = absolute_sign * direction_sign
                    view_bias[row] = -spacing * k
                    square_coefficient = spacing if k == 0 else 2.0 * spacing
                    rgb[channel, row] = direction_sign * scale * square_coefficient / 4.0
                    row += 1
    return weights


def build(images, cameras, intrinsics):
    images = np.asarray(images, dtype=np.uint8)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    weights = _empty_weights()
    raw_masks = np.min(images, axis=-1) < 245
    views = np.flatnonzero(np.any(raw_masks, axis=(1, 2)))
    if len(views) == 0:
        return weights
    palette = np.stack([
        np.median(images[j][raw_masks[j]][::4].astype(np.float64) / 255.0, axis=0)
        for j in views
    ])
    fallback = np.clip(np.median(palette, axis=0), 0.025, 0.975)
    weights['rgb_linear.bias'][:] = np.log(fallback / (1.0 - fallback))
    structure = np.ones((3, 3, 3), dtype=bool)
    masks = np.stack([
        ndi.binary_dilation(m, structure=np.ones((3, 3), dtype=bool))
        for m in raw_masks
    ])
    lower, upper = _frustum_bounds(masks, cameras, intrinsics, views)
    if not np.all(np.isfinite(lower)) or not np.all(upper > lower):
        return weights

    coarse_points, coarse_shape, coarse_step = _grid(lower, upper, 96, 900000)
    coarse = _carve(coarse_points, coarse_shape, masks, cameras, intrinsics, views)
    if not np.any(coarse):
        return weights
    occupied_coarse = coarse_points[coarse.ravel()]
    fine_lower = occupied_coarse.min(axis=0) - 3.0 * coarse_step
    fine_upper = occupied_coarse.max(axis=0) + 3.0 * coarse_step
    fine_points, fine_shape, fine_step = _grid(fine_lower, fine_upper, 224, 2400000)
    occupied = _carve(fine_points, fine_shape, masks, cameras, intrinsics, views)
    if np.any(occupied):
        origin, step = fine_lower, fine_step
    else:
        occupied = coarse
        origin, step = lower, coarse_step
    del coarse_points, fine_points, occupied_coarse

    labels, _ = ndi.label(occupied, structure=structure)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    minimum_size = max(3, int(0.0005 * sizes.max()))
    occupied = (sizes >= minimum_size)[labels]
    if not np.any(occupied):
        return weights
    del labels
    indices = np.argwhere(occupied)
    points = origin + (indices.astype(np.float64) + 0.5) * step
    extent = points.max(axis=0) - points.min(axis=0)
    thin_axis = int(np.argmin(extent))
    padded = np.pad(occupied, 1, mode='constant', constant_values=False)
    distance_grid = ndi.distance_transform_edt(padded, sampling=step)[1:-1, 1:-1, 1:-1]
    distances = distance_grid[occupied]
    exterior_mask = ndi.binary_dilation(padded, structure=structure) & ~padded
    exterior = origin + (np.argwhere(exterior_mask).astype(np.float64) - 0.5) * step
    surface_mask = occupied & ~ndi.binary_erosion(occupied, structure=structure, border_value=0)
    surface = origin + (np.argwhere(surface_mask).astype(np.float64) + 0.5) * step
    centers, radii = _ellipsoids(points, distances, exterior, step, thin_axis)
    colors = _colors(images, raw_masks, cameras, intrinsics, views,
                     centers, radii, surface, step, thin_axis, fallback)
    support_lower = points.min(axis=0) - 2.0 * step
    support_upper = points.max(axis=0) + 2.0 * step
    return _compile(weights, centers, radii, colors,
                    support_lower, support_upper, thin_axis)
