import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree


def _empty_state():
    out = {}
    for i, nin in enumerate((63, 128, 128, 128)):
        out['pts_linears.%d.weight' % i] = np.zeros((128, nin), dtype=np.float32)
        out['pts_linears.%d.bias' % i] = np.zeros(128, dtype=np.float32)
    for name, shape in (
        ('alpha_linear.weight', (1, 128)),
        ('alpha_linear.bias', (1,)),
        ('feature_linear.weight', (128, 128)),
        ('feature_linear.bias', (128,)),
        ('views_linears.0.weight', (64, 155)),
        ('views_linears.0.bias', (64,)),
        ('rgb_linear.weight', (3, 64)),
        ('rgb_linear.bias', (3,))
    ):
        out[name] = np.zeros(shape, dtype=np.float32)
    return out


def _project(points, camera, intrinsic):
    # Row-vector equivalent of R.T @ (X - t); no matrix inversion.
    pc = (points - camera[:3, 3]) @ camera[:3, :3]
    depth = -pc[:, 2]
    denominator = np.maximum(depth, 1.0e-10)
    u = intrinsic[0, 0] * pc[:, 0] / denominator + intrinsic[0, 2]
    v = intrinsic[1, 2] - intrinsic[1, 1] * pc[:, 1] / denominator
    return depth, u, v


def _partitions(points, masses, count):
    # Fixed recursive spatial subdivision, with no approximation-error scoring.
    count = min(int(count), len(points))
    if count == 0:
        return []

    def divide(ids, leaves):
        if leaves == 1:
            return [ids]
        axis = int(np.argmax(np.ptp(points[ids], axis=0)))
        ids = ids[np.argsort(points[ids, axis], kind='mergesort')]
        left_leaves = leaves // 2
        right_leaves = leaves - left_leaves
        cumulative = np.cumsum(masses[ids], dtype=np.float64)
        target = cumulative[-1] * (float(left_leaves) / leaves)
        cut = int(np.searchsorted(cumulative, target, side='left')) + 1
        cut = max(left_leaves, min(cut, len(ids) - right_leaves))
        return divide(ids[:cut], left_leaves) + divide(ids[cut:], right_leaves)

    return divide(np.arange(len(points), dtype=np.int64), count)


def _carve(lo, hi, resolution, cameras, intrinsics, fields, active, height, width):
    h = float(np.max(hi - lo)) / float(resolution)
    shape = np.maximum(1, np.ceil((hi - lo) / h).astype(np.int64))
    shape = tuple(int(x) for x in shape)
    lattice = np.indices(shape, dtype=np.float32).reshape(3, -1).T
    points = lo[None, :] + (lattice + 0.5) * h
    del lattice
    ids = np.arange(len(points), dtype=np.int64)
    misses = np.zeros(len(points), dtype=np.uint8)
    tolerance = 1 if len(active) >= 12 else 0
    for view in active:
        for start in range(0, len(ids), 131072):
            ix = ids[start:start + 131072]
            depth, u, v = _project(points[ix], cameras[view], intrinsics[view])
            signed = ndimage.map_coordinates(
                fields[view], np.vstack((v, u)), order=1,
                mode='constant', cval=-1000.0, prefilter=False
            )
            good = (
                (depth >= 2.0) & (depth <= 6.0) &
                (u >= 0.0) & (u <= width - 1.0) &
                (v >= 0.0) & (v <= height - 1.0) &
                (signed >= -0.25)
            )
            misses[ix] += (~good).astype(np.uint8)
        ids = ids[misses[ids] <= tolerance]
        if len(ids) == 0:
            break
    occupied = np.zeros(len(points), dtype=bool)
    occupied[ids] = True
    return occupied.reshape(shape), h


def _medial_balls(occupied, origin, h, count):
    distance, nearest = ndimage.distance_transform_edt(
        occupied, sampling=(h, h, h), return_indices=True
    )
    grid = np.indices(occupied.shape, dtype=np.float32)
    vectors = nearest.astype(np.float32) - grid
    del nearest, grid
    lengths = np.sqrt(np.sum(vectors * vectors, axis=0))
    vectors /= np.maximum(lengths, 1.0e-6)[None, ...]
    del lengths
    skeleton = np.zeros_like(occupied)
    # Opposing nearest-boundary directions identify medial ridges.
    for axis in range(3):
        sa = [slice(None)] * 3
        sb = [slice(None)] * 3
        sa[axis] = slice(None, -1)
        sb[axis] = slice(1, None)
        sa, sb = tuple(sa), tuple(sb)
        dot = np.sum(
            vectors[(slice(None),) + sa] * vectors[(slice(None),) + sb], axis=0
        )
        ridge = (
            (distance[sa] > 1.3 * h) &
            (distance[sb] > 1.3 * h) & (dot < 0.25)
        )
        skeleton[sa] |= ridge
        skeleton[sb] |= ridge
    del vectors
    local_maximum = ndimage.maximum_filter(distance, size=3, mode='constant', cval=0.0)
    skeleton |= (distance > 1.3 * h) & (distance >= local_maximum - 1.0e-12)
    del local_maximum
    ijk = np.argwhere(skeleton)
    if len(ijk) == 0:
        ijk = np.asarray(np.unravel_index(np.argmax(distance), occupied.shape))[None, :]
    points = origin[None, :] + (ijk.astype(np.float64) + 0.5) * h
    radii = distance[tuple(ijk.T)]
    masses = (h / np.maximum(radii, 1.5 * h)) ** 1.25
    groups = _partitions(points, masses, count)
    chosen = np.asarray([g[int(np.argmax(radii[g]))] for g in groups], dtype=np.int64)
    centers = points[chosen]
    # Fixed voxel-boundary and opacity allowance, not a tuned correction.
    radii = 1.02 * np.maximum(radii[chosen] - 0.5 * h, h) + 0.9 * h
    return centers, radii


def _surface_points(occupied, origin, h):
    structure = ndimage.generate_binary_structure(3, 1)
    boundary = occupied & ~ndimage.binary_erosion(occupied, structure=structure)
    ijk = np.argwhere(boundary)
    smooth = ndimage.gaussian_filter(occupied.astype(np.float32), sigma=1.1)
    gradients = np.gradient(smooth, h)
    normals = -np.stack([g[tuple(ijk.T)] for g in gradients], axis=1).astype(np.float64)
    normals /= np.maximum(np.sqrt(np.sum(normals * normals, axis=1)), 1.0e-12)[:, None]
    points = origin[None, :] + (ijk.astype(np.float64) + 0.5) * h
    points += 0.35 * h * normals
    return points, normals


def _bilinear(image, u, v):
    height, width = image.shape[:2]
    u = np.clip(u, 0.0, width - 1.000001)
    v = np.clip(v, 0.0, height - 1.000001)
    x = np.floor(u).astype(np.int64)
    y = np.floor(v).astype(np.int64)
    a = (u - x)[:, None]
    b = (v - y)[:, None]
    return (
        image[y, x].astype(np.float64) * (1.0 - a) * (1.0 - b) +
        image[y, x + 1].astype(np.float64) * a * (1.0 - b) +
        image[y + 1, x].astype(np.float64) * (1.0 - a) * b +
        image[y + 1, x + 1].astype(np.float64) * a * b
    ) / 255.0


def _surface_colors(points, normals, images, cameras, intrinsics, fields, active, h, fallback):
    height, width = images.shape[1:3]
    color_sum = np.zeros((len(points), 3), dtype=np.float64)
    weight_sum = np.zeros(len(points), dtype=np.float64)
    center = np.mean(points, axis=0)
    directions = cameras[np.asarray(active), :3, 3] - center[None, :]
    directions /= np.maximum(np.sqrt(np.sum(directions * directions, axis=1)), 1.0e-12)[:, None]
    similarity = np.clip(directions @ directions.T, -1.0, 1.0)
    camera_weights = 1.0 / np.sum(np.exp((similarity - 1.0) / 0.025), axis=1)
    for order, view in enumerate(active):
        depth, u, v = _project(points, cameras[view], intrinsics[view])
        valid = (
            (depth >= 2.0) & (depth <= 6.0) &
            (u >= 0.0) & (u < width - 1.0) &
            (v >= 0.0) & (v < height - 1.0)
        )
        ids = np.flatnonzero(valid)
        if len(ids) == 0:
            continue
        xp = np.floor(u[ids] + 0.5).astype(np.int64)
        yp = np.floor(v[ids] + 0.5).astype(np.int64)
        zbuffer = np.full(height * width, np.inf, dtype=np.float64)
        np.minimum.at(zbuffer, yp * width + xp, depth[ids])
        zbuffer = ndimage.minimum_filter(
            zbuffer.reshape(height, width), size=3, mode='constant', cval=np.inf
        )
        front = zbuffer[yp, xp]
        delta = np.maximum(depth[ids] - front, 0.0)
        to_camera = cameras[view, :3, 3][None, :] - points[ids]
        to_camera /= np.maximum(np.sqrt(np.sum(to_camera * to_camera, axis=1)), 1.0e-12)[:, None]
        facing = np.maximum(np.sum(normals[ids] * to_camera, axis=1), 0.0)
        signed = ndimage.map_coordinates(
            fields[view], np.vstack((v[ids], u[ids])), order=1,
            mode='constant', cval=-1000.0, prefilter=False
        )
        weights = camera_weights[order] * facing ** 3
        weights *= np.exp(-(delta / (2.0 * h)) ** 2)
        weights *= (delta <= 3.0 * h) & (signed > 1.0)
        rgb = _bilinear(images[view], u[ids], v[ids])
        color_sum[ids] += weights[:, None] * rgb
        weight_sum[ids] += weights
    known = weight_sum > 1.0e-10
    colors = np.empty_like(color_sum)
    if np.any(known):
        colors[known] = color_sum[known] / weight_sum[known, None]
        missing = ~known
        if np.any(missing):
            tree = cKDTree(points[known])
            nearest = tree.query(points[missing], k=1)[1]
            colors[missing] = colors[known][nearest]
    else:
        colors[:] = fallback
    return np.clip(colors, 0.015, 0.985)


def _color_supports(points, colors, h, count):
    # Local image variation only changes deterministic sampling density.
    importance = np.ones(len(points), dtype=np.float64)
    neighbors = min(12, len(points))
    if neighbors > 1:
        tree = cKDTree(points)
        ix = tree.query(points, k=neighbors)[1]
        local_mean = np.mean(colors[ix], axis=1)
        contrast = np.max(np.abs(colors - local_mean), axis=1)
        importance += 3.0 * np.clip(contrast / 0.05, 0.0, 1.0)
    groups = _partitions(points, importance, count)
    centers, radii, values = [], [], []
    for group in groups:
        weights = importance[group]
        center = np.sum(points[group] * weights[:, None], axis=0) / np.sum(weights)
        squared = np.sum((points[group] - center[None, :]) ** 2, axis=1)
        extent2 = float(np.max(squared))
        radius = max(4.0 * h, 1.30 * np.sqrt(extent2) + 2.0 * h)
        weights = weights * np.exp(-2.0 * squared / max(extent2, h * h))
        value = np.sum(colors[group] * weights[:, None], axis=0) / np.sum(weights)
        centers.append(center)
        radii.append(radius)
        values.append(value)
    return (
        np.asarray(centers, dtype=np.float64),
        np.asarray(radii, dtype=np.float64),
        np.clip(np.asarray(values, dtype=np.float64), 0.015, 0.985),
        np.clip(np.mean(colors, axis=0), 0.02, 0.98)
    )


def _quadratic_ball(center, radius):
    # D(t) = [2.5 - (8/3) cos(k t) + (1/6) cos(2 k t)] / k^2.
    # D(t) = t^2 + O(t^6). Inputs here are sin/cos channels shifted by +1.
    k = 0.8
    a = 8.0 / (3.0 * k * k)
    b = -1.0 / (6.0 * k * k)
    coefficients = np.concatenate((
        a * np.sin(k * center), a * np.cos(k * center),
        b * np.sin(2.0 * k * center), b * np.cos(2.0 * k * center)
    ))
    bias = radius * radius - 7.5 / (k * k) - np.sum(coefficients)
    return coefficients, float(bias)


def build(images, cameras, intrinsics):
    images = np.asarray(images)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    state = _empty_state()
    if images.ndim != 4 or images.shape[-1] != 3:
        raise ValueError('Expected images with shape (V,H,W,3).')
    views, height, width = images.shape[:3]
    if cameras.shape != (views, 4, 4) or intrinsics.shape != (views, 3, 3):
        raise ValueError('Camera and intrinsic shapes do not match the images.')
    if views == 0:
        return state

    fields = [None] * views
    active = []
    lower = np.full(3, -np.inf, dtype=np.float64)
    upper = np.full(3, np.inf, dtype=np.float64)
    foreground_sum = np.zeros(3, dtype=np.float64)
    foreground_count = 0
    for view in range(views):
        mask = np.min(images[view], axis=2) < 250
        yy, xx = np.nonzero(mask)
        if len(xx) == 0:
            continue
        active.append(view)
        fields[view] = (
            ndimage.distance_transform_edt(mask) - ndimage.distance_transform_edt(~mask)
        ).astype(np.float32)
        foreground_sum += np.sum(images[view][mask], axis=0, dtype=np.float64) / 255.0
        foreground_count += int(np.sum(mask))
        camera = cameras[view]
        intrinsic = intrinsics[view]
        rays = np.asarray([
            [(u - intrinsic[0, 2]) / intrinsic[0, 0],
             -(v - intrinsic[1, 2]) / intrinsic[1, 1], -1.0]
            for u in (float(xx.min()) - 1.0, float(xx.max()) + 1.0)
            for v in (float(yy.min()) - 1.0, float(yy.max()) + 1.0)
        ], dtype=np.float64)
        rays = rays @ camera[:3, :3].T
        corners = np.concatenate((
            camera[:3, 3][None, :] + 2.0 * rays,
            camera[:3, 3][None, :] + 6.0 * rays
        ), axis=0)
        lower = np.maximum(lower, np.min(corners, axis=0))
        upper = np.minimum(upper, np.max(corners, axis=0))
    if not active or np.any(upper <= lower):
        return state
    fallback = foreground_sum / max(foreground_count, 1)

    # Two prescribed geometric resolutions: localization, then surface extraction.
    coarse, coarse_h = _carve(
        lower, upper, 88, cameras, intrinsics, fields, active, height, width
    )
    ix = np.argwhere(coarse)
    if len(ix) == 0:
        return state
    fine_lower = lower + (np.min(ix, axis=0) - 3.0) * coarse_h
    fine_upper = lower + (np.max(ix, axis=0) + 4.0) * coarse_h
    del coarse, ix
    occupied, h = _carve(
        fine_lower, fine_upper, 192, cameras, intrinsics, fields, active, height, width
    )
    labels, components = ndimage.label(occupied, structure=np.ones((3, 3, 3), dtype=bool))
    if components:
        sizes = np.bincount(labels.ravel())
        keep = sizes >= 8
        keep[0] = False
        occupied = keep[labels]
    del labels
    if not np.any(occupied):
        return state

    geometry_centers, geometry_radii = _medial_balls(occupied, fine_lower, h, 110)
    surface, normals = _surface_points(occupied, fine_lower, h)
    surface_colors = _surface_colors(
        surface, normals, images, cameras, intrinsics, fields, active, h, fallback
    )
    color_centers, color_radii, color_values, base = _color_supports(
        surface, surface_colors, h, 127
    )
    bound_lower = np.min(surface, axis=0) - 2.0 * h
    bound_upper = np.max(surface, axis=0) + 2.0 * h

    p0 = state['pts_linears.0.weight']
    b0 = state['pts_linears.0.bias']
    p1 = state['pts_linears.1.weight']
    b1 = state['pts_linears.1.bias']
    p2 = state['pts_linears.2.weight']
    b2 = state['pts_linears.2.bias']
    p3 = state['pts_linears.3.weight']
    b3 = state['pts_linears.3.bias']

    # PE indices 21:33 are sin/cos at frequencies 8 and 16.
    # Since q=X/10, their world-space frequency is 0.8 and 1.6.
    p0[np.arange(12), np.arange(21, 33)] = 1.0
    b0[:12] = 1.0
    for axis in range(3):
        p0[12 + 2 * axis, axis] = 10.0
        p0[13 + 2 * axis, axis] = -10.0

    # Second layer: geometric balls, harmonic transport, and world bounds.
    for i, (center, radius) in enumerate(zip(geometry_centers, geometry_radii)):
        coefficients, bias = _quadratic_ball(center, radius)
        p1[i, :12] = coefficients
        b1[i] = bias
        p2[0, i] = 1.0 / (radius * radius)
    for j in range(12):
        p1[110 + j, j] = 1.0
    for axis in range(3):
        pos, neg = 12 + 2 * axis, 13 + 2 * axis
        high_row, low_row = 122 + 2 * axis, 123 + 2 * axis
        p1[high_row, pos] = 1.0
        p1[high_row, neg] = -1.0
        b1[high_row] = -bound_upper[axis]
        p1[low_row, pos] = -1.0
        p1[low_row, neg] = 1.0
        b1[low_row] = bound_lower[axis]
    p2[0, 122:128] = -10000.0 / h

    # Third layer: bounded additive density and independent color kernels.
    for i, (center, radius) in enumerate(zip(color_centers, color_radii)):
        coefficients, bias = _quadratic_ball(center, radius)
        p2[1 + i, 110:122] = coefficients / (radius * radius)
        b2[1 + i] = bias / (radius * radius)
    p3[0, 0] = 1.0
    state['alpha_linear.weight'][0, 0] = 3000.0

    # For each channel, P=epsilon*base+sum(kernel*RGB),
    # N=epsilon*(1-base)+sum(kernel*(1-RGB)).
    # sigmoid(log(P)-log(N)) implements normalized weighted RGB.
    # The logarithms use prescribed secant interpolation, not fitted coefficients.
    knots = np.geomspace(0.002, 64.0, 22)
    slopes = np.diff(np.log(knots)) / np.diff(knots)
    log_coefficients = np.concatenate(([slopes[0]], np.diff(slopes)))
    thresholds = np.concatenate(([0.0], knots[1:-1]))
    epsilon = 0.02
    ncolors = len(color_values)
    feature = state['feature_linear.weight']
    for channel in range(3):
        for complement in range(2):
            row = 1 + (2 * channel + complement) * 21
            if complement:
                values = 1.0 - color_values[:, channel]
                prior = 1.0 - base[channel]
                sign = -1.0
            else:
                values = color_values[:, channel]
                prior = base[channel]
                sign = 1.0
            p3[row:row + 21, 1:1 + ncolors] = values[None, :]
            b3[row:row + 21] = epsilon * prior - thresholds
            feature[channel, row:row + 21] = sign * log_coefficients
    # Identical logarithm intercepts cancel between P and N.
    # Preserve signed logits through the required view-layer ReLU.
    view_weights = state['views_linears.0.weight']
    rgb_weights = state['rgb_linear.weight']
    for channel in range(3):
        view_weights[channel, channel] = 1.0
        view_weights[3 + channel, channel] = -1.0
        rgb_weights[channel, channel] = 1.0
        rgb_weights[channel, 3 + channel] = -1.0
    return state
