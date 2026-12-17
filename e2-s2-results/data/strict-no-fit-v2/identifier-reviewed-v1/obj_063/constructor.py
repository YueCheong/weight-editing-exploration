import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree


def _state():
    s = {}
    for i in range(4):
        s['pts_linears.%d.weight' % i] = np.zeros((128, 63 if i == 0 else 128), dtype=np.float64)
        s['pts_linears.%d.bias' % i] = np.zeros(128, dtype=np.float64)
    for name, shape in [('alpha_linear', (1, 128)),
                        ('feature_linear', (128, 128)),
                        ('views_linears.0', (64, 155)),
                        ('rgb_linear', (3, 64))]:
        s[name + '.weight'] = np.zeros(shape, dtype=np.float64)
        s[name + '.bias'] = np.zeros(shape[0], dtype=np.float64)
    return s


def _finish(s):
    result = {k: np.asarray(v, dtype=np.float32) for k, v in s.items()}
    assert sum(v.size for v in result.values()) == 84548
    assert all(np.isfinite(v).all() for v in result.values())
    return result


def _grid(lo, step, shape):
    ijk = np.indices(tuple(int(x) for x in shape), dtype=np.float64).reshape(3, -1).T
    return lo[None, :] + (ijk + 0.5) * np.asarray(step)


def _carve(points, cameras, intrinsics, signed_masks):
    active = np.arange(len(points), dtype=np.int64)
    height, width = signed_masks[0].shape
    for camera, intrinsic, signed in zip(cameras, intrinsics, signed_masks):
        if not len(active):
            break
        # Row-vector equivalent of R.T @ (X - t).
        pc = (points[active] - camera[:3, 3]) @ camera[:3, :3]
        depth = -pc[:, 2]
        safe = np.maximum(depth, 1.e-12)
        u = intrinsic[0, 0] * pc[:, 0] / safe + intrinsic[0, 2]
        v = intrinsic[1, 2] - intrinsic[1, 1] * pc[:, 1] / safe
        valid = ((depth >= 2.) & (depth <= 6.) &
                 (u >= 0.) & (u <= width - 1.) &
                 (v >= 0.) & (v <= height - 1.))
        distance = ndi.map_coordinates(signed, np.vstack((v, u)),
                                       order=1, mode='constant',
                                       cval=-1.e6, prefilter=False)
        active = active[valid & (distance >= -0.6)]
    inside = np.zeros(len(points), dtype=bool)
    inside[active] = True
    return inside


def _partition(points, count):
    leaves = []

    def visit(ids, requested):
        requested = min(int(requested), len(ids))
        if requested <= 1:
            leaves.append(ids)
            return
        extent = np.ptp(points[ids], axis=0)
        axis = int(np.argmax(extent))
        order = np.argsort(points[ids, axis], kind='mergesort')
        ids = ids[order]
        left_count = requested // 2
        right_count = requested - left_count
        cut = len(ids) * left_count // requested
        cut = max(left_count, min(len(ids) - right_count, cut))
        visit(ids[:cut], left_count)
        visit(ids[cut:], right_count)

    visit(np.arange(len(points), dtype=np.int64), min(count, len(points)))
    membership = np.empty(len(points), dtype=np.int32)
    for j, ids in enumerate(leaves):
        membership[ids] = j
    return leaves, membership


def _surface_colors(points, normals, images, cameras, intrinsics,
                    signed_masks, h, fallback):
    n = len(points)
    total = np.zeros((n, 3), dtype=np.float64)
    mass = np.zeros(n, dtype=np.float64)
    axes = cameras[:, :3, 2].copy()
    axes /= np.maximum(np.sqrt(np.sum(axes * axes, axis=1, keepdims=True)), 1.e-12)
    angular_mass = np.maximum(axes @ axes.T, 0.) ** 24
    camera_weights = 1. / np.maximum(angular_mass.sum(axis=1), 1.)
    height, width = images.shape[1:3]

    for j, (camera, intrinsic, signed) in enumerate(zip(cameras, intrinsics, signed_masks)):
        pc = (points - camera[:3, 3]) @ camera[:3, :3]
        depth = -pc[:, 2]
        safe = np.maximum(depth, 1.e-12)
        u = intrinsic[0, 0] * pc[:, 0] / safe + intrinsic[0, 2]
        v = intrinsic[1, 2] - intrinsic[1, 1] * pc[:, 1] / safe
        valid = ((depth >= 2.) & (depth <= 6.) &
                 (u >= 0.) & (u < width - 1.) &
                 (v >= 0.) & (v < height - 1.))
        ui = np.clip(np.rint(u), 0, width - 1).astype(np.int64)
        vi = np.clip(np.rint(v), 0, height - 1).astype(np.int64)
        pixel = vi * width + ui
        # A geometric front-depth buffer, independent of the constructed network.
        front = np.full(height * width, np.inf, dtype=np.float64)
        np.minimum.at(front, pixel[valid], depth[valid])
        front = ndi.minimum_filter(front.reshape(height, width), size=5,
                                   mode='constant', cval=np.inf)
        visible = valid & (depth <= front[vi, ui] + 2.5 * h)
        to_camera = camera[:3, 3] - points
        to_camera /= np.maximum(np.sqrt(np.sum(to_camera * to_camera, axis=1, keepdims=True)), 1.e-12)
        facing = np.maximum(np.sum(normals * to_camera, axis=1), 0.)
        coords = np.vstack((v, u))
        margin = ndi.map_coordinates(signed, coords, order=1,
                                     mode='constant', cval=-1.e6, prefilter=False)
        weight = camera_weights[j] * facing ** 4 * visible * (margin > 1.5)
        if not np.any(weight > 0.):
            continue
        im = images[j].astype(np.float64) / 255.
        for channel in range(3):
            value = ndi.map_coordinates(im[:, :, channel], coords, order=1,
                                        mode='nearest', prefilter=False)
            total[:, channel] += weight * value
        mass += weight

    observed = mass > 1.e-10
    colors = np.empty((n, 3), dtype=np.float64)
    if np.any(observed):
        colors[observed] = total[observed] / mass[observed, None]
        if np.any(~observed):
            tree = cKDTree(points[observed])
            nearest = tree.query(points[~observed], k=1)[1]
            colors[~observed] = colors[observed][nearest]
    else:
        colors[:] = fallback
    return np.clip(colors, 0.001, 0.999)


def _dark_details(points, normals, colors, surface_flat, shape, h, span):
    surface_mass = np.zeros(shape, dtype=np.float32)
    surface_mass.ravel()[surface_flat] = 1.
    denominator = ndi.gaussian_filter(surface_mass, 2.5, mode='constant')
    den = np.maximum(denominator.ravel()[surface_flat], 1.e-10)
    background = np.empty_like(colors)
    field = np.zeros(shape, dtype=np.float32)
    for channel in range(3):
        field.fill(0.)
        field.ravel()[surface_flat] = colors[:, channel]
        blurred = ndi.gaussian_filter(field, 2.5, mode='constant')
        background[:, channel] = blurred.ravel()[surface_flat] / den
    contrast = (background - colors) @ np.array([0.60, 0.25, 0.15])
    dark = ((contrast > 0.07) & (background[:, 0] > 0.18) &
            (colors[:, 0] < 0.75 * background[:, 0]))
    dark_grid = np.zeros(shape, dtype=bool)
    dark_grid.ravel()[surface_flat[dark]] = True
    labels, number = ndi.label(dark_grid, structure=np.ones((3, 3, 3), dtype=bool))
    surface_labels = labels.ravel()[surface_flat]
    counts = np.bincount(surface_labels, minlength=number + 1)
    records = []
    for label in np.flatnonzero(counts >= 2):
        if label == 0:
            continue
        ids = np.flatnonzero(surface_labels == label)
        p = points[ids]
        if np.max(np.ptp(p, axis=0)) > 0.09 * span:
            continue
        weight = contrast[ids]
        weight_sum = weight.sum()
        center = np.sum(p * weight[:, None], axis=0) / weight_sum
        variance = np.sum((p - center) ** 2 * weight[:, None], axis=0) / weight_sum
        normal = np.sum(normals[ids] * weight[:, None], axis=0)
        normal /= max(float(np.sqrt(np.sum(normal * normal))), 1.e-12)
        radii = np.sqrt(6.25 * variance + (0.045 * span * normal) ** 2 + (1.25 * h) ** 2)
        color = np.sum(colors[ids] * weight[:, None], axis=0) / weight_sum
        # Rank observed connected components by integrated image contrast.
        records.append((-float(weight_sum), int(surface_flat[ids[0]]), center, radii, color))
    records.sort(key=lambda item: (item[0], item[1]))
    return [(item[2], item[3], item[4]) for item in records[:18]]


def build(images, cameras, intrinsics):
    images = np.asarray(images)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    if images.ndim != 4 or images.shape[1:] != (400, 400, 3):
        raise ValueError('Expected images with shape (V,400,400,3).')
    views = len(images)
    if views == 0 or cameras.shape != (views, 4, 4) or intrinsics.shape != (views, 3, 3):
        raise ValueError('Camera and intrinsic arrays must match the images.')
    state = _state()
    masks = []
    signed_masks = []
    lo = np.full(3, -np.inf)
    hi = np.full(3, np.inf)
    color_sum = np.zeros(3, dtype=np.float64)
    color_count = 0

    for im, camera, intrinsic in zip(images, cameras, intrinsics):
        mask = np.min(im, axis=2) < 248
        mask = ndi.binary_closing(mask, structure=ndi.generate_binary_structure(2, 1))
        mask = ndi.binary_fill_holes(mask)
        if not np.any(mask):
            return _finish(state)
        masks.append(mask)
        signed = ndi.distance_transform_edt(mask) - ndi.distance_transform_edt(~mask)
        signed_masks.append(signed.astype(np.float32))
        yy, xx = np.nonzero(mask)
        us = [float(xx.min()) - 2., float(xx.max()) + 2.]
        vs = [float(yy.min()) - 2., float(yy.max()) + 2.]
        corners = []
        for depth in (2., 6.):
            for u in us:
                for v in vs:
                    ray = np.array([(u - intrinsic[0, 2]) / intrinsic[0, 0],
                                    -(v - intrinsic[1, 2]) / intrinsic[1, 1], -1.])
                    corners.append(camera[:3, 3] + depth * (camera[:3, :3] @ ray))
        corners = np.asarray(corners)
        lo = np.maximum(lo, corners.min(axis=0))
        hi = np.minimum(hi, corners.max(axis=0))
        pixels = im[mask]
        color_sum += pixels.sum(axis=0, dtype=np.float64)
        color_count += len(pixels)
    if np.any(hi <= lo):
        return _finish(state)
    fallback = np.clip(color_sum / (255. * max(color_count, 1)), 0.001, 0.999)

    # Two predetermined geometric sampling resolutions; no model scoring.
    coarse_shape = np.array([44, 44, 44], dtype=np.int64)
    coarse_step = (hi - lo) / coarse_shape
    coarse_points = _grid(lo, coarse_step, coarse_shape)
    coarse_inside = _carve(coarse_points, cameras, intrinsics, signed_masks)
    if not np.any(coarse_inside):
        return _finish(state)
    surviving = coarse_points[coarse_inside]
    tight_lo = np.maximum(lo, surviving.min(axis=0) - 2. * coarse_step)
    tight_hi = np.minimum(hi, surviving.max(axis=0) + 2. * coarse_step)
    h = float(np.max(tight_hi - tight_lo) / 144.)
    if not h > 0.:
        return _finish(state)
    shape_array = np.maximum(3, np.ceil((tight_hi - tight_lo) / h).astype(np.int64))
    shape = tuple(int(x) for x in shape_array)
    points = _grid(tight_lo, np.full(3, h), shape_array)
    inside = _carve(points, cameras, intrinsics, signed_masks)
    if not np.any(inside):
        return _finish(state)
    occupancy = inside.reshape(shape)
    occupied_flat = np.flatnonzero(inside)
    occupied = points[occupied_flat]
    boundary = occupancy & ~ndi.binary_erosion(
        occupancy, structure=ndi.generate_binary_structure(3, 1), border_value=0)
    surface_flat = np.flatnonzero(boundary.ravel())
    surface = points[surface_flat]
    smooth = ndi.gaussian_filter(occupancy.astype(np.float32), 1., mode='constant')
    gradients = np.gradient(smooth, h)
    normals = -np.column_stack([g.ravel()[surface_flat] for g in gradients]).astype(np.float64)
    normals /= np.maximum(np.sqrt(np.sum(normals * normals, axis=1, keepdims=True)), 1.e-12)
    surface_colors = _surface_colors(surface, normals, images, cameras, intrinsics,
                                     signed_masks, h, fallback)
    span = float(np.max(np.ptp(occupied, axis=0)) + h)
    details = _dark_details(surface, normals, surface_colors, surface_flat, shape, h, span)

    leaves, membership = _partition(occupied, 122 - len(details))
    geometry_count = len(leaves)
    centers = []
    radii = []
    for ids in leaves:
        p = occupied[ids]
        center = p.mean(axis=0)
        variance = np.mean((p - center) ** 2, axis=0)
        centers.append(center)
        radii.append(3.35 * np.sqrt(variance + h * h / 12.) + 0.2 * h)
    centers = np.asarray(centers)
    radii = np.asarray(radii)
    surface_occupied_ids = np.searchsorted(occupied_flat, surface_flat)
    surface_groups = membership[surface_occupied_ids]
    counts = np.bincount(surface_groups, minlength=geometry_count).astype(np.float64)
    colors = np.zeros((geometry_count, 3), dtype=np.float64)
    for channel in range(3):
        colors[:, channel] = np.bincount(surface_groups, weights=surface_colors[:, channel],
                                        minlength=geometry_count) / np.maximum(counts, 1.)
    missing = counts == 0.
    if np.any(missing):
        nearest = cKDTree(surface).query(centers[missing], k=1)[1]
        colors[missing] = surface_colors[nearest]
    strength = np.ones(geometry_count, dtype=np.float64)
    if details:
        centers = np.vstack((centers, np.asarray([d[0] for d in details])))
        radii = np.vstack((radii, np.asarray([d[1] for d in details])))
        colors = np.vstack((colors, np.asarray([d[2] for d in details])))
        strength = np.concatenate((strength, np.full(len(details), 5.)))
    colors = np.clip(colors, 0.001, 0.999)
    kernel_count = len(centers)

    # phi_i = ReLU(1 - sum_a 2*(1-cos(omega*(X_a-c_ia)))/(omega*r_ia)^2)).
    # Frequency level 3 is 8 in q=X/10, hence omega=0.8 in world units.
    omega = 0.8
    sine_start = 3 + 6 * 3
    cosine_start = sine_start + 3
    w0 = state['pts_linears.0.weight']
    b0 = state['pts_linears.0.bias']
    for i in range(kernel_count):
        a = 2. / (omega * radii[i]) ** 2
        w0[i, sine_start:sine_start + 3] = a * np.sin(omega * centers[i])
        w0[i, cosine_start:cosine_start + 3] = a * np.cos(omega * centers[i])
        b0[i] = 1. - a.sum()
    guard_lo = occupied.min(axis=0) - 0.75 * h
    guard_hi = occupied.max(axis=0) + 0.75 * h
    for axis in range(3):
        upper = 122 + 2 * axis
        lower = upper + 1
        w0[upper, axis] = 10.
        b0[upper] = -guard_hi[axis]
        w0[lower, axis] = -10.
        b0[lower] = guard_lo[axis]

    # Six scalar log interpolants yield log(N_c)-log(S-N_c).
    # Applying the required sigmoid approximately returns N_c/S.
    knots = np.geomspace(2.e-4, 32., 20)
    slopes = np.diff(np.log(knots)) / np.diff(knots)
    log_coefficients = np.empty(20, dtype=np.float64)
    log_coefficients[0] = slopes[0]
    log_coefficients[1:-1] = slopes[1:] - slopes[:-1]
    log_coefficients[-1] = -slopes[-1]
    w1 = state['pts_linears.1.weight']
    b1 = state['pts_linears.1.bias']
    for channel in range(3):
        for complement in range(2):
            start = (2 * channel + complement) * 20
            values = colors[:, channel] if complement == 0 else 1. - colors[:, channel]
            w1[start:start + 20, :kernel_count] = (strength * values)[None, :]
            b1[start:start + 20] = -knots
    w1[120, :geometry_count] = 1.
    w1[120, 122:128] = -64. / h
    b1[120] = -0.70

    w2 = state['pts_linears.2.weight']
    for channel in range(3):
        numerator = 40 * channel
        complement = numerator + 20
        w2[2 * channel, numerator:numerator + 20] = log_coefficients
        w2[2 * channel, complement:complement + 20] = -log_coefficients
        w2[2 * channel + 1] = -w2[2 * channel]
    w2[6, 120] = 1.
    state['pts_linears.3.weight'][:7, :7] = np.eye(7)
    state['alpha_linear.weight'][0, 6] = 24. / h
    state['feature_linear.weight'][:7, :7] = np.eye(7)
    state['views_linears.0.weight'][:6, :6] = np.eye(6)
    for channel in range(3):
        state['rgb_linear.weight'][channel, 2 * channel] = 1.
        state['rgb_linear.weight'][channel, 2 * channel + 1] = -1.
    return _finish(state)
