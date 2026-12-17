import numpy as np
from scipy.ndimage import binary_closing, binary_fill_holes, distance_transform_edt, gaussian_filter


def _sample(a, u, v):
    h, w = a.shape[:2]
    u = np.clip(u, 0.0, w - 1.0)
    v = np.clip(v, 0.0, h - 1.0)
    x0 = np.floor(u).astype(np.int64)
    y0 = np.floor(v).astype(np.int64)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    dx = u - x0
    dy = v - y0
    if a.ndim == 3:
        dx = dx[:, None]
        dy = dy[:, None]
    return ((1.0 - dy) * ((1.0 - dx) * a[y0, x0] + dx * a[y0, x1])
            + dy * ((1.0 - dx) * a[y1, x0] + dx * a[y1, x1]))


def _project(points, camera, intrinsic):
    # Row-vector form of R.T @ (X - t); no matrix inversion.
    local = (points - camera[:3, 3]) @ camera[:3, :3]
    depth = -local[:, 2]
    denominator = np.maximum(depth, 1.0e-12)
    u = intrinsic[0, 2] + intrinsic[0, 0] * local[:, 0] / denominator
    v = intrinsic[1, 2] - intrinsic[1, 1] * local[:, 1] / denominator
    return u, v, depth


def _carve(lo, hi, resolution, signed_masks, cameras, intrinsics):
    # Fixed grid membership tests, not an objective or parameter search.
    n = int(resolution)
    step = (hi - lo) / (n - 1)
    a = np.arange(n, dtype=np.float64)
    points = np.empty((n * n * n, 3), dtype=np.float64)
    points[:, 0] = lo[0] + step[0] * np.repeat(a, n * n)
    points[:, 1] = lo[1] + step[1] * np.tile(np.repeat(a, n), n)
    points[:, 2] = lo[2] + step[2] * np.tile(a, n * n)
    for i, signed in enumerate(signed_masks):
        if len(points) == 0:
            break
        u, v, depth = _project(points, cameras[i], intrinsics[i])
        h, w = signed.shape
        keep = ((depth >= 2.0) & (depth <= 6.0)
                & (u >= 0.0) & (u <= w - 1.0)
                & (v >= 0.0) & (v <= h - 1.0))
        points = points[keep]
        inside = _sample(signed, u[keep], v[keep]) >= -0.2
        points = points[inside]
    return points, step


def _spline(values, knots):
    # Constant extension and ordinary piecewise-linear interpolation.
    # These explicit slope differences require no system solve.
    slopes = np.diff(values) / np.diff(knots)
    coefficients = np.empty(len(knots), dtype=np.float64)
    coefficients[0] = slopes[0]
    coefficients[1:-1] = slopes[1:] - slopes[:-1]
    coefficients[-1] = -slopes[-1]
    return float(values[0]), coefficients


def _surface_atlas(images, cameras, intrinsics, signed_masks,
                   normals, supports, center, knots, inset, fallback):
    sectors = 40
    angular_width = 2.0 * np.pi / sectors
    # Fixed five-point angular cell averaging.
    offsets = np.array([-0.4, -0.2, 0.0, 0.2, 0.4])
    angles = (np.arange(sectors)[:, None] * angular_width
              + offsets[None, :] * angular_width).reshape(-1)
    theta = np.repeat(angles, len(knots))
    height = np.tile(knots, len(angles))
    count = len(height)
    origins = np.column_stack((np.full(count, center[0]),
                               np.full(count, center[1]), height))
    directions = np.column_stack((np.cos(theta), np.sin(theta),
                                  np.zeros(count)))

    # Intersect horizontal radial lines with all supporting half-spaces.
    numerator = supports[None, :] - origins @ normals.T
    denominator = directions @ normals.T
    upper = np.full_like(numerator, np.inf)
    np.divide(numerator, denominator, out=upper,
              where=denominator > 1.0e-12)
    face = np.argmin(upper, axis=1)
    radius = upper[np.arange(count), face]
    lower = np.full_like(numerator, -np.inf)
    np.divide(numerator, denominator, out=lower,
              where=denominator < -1.0e-12)
    lower_radius = np.maximum(0.0, np.max(lower, axis=1))
    parallel_outside = np.any((np.abs(denominator) <= 1.0e-12)
                              & (numerator < -1.0e-9), axis=1)
    valid = (np.isfinite(radius) & (radius >= 0.0)
             & (radius >= lower_radius - 1.0e-9) & ~parallel_outside)
    surface = origins + directions * np.where(valid, radius, 0.0)[:, None]
    surface_normals = normals[face]
    points = surface - inset * surface_normals
    del numerator, denominator, upper, lower, origins, directions, surface

    # Keep three source observations by geometric facing and silhouette margin.
    best_weight = np.zeros((count, 3), dtype=np.float64)
    best_color = np.zeros((count, 3, 3), dtype=np.float64)
    for i in range(len(images)):
        u, v, depth = _project(points, cameras[i], intrinsics[i])
        toward_camera = cameras[i, :3, 3] - points
        length = np.sqrt(np.sum(toward_camera * toward_camera, axis=1))
        facing = np.sum(toward_camera * surface_normals, axis=1) / np.maximum(length, 1.0e-12)
        h, w = images[i].shape[:2]
        visible = (valid & (facing > 0.1) & (depth >= 2.0) & (depth <= 6.0)
                   & (u >= 0.0) & (u <= w - 1.0)
                   & (v >= 0.0) & (v <= h - 1.0))
        ids = np.flatnonzero(visible)
        if len(ids) == 0:
            continue
        margin = _sample(signed_masks[i], u[ids], v[ids])
        weight = np.maximum(facing[ids], 0.0) ** 8
        weight *= np.clip(margin / 6.0, 0.0, 1.0) ** 2
        weight[margin < 1.5] = 0.0
        slot = np.argmin(best_weight[ids], axis=1)
        take = weight > best_weight[ids, slot]
        ids = ids[take]
        slot = slot[take]
        weight = weight[take]
        if len(ids) == 0:
            continue
        filtered = gaussian_filter(images[i].astype(np.float32) / np.float32(255.0),
                                   sigma=(0.65, 0.65, 0.0), mode='nearest')
        colors = _sample(filtered, u[ids], v[ids])
        best_weight[ids, slot] = weight
        best_color[ids, slot, :] = colors

    total_weight = np.sum(best_weight, axis=1)
    colors = np.sum(best_color * best_weight[:, :, None], axis=1)
    colors /= np.maximum(total_weight, 1.0e-20)[:, None]
    observed = (total_weight > 1.0e-14) & valid
    colors = colors.reshape(sectors * 5, len(knots), 3)
    observed = observed.reshape(sectors * 5, len(knots))
    # Fixed interpolation across unobserved heights, with nearest endpoint extension.
    for j in range(sectors * 5):
        good = observed[j]
        if np.any(good):
            for c in range(3):
                colors[j, :, c] = np.interp(knots, knots[good], colors[j, good, c])
        else:
            colors[j, :, :] = fallback
    atlas = colors.reshape(sectors, 5, len(knots), 3).mean(axis=1)
    return np.clip(atlas, 0.0, 1.0)


def build(images, cameras, intrinsics):
    images = np.asarray(images)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    if images.ndim != 4 or images.shape[1:] != (400, 400, 3):
        raise ValueError('Expected images with shape (V,400,400,3).')
    if cameras.shape != (len(images), 4, 4) or intrinsics.shape != (len(images), 3, 3):
        raise ValueError('Camera array shapes do not match the images.')

    signed_masks = []
    lo = np.full(3, -np.inf, dtype=np.float64)
    hi = np.full(3, np.inf, dtype=np.float64)
    color_sum = np.zeros(3, dtype=np.float64)
    color_count = 0
    for i in range(len(images)):
        mask = np.min(images[i], axis=2) < 248
        mask = binary_fill_holes(binary_closing(mask, iterations=1))
        ys, xs = np.nonzero(mask)
        if len(xs) == 0:
            raise ValueError('A supplied image contains no foreground.')
        signed = (distance_transform_edt(mask)
                  - distance_transform_edt(~mask)).astype(np.float32)
        signed_masks.append(signed)
        interior = images[i][signed > 3.0]
        if len(interior):
            color_sum += interior.astype(np.float64).sum(axis=0)
            color_count += len(interior)

        # Bounding box of the foreground's truncated camera cone.
        x0 = max(0, int(xs.min()) - 1)
        x1 = min(399, int(xs.max()) + 1)
        y0 = max(0, int(ys.min()) - 1)
        y1 = min(399, int(ys.max()) + 1)
        corners = np.array([[x0, y0], [x0, y1], [x1, y0], [x1, y1]],
                           dtype=np.float64)
        k = intrinsics[i]
        rays = np.column_stack(((corners[:, 0] - k[0, 2]) / k[0, 0],
                                -(corners[:, 1] - k[1, 2]) / k[1, 1],
                                -np.ones(4)))
        world_rays = rays @ cameras[i, :3, :3].T
        frustum = (cameras[i, :3, 3][None, None, :]
                   + np.array([2.0, 6.0])[:, None, None] * world_rays[None, :, :])
        lo = np.maximum(lo, frustum.min(axis=(0, 1)))
        hi = np.minimum(hi, frustum.max(axis=(0, 1)))
    if np.any(hi <= lo):
        raise ValueError('The supplied foreground camera cones have incompatible bounds.')
    fallback = color_sum / max(color_count, 1) / 255.0

    coarse, coarse_step = _carve(lo, hi, 49, signed_masks, cameras, intrinsics)
    if len(coarse) == 0:
        raise ValueError('The fixed coarse silhouette intersection is empty.')
    fine_lo = np.maximum(lo, coarse.min(axis=0) - 2.0 * coarse_step)
    fine_hi = np.minimum(hi, coarse.max(axis=0) + 2.0 * coarse_step)
    del coarse
    points, step = _carve(fine_lo, fine_hi, 129, signed_masks, cameras, intrinsics)
    if len(points) == 0:
        raise ValueError('The fixed fine silhouette intersection is empty.')

    # Six axial planes and 118 fixed nearly uniform spherical directions.
    index = np.arange(118, dtype=np.float64)
    zz = 1.0 - 2.0 * (index + 0.5) / 118.0
    rr = np.sqrt(np.maximum(0.0, 1.0 - zz * zz))
    angle = index * (np.pi * (3.0 - np.sqrt(5.0)))
    directions = np.column_stack((rr * np.cos(angle), rr * np.sin(angle), zz))
    normals = np.vstack((np.eye(3), -np.eye(3), directions))
    supports = np.full(124, -np.inf, dtype=np.float64)
    for start in range(0, len(points), 32768):
        projected = points[start:start + 32768] @ normals.T
        supports = np.maximum(supports, projected.max(axis=0))
    supports += 0.40 * np.sum(np.abs(normals) * step[None, :], axis=1)
    del points

    box_lo = -supports[3:6]
    box_hi = supports[:3]
    extent = box_hi - box_lo
    if np.any(extent <= 0.0):
        raise ValueError('Degenerate silhouette volume.')
    center = 0.5 * (box_lo[:2] + box_hi[:2])
    # Cluster fixed height knots near the poles to retain radial detail there.
    height_count = 85
    fraction = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, height_count)))
    knots = box_lo[2] + extent[2] * fraction
    atlas = _surface_atlas(images, cameras, intrinsics, signed_masks,
                           normals, supports, center, knots,
                           0.25 * float(np.mean(step)), fallback)

    state = {}
    for i, input_width in enumerate((63, 128, 128, 128)):
        state['pts_linears.%d.weight' % i] = np.zeros((128, input_width), dtype=np.float32)
        state['pts_linears.%d.bias' % i] = np.zeros(128, dtype=np.float32)
    state['alpha_linear.weight'] = np.zeros((1, 128), dtype=np.float32)
    state['alpha_linear.bias'] = np.zeros(1, dtype=np.float32)
    state['feature_linear.weight'] = np.zeros((128, 128), dtype=np.float32)
    state['feature_linear.bias'] = np.zeros(128, dtype=np.float32)
    state['views_linears.0.weight'] = np.zeros((64, 155), dtype=np.float32)
    state['views_linears.0.bias'] = np.zeros(64, dtype=np.float32)
    state['rgb_linear.weight'] = np.zeros((3, 64), dtype=np.float32)
    state['rgb_linear.bias'] = np.zeros(3, dtype=np.float32)

    w0 = state['pts_linears.0.weight']
    b0 = state['pts_linears.0.bias']
    w1 = state['pts_linears.1.weight']
    b1 = state['pts_linears.1.bias']
    w2 = state['pts_linears.2.weight']
    b2 = state['pts_linears.2.bias']
    w3 = state['pts_linears.3.weight']
    b3 = state['pts_linears.3.bias']

    # Layer 0: 40 shared angular half-space hinges, 85 height hinges,
    # and three positive coordinate carriers. Only the raw q channels are used.
    angular_width = 2.0 * np.pi / 40.0
    boundary = (np.arange(40) - 0.5) * angular_width
    gate_normals = np.column_stack((np.sin(boundary), -np.cos(boundary), np.zeros(40)))
    w0[:40, :3] = 10.0 * gate_normals
    b0[:40] = -(gate_normals[:, :2] @ center)
    w0[40:125, 2] = 10.0
    b0[40:125] = -knots

    # These offsets cancel algebraically in subsequent planes; world coordinates
    # and scene scale are unchanged. Clamping farther outside still fails an axial plane.
    carrier_origin = box_lo - 0.25 * extent - 0.01
    w0[125:128, :3] = 10.0 * np.eye(3)
    b0[125:128] = -carrier_origin

    # Layer 1: one RGB height spline per angular sector, gated by its two
    # boundary violations. The narrow transition approximates sector selection.
    radial_scale = max(0.5 * max(extent[0], extent[1]), 1.0e-3)
    gate_gain = 8192.0 / radial_scale
    for j in range(40):
        left = j
        right = (j + 1 + 20) % 40
        for c in range(3):
            row = 3 * j + c
            constant, coefficients = _spline(atlas[j, :, c], knots)
            w1[row, 40:125] = coefficients
            b1[row] = constant
            w1[row, left] -= gate_gain
            w1[row, right] -= gate_gain
    w1[120:123, 125:128] = np.eye(3)

    # Layer 2: supporting-plane violations plus the three accumulated colors.
    w2[:124, 120:123] = normals
    b2[:124] = normals @ carrier_origin - supports
    for c in range(3):
        w2[124 + c, np.arange(c, 120, 3)] = 1.0

    # Layer 3: opaque interior with a short exterior density ramp.
    sigma_interior = 180.0
    ramp_width = max(0.002, 0.30 * float(np.min(step)))
    w3[0, :124] = -sigma_interior / ramp_width
    b3[0] = sigma_interior
    w3[1:4, 124:127] = np.eye(3)
    state['alpha_linear.weight'][0, 0] = 1.0
    state['feature_linear.weight'][:3, 1:4] = np.eye(3)

    # A fixed logit interpolant compensates the prescribed output sigmoid.
    # Direction channels remain zero, giving a view-independent radiance field.
    rgb_knots = np.array([1.0 / 1024.0, 0.003, 0.007, 0.012, 0.020,
                          0.032, 0.050, 0.075, 0.110, 0.160, 0.220,
                          0.300, 0.400, 0.500, 0.600, 0.700, 0.800,
                          0.880, 0.940, 0.980, 1023.0 / 1024.0])
    logits = np.log(rgb_knots) - np.log1p(-rgb_knots)
    constant, coefficients = _spline(logits, rgb_knots)
    vw = state['views_linears.0.weight']
    vb = state['views_linears.0.bias']
    rw = state['rgb_linear.weight']
    rb = state['rgb_linear.bias']
    for c in range(3):
        start = c * len(rgb_knots)
        stop = start + len(rgb_knots)
        vw[start:stop, c] = 1.0
        vb[start:stop] = -rgb_knots
        rw[c, start:stop] = coefficients
        rb[c] = constant

    assert sum(value.size for value in state.values()) == 84548
    return state
