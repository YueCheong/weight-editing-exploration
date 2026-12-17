import numpy as np
from scipy import ndimage


def _empty_weights():
    w = {}
    for i in range(4):
        w['pts_linears.%d.weight' % i] = np.zeros((128, 63 if i == 0 else 128), dtype=np.float32)
        w['pts_linears.%d.bias' % i] = np.zeros(128, dtype=np.float32)
    for name, shape in [('alpha_linear', (1, 128)), ('feature_linear', (128, 128)), ('views_linears.0', (64, 155)), ('rgb_linear', (3, 64))]:
        w[name + '.weight'] = np.zeros(shape, dtype=np.float32)
        w[name + '.bias'] = np.zeros(shape[0], dtype=np.float32)
    return w


def _frustum_bounds(masks, cameras, intrinsics):
    lower = np.full(3, -np.inf)
    upper = np.full(3, np.inf)
    for i in range(len(masks)):
        yy, xx = np.nonzero(masks[i])
        if len(xx) == 0:
            return None
        k = intrinsics[i]
        r = cameras[i, :3, :3]
        t = cameras[i, :3, 3]
        us = [float(xx.min()) - 1.0, float(xx.max()) + 1.0]
        vs = [float(yy.min()) - 1.0, float(yy.max()) + 1.0]
        rays = np.array([[(u - k[0, 2]) / k[0, 0], -(v - k[1, 2]) / k[1, 1], -1.0] for u in us for v in vs])
        directions = rays @ r.T
        corners = np.concatenate([t + 2.0 * directions, t + 6.0 * directions], axis=0)
        lower = np.maximum(lower, corners.min(axis=0))
        upper = np.minimum(upper, corners.max(axis=0))
    if not np.all(np.isfinite(lower)) or not np.all(upper > lower):
        return None
    return lower, upper


def _carve(lower, upper, n, masks, cameras, intrinsics):
    step = (upper - lower) / float(n)
    ijk = np.indices((n, n, n), dtype=np.int32).reshape(3, -1).T
    points = lower + (ijk.astype(np.float64) + 0.5) * step
    active = np.arange(len(points), dtype=np.int64)
    height, width = masks.shape[1:]
    for i in range(len(masks)):
        if len(active) == 0:
            break
        p = (points[active] - cameras[i, :3, 3]) @ cameras[i, :3, :3]
        z = -p[:, 2]
        safe = np.maximum(z, 1.0e-12)
        k = intrinsics[i]
        u = np.rint(k[0, 0] * p[:, 0] / safe + k[0, 2]).astype(np.int64)
        v = np.rint(k[1, 2] - k[1, 1] * p[:, 1] / safe).astype(np.int64)
        valid = (z >= 2.0) & (z <= 6.0) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
        ids = np.flatnonzero(valid)
        keep = np.zeros(len(active), dtype=bool)
        keep[ids] = masks[i, v[ids], u[ids]]
        active = active[keep]
    hull = np.zeros(n * n * n, dtype=bool)
    hull[active] = True
    return hull.reshape(n, n, n), step


def _partition(hull, lower, step, budget):
    cells = np.argwhere(hull)
    cell_labels = np.empty(len(cells), dtype=np.int16)
    centers = []
    halfwidths = []

    def visit(ids, count):
        sub = cells[ids]
        lo = sub.min(axis=0)
        hi = sub.max(axis=0)
        span = (hi - lo) * step
        axis = int(np.argmax(span))
        if count <= 1 or hi[axis] == lo[axis]:
            label = len(centers)
            centers.append(lower + 0.5 * (lo + hi + 1.0) * step)
            halfwidths.append(0.5 * (hi - lo + 1.0) * step)
            cell_labels[ids] = label
            return
        cut = (int(lo[axis]) + int(hi[axis])) // 2
        left = sub[:, axis] <= cut
        left_count = count // 2
        visit(ids[left], left_count)
        visit(ids[~left], count - left_count)

    visit(np.arange(len(cells), dtype=np.int64), budget)
    labels = np.full(hull.shape, -1, dtype=np.int16)
    labels[tuple(cells.T)] = cell_labels
    return np.asarray(centers), np.asarray(halfwidths), labels


def _bilinear_rgb(image, u, v):
    height, width = image.shape[:2]
    u = np.clip(u, 0.0, width - 1.0)
    v = np.clip(v, 0.0, height - 1.0)
    x0 = np.floor(u).astype(np.int64)
    y0 = np.floor(v).astype(np.int64)
    x1 = np.minimum(x0 + 1, width - 1)
    y1 = np.minimum(y0 + 1, height - 1)
    a = (u - x0)[:, None]
    b = (v - y0)[:, None]
    c00 = image[y0, x0].astype(np.float64)
    c10 = image[y0, x1].astype(np.float64)
    c01 = image[y1, x0].astype(np.float64)
    c11 = image[y1, x1].astype(np.float64)
    return ((1.0 - b) * ((1.0 - a) * c00 + a * c10) + b * ((1.0 - a) * c01 + a * c11)) / 255.0


def _surface_colors(images, raw_masks, cameras, intrinsics, hull, labels, lower, step, centers):
    shell = hull & ~ndimage.binary_erosion(hull, structure=np.ones((3, 3, 3), dtype=bool), border_value=0)
    cells = np.argwhere(shell)
    addresses = tuple(cells.T)
    points = lower + (cells.astype(np.float64) + 0.5) * step
    point_labels = labels[addresses].astype(np.int64)
    smooth = ndimage.gaussian_filter(hull.astype(np.float32), sigma=1.0, mode='constant', cval=0.0)
    gradients = np.gradient(smooth, float(step[0]), float(step[1]), float(step[2]))
    normals = -np.column_stack([g[addresses] for g in gradients]).astype(np.float64)
    normals /= np.maximum(np.sqrt(np.sum(normals * normals, axis=1, keepdims=True)), 1.0e-12)
    count = len(centers)
    color_sum = np.zeros((count, 3), dtype=np.float64)
    weight_sum = np.zeros(count, dtype=np.float64)
    scene_center = lower + 0.5 * np.asarray(hull.shape) * step
    directions = cameras[:, :3, 3] - scene_center
    directions /= np.maximum(np.sqrt(np.sum(directions * directions, axis=1, keepdims=True)), 1.0e-12)
    azimuth = np.arctan2(directions[:, 1], directions[:, 0])
    azbin = np.floor((azimuth + np.pi) * (16.0 / (2.0 * np.pi))).astype(np.int64) % 16
    elbin = np.clip(np.floor((directions[:, 2] + 1.0) * 4.0).astype(np.int64), 0, 7)
    bins = elbin * 16 + azbin
    bin_counts = np.bincount(bins, minlength=128)
    view_weights = 1.0 / bin_counts[bins]
    fallback_sum = np.zeros(3, dtype=np.float64)
    fallback_weight = 0.0
    height, width = images.shape[1:3]
    voxel_diagonal = float(np.sqrt(np.sum(step * step)))

    for i in range(len(images)):
        raw = raw_masks[i]
        if np.any(raw):
            fallback_sum += view_weights[i] * images[i][raw].mean(axis=0) / 255.0
            fallback_weight += view_weights[i]
        p = (points - cameras[i, :3, 3]) @ cameras[i, :3, :3]
        depth = -p[:, 2]
        safe = np.maximum(depth, 1.0e-12)
        k = intrinsics[i]
        u = k[0, 0] * p[:, 0] / safe + k[0, 2]
        v = k[1, 2] - k[1, 1] * p[:, 1] / safe
        ui = np.rint(u).astype(np.int64)
        vi = np.rint(v).astype(np.int64)
        valid = (depth >= 2.0) & (depth <= 6.0) & (ui >= 0) & (ui < width) & (vi >= 0) & (vi < height)
        ids = np.flatnonzero(valid)
        if len(ids) == 0:
            continue
        zbuffer = np.full((height, width), np.inf, dtype=np.float64)
        np.minimum.at(zbuffer, (vi[ids], ui[ids]), depth[ids])
        radius = max(1, int(np.ceil(max(k[0, 0], k[1, 1]) * float(np.max(step)) / max(float(depth[ids].min()), 2.0))))
        zbuffer = ndimage.minimum_filter(zbuffer, size=2 * radius + 1, mode='constant', cval=np.inf)
        toward_camera = cameras[i, :3, 3] - points[ids]
        toward_camera /= np.maximum(np.sqrt(np.sum(toward_camera * toward_camera, axis=1, keepdims=True)), 1.0e-12)
        facing = np.sum(normals[ids] * toward_camera, axis=1)
        color_mask = ndimage.binary_erosion(raw, iterations=1, border_value=0)
        visible = (depth[ids] <= zbuffer[vi[ids], ui[ids]] + 2.0 * voxel_diagonal)
        visible &= color_mask[vi[ids], ui[ids]] & (facing > 0.05)
        chosen = ids[visible]
        if len(chosen) == 0:
            continue
        weights = view_weights[i] * facing[visible] ** 2
        colors = _bilinear_rgb(images[i], u[chosen], v[chosen])
        lab = point_labels[chosen]
        weight_sum += np.bincount(lab, weights=weights, minlength=count)
        for c in range(3):
            color_sum[:, c] += np.bincount(lab, weights=weights * colors[:, c], minlength=count)

    fallback = fallback_sum / max(fallback_weight, 1.0e-12)
    colors = np.tile(fallback, (count, 1))
    observed = weight_sum > 1.0e-10
    colors[observed] = color_sum[observed] / weight_sum[observed, None]
    observed_ids = np.flatnonzero(observed)
    for j in np.flatnonzero(~observed):
        if len(observed_ids):
            delta = centers[observed_ids] - centers[j]
            nearest = observed_ids[int(np.argmin(np.sum(delta * delta, axis=1)))]
            colors[j] = colors[nearest]
    return np.clip(colors, 0.008, 0.992)


def build(images, cameras, intrinsics):
    images = np.asarray(images)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    result = _empty_weights()
    if len(images) == 0:
        return result

    # White-background segmentation is computed only from supplied RGB.
    raw_masks = np.min(images, axis=-1) < 248
    masks = np.empty_like(raw_masks)
    for i in range(len(images)):
        masks[i] = ndimage.binary_dilation(raw_masks[i], iterations=1)
    bounds = _frustum_bounds(masks, cameras, intrinsics)
    if bounds is None:
        return result
    lower, upper = bounds

    # Two fixed-resolution geometric passes; no photometric scoring.
    coarse, coarse_step = _carve(lower, upper, 48, masks, cameras, intrinsics)
    coarse_cells = np.argwhere(coarse)
    if len(coarse_cells):
        coarse_points = lower + (coarse_cells + 0.5) * coarse_step
        refined_lower = np.maximum(lower, coarse_points.min(axis=0) - 2.0 * coarse_step)
        refined_upper = np.minimum(upper, coarse_points.max(axis=0) + 2.0 * coarse_step)
        lower, upper = refined_lower, refined_upper
    hull, step = _carve(lower, upper, 112, masks, cameras, intrinsics)
    if not np.any(hull):
        return result

    centers, halfwidths, labels = _partition(hull, lower, step, 127)
    object_span = float(np.max(upper - lower))
    radii = np.maximum(1.24 * halfwidths, max(0.05 * object_span, 1.0e-4))
    colors = _surface_colors(images, raw_masks, cameras, intrinsics, hull, labels, lower, step, centers)
    count = len(centers)

    guard_center = 0.5 * ((centers - radii).min(axis=0) + (centers + radii).max(axis=0))
    corner_offsets = np.abs(centers - guard_center) + radii
    guard_radius = 1.03 * float(np.sqrt(np.sum(corner_offsets * corner_offsets, axis=1)).max()) + float(np.sqrt(np.sum(step * step)))

    # Select a dyadic frequency directly from a geometric period bound.
    level = int(np.clip(np.floor(np.log2(10.0 * np.pi / (1.1 * guard_radius))), 0, 8))
    frequency = float(2 ** level)
    k = frequency / 10.0
    sin1 = 3 + 6 * level
    cos1 = sin1 + 3
    sin2 = sin1 + 6
    cos2 = sin2 + 3
    w0 = result['pts_linears.0.weight']
    b0 = result['pts_linears.0.bias']
    scales = np.empty(count, dtype=np.float64)

    # h_i = scale_i * ReLU(1 - sum_a ((1-cos(k*(x_a-c_a))) / (1-cos(k*r_a)))**2).
    # The cosine double-angle identity makes each support one affine PE neuron.
    for j in range(count):
        denominators = (2.0 * np.sin(0.5 * k * radii[j]) ** 2) ** 2
        scale = float(np.min(denominators))
        scales[j] = scale
        a = scale / denominators
        phase = k * centers[j]
        w0[j, sin1:sin1 + 3] = 2.0 * a * np.sin(phase)
        w0[j, cos1:cos1 + 3] = 2.0 * a * np.cos(phase)
        w0[j, sin2:sin2 + 3] = -0.5 * a * np.sin(2.0 * phase)
        w0[j, cos2:cos2 + 3] = -0.5 * a * np.cos(2.0 * phase)
        b0[j] = scale - 1.5 * np.sum(a)

    # A low-frequency outer guard is zero throughout the primary supports.
    guard_k = 0.1
    w0[127, 3:6] = -np.sin(guard_k * guard_center)
    w0[127, 6:9] = -np.cos(guard_k * guard_center)
    b0[127] = 3.0 - 0.5 * (guard_k * guard_radius) ** 2

    w1 = result['pts_linears.1.weight']
    b1 = result['pts_linears.1.bias']
    inverse_scales = 1.0 / scales
    w1[0, :count] = inverse_scales
    w1[1, 127] = 1.0
    for c in range(3):
        w1[2 + 2 * c, :count] = inverse_scales * colors[:, c]
        w1[3 + 2 * c, :count] = inverse_scales * (1.0 - colors[:, c])
    b1[2:8] = 1.0e-5

    # Fixed linear interpolation of log, expressed using reverse hinges.
    # Reverse hinges avoid cancellation between very large linear terms.
    knots = np.concatenate([np.geomspace(1.0e-5, 0.003, 5), np.geomspace(0.006, 32.0, 17)])
    slopes = np.diff(np.log(knots)) / np.diff(knots)
    log_coefficients = np.empty(21, dtype=np.float64)
    log_coefficients[:-1] = -(slopes[:-1] - slopes[1:])
    log_coefficients[-1] = -slopes[-1]
    w2 = result['pts_linears.2.weight']
    b2 = result['pts_linears.2.bias']
    w2[0, 0] = 1.0
    w2[1, 1] = 1.0
    for variable in range(6):
        start = 2 + 21 * variable
        for j in range(21):
            w2[start + j, 2 + variable] = -1.0
            b2[start + j] = knots[j + 1]

    w3 = result['pts_linears.3.weight']
    b3 = result['pts_linears.3.bias']
    density_scale = 12.0 / max(float(np.median(np.min(radii, axis=1))), 1.0e-4)
    w3[0, 0] = density_scale
    w3[0, 1] = -density_scale * 128.0 * 5000.0
    for c in range(3):
        p_start = 2 + 42 * c
        q_start = p_start + 21
        w3[1 + c, p_start:p_start + 21] = log_coefficients
        w3[1 + c, q_start:q_start + 21] = -log_coefficients
        b3[1 + c] = 12.0

    # sigmoid(log(P)-log(Q)) = P/(P+Q), up to fixed log interpolation.
    result['alpha_linear.weight'][0, 0] = 1.0
    for c in range(3):
        result['feature_linear.weight'][c, 1 + c] = 1.0
        result['views_linears.0.weight'][c, c] = 1.0
        result['rgb_linear.weight'][c, c] = 1.0
    result['rgb_linear.bias'][:] = -12.0
    return result
