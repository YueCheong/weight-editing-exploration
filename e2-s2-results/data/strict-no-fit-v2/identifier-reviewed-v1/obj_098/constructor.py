import numpy as np
import scipy.ndimage as ndi
from scipy.spatial import cKDTree


def _empty_state():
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
    # Row-vector form of R transpose applied to world-to-camera offsets.
    p = (points - camera[:3, 3]) @ camera[:3, :3]
    depth = -p[:, 2]
    safe = np.maximum(depth, 1e-12)
    u = intrinsic[0, 0] * p[:, 0] / safe + intrinsic[0, 2]
    v = intrinsic[1, 2] - intrinsic[1, 1] * p[:, 1] / safe
    return u, v, depth


def _carve(masks, cameras, intrinsics, lower, upper, resolution):
    h = float(np.max(upper - lower) / resolution)
    shape = np.maximum(3, np.ceil((upper - lower) / h).astype(np.int64))
    origin = lower + 0.5 * h
    axes = [origin[k] + h * np.arange(shape[k]) for k in range(3)]
    points = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1, 3)
    alive = np.arange(len(points), dtype=np.int64)
    height, width = masks[0].shape
    for mask, camera, intrinsic in zip(masks, cameras, intrinsics):
        pieces = []
        for start in range(0, len(alive), 131072):
            ids = alive[start:start + 131072]
            u, v, depth = _project(points[ids], camera, intrinsic)
            ix = np.rint(u).astype(np.int64)
            iy = np.rint(v).astype(np.int64)
            valid = ((depth >= 2.0) & (depth <= 6.0) &
                     (ix >= 0) & (ix < width) & (iy >= 0) & (iy < height))
            valid &= mask[np.clip(iy, 0, height - 1), np.clip(ix, 0, width - 1)]
            pieces.append(ids[valid])
        alive = np.concatenate(pieces) if pieces else np.empty(0, np.int64)
        if len(alive) == 0:
            break
    occupancy = np.zeros(len(points), dtype=bool)
    occupancy[alive] = True
    return occupancy.reshape(tuple(shape)), origin, h


def _geometry(occupancy, origin, h):
    distance = ndi.distance_transform_edt(occupancy, sampling=h)
    maximum = float(distance.max())
    threshold = 0.58 * maximum
    core_labels, _ = ndi.label(distance >= threshold)
    peak = np.unravel_index(np.argmax(distance), distance.shape)
    core = np.argwhere(core_labels == core_labels[peak]) * h + origin
    lo = core.min(axis=0)
    hi = core.max(axis=0)
    center = 0.5 * (lo + hi)
    radii = np.maximum(0.5 * (hi - lo) + threshold + 0.25 * h, h)
    primitives = [(center, radii)]
    all_indices = np.argwhere(occupancy)
    zmin = origin[2] + h * all_indices[:, 2].min() - 0.5 * h
    zmax = origin[2] + h * all_indices[:, 2].max() + 0.5 * h
    zcoords = origin[2] + h * np.arange(occupancy.shape[2])

    def append_slices(a, b, count, separate):
        if b - a < h:
            return
        edges = np.linspace(a, b, count + 1)
        for j in range(count):
            zl, zh = edges[j], edges[j + 1]
            zc = 0.5 * (zl + zh)
            band = max(0.6 * h, 0.2 * (zh - zl))
            levels = np.flatnonzero(np.abs(zcoords - zc) <= band)
            if len(levels) == 0 or not occupancy[:, :, levels].any():
                levels = np.flatnonzero((zcoords >= zl) & (zcoords <= zh))
            if len(levels) == 0:
                continue
            cross_section = np.any(occupancy[:, :, levels], axis=2)
            if not cross_section.any():
                continue
            if separate:
                labels, n = ndi.label(cross_section, structure=np.ones((3, 3), bool))
                sizes = np.bincount(labels.ravel(), minlength=n + 1)
                order = np.argsort(-sizes[1:], kind='mergesort')[:2] + 1
                groups = [labels == label for label in order if sizes[label] > 0]
            else:
                groups = [cross_section]
            for group in groups:
                ij = np.argwhere(group)
                xylo = origin[:2] + h * ij.min(axis=0)
                xyhi = origin[:2] + h * ij.max(axis=0)
                c = np.array([0.5 * (xylo[0] + xyhi[0]),
                              0.5 * (xylo[1] + xyhi[1]), zc])
                rxy = 1.025 * (0.5 * (xyhi - xylo) + 0.55 * h)
                stretch = 1.3 if separate else 1.8
                rz = min(stretch * (zh - zl), zc - a + 0.6 * h, b - zc + 0.6 * h)
                r = np.array([rxy[0], rxy[1], max(rz, 0.6 * h)])
                primitives.append((c, r))

    append_slices(zmin, min(zmax, center[2] - 0.82 * radii[2]), 8, False)
    append_slices(max(zmin, center[2] + 0.98 * radii[2]), zmax, 5, True)
    return primitives, float(np.mean(radii))


def _surface_samples(occupancy, origin, h, images, masks, cameras, intrinsics):
    interior = ndi.binary_erosion(occupancy, structure=ndi.generate_binary_structure(3, 1))
    surface = occupancy & ~interior
    indices = np.argwhere(surface)
    points = origin + h * indices
    smooth = ndi.gaussian_filter(occupancy.astype(np.float32), 1.1, mode='constant')
    gradients = np.gradient(smooth, h)
    normals = -np.stack([g[surface] for g in gradients], axis=1).astype(np.float64)
    normals /= np.maximum(np.sqrt(np.sum(normals * normals, axis=1, keepdims=True)), 1e-12)
    color_sum = np.zeros((len(points), 3), np.float64)
    weight_sum = np.zeros(len(points), np.float64)
    detail_sum = np.zeros(len(points), np.float64)
    height, width = images.shape[1:3]
    for image, mask, camera, intrinsic in zip(images, masks, cameras, intrinsics):
        u, v, depth = _project(points, camera, intrinsic)
        ix = np.rint(u).astype(np.int64)
        iy = np.rint(v).astype(np.int64)
        valid = ((depth > 0) & (u >= 0) & (u < width - 1) &
                 (v >= 0) & (v < height - 1))
        ids = np.flatnonzero(valid)
        if len(ids) == 0:
            continue
        zbuffer = np.full(height * width, np.inf, np.float64)
        pixel_ids = iy[ids] * width + ix[ids]
        np.minimum.at(zbuffer, pixel_ids, depth[ids])
        zbuffer = ndi.minimum_filter(zbuffer.reshape(height, width), size=3,
                                    mode='constant', cval=np.inf)
        toward_camera = camera[:3, 3] - points[ids]
        toward_camera /= np.maximum(np.sqrt(np.sum(toward_camera ** 2, axis=1, keepdims=True)), 1e-12)
        facing = np.sum(normals[ids] * toward_camera, axis=1)
        gap = np.maximum(depth[ids] - zbuffer[iy[ids], ix[ids]], 0.0)
        mask_distance = ndi.distance_transform_edt(mask)
        edge = mask_distance[iy[ids], ix[ids]]
        keep = (facing > 0.04) & (gap < 3.0 * h) & (edge > 0.0)
        ids = ids[keep]
        if len(ids) == 0:
            continue
        w = (np.maximum(facing[keep], 0.0) ** 4 *
             np.clip(edge[keep] / 2.0, 0.0, 1.0) *
             np.clip(1.0 - gap[keep] / (3.0 * h), 0.0, 1.0))
        im = image.astype(np.float64) / 255.0
        x0 = np.floor(u[ids]).astype(np.int64)
        y0 = np.floor(v[ids]).astype(np.int64)
        tx = (u[ids] - x0)[:, None]
        ty = (v[ids] - y0)[:, None]
        rgb = ((1.0 - ty) * ((1.0 - tx) * im[y0, x0] + tx * im[y0, x0 + 1]) +
               ty * ((1.0 - tx) * im[y0 + 1, x0] + tx * im[y0 + 1, x0 + 1]))
        gradient = np.zeros((height, width), np.float64)
        gradient[:, 1:-1] += 0.5 * np.mean(np.abs(im[:, 2:] - im[:, :-2]), axis=2)
        gradient[1:-1, :] += 0.5 * np.mean(np.abs(im[2:, :] - im[:-2, :]), axis=2)
        color_sum[ids] += w[:, None] * rgb
        weight_sum[ids] += w
        detail_sum[ids] += w * gradient[iy[ids], ix[ids]]
    observed = weight_sum > 1e-10
    colors = np.empty_like(color_sum)
    detail = np.zeros(len(points), np.float64)
    if np.any(observed):
        colors[observed] = color_sum[observed] / weight_sum[observed, None]
        detail[observed] = detail_sum[observed] / weight_sum[observed]
        if not np.all(observed):
            nearest = cKDTree(points[observed]).query(points[~observed], k=1)[1]
            colors[~observed] = colors[observed][nearest]
            detail[~observed] = detail[observed][nearest]
    else:
        sums = np.zeros(3, np.float64)
        count = 0
        for image, mask in zip(images, masks):
            sums += image[mask].astype(np.float64).sum(axis=0) / 255.0
            count += int(mask.sum())
        colors[:] = sums / max(count, 1)
    colors = np.clip(colors, 0.01, 0.99)
    chroma = colors.max(axis=1) - colors.min(axis=1)
    importance = (1.0 + np.minimum(30.0 * detail, 2.0) +
                  5.0 * np.clip((chroma - 0.16) / 0.32, 0.0, 1.0))
    importance /= np.maximum(np.sum(np.abs(normals), axis=1), 1.0)
    return points, colors, importance


def _color_kernels(points, colors, importance, budget, h, head_scale):
    kernels = []

    def partition(ids, slots):
        slots = min(slots, len(ids))
        if slots <= 1:
            p = points[ids]
            centroid = np.sum(p * importance[ids, None], axis=0) / importance[ids].sum()
            nearest = np.argmin(np.sum((p - centroid) ** 2, axis=1))
            center = p[nearest].copy()
            extent = np.max(np.abs(p - center), axis=0)
            radii = np.maximum(1.55 * extent + 0.03 * head_scale,
                               max(0.18 * head_scale, 2.0 * h))
            scale = np.maximum(extent, max(0.08 * head_scale, h))
            distance = np.sum(((p - center) / scale) ** 2, axis=1)
            count = min(len(ids), max(3, int(np.ceil(0.22 * len(ids)))))
            local = np.argpartition(distance, count - 1)[:count]
            w = 1.0 / (1.0 + distance[local])
            color = np.sum(colors[ids[local]] * w[:, None], axis=0) / w.sum()
            kernels.append((center, radii, color))
            return
        span = np.ptp(points[ids], axis=0)
        axis = int(np.argmax(span))
        order = ids[np.argsort(points[ids, axis], kind='mergesort')]
        left_slots = slots // 2
        right_slots = slots - left_slots
        cumulative = np.cumsum(importance[order])
        target = cumulative[-1] * left_slots / slots
        cut = int(np.searchsorted(cumulative, target)) + 1
        cut = max(left_slots, min(len(order) - right_slots, cut))
        partition(order[:cut], left_slots)
        partition(order[cut:], right_slots)

    partition(np.arange(len(points), dtype=np.int64), budget)
    return kernels


def _compile(primitives, kernels, base_color):
    state = _empty_state()
    w0 = state['pts_linears.0.weight']
    b0 = state['pts_linears.0.bias']
    # Encoding level 3 has frequency 8 in q, hence 0.8 in world coordinates.
    omega = 0.8
    sin_channels = np.arange(21, 24)
    cos_channels = np.arange(24, 27)
    shapes = list(primitives) + [(c, r) for c, r, color in kernels]
    for row, (center, radii) in enumerate(shapes):
        denominator = 2.0 * np.sin(0.5 * omega * radii) ** 2
        coefficient = 1.0 / np.maximum(denominator, 1e-12)
        w0[row, sin_channels] = coefficient * np.sin(omega * center)
        w0[row, cos_channels] = coefficient * np.cos(omega * center)
        b0[row] = 1.0 - coefficient.sum()

    w1 = state['pts_linears.1.weight']
    b1 = state['pts_linears.1.bias']
    epsilon = 0.04
    base_color = np.clip(base_color, 0.05, 0.95)
    b1[:3] = epsilon * base_color
    b1[3:6] = epsilon * (1.0 - base_color)
    for j, (_, _, color) in enumerate(kernels):
        column = len(primitives) + j
        w1[:3, column] = color
        w1[3:6, column] = 1.0 - color
    w1[6, :len(primitives)] = 1.0

    # Fixed secant interpolation of log, with constant continuation at both ends.
    # log(sum(w*c)) - log(sum(w*(1-c))) is the desired RGB logit.
    lower = 0.5 * epsilon * float(np.min(np.minimum(base_color, 1.0 - base_color)))
    upper = float(len(kernels) + epsilon + 1.0)
    knots = np.geomspace(lower, upper, 20)
    slopes = np.diff(np.log(knots)) / np.diff(knots)
    coefficients = np.empty(20, np.float64)
    coefficients[0] = slopes[0]
    coefficients[1:-1] = slopes[1:] - slopes[:-1]
    coefficients[-1] = -slopes[-1]
    w2 = state['pts_linears.2.weight']
    b2 = state['pts_linears.2.bias']
    w3 = state['pts_linears.3.weight']
    b3 = state['pts_linears.3.bias']
    for channel in range(6):
        rows = np.arange(20 * channel, 20 * (channel + 1))
        w2[rows, channel] = 1.0
        b2[rows] = -knots
        w3[channel, rows] = coefficients
        # Common log offset keeps all six values positive through the ReLU.
        b3[channel] = 1.0
    w2[120, 6] = 1.0
    w3[6, 120] = 1.0
    state['alpha_linear.weight'][0, 6] = 18000.0
    for channel in range(6):
        state['feature_linear.weight'][channel, channel] = 1.0
        state['views_linears.0.weight'][channel, channel] = 1.0
    for channel in range(3):
        state['rgb_linear.weight'][channel, channel] = 1.0
        state['rgb_linear.weight'][channel, channel + 3] = -1.0
    return state


def build(images, cameras, intrinsics):
    images = np.asarray(images, dtype=np.uint8)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    masks = [np.min(image, axis=2) < 250 for image in images]
    if len(masks) == 0 or any(not mask.any() for mask in masks):
        return _empty_state()
    carve_masks = [ndi.binary_dilation(mask, structure=np.ones((3, 3), bool)) for mask in masks]
    lower = np.full(3, -np.inf)
    upper = np.full(3, np.inf)
    for mask, camera, intrinsic in zip(masks, cameras, intrinsics):
        yy, xx = np.nonzero(mask)
        us = (float(xx.min()) - 2.0, float(xx.max()) + 2.0)
        vs = (float(yy.min()) - 2.0, float(yy.max()) + 2.0)
        corners = []
        for depth in (2.0, 6.0):
            for u in us:
                for v in vs:
                    local = depth * np.array([(u - intrinsic[0, 2]) / intrinsic[0, 0],
                                              -(v - intrinsic[1, 2]) / intrinsic[1, 1], -1.0])
                    corners.append(camera[:3, :3] @ local + camera[:3, 3])
        corners = np.asarray(corners)
        lower = np.maximum(lower, corners.min(axis=0))
        upper = np.minimum(upper, corners.max(axis=0))
    if np.any(upper <= lower):
        return _empty_state()
    coarse, coarse_origin, coarse_h = _carve(carve_masks, cameras, intrinsics, lower, upper, 96)
    occupied = np.argwhere(coarse)
    if len(occupied) == 0:
        return _empty_state()
    refined_lower = coarse_origin + coarse_h * occupied.min(axis=0) - 2.0 * coarse_h
    refined_upper = coarse_origin + coarse_h * occupied.max(axis=0) + 2.0 * coarse_h
    occupancy, origin, h = _carve(carve_masks, cameras, intrinsics,
                                  refined_lower, refined_upper, 160)
    if not occupancy.any():
        return _empty_state()
    primitives, head_scale = _geometry(occupancy, origin, h)
    points, colors, importance = _surface_samples(occupancy, origin, h, images,
                                                 masks, cameras, intrinsics)
    if len(points) == 0:
        return _empty_state()
    budget = 128 - len(primitives)
    kernels = _color_kernels(points, colors, importance, budget, h, head_scale)
    base_color = np.mean(colors, axis=0)
    return _compile(primitives, kernels, base_color)
