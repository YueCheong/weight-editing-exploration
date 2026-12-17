import numpy as np
from scipy import ndimage


def _weights():
    out = {}
    widths = [63, 128, 128, 128]
    for i, width in enumerate(widths):
        out['pts_linears.%d.weight' % i] = np.zeros((128, width), np.float32)
        out['pts_linears.%d.bias' % i] = np.zeros(128, np.float32)
    for name, shape in [('alpha_linear', (1, 128)),
                        ('feature_linear', (128, 128)),
                        ('views_linears.0', (64, 155)),
                        ('rgb_linear', (3, 64))]:
        out[name + '.weight'] = np.zeros(shape, np.float32)
        out[name + '.bias'] = np.zeros(shape[0], np.float32)
    return out


def _sphere(n):
    j = np.arange(n, dtype=np.float64)
    z = 1.0 - 2.0 * (j + 0.5) / n
    a = j * (np.pi * (3.0 - np.sqrt(5.0)))
    r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    return np.column_stack((r * np.cos(a), r * np.sin(a), z))


def _sample(im, u, v):
    h, w = im.shape[:2]
    u = np.clip(u, 0.0, w - 1.0)
    v = np.clip(v, 0.0, h - 1.0)
    x = np.floor(u).astype(np.int64)
    y = np.floor(v).astype(np.int64)
    xx = np.minimum(x + 1, w - 1)
    yy = np.minimum(y + 1, h - 1)
    a, b = u - x, v - y
    if im.ndim == 3:
        a, b = a[:, None], b[:, None]
    return ((1.0 - a) * (1.0 - b) * im[y, x]
            + a * (1.0 - b) * im[y, xx]
            + (1.0 - a) * b * im[yy, x]
            + a * b * im[yy, xx])


def _carve(lo, hi, resolution, masks, cameras, intrinsics):
    extent = hi - lo
    spacing = float(np.max(extent)) / (resolution - 1)
    dims = np.maximum(5, np.ceil(extent / spacing).astype(np.int64) + 1)
    axes = [np.linspace(lo[k], hi[k], int(dims[k])) for k in range(3)]
    step = extent / (dims - 1)
    grid = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1, 3)
    ids = np.arange(len(grid), dtype=np.int64)
    h, w = masks[0].shape
    for mask, cam, K in zip(masks, cameras, intrinsics):
        pieces = []
        for start in range(0, len(ids), 131072):
            ix = ids[start:start + 131072]
            local = (grid[ix] - cam[:3, 3]) @ cam[:3, :3]
            depth = -local[:, 2]
            den = np.maximum(depth, 1e-10)
            u = K[0, 0] * local[:, 0] / den + K[0, 2]
            v = -K[1, 1] * local[:, 1] / den + K[1, 2]
            valid = ((depth >= 2.0) & (depth <= 6.0)
                     & (u >= 0.0) & (u <= w - 1)
                     & (v >= 0.0) & (v <= h - 1))
            x = np.clip(np.rint(u), 0, w - 1).astype(np.int64)
            y = np.clip(np.rint(v), 0, h - 1).astype(np.int64)
            pieces.append(ix[valid & mask[y, x]])
        if not pieces:
            return np.empty((0, 3), np.float64), step
        ids = np.concatenate(pieces)
        if len(ids) == 0:
            return np.empty((0, 3), np.float64), step
    return grid[ids], step


def _partition(points, mass, count):
    leaves = []
    def divide(ids, n):
        if n == 1:
            leaves.append(ids)
            return
        axis = int(np.argmax(np.ptp(points[ids], axis=0)))
        order = ids[np.argsort(points[ids, axis], kind='mergesort')]
        left = n // 2
        cumulative = np.cumsum(mass[order])
        target = cumulative[-1] * left / n
        split = int(np.searchsorted(cumulative, target)) + 1
        split = max(left, min(split, len(order) - (n - left)))
        divide(order[:split], left)
        divide(order[split:], n - left)
    divide(np.arange(len(points), dtype=np.int64), count)
    return leaves


def build(images, cameras, intrinsics):
    images = np.asarray(images)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    out = _weights()
    V, H, W = images.shape[:3]
    masks, carving_masks, view_means = [], [], []
    lo = np.full(3, -np.inf)
    hi = np.full(3, np.inf)

    # Foreground masks and conservative intersections of frustum AABBs.
    for i in range(V):
        mask = np.min(images[i], axis=2) < 248
        mask = ndimage.binary_fill_holes(ndimage.binary_closing(mask))
        if not np.any(mask):
            return out
        masks.append(mask)
        carving_masks.append(ndimage.binary_dilation(mask, iterations=1))
        interior = ndimage.binary_erosion(mask, iterations=2)
        if not np.any(interior):
            interior = mask
        view_means.append(np.mean(images[i][interior], axis=0) / 255.0)
        yy, xx = np.nonzero(mask)
        u0, u1 = max(0, int(xx.min()) - 2), min(W - 1, int(xx.max()) + 2)
        v0, v1 = max(0, int(yy.min()) - 2), min(H - 1, int(yy.max()) + 2)
        uv = np.array([[u0, v0], [u0, v1], [u1, v0], [u1, v1]], np.float64)
        K = intrinsics[i]
        rays = np.column_stack(((uv[:, 0] - K[0, 2]) / K[0, 0],
                                -(uv[:, 1] - K[1, 2]) / K[1, 1],
                                -np.ones(4)))
        corners = np.concatenate((2.0 * rays, 6.0 * rays), axis=0)
        corners = corners @ cameras[i, :3, :3].T + cameras[i, :3, 3]
        lo = np.maximum(lo, corners.min(axis=0))
        hi = np.minimum(hi, corners.max(axis=0))
    if np.any(hi <= lo):
        return out

    # The coarse pass establishes tighter sampling bounds only.
    coarse, coarse_step = _carve(lo, hi, 60, carving_masks, cameras, intrinsics)
    if len(coarse) == 0:
        return out
    fine_lo = np.maximum(lo, coarse.min(axis=0) - 2.0 * coarse_step)
    fine_hi = np.minimum(hi, coarse.max(axis=0) + 2.0 * coarse_step)
    occupied, step = _carve(fine_lo, fine_hi, 152, carving_masks, cameras, intrinsics)
    if len(occupied) == 0:
        occupied, step = coarse, coarse_step
    center = occupied.mean(axis=0)
    span = max(float(np.max(np.ptp(occupied, axis=0))), 1e-3)

    normals = np.concatenate((_sphere(114), np.eye(3), -np.eye(3)), axis=0)
    bounds = np.full(120, -np.inf)
    for start in range(0, len(occupied), 8192):
        bounds = np.maximum(bounds, np.max(occupied[start:start + 8192] @ normals.T, axis=0))
    bounds += 0.5 * (np.abs(normals) @ step) + 0.0015

    # Sample the compiled convex boundary by analytic ray/plane intersections.
    directions = _sphere(24576)
    N = len(directions)
    points = np.empty((N, 3), np.float64)
    face_normals = np.empty_like(points)
    smooth_normals = np.empty_like(points)
    area = np.empty(N, np.float64)
    offsets = bounds - normals @ center
    for start in range(0, N, 2048):
        end = min(start + 2048, N)
        d = directions[start:end]
        dot = d @ normals.T
        distances = np.full_like(dot, np.inf)
        np.divide(offsets[None, :], dot, out=distances, where=dot > 1e-10)
        face = np.argmin(distances, axis=1)
        radius = distances[np.arange(len(d)), face]
        p = center + radius[:, None] * d
        fn = normals[face]
        points[start:end] = p
        face_normals[start:end] = fn
        area[start:end] = radius * radius / np.maximum(np.sum(fn * d, axis=1), 0.08)
        gap = np.maximum(bounds[None, :] - p @ normals.T, 0.0)
        smooth = np.exp(-gap / (0.04 * span)) @ normals
        smooth /= np.maximum(np.sqrt(np.sum(smooth * smooth, axis=1, keepdims=True)), 1e-12)
        smooth_normals[start:end] = smooth

    # Camera-density compensation is a fixed angular kernel statistic.
    camera_vectors = cameras[:, :3, 3] - center
    camera_vectors /= np.sqrt(np.sum(camera_vectors * camera_vectors, axis=1, keepdims=True))
    angular_density = np.exp((camera_vectors @ camera_vectors.T - 1.0) / 0.035).sum(axis=1)
    camera_weights = 1.0 / np.maximum(angular_density, 1e-12)
    global_color = np.sum(np.asarray(view_means) * camera_weights[:, None], axis=0) / camera_weights.sum()
    global_color = np.clip(global_color, 0.025, 0.97)
    total_weight = np.zeros(N)
    total_color = np.zeros((N, 3))
    total_detail = np.zeros(N)
    conditional_weight = np.zeros((N, 2))
    conditional_color = np.zeros((N, 2, 3))
    elevation_anchors = np.array([0.2, 0.8])

    for i in range(V):
        cam, K = cameras[i], intrinsics[i]
        local = (points - cam[:3, 3]) @ cam[:3, :3]
        depth = -local[:, 2]
        den = np.maximum(depth, 1e-10)
        u = K[0, 0] * local[:, 0] / den + K[0, 2]
        v = -K[1, 1] * local[:, 1] / den + K[1, 2]
        valid = ((depth > 0.0) & (u >= 0.0) & (u <= W - 1)
                 & (v >= 0.0) & (v <= H - 1))
        toward_camera = cam[:3, 3] - points
        toward_camera /= np.maximum(np.sqrt(np.sum(toward_camera * toward_camera, axis=1, keepdims=True)), 1e-12)
        visible = np.sum(face_normals * toward_camera, axis=1) > 1e-5
        facing = np.maximum(np.sum(smooth_normals * toward_camera, axis=1), 0.0)
        distance_image = ndimage.distance_transform_edt(masks[i])
        margin = np.clip(_sample(distance_image, u, v) / 4.0, 0.0, 1.0)
        weight = camera_weights[i] * facing ** 6 * margin * valid * visible
        im = images[i].astype(np.float64) / 255.0
        rgb = _sample(im, u, v)
        total_weight += weight
        total_color += weight[:, None] * rgb
        gray = ndimage.gaussian_filter(im.mean(axis=2), 1.0)
        gy, gx = np.gradient(gray)
        detail = _sample(np.sqrt(gx * gx + gy * gy), u, v)
        total_detail += weight * detail
        ew = np.exp(-0.5 * ((toward_camera[:, 2, None] - elevation_anchors[None, :]) / 0.20) ** 2)
        cw = weight[:, None] * ew
        conditional_weight += cw
        conditional_color += cw[:, :, None] * rgb[:, None, :]

    ordinary_color = (total_color + 1e-9 * global_color) / (total_weight[:, None] + 1e-9)
    point_colors = np.empty((N, 2, 3), np.float64)
    for j in range(2):
        c = ((conditional_color[:, j] + 1e-9 * ordinary_color)
             / (conditional_weight[:, j, None] + 1e-9))
        weak = conditional_weight[:, j] < 0.015 * total_weight
        c[weak] = ordinary_color[weak]
        point_colors[:, j] = np.clip(c, 0.025, 0.97)
    detail = total_detail / np.maximum(total_weight, 1e-12)
    mass = area * np.where(total_weight > 1e-6, 1.0, 0.2)
    mass *= 1.0 + 2.5 * np.clip(detail / 0.035, 0.0, 1.0)
    mass = np.maximum(mass, 1e-12)

    # Fixed-count spatial subdivision, with no objective or coefficient solve.
    leaves = _partition(points, mass, 126)
    centers = np.empty((126, 3))
    radii = np.empty((126, 3))
    kernel_colors = np.empty((127, 2, 3))
    for j, ids in enumerate(leaves):
        w = mass[ids]
        w = w / w.sum()
        c = np.sum(points[ids] * w[:, None], axis=0)
        centers[j] = c
        extent = np.max(np.abs(points[ids] - c), axis=0)
        radii[j] = np.maximum(1.6 * extent + 1.5 * step, 0.035 * span)
        kernel_colors[j] = np.sum(point_colors[ids] * w[:, None, None], axis=0)
    kernel_colors[126] = np.sum(point_colors * mass[:, None, None], axis=0) / mass.sum()

    W0, b0 = out['pts_linears.0.weight'], out['pts_linears.0.bias']
    W1, b1 = out['pts_linears.1.weight'], out['pts_linears.1.bias']
    W2, b2 = out['pts_linears.2.weight'], out['pts_linears.2.bias']
    W3, b3 = out['pts_linears.3.weight'], out['pts_linears.3.bias']

    # q = XYZ/10: multiplying the raw coordinate channels by ten preserves world units.
    W0[:120, :3] = 10.0 * normals
    b0[:120] = -bounds
    # Frequency level three is sin(8q), cos(8q), at input indices 21:27.
    for axis in range(3):
        W0[120 + 2 * axis, 21 + axis] = 1.0
        W0[121 + 2 * axis, 24 + axis] = 1.0
        b0[120 + 2 * axis:122 + 2 * axis] = 1.0
    frequency = 0.8
    for j in range(126):
        a = 2.0 / (frequency * frequency * radii[j] * radii[j])
        phase = frequency * centers[j]
        ws = a * np.sin(phase)
        wc = a * np.cos(phase)
        for axis in range(3):
            W1[j, 120 + 2 * axis] = ws[axis]
            W1[j, 121 + 2 * axis] = wc[axis]
        b1[j] = 1.0 - np.sum(a) - np.sum(ws + wc)
    b1[126] = 0.025
    soft_width = max(0.004, 0.35 * float(np.max(step)))
    W1[127, :120] = -1.0 / soft_width
    b1[127] = 1.0

    # log(n)-log(s-n) is the logit of a normalized positive color sum.
    # These secant slopes are fixed interpolation identities, not fitted coefficients.
    knots = np.array([0.003, 0.012, 0.04, 0.10, 0.23, 0.46, 0.85, 1.5, 2.8, 6.0])
    slopes = np.diff(np.log(knots)) / np.diff(knots)
    changes = np.empty(10)
    changes[0] = slopes[0]
    changes[1:9] = slopes[1:] - slopes[:-1]
    changes[9] = -slopes[-1]
    positive_offset = 12.0
    for elevation in range(2):
        for channel in range(3):
            feature = 3 * elevation + channel
            first = 20 * feature
            colors = kernel_colors[:, elevation, channel]
            for k in range(10):
                W2[first + k, :127] = colors
                b2[first + k] = -knots[k]
                W2[first + 10 + k, :127] = 1.0 - colors
                b2[first + 10 + k] = -knots[k]
            W3[feature, first:first + 10] = changes
            W3[feature, first + 10:first + 20] = -changes
            b3[feature] = positive_offset
    W2[127, 127] = 1.0
    W3[127, 127] = 1.0
    out['alpha_linear.weight'][0, 127] = 160.0
    for j in range(6):
        out['feature_linear.weight'][j, j] = 1.0

    # Ten fixed ReLU switches approximate a clamped elevation blend of logits.
    # The supplied viewing ray points toward the scene, so elevation is -d_z.
    VW = out['views_linears.0.weight']
    Vb = out['views_linears.0.bias']
    RW = out['rgb_linear.weight']
    Rb = out['rgb_linear.bias']
    sharpness = 80.0
    for channel in range(3):
        base = 21 * channel
        VW[base, channel] = 1.0
        RW[channel, base] = 1.0
        Rb[channel] = -positive_offset
        for k in range(10):
            threshold = (k + 0.5) / 10.0
            high = base + 1 + 2 * k
            low = high + 1
            VW[high, 3 + channel] = 1.0
            VW[low, channel] = 1.0
            VW[high, 130] = -sharpness / 0.6
            VW[low, 130] = -sharpness / 0.6
            bias = sharpness * (-0.2 / 0.6 - threshold) - positive_offset
            Vb[high] = bias
            Vb[low] = bias
            RW[channel, high] = 0.1
            RW[channel, low] = -0.1
    return out
