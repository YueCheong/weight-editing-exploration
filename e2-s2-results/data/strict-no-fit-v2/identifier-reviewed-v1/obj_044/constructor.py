import numpy as np
import scipy.ndimage as ndi


def _empty_weights():
    w = {}
    for i in range(4):
        prefix = 'pts_linears.%d.' % i
        w[prefix + 'weight'] = np.zeros((128, 63 if i == 0 else 128), np.float32)
        w[prefix + 'bias'] = np.zeros(128, np.float32)
    for name, shape in [('alpha_linear', (1, 128)),
                        ('feature_linear', (128, 128)),
                        ('views_linears.0', (64, 155)),
                        ('rgb_linear', (3, 64))]:
        w[name + '.weight'] = np.zeros(shape, np.float32)
        w[name + '.bias'] = np.zeros(shape[0], np.float32)
    return w


def _carve(axes, masks, cameras, intrinsics):
    p = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1, 3)
    height, width = masks[0].shape
    for v in range(len(cameras)):
        if len(p) == 0:
            break
        r = cameras[v, :3, :3]
        t = cameras[v, :3, 3]
        # Row-vector form of the supplied rigid inverse R.T @ (p-t).
        pc = (p - t) @ r
        depth = -pc[:, 2]
        safe = np.where(np.abs(depth) > 1e-12, depth, 1e-12)
        k = intrinsics[v]
        u = np.floor(k[0, 0] * pc[:, 0] / safe + k[0, 2] + 0.5).astype(np.int64)
        y = np.floor(k[1, 2] - k[1, 1] * pc[:, 1] / safe + 0.5).astype(np.int64)
        valid = ((depth >= 2.0) & (depth <= 6.0) &
                 (u >= 0) & (u < width) & (y >= 0) & (y < height))
        ids = np.flatnonzero(valid)
        keep = np.zeros(len(p), dtype=bool)
        keep[ids] = masks[v][y[ids], u[ids]]
        p = p[keep]
    return p


def _ray_union(origins, directions, plane_normals, plane_offsets):
    # Exact scalar ray/half-space intersections for a finite union of slabs.
    origins = np.asarray(origins, np.float64).reshape(-1, 3)
    directions = np.asarray(directions, np.float64).reshape(-1, 3)
    count = len(directions)
    best = np.full(count, np.inf, np.float64)
    normals = np.zeros((count, 3), np.float64)
    for ns, bs in zip(plane_normals, plane_offsets):
        den = directions @ ns.T
        num = bs[None, :] - origins @ ns.T
        moving = np.abs(den) > 1e-12
        ratios = num / np.where(moving, den, 1.0)
        lower = np.where(den < -1e-12, ratios, -np.inf)
        upper = np.where(den > 1e-12, ratios, np.inf)
        enter = np.maximum(0.0, np.max(lower, axis=1))
        leave = np.min(upper, axis=1)
        parallel_ok = np.all(moving | (num >= -1e-9), axis=1)
        valid = parallel_ok & (leave >= enter - 1e-9) & (leave >= 0.0)
        replace = valid & (enter < best)
        if np.any(replace):
            chosen = np.argmax(lower, axis=1)
            n = ns[chosen[replace]]
            n = n / np.maximum(np.sqrt(np.sum(n * n, axis=1, keepdims=True)), 1e-12)
            normals[replace] = n
            best[replace] = enter[replace]
    return best, normals


def _bilinear(a, u, v):
    height, width = a.shape[:2]
    u = np.clip(u, 0.0, width - 1.000001)
    v = np.clip(v, 0.0, height - 1.000001)
    x0 = np.floor(u).astype(np.int64)
    y0 = np.floor(v).astype(np.int64)
    x1 = np.minimum(x0 + 1, width - 1)
    y1 = np.minimum(y0 + 1, height - 1)
    du, dv = u - x0, v - y0
    if a.ndim == 3:
        du, dv = du[:, None], dv[:, None]
    return ((1.0 - du) * (1.0 - dv) * a[y0, x0] +
            du * (1.0 - dv) * a[y0, x1] +
            (1.0 - du) * dv * a[y1, x0] +
            du * dv * a[y1, x1])


def build(images, cameras, intrinsics):
    images = np.asarray(images)
    cameras = np.asarray(cameras, np.float64)
    intrinsics = np.asarray(intrinsics, np.float64)
    weights = _empty_weights()
    views, height, width = images.shape[:3]
    if views == 0:
        return weights

    silhouettes = []
    color_masks = []
    color_total = np.zeros(3, np.float64)
    color_count = 0
    lower_bound = np.full(3, -np.inf)
    upper_bound = np.full(3, np.inf)
    structure = np.ones((3, 3), dtype=bool)

    for v in range(views):
        raw = np.min(images[v], axis=2) < 248
        closed = ndi.binary_closing(raw, structure=structure)
        labels, count = ndi.label(closed)
        if count == 0:
            return weights
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        silhouette = ndi.binary_fill_holes(labels == np.argmax(sizes))
        cm = raw & silhouette
        color_masks.append(cm)
        color_total += np.sum(images[v][cm], axis=0, dtype=np.float64)
        color_count += int(np.count_nonzero(cm))
        silhouette = ndi.binary_dilation(silhouette, iterations=1)
        silhouettes.append(silhouette)

        ys, xs = np.nonzero(silhouette)
        x0, x1 = float(xs.min()) - 0.5, float(xs.max()) + 0.5
        y0, y1 = float(ys.min()) - 0.5, float(ys.max()) + 0.5
        uv = np.array([[x0, y0], [x0, y1], [x1, y0], [x1, y1]])
        k = intrinsics[v]
        rays = np.column_stack(((uv[:, 0] - k[0, 2]) / k[0, 0],
                                -(uv[:, 1] - k[1, 2]) / k[1, 1],
                                -np.ones(4)))
        world_rays = rays @ cameras[v, :3, :3].T
        t = cameras[v, :3, 3]
        corners = np.concatenate((t + 2.0 * world_rays, t + 6.0 * world_rays), axis=0)
        lower_bound = np.maximum(lower_bound, corners.min(axis=0))
        upper_bound = np.minimum(upper_bound, corners.max(axis=0))

    if np.any(upper_bound <= lower_bound):
        return weights
    base_color = np.clip(color_total / (255.0 * max(color_count, 1)), 0.02, 0.98)

    # Two predetermined voxel resolutions; neither pass evaluates a network.
    coarse_axes = [np.linspace(lower_bound[a], upper_bound[a], 65) for a in range(3)]
    coarse = _carve(coarse_axes, silhouettes, cameras, intrinsics)
    if len(coarse) == 0:
        return weights
    coarse_step = np.array([a[1] - a[0] for a in coarse_axes])
    fine_lo = np.maximum(lower_bound, coarse.min(axis=0) - 2.0 * coarse_step)
    fine_hi = np.minimum(upper_bound, coarse.max(axis=0) + 2.0 * coarse_step)
    axes = [np.linspace(fine_lo[a], fine_hi[a], n)
            for a, n in enumerate((144, 144, 112))]
    points = _carve(axes, silhouettes, cameras, intrinsics)
    if len(points) == 0:
        points, axes = coarse, coarse_axes
    spacing = np.array([a[1] - a[0] for a in axes])
    extent = points.max(axis=0) - points.min(axis=0) + spacing
    if np.any(extent <= 0.0):
        return weights

    nplanes, nlevels, nanchors = 24, 28, 96
    angles = 2.0 * np.pi * np.arange(nplanes) / nplanes
    horizontal_normals = np.column_stack((np.cos(angles), np.sin(angles)))
    zmin = points[:, 2].min() - 0.5 * spacing[2]
    zmax = points[:, 2].max() + 0.5 * spacing[2]
    zknots = np.linspace(zmin, zmax, nlevels)
    object_height = max(zmax - zmin, 1e-5)
    slice_ids = np.rint((points[:, 2] - axes[2][0]) / spacing[2]).astype(np.int64)
    occupied_slices = np.unique(slice_ids)
    support = np.empty((nlevels, nplanes), np.float64)
    centers = np.empty((nlevels, 2), np.float64)
    areas = np.empty(nlevels, np.float64)
    padding = 0.25 * (np.abs(horizontal_normals[:, 0]) * spacing[0] +
                      np.abs(horizontal_normals[:, 1]) * spacing[1])
    for j, z in enumerate(zknots):
        nearest = occupied_slices[np.argmin(np.abs(axes[2][occupied_slices] - z))]
        section = points[slice_ids == nearest, :2]
        support[j] = np.max(section @ horizontal_normals.T, axis=0) + padding
        centers[j] = np.mean(section, axis=0)
        areas[j] = len(section) * spacing[0] * spacing[1]

    slopes = np.diff(support, axis=0) / np.diff(zknots)[:, None]
    intercepts = support[:-1] - slopes * zknots[:-1, None]
    slab_normals = np.zeros((nlevels - 1, nplanes + 2, 3), np.float64)
    slab_offsets = np.zeros((nlevels - 1, nplanes + 2), np.float64)
    slab_normals[:, :nplanes, :2] = horizontal_normals[None, :, :]
    slab_normals[:, :nplanes, 2] = -slopes
    slab_offsets[:, :nplanes] = intercepts
    slab_normals[:, nplanes, 2] = 1.0
    slab_offsets[:, nplanes] = zknots[1:]
    slab_normals[:, nplanes + 1, 2] = -1.0
    slab_offsets[:, nplanes + 1] = -zknots[:-1]

    # Fixed surface charts: 32 upper anchors, 60 lateral anchors, four lower anchors.
    peak = int(np.argmax(areas))
    center_xy = centers[peak]
    radii_xy = np.maximum(0.5 * extent[:2], 1e-5)
    max_radius = float(np.max(radii_xy))
    golden_angle = np.pi * (3.0 - np.sqrt(5.0))
    origins, directions, kernel_radii = [], [], []

    for i in range(32):
        theta = golden_angle * i
        d = np.array([np.cos(theta), np.sin(theta)])
        den = horizontal_normals @ d
        slack = support[peak] - horizontal_normals @ center_xy
        edge = np.min(slack[den > 1e-10] / den[den > 1e-10])
        xy = center_xy + 0.97 * np.sqrt((i + 0.5) / 32.0) * edge * d
        origins.append([xy[0], xy[1], zmax + object_height])
        directions.append([0.0, 0.0, -1.0])
        kernel_radii.append([2.35 * radii_xy[0] / np.sqrt(32.0),
                             2.35 * radii_xy[1] / np.sqrt(32.0),
                             0.24 * object_height])

    for j in range(5):
        z = zmin + (j + 0.5) * object_height / 5.0
        cx = np.interp(z, zknots, centers[:, 0])
        cy = np.interp(z, zknots, centers[:, 1])
        for i in range(12):
            theta = 2.0 * np.pi * (i + 0.5 * (j % 2)) / 12.0
            d = np.array([np.cos(theta), np.sin(theta)])
            xy = np.array([cx, cy]) + 4.0 * max_radius * d
            origins.append([xy[0], xy[1], z])
            directions.append([-d[0], -d[1], 0.0])
            kernel_radii.append([0.60 * radii_xy[0], 0.60 * radii_xy[1],
                                 0.24 * object_height])

    for i in range(4):
        theta = 2.0 * np.pi * (i + 0.25) / 4.0
        d = np.array([np.cos(theta), np.sin(theta)])
        den = horizontal_normals @ d
        slack = support[peak] - horizontal_normals @ center_xy
        edge = np.min(slack[den > 1e-10] / den[den > 1e-10])
        xy = center_xy + 0.45 * edge * d
        origins.append([xy[0], xy[1], zmin - object_height])
        directions.append([0.0, 0.0, 1.0])
        kernel_radii.append([0.90 * radii_xy[0], 0.90 * radii_xy[1],
                             0.18 * object_height])

    origins = np.asarray(origins, np.float64)
    directions = np.asarray(directions, np.float64)
    kernel_radii = np.maximum(np.asarray(kernel_radii, np.float64), 1e-5)
    hit, surface_normals = _ray_union(origins, directions, slab_normals, slab_offsets)
    if not np.all(np.isfinite(hit)):
        return weights
    anchors = origins + directions * hit[:, None]

    # Read observed RGB using analytic visibility of the constructed polyhedral slabs.
    totals = np.zeros((nanchors, 3), np.float64)
    masses = np.zeros(nanchors, np.float64)
    visibility_tolerance = 2.5 * float(np.max(spacing))
    for v in range(views):
        t = cameras[v, :3, 3]
        toward_camera = t - anchors
        distances = np.sqrt(np.sum(toward_camera * toward_camera, axis=1))
        facing = np.sum(toward_camera * surface_normals, axis=1) / np.maximum(distances, 1e-12)
        entry, unused_normals = _ray_union(t, anchors - t, slab_normals, slab_offsets)
        visible = np.isfinite(entry) & (np.abs((entry - 1.0) * distances) <= visibility_tolerance)
        pc = (anchors - t) @ cameras[v, :3, :3]
        depth = -pc[:, 2]
        safe = np.maximum(depth, 1e-12)
        k = intrinsics[v]
        u = k[0, 0] * pc[:, 0] / safe + k[0, 2]
        y = k[1, 2] - k[1, 1] * pc[:, 1] / safe
        in_frame = ((depth > 0.0) & (u >= 1.0) & (u < width - 2.0) &
                    (y >= 1.0) & (y < height - 2.0))
        mask = color_masks[v].astype(np.float32)
        coverage = ndi.gaussian_filter(mask, 3.0, mode='constant')
        numerator = ndi.gaussian_filter(images[v].astype(np.float32) / 255.0 * mask[:, :, None],
                                        sigma=(3.0, 3.0, 0.0), mode='constant')
        smooth_rgb = numerator / np.maximum(coverage[:, :, None], 1e-6)
        confidence = _bilinear(coverage, u, y)
        sampled = _bilinear(smooth_rgb, u, y)
        valid = visible & in_frame & (confidence > 0.90)
        mass = np.maximum(facing, 0.0) ** 4 * valid
        totals += mass[:, None] * sampled
        masses += mass

    colors = np.tile(base_color, (nanchors, 1))
    observed = masses > 1e-10
    colors[observed] = totals[observed] / masses[observed, None]
    if np.any(observed) and np.any(~observed):
        good = np.flatnonzero(observed)
        bad = np.flatnonzero(~observed)
        d2 = np.sum((anchors[bad, None, :] - anchors[good][None, :, :]) ** 2, axis=2)
        colors[bad] = colors[good[np.argmin(d2, axis=1)]]
    colors = np.clip(colors, 0.015, 0.985)

    w0 = weights['pts_linears.0.weight']
    b0 = weights['pts_linears.0.bias']
    w1 = weights['pts_linears.1.weight']
    b1 = weights['pts_linears.1.bias']
    w2 = weights['pts_linears.2.weight']
    b2 = weights['pts_linears.2.bias']
    w3 = weights['pts_linears.3.weight']
    b3 = weights['pts_linears.3.bias']

    # Analytic compact cosine bumps. The density support excludes their periodic copies.
    level = int(np.clip(np.floor(np.log2(20.0 / max(float(np.max(extent)), 1e-5))), 0, 9))
    frequency = (2.0 ** level) / 10.0
    sin_start = 3 + 6 * level
    cos_start = sin_start + 3
    for i in range(nanchors):
        amplitudes = 2.0 / (frequency * frequency * kernel_radii[i] ** 2)
        phase = frequency * anchors[i]
        w0[i, sin_start:sin_start + 3] = amplitudes * np.sin(phase)
        w0[i, cos_start:cos_start + 3] = amplitudes * np.cos(phase)
        b0[i] = 1.0 - np.sum(amplitudes)
        w1[i, i] = 1.0

    # Signed world coordinates and the 26 interior height hinges.
    for a in range(3):
        w0[96 + 2 * a, a] = 10.0
        w0[97 + 2 * a, a] = -10.0
    for j, z in enumerate(zknots[1:-1]):
        w0[102 + j, 2] = 10.0
        b0[102 + j] = -z

    # Positive violations of the interpolated horizontal support inequalities.
    for j in range(nplanes):
        row = 96 + j
        nx, ny = horizontal_normals[j]
        initial_slope = slopes[0, j]
        w1[row, 96:102] = [nx, -nx, ny, -ny, -initial_slope, initial_slope]
        w1[row, 102:128] = -np.diff(slopes[:, j])
        b1[row] = initial_slope * zknots[0] - support[0, j]
    w1[120, 100] = -1.0
    w1[120, 101] = 1.0
    b1[120] = zmin
    w1[121, 100] = 1.0
    w1[121, 101] = -1.0
    b1[121] = -zmax

    # Six positive sums permit RGB normalization through log odds and final sigmoid.
    fallback_mass = 0.04
    for c in range(3):
        w2[c, :nanchors] = colors[:, c]
        w2[c + 3, :nanchors] = 1.0 - colors[:, c]
        b2[c] = fallback_mass * base_color[c]
        b2[c + 3] = fallback_mass * (1.0 - base_color[c])
    w2[6, 96:122] = 1.0

    # Explicit piecewise-linear interpolation of log; coefficients are finite differences.
    log_lower = 0.5 * fallback_mass * float(np.min(np.concatenate((base_color, 1.0 - base_color))))
    log_knots = np.geomspace(log_lower, nanchors + fallback_mass + 1.0, 21)
    log_slopes = np.diff(np.log(log_knots)) / np.diff(log_knots)
    log_coefficients = np.concatenate(([log_slopes[0]], np.diff(log_slopes)))
    for j in range(6):
        for k in range(20):
            row = 20 * j + k
            w3[row, j] = 1.0
            b3[row] = -log_knots[k]

    boundary_width = max(0.6 * float(np.min(spacing)), 1e-5)
    w3[120, 6] = -1.0 / boundary_width
    b3[120] = 1.0
    weights['alpha_linear.weight'][0, 120] = 120.0 / object_height

    feature = weights['feature_linear.weight']
    view = weights['views_linears.0.weight']
    rgb = weights['rgb_linear.weight']
    for c in range(3):
        feature[c, 20 * c:20 * (c + 1)] = log_coefficients
        feature[c, 20 * (c + 3):20 * (c + 4)] = -log_coefficients
        # The identical log-interpolation constants cancel in each log-odds difference.
        view[2 * c, c] = 1.0
        view[2 * c + 1, c] = -1.0
        rgb[c, 2 * c] = 1.0
        rgb[c, 2 * c + 1] = -1.0

    return {name: np.ascontiguousarray(value, dtype=np.float32)
            for name, value in weights.items()}
