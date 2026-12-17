import numpy as np
import scipy.ndimage as ndi


def _weights():
    out = {}
    for i, width in enumerate((63, 128, 128, 128)):
        out['pts_linears.%d.weight' % i] = np.zeros((128, width), np.float32)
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


def _bilinear(a, u, v, fill=0.0):
    h, w = a.shape[:2]
    u = np.asarray(u, np.float64)
    v = np.asarray(v, np.float64)
    valid = (u >= 0) & (u <= w - 1) & (v >= 0) & (v <= h - 1)
    uc = np.clip(u, 0, w - 1)
    vc = np.clip(v, 0, h - 1)
    x = np.minimum(np.floor(uc).astype(np.int64), w - 2)
    y = np.minimum(np.floor(vc).astype(np.int64), h - 2)
    ax = uc - x
    ay = vc - y
    if a.ndim == 3:
        ax = ax[:, None]
        ay = ay[:, None]
    value = ((1 - ax) * (1 - ay) * a[y, x]
             + ax * (1 - ay) * a[y, x + 1]
             + (1 - ax) * ay * a[y + 1, x]
             + ax * ay * a[y + 1, x + 1])
    value[~valid] = fill
    return value


def _project(p, camera, intrinsic):
    # Row-vector version of R.T @ (world - translation).
    pc = (p - camera[:3, 3]) @ camera[:3, :3]
    depth = -pc[:, 2]
    den = np.maximum(depth, 1e-12)
    u = intrinsic[0, 0] * pc[:, 0] / den + intrinsic[0, 2]
    v = intrinsic[1, 2] - intrinsic[1, 1] * pc[:, 1] / den
    return u, v, depth


def _largest(mask):
    labels, count = ndi.label(mask)
    if count == 0:
        return mask
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return labels == int(np.argmax(sizes))


def _carve(lo, hi, resolution, cameras, intrinsics, distances):
    extent = hi - lo
    step = float(np.max(extent)) / resolution
    counts = np.maximum(2, np.ceil(extent / step).astype(np.int64))
    spacing = extent / counts
    axes = [lo[j] + (np.arange(counts[j]) + 0.5) * spacing[j]
            for j in range(3)]
    mesh = np.meshgrid(*axes, indexing='ij')
    p = np.stack(mesh, axis=-1).reshape(-1, 3)
    ids = np.arange(len(p), dtype=np.int64)
    total = len(p)
    for camera, intrinsic, distance in zip(cameras, intrinsics, distances):
        if len(p) == 0:
            break
        u, v, depth = _project(p, camera, intrinsic)
        keep = ((depth >= 2.0) & (depth <= 6.0)
                & (_bilinear(distance, u, v, -1e6) >= -0.35))
        p = p[keep]
        ids = ids[keep]
    if len(p):
        occupied = np.zeros(total, dtype=bool)
        occupied[ids] = True
        component = _largest(occupied.reshape(tuple(counts))).ravel()
        p = p[component[ids]]
    return p, spacing


def _spline(values, z):
    # Exact fixed linear interpolation, expressed as affine + hinges.
    slopes = np.diff(values) / np.diff(z)
    coeff = np.zeros(128, np.float64)
    coeff[4] = slopes[0]
    coeff[5] = -slopes[0]
    coeff[6:100] = np.diff(slopes)
    intercept = values[0] - slopes[0] * z[0]
    return coeff, float(intercept)


def _add_xyz(coeff, xyz):
    for axis in range(3):
        coeff[2 * axis] += xyz[axis]
        coeff[2 * axis + 1] -= xyz[axis]


def _occluded(points, toward, z, supports, normals, spacing, diagonal):
    # Fixed geometric line probes against the silhouette-derived solid.
    distances = diagonal * (np.arange(1, 33, dtype=np.float64) / 32.0) ** 2
    q = points[:, None, :] + toward[:, None, :] * distances[None, :, None]
    flat = q.reshape(-1, 3)
    margin = 0.20 * float(np.min(spacing))
    valid = ((flat[:, 2] > z[0] + margin)
             & (flat[:, 2] < z[-1] - margin))
    inside = np.zeros(len(flat), dtype=bool)
    if np.any(valid):
        test = flat[valid]
        t = (test[:, 2] - z[0]) / (z[1] - z[0])
        index = np.clip(np.floor(t).astype(np.int64), 0, len(z) - 2)
        fraction = np.clip(t - index, 0, 1)
        bound = ((1 - fraction[:, None]) * supports[index]
                 + fraction[:, None] * supports[index + 1])
        inside[valid] = np.all(test[:, :2] @ normals.T < bound - margin, axis=1)
    return np.any(inside.reshape(len(points), 32), axis=1)


def _surface_colors(points, surface_normals, images, cameras, intrinsics,
                    distances, z, supports, normals, spacing, diagonal,
                    fallback):
    color_sum = np.zeros((len(points), 3), np.float64)
    weight_sum = np.zeros(len(points), np.float64)
    for image, camera, intrinsic, distance in zip(images, cameras, intrinsics, distances):
        toward = camera[:3, 3] - points
        toward /= np.maximum(np.sqrt(np.sum(toward * toward, axis=1))[:, None], 1e-12)
        cosine = np.sum(toward * surface_normals, axis=1)
        u, v, depth = _project(points, camera, intrinsic)
        interior = _bilinear(distance, u, v, -1e6)
        valid = ((cosine > 0.025) & (interior > 1.0)
                 & (depth >= 2.0) & (depth <= 6.0))
        ids = np.flatnonzero(valid)
        if len(ids) == 0:
            continue
        blocked = _occluded(points[ids], toward[ids], z, supports, normals,
                            spacing, diagonal)
        ids = ids[~blocked]
        if len(ids) == 0:
            continue
        rgb = ndi.gaussian_filter(image.astype(np.float32) / 255.0,
                                  sigma=(0.45, 0.45, 0.0), mode='nearest')
        samples = _bilinear(rgb, u[ids], v[ids])
        weight = cosine[ids] ** 6 * np.minimum(interior[ids] / 3.0, 1.0)
        color_sum[ids] += weight[:, None] * samples
        weight_sum[ids] += weight
    result = np.tile(fallback, (len(points), 1))
    valid = weight_sum > 1e-12
    result[valid] = color_sum[valid] / weight_sum[valid, None]
    return np.clip(result, 0.008, 0.992)


def _cap_statistics(images, cameras, intrinsics, distances,
                    z, supports, normals, center, radius):
    valid_height = np.all(supports >= (normals @ center)[None, :], axis=1)
    if not np.any(valid_height):
        return None
    zcap = z[np.flatnonzero(valid_height)[-1]]
    target = np.array([center[0], center[1], zcap])
    toward = cameras[:, :3, 3] - target
    toward /= np.maximum(np.sqrt(np.sum(toward * toward, axis=1))[:, None], 1e-12)
    view = int(np.argmax(toward[:, 2]))
    if toward[view, 2] < 0.75:
        return None
    rgb = images[view].astype(np.float64) / 255.0
    low = np.min(rgb, axis=2)
    high = np.max(rgb, axis=2)
    pale = ((distances[view] > 1.5) & (low > 0.28) & (low > 0.52 * high))
    yy, xx = np.nonzero(pale)
    if len(xx) < 8:
        return None
    intrinsic = intrinsics[view]
    camera = cameras[view]
    dc = np.column_stack(((xx - intrinsic[0, 2]) / intrinsic[0, 0],
                          -(yy - intrinsic[1, 2]) / intrinsic[1, 1],
                          -np.ones(len(xx))))
    rays = dc @ camera[:3, :3].T
    good = np.abs(rays[:, 2]) > 1e-8
    depth = np.zeros(len(xx), np.float64)
    depth[good] = (zcap - camera[2, 3]) / rays[good, 2]
    xy = camera[None, :2, 3] + depth[:, None] * rays[:, :2]
    rr = np.sqrt(np.sum((xy - center) ** 2, axis=1))
    good &= (depth >= 2.0) & (depth <= 6.0) & (rr < 0.82 * radius)
    if np.count_nonzero(good) < 8:
        return None
    xy = xy[good]
    cap_center = np.median(xy, axis=0)
    rr = np.sqrt(np.sum((xy - cap_center) ** 2, axis=1))
    cap_radius = float(np.clip(1.08 * np.quantile(rr, 0.90),
                               0.25 * radius, 0.77 * radius))
    color = np.mean(rgb[yy[good], xx[good]], axis=0)
    valid_height = np.all(supports >= (normals @ cap_center)[None, :], axis=1)
    if np.any(valid_height):
        zcap = z[np.flatnonzero(valid_height)[-1]]
    return cap_center, cap_radius, float(zcap), np.clip(color, 0.008, 0.992)


def build(images, cameras, intrinsics):
    images = np.asarray(images, dtype=np.uint8)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    out = _weights()
    distances = []
    lower_bounds = []
    upper_bounds = []
    foreground_means = []

    for image, camera, intrinsic in zip(images, cameras, intrinsics):
        mask = np.min(image, axis=2) < 243
        mask = ndi.binary_fill_holes(_largest(mask))
        if not np.any(mask):
            return out
        inside = ndi.distance_transform_edt(mask)
        outside = ndi.distance_transform_edt(~mask)
        distance = (inside - outside).astype(np.float32)
        distances.append(distance)
        interior = inside > 2.0
        if not np.any(interior):
            interior = mask
        foreground_means.append(np.mean(image[interior].astype(np.float64), axis=0) / 255.0)
        yy, xx = np.nonzero(mask)
        us = (float(xx.min()) - 2.0, float(xx.max()) + 2.0)
        vs = (float(yy.min()) - 2.0, float(yy.max()) + 2.0)
        corners = []
        for depth in (2.0, 6.0):
            for u in us:
                for v in vs:
                    ray = np.array([(u - intrinsic[0, 2]) / intrinsic[0, 0],
                                    -(v - intrinsic[1, 2]) / intrinsic[1, 1], -1.0])
                    corners.append(camera[:3, 3] + depth * (camera[:3, :3] @ ray))
        corners = np.asarray(corners)
        lower_bounds.append(np.min(corners, axis=0))
        upper_bounds.append(np.max(corners, axis=0))

    if len(distances) == 0:
        return out
    lo = np.max(np.asarray(lower_bounds), axis=0)
    hi = np.min(np.asarray(upper_bounds), axis=0)
    if np.any(hi <= lo):
        return out
    coarse, coarse_spacing = _carve(lo, hi, 64, cameras, intrinsics, distances)
    if len(coarse) == 0:
        return out
    fine_lo = np.maximum(lo, np.min(coarse, axis=0) - coarse_spacing)
    fine_hi = np.minimum(hi, np.max(coarse, axis=0) + coarse_spacing)
    points, spacing = _carve(fine_lo, fine_hi, 184, cameras, intrinsics, distances)
    if len(points) == 0:
        return out

    # World Z is the visible longitudinal direction; coordinates are not transformed.
    knot_count = 96
    geometry_count = 16
    color_count = 24
    z = np.linspace(np.min(points[:, 2]) - 0.5 * spacing[2],
                    np.max(points[:, 2]) + 0.5 * spacing[2], knot_count)
    if z[-1] - z[0] < 1e-8:
        return out
    angles = 2.0 * np.pi * np.arange(geometry_count) / geometry_count
    normals = np.column_stack((np.cos(angles), np.sin(angles)))
    bins = np.clip(np.rint((points[:, 2] - z[0]) / (z[1] - z[0])).astype(np.int64),
                   0, knot_count - 1)
    counts = np.bincount(bins, minlength=knot_count)
    occupied = counts > 0
    supports = np.full((knot_count, geometry_count), -np.inf, np.float64)
    for j in range(geometry_count):
        np.maximum.at(supports[:, j], bins, points[:, :2] @ normals[j])
        supports[:, j] = np.interp(z, z[occupied], supports[occupied, j])
    supports += 0.25 * (np.abs(normals) @ spacing[:2])[None, :]
    supports = ndi.gaussian_filter1d(supports, 0.55, axis=0, mode='nearest')
    centers = np.zeros((knot_count, 2), np.float64)
    for axis in range(2):
        sums = np.bincount(bins, weights=points[:, axis], minlength=knot_count)
        centers[occupied, axis] = sums[occupied] / counts[occupied]
        centers[:, axis] = np.interp(z, z[occupied], centers[occupied, axis])
    center = np.median(centers[knot_count // 5:4 * knot_count // 5], axis=0)
    radii = (supports[:, 0] + supports[:, 8] + supports[:, 4] + supports[:, 12]) / 4.0
    radius = max(float(np.median(radii[knot_count // 5:4 * knot_count // 5])), 1e-4)

    color_angles = 2.0 * np.pi * np.arange(color_count) / color_count
    directions = np.column_stack((np.cos(color_angles), np.sin(color_angles)))
    tangents = np.column_stack((-np.sin(color_angles), np.cos(color_angles)))
    denominators = directions @ normals.T
    smooth_supports = ndi.gaussian_filter1d(supports, 1.0, axis=0, mode='nearest')
    axial_slopes = np.empty_like(smooth_supports)
    axial_slopes[1:-1] = (smooth_supports[2:] - smooth_supports[:-2]) / (z[2:] - z[:-2])[:, None]
    axial_slopes[0] = (smooth_supports[1] - smooth_supports[0]) / (z[1] - z[0])
    axial_slopes[-1] = (smooth_supports[-1] - smooth_supports[-2]) / (z[-1] - z[-2])
    surface = np.empty((knot_count, color_count, 3), np.float64)
    surface_normals = np.empty_like(surface)
    for k in range(knot_count):
        origin = center
        offsets = supports[k] - normals @ origin
        if np.min(offsets) <= 0:
            origin = centers[k]
            offsets = supports[k] - normals @ origin
        ratios = np.full_like(denominators, np.inf)
        positive = denominators > 1e-8
        numerator = np.broadcast_to(offsets, denominators.shape)
        ratios[positive] = numerator[positive] / denominators[positive]
        active = np.argmin(ratios, axis=1)
        radial = np.maximum(ratios[np.arange(color_count), active], 0.0)
        surface[k, :, :2] = origin + radial[:, None] * directions
        surface[k, :, 2] = z[k]
        surface_normals[k, :, :2] = normals[active]
        surface_normals[k, :, 2] = -axial_slopes[k, active]
    surface_normals /= np.maximum(np.sqrt(np.sum(surface_normals ** 2, axis=2))[:, :, None], 1e-12)
    fallback = np.mean(foreground_means, axis=0)
    diagonal = float(np.sqrt(np.sum((fine_hi - fine_lo) ** 2)))
    colors = _surface_colors(surface.reshape(-1, 3), surface_normals.reshape(-1, 3),
                             images, cameras, intrinsics, distances, z, supports,
                             normals, spacing, diagonal, fallback)
    colors = colors.reshape(knot_count, color_count, 3)
    logits = np.log(colors / (1.0 - colors))
    baseline = np.mean(logits, axis=1)
    residual = np.empty((knot_count, color_count, 2), np.float64)
    # Fixed channel sharing, using averages rather than a learned color basis.
    residual[:, :, 0] = 0.5 * ((logits[:, :, 0] - baseline[:, None, 0])
                               + (logits[:, :, 1] - baseline[:, None, 1]))
    residual[:, :, 1] = logits[:, :, 2] - baseline[:, None, 2]
    cap = _cap_statistics(images, cameras, intrinsics, distances,
                          z, supports, normals, center, radius)
    cap_center = center if cap is None else cap[0]

    w0 = out['pts_linears.0.weight']
    b0 = out['pts_linears.0.bias']
    for axis in range(3):
        w0[2 * axis, axis] = 10.0
        w0[2 * axis + 1, axis] = -10.0
    for k, height in enumerate(z[1:-1]):
        w0[6 + k, 2] = 10.0
        b0[6 + k] = -height
    for j, tangent in enumerate(tangents):
        w0[100 + j, :2] = 10.0 * tangent
        b0[100 + j] = -float(tangent @ center)
    cap_angles = np.pi * np.arange(4) / 4.0
    cap_axes = np.column_stack((np.cos(cap_angles), np.sin(cap_angles)))
    for j, axis in enumerate(cap_axes):
        w0[124 + j, :2] = 10.0 * axis
        b0[124 + j] = -float(axis @ cap_center)

    w1 = out['pts_linears.1.weight']
    b1 = out['pts_linears.1.bias']
    for j, normal in enumerate(normals):
        coeff, intercept = _spline(supports[:, j], z)
        coeff = -coeff
        _add_xyz(coeff, (normal[0], normal[1], 0.0))
        w1[j] = coeff
        b1[j] = -intercept
    w1[16, 4], w1[16, 5], b1[16] = -1.0, 1.0, z[0]
    w1[17, 4], w1[17, 5], b1[17] = 1.0, -1.0, -z[-1]

    half_angle = np.pi / color_count
    gate_scale = 18.0 / radius
    for j in range(color_count):
        gate = np.zeros(128, np.float64)
        xy = gate_scale * (np.sin(half_angle) * directions[j]
                           + np.cos(half_angle) * tangents[j])
        _add_xyz(gate, (xy[0], xy[1], 0.0))
        gate[100 + j] = -2.0 * gate_scale * np.cos(half_angle)
        gate_bias = -float(xy @ center)
        for channel in range(2):
            coeff, intercept = _spline(residual[:, j, channel], z)
            row = 18 + 4 * j + 2 * channel
            w1[row] = gate + 0.5 * coeff
            b1[row] = gate_bias + 0.5 * intercept
            w1[row + 1] = gate - 0.5 * coeff
            b1[row + 1] = gate_bias - 0.5 * intercept

    for channel in range(3):
        coeff, intercept = _spline(baseline[:, channel], z)
        row = 114 + 2 * channel
        w1[row], b1[row] = coeff, intercept
        w1[row + 1], b1[row + 1] = -coeff, -intercept

    if cap is not None:
        cap_center, cap_radius, cap_height, cap_color = cap
        cap_logit = np.log(cap_color / (1.0 - cap_color))
        depth = 0.40 * radius
        slope = depth / cap_radius
        scale = 24.0 / radius
        radial_factor = np.pi / 8.0
        gate = np.zeros(128, np.float64)
        xy = scale * slope * radial_factor * np.sum(cap_axes, axis=0)
        _add_xyz(gate, (xy[0], xy[1], scale))
        gate[124:128] = -2.0 * scale * slope * radial_factor
        gate_bias = (-scale * (cap_height - depth)
                     - scale * slope * radial_factor * float(np.sum(cap_axes @ cap_center)))
        for channel in range(3):
            coeff, intercept = _spline(cap_logit[channel] - baseline[:, channel], z)
            row = 120 + 2 * channel
            w1[row] = gate + 0.5 * coeff
            b1[row] = gate_bias + 0.5 * intercept
            w1[row + 1] = gate - 0.5 * coeff
            b1[row + 1] = gate_bias - 0.5 * intercept

    w2 = out['pts_linears.2.weight']
    b2 = out['pts_linears.2.bias']
    boundary_width = max(0.30 * float(np.min(spacing)), 1e-5)
    w2[0, :18] = -1.0 / boundary_width
    b2[0] = 1.0
    aggregate = np.zeros((3, 128), np.float64)
    for channel in range(3):
        aggregate[channel, 114 + 2 * channel] = 1.0
        aggregate[channel, 115 + 2 * channel] = -1.0
        aggregate[channel, 120 + 2 * channel] = 1.0
        aggregate[channel, 121 + 2 * channel] = -1.0
        for j in range(color_count):
            row = 18 + 4 * j + (2 if channel == 2 else 0)
            aggregate[channel, row] = 1.0
            aggregate[channel, row + 1] = -1.0
        w2[1 + 2 * channel] = aggregate[channel]
        w2[2 + 2 * channel] = -aggregate[channel]

    w3 = out['pts_linears.3.weight']
    for j in range(7):
        w3[j, j] = 1.0
    out['alpha_linear.weight'][0, 0] = 180.0
    for j in range(6):
        out['feature_linear.weight'][j, j + 1] = 1.0
        out['views_linears.0.weight'][j, j] = 1.0
    for channel in range(3):
        out['rgb_linear.weight'][channel, 2 * channel] = 1.0
        out['rgb_linear.weight'][channel, 2 * channel + 1] = -1.0
    return out
