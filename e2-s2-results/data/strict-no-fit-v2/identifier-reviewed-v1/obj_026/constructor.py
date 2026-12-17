import numpy as np
from scipy.ndimage import binary_fill_holes, binary_closing, binary_dilation, gaussian_filter, gaussian_filter1d, label


def _project(p, camera, k):
    pc = (p - camera[:3, 3]) @ camera[:3, :3]
    depth = -pc[:, 2]
    den = np.where(np.abs(depth) > 1e-10, depth, 1e-10)
    u = k[0, 0] * pc[:, 0] / den + k[0, 2]
    v = k[1, 2] - k[1, 1] * pc[:, 1] / den
    return u, v, depth


def _sample(im, u, v):
    h, w = im.shape[:2]
    x = np.clip(u, 0.0, w - 1.000001)
    y = np.clip(v, 0.0, h - 1.000001)
    ix = np.floor(x).astype(np.int64)
    iy = np.floor(y).astype(np.int64)
    ax = x - ix
    ay = y - iy
    if im.ndim == 3:
        ax = ax[:, None]
        ay = ay[:, None]
    a = im[iy, ix].astype(np.float64)
    b = im[iy, ix + 1].astype(np.float64)
    c = im[iy + 1, ix].astype(np.float64)
    d = im[iy + 1, ix + 1].astype(np.float64)
    return (1.0 - ay) * ((1.0 - ax) * a + ax * b) + ay * ((1.0 - ax) * c + ax * d)


def _carve(points, masks, cameras, intrinsics):
    keep = np.ones(len(points), dtype=bool)
    h, w = masks.shape[1:]
    for j in range(len(cameras)):
        ids = np.flatnonzero(keep)
        if len(ids) == 0:
            break
        u, v, depth = _project(points[ids], cameras[j], intrinsics[j])
        ix = np.floor(u + 0.5).astype(np.int64)
        iy = np.floor(v + 0.5).astype(np.int64)
        valid = (depth >= 2.0) & (depth <= 6.0)
        valid &= (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
        good = np.zeros(len(ids), dtype=bool)
        q = np.flatnonzero(valid)
        good[q] = masks[j, iy[q], ix[q]]
        keep[ids] = good
    return keep


def _bounds(masks, cameras, intrinsics):
    lo = np.full(3, -np.inf)
    hi = np.full(3, np.inf)
    for j in range(len(cameras)):
        yy, xx = np.nonzero(masks[j])
        if len(xx) == 0:
            continue
        uv = np.array([[xx.min(), yy.min()], [xx.min(), yy.max()],
                       [xx.max(), yy.min()], [xx.max(), yy.max()]], dtype=np.float64)
        k = intrinsics[j]
        rays = np.column_stack(((uv[:, 0] - k[0, 2]) / k[0, 0],
                                -(uv[:, 1] - k[1, 2]) / k[1, 1],
                                -np.ones(4)))
        rays = rays @ cameras[j, :3, :3].T
        t = cameras[j, :3, 3]
        corners = np.concatenate((t + 2.0 * rays, t + 6.0 * rays), axis=0)
        lo = np.maximum(lo, corners.min(axis=0))
        hi = np.minimum(hi, corners.max(axis=0))
    if not np.all(np.isfinite(lo)) or np.any(hi <= lo):
        raise ValueError('Foreground frusta have no finite common bounds.')
    return lo, hi


def _opening(images, cameras, intrinsics, center, bottom, height, radius):
    # Dark connected regions are measured once in a fixed horizontal plane.
    axis = np.linspace(-0.59 * radius, 0.59 * radius, 101)
    xx, yy = np.meshgrid(axis, axis, indexing='ij')
    xy = np.column_stack((xx.ravel() + center[0], yy.ravel() + center[1]))
    disk = (xx * xx + yy * yy).ravel() < (0.58 * radius) ** 2
    p = np.column_stack((xy, np.full(len(xy), bottom + 0.72 * height)))
    elevation = cameras[:, 2, 2]
    ids = np.flatnonzero(elevation >= np.quantile(elevation, 0.85))
    centers = []
    halfwidths = []
    for j in ids:
        rgb = images[j].astype(np.float32) / 255.0
        gray = gaussian_filter(rgb @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32), 1.0)
        u, v, depth = _project(p, cameras[j], intrinsics[j])
        lum = _sample(gray, u, v)
        valid = disk & (depth > 0) & (u >= 0) & (u < images.shape[2] - 1)
        valid &= (v >= 0) & (v < images.shape[1] - 1)
        if np.count_nonzero(valid) < 100:
            continue
        low, high = np.quantile(lum[valid], [0.20, 0.60])
        dark = valid & (lum < low + 0.15 * (high - low))
        components, count = label(dark.reshape(xx.shape))
        if count == 0:
            continue
        sizes = np.bincount(components.ravel())
        sizes[0] = 0
        selected = components.ravel() == int(np.argmax(sizes))
        if np.count_nonzero(selected) < 16:
            continue
        a, b = np.quantile(xy[selected], [0.03, 0.97], axis=0)
        centers.append(0.5 * (a + b))
        halfwidths.append(0.5 * (b - a))
    if centers:
        c = np.median(np.asarray(centers), axis=0)
        widths = np.median(np.asarray(halfwidths), axis=0)
    else:
        c = center.copy()
        widths = np.full(2, 0.24 * radius)
    displacement = c - center
    length = float(np.sqrt(np.sum(displacement * displacement)))
    if length > 0.34 * radius:
        c = center + displacement * (0.34 * radius / length)
    widths = np.clip(widths, 0.18 * radius, 0.33 * radius)
    return c, widths


def _geometry(images, masks, cameras, intrinsics):
    lo, hi = _bounds(masks, cameras, intrinsics)
    axes = [np.linspace(lo[k], hi[k], 65) for k in range(3)]
    coarse = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1, 3)
    occupied = _carve(coarse, masks, cameras, intrinsics)
    if not np.any(occupied):
        raise ValueError('No foreground volume survived silhouette intersection.')
    cloud = coarse[occupied]
    cmin = cloud.min(axis=0)
    cmax = cloud.max(axis=0)
    center = 0.5 * (cmin[:2] + cmax[:2])
    spacing = (hi - lo) / 64.0
    rbound = np.sqrt(np.sum((cloud[:, :2] - center) ** 2, axis=1)).max()
    rbound = 1.08 * rbound + 2.0 * max(spacing[0], spacing[1])
    z = np.linspace(cmin[2] - spacing[2], cmax[2] + spacing[2], 161)
    angles = np.arange(48) * (2.0 * np.pi / 48.0)
    rr = np.linspace(0.0, rbound, 192)
    p = np.empty((len(z), len(angles), len(rr), 3), dtype=np.float32)
    p[..., 0] = center[0] + np.cos(angles)[None, :, None] * rr[None, None, :]
    p[..., 1] = center[1] + np.sin(angles)[None, :, None] * rr[None, None, :]
    p[..., 2] = z[:, None, None]
    occupied = _carve(p.reshape(-1, 3), masks, cameras, intrinsics).reshape(p.shape[:-1])
    directional_radius = np.max(np.where(occupied, rr[None, None, :], 0.0), axis=2)
    midpoint = np.array([center[0], center[1], 0.5 * (cmin[2] + cmax[2])])
    camera_distance = np.sqrt(np.sum((cameras[:, :3, 3] - midpoint) ** 2, axis=1))
    pixel_world = float(np.median(camera_distance / intrinsics[:, 0, 0]))
    raw = np.maximum(0.0, np.median(directional_radius, axis=1) + 0.5 * (rr[1] - rr[0]) - pixel_world)
    smooth = gaussian_filter1d(raw, 0.75, mode='nearest')
    radius = float(raw.max())
    if radius <= 1e-5:
        raise ValueError('Degenerate silhouette radius.')
    peak_indices = np.flatnonzero(raw >= 0.997 * radius)
    top = float(np.median(z[peak_indices]))
    base_indices = np.flatnonzero((z < top) & (smooth >= 0.24 * radius))
    bottom = float(z[base_indices[0]]) if len(base_indices) else float(cmin[2])
    height = top - bottom
    if height <= 1e-5:
        raise ValueError('Degenerate vertical extent.')
    body_z = bottom + height * np.r_[0.0, 0.02, np.linspace(0.05, 0.95, 25), 0.975, 1.0]
    body_r = np.interp(body_z, z, smooth)
    body_r = np.maximum.accumulate(np.clip(body_r, 0.02 * radius, radius))
    body_r[-1] = radius
    wall = 0.045 * radius
    floor = bottom + 0.08 * height
    inner2 = np.maximum(body_r - wall, 0.0) ** 2
    inner2 *= np.clip((body_z - floor) / (0.08 * height), 0.0, 1.0)
    inner2 = np.where(body_z < floor, radius * (body_z - floor), inner2)
    inner2 = np.maximum.accumulate(inner2)
    knots = np.r_[bottom - 0.012 * height, body_z, top + 0.012 * height]
    outer_values = np.r_[-radius * radius, body_r * body_r, -radius * radius]
    inner_values = np.r_[radius * (knots[0] - floor), inner2, inner2[-1]]
    opening_center, opening_widths = _opening(images, cameras, intrinsics, center, bottom, height, radius)
    hole_radius = float(np.sqrt(np.prod(opening_widths)))
    mound_center = center - 0.15 * (opening_center - center)
    return dict(center=center, radius=radius, bottom=bottom, top=top, height=height,
                knots=knots, outer_values=outer_values, inner_values=inner_values,
                body_z=body_z, body_r=body_r, body_inner2=inner2,
                hole_center=opening_center, hole_widths=opening_widths,
                hole_radius=hole_radius, hole_scale=(hole_radius / opening_widths) ** 2,
                mound_center=mound_center, mound_radius=0.76 * radius,
                mound_z=bottom + 0.27 * height, mound_height=0.47 * height)


def _solid(p, g):
    z = p[..., 2]
    r2 = np.sum((p[..., :2] - g['center']) ** 2, axis=-1)
    outer2 = np.interp(z.ravel(), g['knots'], g['outer_values']).reshape(z.shape)
    inner2 = np.interp(z.ravel(), g['knots'], g['inner_values']).reshape(z.shape)
    rm2 = np.sum((p[..., :2] - g['mound_center']) ** 2, axis=-1)
    mound = g['mound_radius'] ** 2 * (1.0 - ((z - g['mound_z']) / g['mound_height']) ** 2) - rm2
    rh2 = np.sum((p[..., :2] - g['hole_center']) ** 2 * g['hole_scale'], axis=-1)
    opening = rh2 - g['hole_radius'] ** 2 * (0.8 + 0.2 * (z - g['bottom']) / g['height'])
    tolerance = 0.001 * g['radius'] ** 2
    return (outer2 - r2 > tolerance) & ((r2 - inner2 > tolerance) | ((mound > tolerance) & (opening > tolerance)))


def _visible(p, camera_position, g):
    # Fixed segment occupancy checks, solely for geometric visibility.
    delta = camera_position - p
    length = np.sqrt(np.sum(delta * delta, axis=1))
    direction = delta / np.maximum(length[:, None], 1e-12)
    distances = np.linspace(0.035, 2.65, 100) * g['radius']
    distances = np.minimum(distances[None, :], 0.95 * length[:, None])
    q = p[:, None, :] + direction[:, None, :] * distances[..., None]
    return ~np.any(_solid(q, g), axis=1)


def _observed_colors(p, normals, interior, images, masks, cameras, intrinsics, g, fallback):
    sums = np.zeros((len(p), 3), dtype=np.float64)
    weights = np.zeros(len(p), dtype=np.float64)
    backup_sums = np.zeros_like(sums)
    backup_weights = np.zeros_like(weights)
    h, w = images.shape[1:3]
    for j in range(len(cameras)):
        elevation = cameras[j, 2, 2]
        if interior and elevation < 0.70:
            continue
        if not interior and elevation > 0.63:
            continue
        delta = cameras[j, :3, 3] - p
        unit = delta / np.maximum(np.sqrt(np.sum(delta * delta, axis=1))[:, None], 1e-12)
        if interior:
            weight = np.maximum(unit[:, 2], 0.0) ** 4
        else:
            weight = np.maximum(np.sum(normals * unit, axis=1), 0.0) ** 4
        u, v, depth = _project(p, cameras[j], intrinsics[j])
        rgb = _sample(images[j], u, v) / 255.0
        valid = (depth >= 2.0) & (depth <= 6.0)
        valid &= (u >= 0) & (u < w - 1) & (v >= 0) & (v < h - 1)
        ix = np.clip(np.floor(u + 0.5).astype(np.int64), 0, w - 1)
        iy = np.clip(np.floor(v + 0.5).astype(np.int64), 0, h - 1)
        valid &= masks[j, iy, ix] & (np.min(rgb, axis=1) < 0.94)
        weight *= valid
        backup_sums += weight[:, None] * rgb
        backup_weights += weight
        if interior:
            weight = weight * _visible(p, cameras[j, :3, 3], g)
        sums += weight[:, None] * rgb
        weights += weight
    backup = np.tile(fallback, (len(p), 1))
    ok = backup_weights > 1e-10
    backup[ok] = backup_sums[ok] / backup_weights[ok, None]
    result = backup.copy()
    ok = weights > 1e-10
    result[ok] = sums[ok] / weights[ok, None]
    return np.clip(result, 0.015, 0.985)


def _colors(images, masks, cameras, intrinsics, g):
    n = 10
    radius = g['radius']
    lower = g['center'] - 1.04 * radius
    step = 2.08 * radius / (n - 1)
    xx, yy = np.meshgrid(lower[0] + step * np.arange(n), lower[1] + step * np.arange(n), indexing='ij')
    xy = np.column_stack((xx.ravel(), yy.ravel()))
    displacement = xy - g['center']
    r = np.sqrt(np.sum(displacement * displacement, axis=1))
    direction = displacement / np.maximum(r[:, None], 1e-12)
    samples = []
    low_samples = []
    for j in range(len(images)):
        sampled = images[j, ::6, ::6]
        foreground = masks[j, ::6, ::6]
        a = sampled[foreground].astype(np.float64) / 255.0
        if len(a):
            samples.append(a)
            if cameras[j, 2, 2] < 0.63:
                low_samples.append(a)
    all_colors = np.concatenate(samples, axis=0)
    outside_fallback = np.median(np.concatenate(low_samples, axis=0) if low_samples else all_colors, axis=0)
    inside_fallback = np.quantile(all_colors, 0.82, axis=0)
    rs = np.clip(r, g['body_r'][0] + 0.012 * radius, 0.988 * radius)
    outside_z = np.interp(rs * rs, g['body_r'] ** 2, g['body_z'])
    outside_xy = g['center'] + direction * (rs - 0.003 * radius)[:, None]
    outside_p = np.column_stack((outside_xy, outside_z))
    intervals = np.searchsorted(g['body_z'], outside_z, side='right') - 1
    intervals = np.clip(intervals, 0, len(g['body_z']) - 2)
    slopes2 = np.diff(g['body_r'] ** 2) / np.diff(g['body_z'])
    slope = slopes2[intervals] / np.maximum(2.0 * rs, 1e-12)
    normals = np.column_stack((direction, -slope))
    normals /= np.maximum(np.sqrt(np.sum(normals * normals, axis=1))[:, None], 1e-12)
    outside = _observed_colors(outside_p, normals, False, images, masks, cameras, intrinsics, g, outside_fallback)
    ri = np.minimum(r, 0.985 * radius)
    inside_xy = g['center'] + direction * ri[:, None]
    floor_z = np.interp(ri * ri, g['body_inner2'], g['body_z'])
    rm2 = np.sum((inside_xy - g['mound_center']) ** 2, axis=1)
    upper = g['mound_z'] + g['mound_height'] * np.sqrt(np.maximum(0.0, 1.0 - rm2 / g['mound_radius'] ** 2))
    rh2 = np.sum((inside_xy - g['hole_center']) ** 2 * g['hole_scale'], axis=1)
    bore_height = g['bottom'] + g['height'] * (rh2 / g['hole_radius'] ** 2 - 0.8) / 0.2
    upper = np.minimum(upper, bore_height)
    upper = np.where(rm2 < g['mound_radius'] ** 2, upper, floor_z)
    inside_z = np.maximum(floor_z, upper) + 0.001 * radius
    inside_p = np.column_stack((inside_xy, inside_z))
    inside = _observed_colors(inside_p, None, True, images, masks, cameras, intrinsics, g, inside_fallback)
    return lower, step, np.log(outside / (1.0 - outside)), np.log(inside / (1.0 - inside))


def _quadratic(axes, centers, scales):
    # An explicit cosine identity approximation to a squared distance.
    # Frequencies 4 and 8 cancel the fourth-order error; no coefficients are fitted.
    row = np.zeros(63, dtype=np.float64)
    bias = 0.0
    omega = 0.4
    terms = [(2, 4.0, -8.0 / (3.0 * omega * omega)),
             (3, 8.0, 1.0 / (6.0 * omega * omega))]
    for axis, center, scale in zip(axes, centers, scales):
        for level, frequency, coefficient in terms:
            coefficient *= scale
            phase = frequency * center / 10.0
            row[3 + 6 * level + axis] += coefficient * np.sin(phase)
            row[3 + 6 * level + 3 + axis] += coefficient * np.cos(phase)
            bias -= coefficient
    return row, bias


def _allocate():
    result = {}
    for j in range(4):
        result['pts_linears.%d.weight' % j] = np.zeros((128, 63 if j == 0 else 128), dtype=np.float32)
        result['pts_linears.%d.bias' % j] = np.zeros(128, dtype=np.float32)
    for name, shape in [('alpha_linear', (1, 128)), ('feature_linear', (128, 128)),
                        ('views_linears.0', (64, 155)), ('rgb_linear', (3, 64))]:
        result[name + '.weight'] = np.zeros(shape, dtype=np.float32)
        result[name + '.bias'] = np.zeros(shape[0], dtype=np.float32)
    return result


def _compile(g, lower, step, outside_logits, inside_logits):
    result = _allocate()
    w0 = result['pts_linears.0.weight']
    b0 = result['pts_linears.0.bias']
    cursor = 0
    def first(row, bias):
        nonlocal cursor
        index = cursor
        cursor += 1
        w0[index] = row
        b0[index] = bias
        return index
    def coordinate(axis, scale, bias):
        row = np.zeros(63)
        row[axis] = 10.0 * scale
        return first(row, bias)
    n = 10
    hx = [coordinate(0, 1.0 / step, -lower[0] / step - i) for i in range(n)]
    hy = [coordinate(1, 1.0 / step, -lower[1] / step - j) for j in range(n)]
    hd = {}
    for k in range(-(n - 1), n):
        row = np.zeros(63)
        row[0] = 10.0 / step
        row[1] = -10.0 / step
        hd[k] = first(row, (-lower[0] + lower[1]) / step - k)
    xnegative = coordinate(0, -1.0 / step, lower[0] / step)
    radial = first(*_quadratic([0, 1], g['center'], [1.0, 1.0]))
    mound_radial = first(*_quadratic([0, 1], g['mound_center'], [1.0, 1.0]))
    hole_radial = first(*_quadratic([0, 1], g['hole_center'], g['hole_scale']))
    mound_vertical = first(*_quadratic([2], [g['mound_z']], [1.0]))
    zp = coordinate(2, 1.0, -g['bottom'])
    zn = coordinate(2, -1.0, g['bottom'])
    zhinges = [coordinate(2, 1.0, -z) for z in g['knots'][1:-1]]
    if cursor > 128:
        raise ValueError('Analytic circuit exceeds the first-layer width.')
    def spline(values):
        slopes = np.diff(values) / np.diff(g['knots'])
        row = np.zeros(128)
        row[zp] = slopes[0]
        row[zn] = -slopes[0]
        for k, index in enumerate(zhinges):
            row[index] += slopes[k + 1] - slopes[k]
        bias = values[0] + slopes[0] * (g['bottom'] - g['knots'][0])
        return row, bias
    outer, outer_bias = spline(g['outer_values'])
    outer[radial] -= 1.0
    inner, inner_bias = spline(g['inner_values'])
    inner = -inner
    inner_bias = -inner_bias
    inner[radial] += 1.0
    mound = np.zeros(128)
    mound[mound_radial] = -1.0
    mound[mound_vertical] = -(g['mound_radius'] / g['mound_height']) ** 2
    mound_bias = g['mound_radius'] ** 2
    hole = np.zeros(128)
    hole[hole_radial] = 1.0
    hole[zp] = -0.2 * g['hole_radius'] ** 2 / g['height']
    hole[zn] = -hole[zp]
    hole_bias = -0.8 * g['hole_radius'] ** 2
    w1 = result['pts_linears.1.weight']
    b1 = result['pts_linears.1.bias']
    # Cardinal hats on a fixed triangulation of the XY lattice.
    # phi_ij = ReLU(1 - (|X-i|+|Y-j|+|X-Y-i+j|)/2).
    for i in range(n):
        for j in range(n):
            k = i * n + j
            w1[k, hx[0]] += 1.0
            w1[k, xnegative] -= 1.0
            w1[k, hx[i]] -= 1.0
            w1[k, hy[j]] -= 1.0
            w1[k, hd[i - j]] -= 1.0
            b1[k] = 1.0 - i
    op, on, sd, mp, mn, md, mex, hn, gate = range(100, 109)
    w1[op], b1[op] = outer, outer_bias
    w1[on], b1[on] = -outer, -outer_bias
    w1[sd], b1[sd] = outer - inner, outer_bias - inner_bias
    w1[mp], b1[mp] = mound, mound_bias
    w1[mn], b1[mn] = -mound, -mound_bias
    w1[md], b1[md] = mound - hole, mound_bias - hole_bias
    shade_width = 0.14 * g['radius'] ** 2
    hole_band = 0.012 * g['radius'] ** 2
    w1[mex], b1[mex] = mound, mound_bias - shade_width
    w1[hn], b1[hn] = -hole, -hole_bias
    w1[gate], b1[gate] = outer, outer_bias - 0.032 * g['radius'] ** 2
    w2 = result['pts_linears.2.weight']
    b2 = result['pts_linears.2.bias']
    for k in range(100):
        w2[k, k] = 1.0
        w2[k, gate] = -1.0 / (0.012 * g['radius'] ** 2)
    offset = 8.0
    for channel in range(3):
        w2[100 + channel, :100] = inside_logits[:, channel]
        b2[100 + channel] = offset
    shell, minimum_positive, minimum_negative, outer_difference, shade = range(103, 108)
    w2[shell, op] = 1.0
    w2[shell, on] = -1.0
    w2[shell, sd] = -1.0
    minimum = np.zeros(128)
    minimum[mp] = 1.0
    minimum[mn] = -1.0
    minimum[md] = -1.0
    w2[minimum_positive] = minimum
    w2[minimum_negative] = -minimum
    w2[outer_difference] = minimum
    w2[outer_difference, op] -= 1.0
    w2[outer_difference, on] += 1.0
    w2[shade, mp] = 1.0 / shade_width
    w2[shade, mex] = -1.0 / shade_width
    w2[shade, hn] = -1.0 / hole_band
    w3 = result['pts_linears.3.weight']
    w3[0, shell] = 1.0
    w3[1, minimum_positive] = 1.0
    w3[1, minimum_negative] = -1.0
    w3[1, outer_difference] = -1.0
    for channel in range(3):
        w3[2 + channel, 100 + channel] = 1.0
        w3[2 + channel, :100] = outside_logits[:, channel] - inside_logits[:, channel]
        w3[2 + channel, shade] = -0.55
    density_gain = 12000.0 / g['radius'] ** 3
    result['alpha_linear.weight'][0, :2] = density_gain
    for channel in range(3):
        result['feature_linear.weight'][channel, 2 + channel] = 1.0
        result['views_linears.0.weight'][channel, channel] = 1.0
        result['rgb_linear.weight'][channel, channel] = 1.0
    result['rgb_linear.bias'][:] = -offset
    if sum(a.size for a in result.values()) != 84548:
        raise ValueError('Incorrect parameter count.')
    if not all(np.all(np.isfinite(a)) for a in result.values()):
        raise ValueError('Non-finite analytic parameter.')
    return result


def build(images, cameras, intrinsics):
    images = np.asarray(images)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    if images.ndim != 4 or images.shape[1:] != (400, 400, 3):
        raise ValueError('Expected images with shape (V,400,400,3).')
    if cameras.shape != (len(images), 4, 4) or intrinsics.shape != (len(images), 3, 3):
        raise ValueError('Camera arrays do not match the images.')
    masks = np.empty(images.shape[:3], dtype=bool)
    for j in range(len(images)):
        foreground = np.min(images[j], axis=2) < 246
        masks[j] = binary_fill_holes(binary_closing(foreground, iterations=1))
    if not np.any(masks):
        return _allocate()
    carving_masks = np.stack([binary_dilation(m, iterations=1) for m in masks])
    geometry = _geometry(images, carving_masks, cameras, intrinsics)
    lower, step, outside_logits, inside_logits = _colors(images, masks, cameras, intrinsics, geometry)
    return _compile(geometry, lower, step, outside_logits, inside_logits)
