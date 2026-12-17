import numpy as np
from scipy import ndimage as ndi


def _empty_weights():
    w = {}
    for i in range(4):
        w['pts_linears.%d.weight' % i] = np.zeros((128, 63 if i == 0 else 128), np.float32)
        w['pts_linears.%d.bias' % i] = np.zeros(128, np.float32)
    for name, shape in [('alpha_linear', (1, 128)), ('feature_linear', (128, 128)), ('views_linears.0', (64, 155)), ('rgb_linear', (3, 64))]:
        w[name + '.weight'] = np.zeros(shape, np.float32)
        w[name + '.bias'] = np.zeros(shape[0], np.float32)
    return w


def _sample(a, u, v):
    u = np.clip(u, 0, a.shape[1] - 1.000001)
    v = np.clip(v, 0, a.shape[0] - 1.000001)
    x = np.floor(u).astype(np.int64)
    y = np.floor(v).astype(np.int64)
    du, dv = u - x, v - y
    if a.ndim == 3:
        du, dv = du[:, None], dv[:, None]
    return ((1 - du) * (1 - dv) * a[y, x] + du * (1 - dv) * a[y, x + 1]
            + (1 - du) * dv * a[y + 1, x] + du * dv * a[y + 1, x + 1])


def _project(p, camera, intrinsic):
    # Row-vector equivalent of R.T @ (p - t); no matrix inversion.
    a = (p - camera[:3, 3]) @ camera[:3, :3]
    depth = -a[:, 2]
    den = np.maximum(depth, 1.e-9)
    u = intrinsic[0, 0] * a[:, 0] / den + intrinsic[0, 2]
    v = -intrinsic[1, 1] * a[:, 1] / den + intrinsic[1, 2]
    return u, v, depth


def _hinges(t, values):
    # Exact coefficients of the linear interpolant, constant outside its knots.
    values = np.asarray(values, np.float64)
    shape = (-1,) + (1,) * (values.ndim - 1)
    slopes = np.diff(values, axis=0) / np.diff(t).reshape(shape)
    coefficients = np.zeros_like(values)
    coefficients[0] = slopes[0]
    coefficients[1:-1] = slopes[1:] - slopes[:-1]
    coefficients[-1] = -slopes[-1]
    return coefficients


def _height(radius, angle, rim, ceiling, reference_radius):
    delta = 2 * np.pi / len(rim)
    s = np.mod(angle, 2 * np.pi) / delta
    j = np.floor(s).astype(np.int64) % len(rim)
    f = s - np.floor(s)
    a = np.sin((1 - f) * delta) / np.sin(delta)
    b = np.sin(f * delta) / np.sin(delta)
    return ceiling + radius / reference_radius * ((rim[j] - ceiling) * a + (rim[(j + 1) % len(rim)] - ceiling) * b)


def _visible(points, directions, distances, knots, outer, inner, center, rim, ceiling, reference_radius, pixel):
    # Fixed segment occupancy tests for source-pixel visibility only.
    # No radiance-field rendering or comparison with predicted images occurs.
    result = np.ones(len(points), dtype=bool)
    radius_bound = float(np.max(outer)) + 0.04
    lower = np.array([center[0] - radius_bound, center[1] - radius_bound, knots[0]])
    upper = np.array([center[0] + radius_bound, center[1] + radius_bound, ceiling + pixel])
    fractions = (np.arange(112, dtype=np.float64) + 0.5) / 112
    start = max(0.04, 4 * pixel)
    inset = 0.16 * pixel
    for first in range(0, len(points), 256):
        last = min(first + 256, len(points))
        p, d = points[first:last], directions[first:last]
        exits = np.where(d > 1.e-10, (upper - p) / np.maximum(d, 1.e-10),
                         np.where(d < -1.e-10, (lower - p) / np.minimum(d, -1.e-10), np.inf))
        end = np.minimum(np.min(exits, axis=1), distances[first:last])
        s = start + np.maximum(end - start, 0)[:, None] * fractions[None, :]
        q = p[:, None, :] + s[:, :, None] * d[:, None, :]
        x, y, z = q[:, :, 0] - center[0], q[:, :, 1] - center[1], q[:, :, 2]
        r = np.sqrt(x * x + y * y)
        ro = np.interp(z.ravel(), knots, outer).reshape(z.shape)
        ri = np.interp(z.ravel(), knots, inner).reshape(z.shape)
        h = _height(r, np.arctan2(y, x), rim, ceiling, reference_radius)
        occupied = (r < ro - inset) & (r > ri + inset) & (z < h - inset)
        occupied &= (s < end[:, None])
        result[first:last] = ~np.any(occupied, axis=1)
    return result


def _surface_colors(images, cameras, intrinsics, fields, view_ids, knots, outer, inner, center, rim, ceiling, reference_radius, pixel, inside, fallback):
    count = len(knots)
    angles = np.arange(32) * (2 * np.pi / 32)
    profile = inner if inside else outer
    radii = profile + (0.18 * pixel if inside else -0.18 * pixel)
    radii = np.maximum(radii, 0.001)
    rr = np.repeat(radii, 32)
    theta = np.tile(angles, count)
    zz = np.repeat(knots, 32)
    points = np.column_stack((center[0] + rr * np.cos(theta), center[1] + rr * np.sin(theta), zz))
    slope = np.repeat(np.gradient(profile, knots), 32)
    normals = np.column_stack((np.cos(theta), np.sin(theta), -slope))
    if inside:
        normals = -normals
    normals /= np.sqrt(np.sum(normals * normals, axis=1))[:, None]
    eligible = np.repeat(profile > 0.6 * pixel, 32)
    eligible &= zz < _height(rr, theta, rim, ceiling, reference_radius) - 0.6 * pixel
    numerator = np.zeros((len(points), 3), np.float64)
    denominator = np.zeros(len(points), np.float64)
    for v in view_ids:
        toward = cameras[v, :3, 3] - points
        distance = np.sqrt(np.sum(toward * toward, axis=1))
        directions = toward / distance[:, None]
        facing = np.sum(normals * directions, axis=1)
        u, py, depth = _project(points, cameras[v], intrinsics[v])
        valid = eligible & (facing > 0.18) & (depth > 2) & (depth < 6)
        valid &= (u >= 0) & (u < images.shape[2] - 1) & (py >= 0) & (py < images.shape[1] - 1)
        ids = np.flatnonzero(valid)
        if not len(ids):
            continue
        ids = ids[_sample(fields[v], u[ids], py[ids]) > 0.65]
        if not len(ids):
            continue
        visibility = _visible(points[ids], directions[ids], distance[ids], knots, outer, inner,
                              center, rim, ceiling, reference_radius, pixel)
        ids = ids[visibility]
        if not len(ids):
            continue
        color = _sample(images[v], u[ids], py[ids]) / 255.0
        weight = facing[ids] ** 3 / (distance[ids] ** 2)
        numerator[ids] += weight[:, None] * color
        denominator[ids] += weight
    numerator = numerator.reshape(count, 32, 3)
    denominator = denominator.reshape(count, 32)
    color = numerator / np.maximum(denominator[:, :, None], 1.e-20)
    result = np.empty_like(color)
    for j in range(32):
        good = denominator[:, j] > 0
        if np.any(good):
            for c in range(3):
                result[:, j, c] = np.interp(knots, knots[good], color[good, j, c])
        else:
            result[:, j] = fallback[:, j]
    return ndi.gaussian_filter(result, sigma=(0.65, 0.65, 0), mode=('nearest', 'wrap', 'nearest'))


def build(images, cameras, intrinsics):
    images = np.asarray(images)
    cameras = np.asarray(cameras, np.float64)
    intrinsics = np.asarray(intrinsics, np.float64)
    if images.ndim != 4 or images.shape[-1] != 3:
        raise ValueError('Expected V,H,W,3 RGB images')
    weights = _empty_weights()
    fields, masks, view_ids, color_samples = {}, {}, [], []
    lower = np.full(3, -np.inf)
    upper = np.full(3, np.inf)
    for v in range(len(images)):
        mask = np.min(images[v], axis=2) < 248
        mask = ndi.binary_closing(mask, structure=np.ones((3, 3), bool))
        labels, components = ndi.label(mask)
        if components == 0:
            continue
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        mask = ndi.binary_fill_holes(labels == np.argmax(sizes))
        masks[v] = mask
        fields[v] = (ndi.distance_transform_edt(mask) - ndi.distance_transform_edt(~mask)).astype(np.float32)
        view_ids.append(v)
        color_samples.append(images[v][mask][::11].astype(np.float64) / 255.0)
        yy, xx = np.nonzero(mask)
        k = intrinsics[v]
        rays = np.array([[(u - k[0, 2]) / k[0, 0], -(y - k[1, 2]) / k[1, 1], -1]
                         for u in (float(xx.min()) - 2, float(xx.max()) + 2)
                         for y in (float(yy.min()) - 2, float(yy.max()) + 2)])
        directions = rays @ cameras[v, :3, :3].T
        corners = np.concatenate([cameras[v, :3, 3] + s * directions for s in (2.0, 6.0)], axis=0)
        lower = np.maximum(lower, corners.min(axis=0))
        upper = np.minimum(upper, corners.max(axis=0))
    if not view_ids:
        return weights
    if np.any(upper <= lower):
        raise ValueError('Foreground frusta have inconsistent bounds')
    lower -= 0.005
    upper += 0.005
    default_color = np.median(np.concatenate(color_samples, axis=0), axis=0)
    pixel = float(np.median([np.sqrt(np.sum(cameras[v, :3, 3] ** 2)) / intrinsics[v, 0, 0] for v in view_ids]))

    # Finite visual-hull construction in the supplied world coordinates.
    nx, ny, nz = 161, 161, 321
    xs = np.linspace(lower[0], upper[0], nx)
    ys = np.linspace(lower[1], upper[1], ny)
    zs = np.linspace(lower[2], upper[2], nz)
    dx, dy, dz = xs[1] - xs[0], ys[1] - ys[0], zs[1] - zs[0]
    plane = nx * ny
    active = np.arange(plane * nz, dtype=np.int32)
    order = sorted(view_ids, key=lambda v: abs(float(cameras[v, 2, 2])))
    for v in order:
        retained = []
        for first in range(0, len(active), 196608):
            ids = active[first:first + 196608]
            iz = ids // plane
            iy = (ids // nx) % ny
            ix = ids % nx
            points = np.column_stack((xs[ix], ys[iy], zs[iz]))
            u, py, depth = _project(points, cameras[v], intrinsics[v])
            good = (depth >= 2) & (depth <= 6) & (u >= 0) & (u < images.shape[2] - 1)
            good &= (py >= 0) & (py < images.shape[1] - 1)
            good &= _sample(fields[v], u, py) >= -0.55
            retained.append(ids[good])
        active = np.concatenate(retained) if retained else np.empty(0, np.int32)
        if not len(active):
            raise ValueError('Empty silhouette intersection')
    iz, iy, ix = active // plane, (active // nx) % ny, active % nx
    px, py, pz = xs[ix], ys[iy], zs[iz]
    xmin, ymin = np.full(nz, np.inf), np.full(nz, np.inf)
    xmax, ymax = np.full(nz, -np.inf), np.full(nz, -np.inf)
    np.minimum.at(xmin, iz, px)
    np.minimum.at(ymin, iz, py)
    np.maximum.at(xmax, iz, px)
    np.maximum.at(ymax, iz, py)
    counts = np.bincount(iz, minlength=nz)
    levels = np.flatnonzero(counts)
    bottom = zs[levels[0]] - 0.5 * dz
    ceiling = zs[levels[-1]] + 0.5 * dz
    height = ceiling - bottom
    width = 0.25 * (xmax - xmin + ymax - ymin)
    middle = (counts > 0) & (zs > bottom + 0.12 * height) & (zs < ceiling - 0.25 * height)
    if not np.any(middle):
        middle = counts > 0
    slender = middle & (width <= np.quantile(width[middle], 0.30))
    center = np.array([np.median((xmin[slender] + xmax[slender]) * 0.5),
                       np.median((ymin[slender] + ymax[slender]) * 0.5)])
    radius = np.sqrt((px - center[0]) ** 2 + (py - center[1]) ** 2)
    angle = np.mod(np.arctan2(py - center[1], px - center[0]), 2 * np.pi)
    angular_bin = np.floor(angle * (64 / (2 * np.pi)) + 0.5).astype(np.int64) % 64
    radial = np.zeros((nz, 64), np.float64)
    np.maximum.at(radial, (iz, angular_bin), radius)
    raw = np.zeros(nz, np.float64)
    cell_margin = 0.45 * np.sqrt(dx * dx + dy * dy)
    for j in levels:
        values = radial[j, radial[j] > 0]
        raw[j] = (np.quantile(values, 0.80) if len(values) else 0) + cell_margin
    raw = np.interp(zs, zs[levels], raw[levels])
    raw = ndi.median_filter(raw, size=3, mode='nearest')
    maximum_radius = float(np.max(raw[levels]))
    wall = max(3.3 * pixel, 0.055 * maximum_radius)
    narrow = (zs > bottom + 0.14 * height) & (zs < ceiling - 0.25 * height)
    narrow &= (raw < 0.24 * maximum_radius) & (counts > 0)
    floor = float(zs[np.flatnonzero(narrow)[-1]] + wall) if np.any(narrow) else bottom + 0.48 * height

    # Angular rim bounds are direct maxima on the outer part of the carved volume.
    rim64 = np.full(64, -np.inf)
    edge = (pz > floor + 0.40 * (ceiling - floor)) & (radius >= 0.93 * raw[iz])
    np.maximum.at(rim64, angular_bin[edge], pz[edge] + 0.5 * dz)
    good = np.flatnonzero(np.isfinite(rim64))
    if len(good):
        rim64 = np.interp(np.arange(64), np.concatenate((good - 64, good, good + 64)), np.tile(rim64[good], 3))
    else:
        rim64[:] = ceiling
    rim64 = ndi.median_filter(rim64, size=3, mode='wrap')
    jj = 4 * np.arange(16)
    rim = 0.25 * rim64[(jj - 1) % 64] + 0.5 * rim64[jj] + 0.25 * rim64[(jj + 1) % 64]
    rim = np.minimum(rim, ceiling)
    high = (zs[levels] > ceiling - 0.22 * height)
    reference_radius = float(np.median(raw[levels][high])) if np.any(high) else maximum_radius
    reference_radius = max(reference_radius, 4 * pixel)

    # Offset cavity and fixed arc-length sampling; these are geometric formulas.
    zraw = np.concatenate(([bottom - dz], zs[levels], [ceiling + dz]))
    rraw = np.concatenate(([-wall], raw[levels], [raw[levels[-1]]]))
    iraw = np.maximum(-wall, np.minimum(np.interp(zraw - wall, zraw, rraw) - wall, 3 * (zraw - floor)))
    arc = np.concatenate(([0.0], np.cumsum(np.sqrt(np.diff(zraw) ** 2 + np.diff(rraw) ** 2 + np.diff(iraw) ** 2))))
    knots = np.interp(np.linspace(0, arc[-1], 84), arc, zraw)
    extras = np.array([zs[levels[0]], zs[levels[-1]], floor, floor + wall])
    extras = extras[(extras > zraw[0]) & (extras < zraw[-1])]
    knots = np.unique(np.concatenate((knots, extras)))
    outer = np.interp(knots, zraw, rraw)
    inner = np.interp(knots, zraw, iraw)
    nk = len(knots)
    if nk > 88:
        raise ValueError('Interpolation channel budget exceeded')

    fallback = np.broadcast_to(default_color, (nk, 32, 3)).copy()
    outside_color = _surface_colors(images, cameras, intrinsics, fields, view_ids, knots, outer, inner,
                                    center, rim, ceiling, reference_radius, pixel, False, fallback)
    inside_color = _surface_colors(images, cameras, intrinsics, fields, view_ids, knots, outer, inner,
                                   center, rim, ceiling, reference_radius, pixel, True, outside_color)
    inside_color[knots <= floor] = outside_color[knots <= floor]
    def logits(color):
        color = np.clip(color, 0.025, 0.96)
        return np.log(color / (1 - color))
    out_log, in_log = logits(outside_color), logits(inside_color)
    out_base, in_base = out_log.mean(axis=1), in_log.mean(axis=1)
    body = (knots > floor + 0.15 * (ceiling - floor)) & (knots < ceiling - 0.10 * (ceiling - floor))
    body &= outer > 0.4 * maximum_radius
    if not np.any(body):
        body = outer > 0.4 * maximum_radius
    out_angular = out_log[body].mean(axis=0)
    in_angular = in_log[body].mean(axis=0)
    out_angular -= out_angular.mean(axis=0)
    in_angular -= in_angular.mean(axis=0)
    a = 2 * np.arange(16)
    out_delta = 0.25 * out_angular[(a - 1) % 32] + 0.5 * out_angular[a] + 0.25 * out_angular[(a + 1) % 32]
    in_delta = 0.25 * in_angular[(a - 1) % 32] + 0.5 * in_angular[a] + 0.25 * in_angular[(a + 1) % 32]
    out_delta *= reference_radius / max(float(np.median(outer[body])), pixel)
    in_delta *= reference_radius / max(float(np.median(np.maximum(inner[body], pixel))), pixel)

    # Compile into exactly the requested architecture. Only raw XYZ encoding
    # channels are required; unused sinusoidal and directional weights are zero.
    w0 = weights['pts_linears.0.weight']
    b0 = weights['pts_linears.0.bias']
    w1 = weights['pts_linears.1.weight']
    b1 = weights['pts_linears.1.bias']
    w2 = weights['pts_linears.2.weight']
    b2 = weights['pts_linears.2.bias']
    w3 = weights['pts_linears.3.weight']
    b3 = weights['pts_linears.3.bias']
    angles = np.arange(32) * (2 * np.pi / 32)
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    w0[:32, :2] = 10 * directions
    b0[:32] = -(directions @ center)
    hs = slice(32, 32 + nk)
    w0[hs, 2] = 10
    b0[hs] = -knots
    zp, zn = 32 + nk, 33 + nk
    w0[zp, 2], w0[zn, 2] = 10, -10
    radial_coefficient = np.pi / 32
    w1[0, :32] = -radial_coefficient
    w1[0, hs] = _hinges(knots, outer)
    b1[0] = outer[0]
    w1[1, :32] = radial_coefficient
    w1[1, hs] = -_hinges(knots, inner)
    b1[1] = -inner[0]
    w1[2, zp], w1[3, zn] = 1, 1
    cotangent = 1 / np.tan(2 * np.pi / 16)
    for j in range(16):
        row, n = 4 + j, 2 * j
        w1[row, n] += 1 / reference_radius
        w1[row, (n + 16) % 32] -= 1 / reference_radius
        w1[row, (n + 8) % 32] -= cotangent / reference_radius
        w1[row, (n + 24) % 32] -= cotangent / reference_radius
    shift = 8.0
    w1[20:23, hs] = _hinges(knots, out_base).T
    b1[20:23] = shift + out_base[0]
    w1[23:26, hs] = _hinges(knots, in_base).T
    b1[23:26] = shift + in_base[0]

    w2[0, 0] = 1
    w2[1, 0], w2[1, 1] = 1, -1
    w2[2, 2], w2[2, 3] = -1, 1
    w2[2, 4:20] = rim - ceiling
    b2[2] = ceiling
    w2[3, 0] = 1 / (0.35 * wall)
    w2[4, 0] = 1 / (0.35 * wall)
    b2[3], b2[4] = -0.30 / 0.35, -0.65 / 0.35
    w2[5:8, 20:23] = np.eye(3)
    w2[5:8, 4:20] = out_delta.T
    w2[8:11, 23:26] = np.eye(3)
    w2[8:11, 4:20] = in_delta.T

    w3[0, 0], w3[1, 1] = 1, 1
    w3[2, 0], w3[2, 1], w3[2, 2] = 1, -1, -1
    w3[3, 3], w3[3, 4] = 1, -1
    w3[4:7, 5:8] = np.eye(3)
    w3[7:10, 8:11] = np.eye(3)
    gain = 32 / (wall * wall)
    weights['alpha_linear.weight'][0, :3] = gain * np.array([1, -1, -1])

    feature = weights['feature_linear.weight']
    feature_bias = weights['feature_linear.bias']
    feature[:3, 4:7] = np.eye(3)
    feature_bias[:3] = -shift
    feature[3:6, 7:10] = np.eye(3)
    feature[3:6, 4:7] = -np.eye(3)
    feature[6, 3] = 1
    view = weights['views_linears.0.weight']
    view_bias = weights['views_linears.0.bias']
    rgb = weights['rgb_linear.weight']
    # A bounded piecewise-linear switch transfers interior color to the inner
    # side of the wall without introducing a dark intermediate color.
    gate_bound = 8.0
    for c in range(3):
        view[c, c] = 1
        view_bias[c] = shift
        view[3 + c, 3 + c] = 1
        view[6 + c, 3 + c] = -1
        view[3 + c, 6] = gate_bound
        view[6 + c, 6] = gate_bound
        view_bias[3 + c] = -gate_bound
        view_bias[6 + c] = -gate_bound
        rgb[c, c], rgb[c, 3 + c], rgb[c, 6 + c] = 1, 1, -1
    weights['rgb_linear.bias'][:] = -shift
    for value in weights.values():
        if not np.all(np.isfinite(value)):
            raise ValueError('Nonfinite analytic construction')
    return weights
