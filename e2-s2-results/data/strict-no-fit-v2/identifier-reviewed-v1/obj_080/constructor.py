import numpy as np
import scipy.ndimage as ndi


def _project(p, camera, intrinsic):
    c = (p - camera[:3, 3]) @ camera[:3, :3]
    depth = -c[:, 2]
    denominator = np.where(np.abs(depth) > 1e-12, depth, 1e-12)
    u = intrinsic[0, 0] * c[:, 0] / denominator + intrinsic[0, 2]
    v = intrinsic[1, 2] - intrinsic[1, 1] * c[:, 1] / denominator
    return u, v, depth


def _sample(a, u, v, outside=0.0):
    return ndi.map_coordinates(a, np.vstack((v, u)), order=1,
                               mode='constant', cval=outside, prefilter=False)


def _logit(c):
    c = np.clip(c, 0.015, 0.985)
    return np.log(c / (1.0 - c))


def _fill(values, knots, default):
    values = np.asarray(values, dtype=np.float64)
    ok = np.isfinite(values)
    if not np.any(ok):
        return np.full(len(knots), default, dtype=np.float64)
    return np.interp(knots, np.asarray(knots)[ok], values[ok])


def _quantile(values, mask, q):
    a = values[mask]
    return float(np.quantile(a, q)) if a.size else np.nan


def _tangents(values, knots):
    s = np.diff(values) / np.diff(knots)
    return np.concatenate((s[:1], 0.5 * (s[:-1] + s[1:]), s[-1:]))


def _foreground(images):
    masks, distances, samples = [], [], []
    for image in images:
        mask = np.min(image, axis=2) < 250
        labels, count = ndi.label(mask)
        if count == 0:
            raise ValueError('An input image has no detectable foreground.')
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        mask = ndi.binary_fill_holes(labels == int(np.argmax(sizes)))
        distance = (ndi.distance_transform_edt(mask) -
                    ndi.distance_transform_edt(~mask)).astype(np.float32)
        masks.append(mask)
        distances.append(distance)
        samples.append(image[mask][::37].astype(np.float64) / 255.0)
    fallback = np.median(np.concatenate(samples, axis=0), axis=0)
    return masks, distances, fallback


def _frustum_bounds(masks, cameras, intrinsics):
    lower = np.full(3, -np.inf)
    upper = np.full(3, np.inf)
    for mask, camera, intrinsic in zip(masks, cameras, intrinsics):
        yy, xx = np.nonzero(mask)
        us = (float(xx.min()) - 1.0, float(xx.max()) + 1.0)
        vs = (float(yy.min()) - 1.0, float(yy.max()) + 1.0)
        rays = np.array([[(u - intrinsic[0, 2]) / intrinsic[0, 0],
                          -(v - intrinsic[1, 2]) / intrinsic[1, 1], -1.0]
                         for u in us for v in vs])
        directions = rays @ camera[:3, :3].T
        corners = (camera[:3, 3][None, None, :] +
                   directions[:, None, :] * np.array([2.0, 6.0])[None, :, None])
        lower = np.maximum(lower, corners.min(axis=(0, 1)))
        upper = np.minimum(upper, corners.max(axis=(0, 1)))
    if np.any(upper <= lower):
        raise ValueError('The calibrated silhouette bounds do not intersect.')
    return lower, upper


def _carve(axes, distances, cameras, intrinsics):
    shape = tuple(len(a) for a in axes)
    points = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1, 3)
    active = np.arange(len(points), dtype=np.int64)
    for distance, camera, intrinsic in zip(distances, cameras, intrinsics):
        retained = []
        for start in range(0, len(active), 131072):
            ids = active[start:start + 131072]
            u, v, depth = _project(points[ids], camera, intrinsic)
            inside = ((depth >= 2.0) & (depth <= 6.0) &
                      (_sample(distance, u, v, -100.0) >= 0.15))
            retained.append(ids[inside])
        active = np.concatenate(retained) if retained else np.empty(0, dtype=np.int64)
        if active.size == 0:
            raise ValueError('The sampled silhouette intersection is empty.')
    occupied = np.zeros(len(points), dtype=bool)
    occupied[active] = True
    return occupied.reshape(shape)


def _hull(masks, distances, cameras, intrinsics):
    lower, upper = _frustum_bounds(masks, cameras, intrinsics)
    coarse_axes = [np.linspace(lower[i], upper[i], 65) for i in range(3)]
    coarse = _carve(coarse_axes, distances, cameras, intrinsics)
    indices = np.nonzero(coarse)
    spacing = (upper - lower) / 64.0
    lower = np.array([coarse_axes[i][indices[i].min()] for i in range(3)]) - 2.0 * spacing
    upper = np.array([coarse_axes[i][indices[i].max()] for i in range(3)]) + 2.0 * spacing
    step = float(np.max(upper - lower)) / 240.0
    axes = [np.linspace(lower[i], upper[i], int(np.ceil((upper[i] - lower[i]) / step)) + 1)
            for i in range(3)]
    occupied = _carve(axes, distances, cameras, intrinsics)
    return axes, occupied


def _geometry(axes, occupied):
    x, y, z = axes
    nx, ny, nz = occupied.shape
    step = np.array([a[1] - a[0] for a in axes])
    ids = np.nonzero(occupied)
    low = np.array([axes[i][ids[i].min()] - step[i] / 2.0 for i in range(3)])
    high = np.array([axes[i][ids[i].max()] + step[i] / 2.0 for i in range(3)])
    kx = np.linspace(low[0], high[0], 13)
    ky = np.linspace(low[1], high[1], 9)
    kz = np.linspace(low[2], high[2], 20)
    core_x = (x > low[0] + 0.25 * (high[0] - low[0])) & (x < high[0] - 0.25 * (high[0] - low[0]))
    core_y = (y > low[1] + 0.20 * (high[1] - low[1])) & (y < high[1] - 0.20 * (high[1] - low[1]))

    valid_x = occupied.any(axis=0)
    xmin = x[np.argmax(occupied, axis=0)] - step[0] / 2.0
    xmax = x[nx - 1 - np.argmax(occupied[::-1], axis=0)] + step[0] / 2.0
    xl, xh = [], []
    for knot in kz:
        selection = valid_x & core_y[:, None] & (np.abs(z - knot) <= 0.58 * (kz[1] - kz[0]))[None, :]
        xl.append(_quantile(xmin, selection, 0.12))
        xh.append(_quantile(xmax, selection, 0.88))

    valid_y = occupied.any(axis=1)
    ymin = y[np.argmax(occupied, axis=1)] - step[1] / 2.0
    ymax = y[ny - 1 - np.argmax(occupied[:, ::-1, :], axis=1)] + step[1] / 2.0
    yl, yh = [], []
    for knot in kx:
        selection = valid_y & (np.abs(x - knot) <= 0.58 * (kx[1] - kx[0]))[:, None]
        yl.append(_quantile(ymin, selection, 0.08))
        yh.append(_quantile(ymax, selection, 0.92))

    valid_xy = occupied.any(axis=2)
    bottom = z[np.argmax(occupied, axis=2)] - step[2] / 2.0
    top = z[nz - 1 - np.argmax(occupied[:, :, ::-1], axis=2)] + step[2] / 2.0
    zl, zh = [], []
    for knot in kx:
        selection = valid_xy & core_y[None, :] & (np.abs(x - knot) <= 0.58 * (kx[1] - kx[0]))[:, None]
        zl.append(_quantile(bottom, selection, 0.25))
        zh.append(_quantile(top, selection, 0.60))
    zy = []
    for knot in ky:
        selection = valid_xy & core_x[:, None] & (np.abs(y - knot) <= 0.58 * (ky[1] - ky[0]))[None, :]
        zy.append(_quantile(top, selection, 0.60))
    central = valid_xy & core_x[:, None] & core_y[None, :]
    reference = _quantile(top, central, 0.60)
    if not np.isfinite(reference):
        reference = float(np.median(top[valid_xy]))
    g = {'kx': kx, 'ky': ky, 'kz': kz,
         'xl': _fill(xl, kz, low[0]), 'xh': _fill(xh, kz, high[0]),
         'yl': _fill(yl, kx, low[1]), 'yh': _fill(yh, kx, high[1]),
         'zl': _fill(zl, kx, low[2]), 'zh': _fill(zh, kx, high[2]),
         'zy': _fill(zy, ky, reference), 'reference': reference,
         'step': step, 'low': low, 'high': high}
    return g, valid_xy, top


def _clearances(p, g):
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    return np.column_stack((
        x - np.interp(z, g['kz'], g['xl']),
        np.interp(z, g['kz'], g['xh']) - x,
        y - np.interp(x, g['kx'], g['yl']),
        np.interp(x, g['kx'], g['yh']) - y,
        z - np.interp(x, g['kx'], g['zl']),
        np.interp(x, g['kx'], g['zh']) + np.interp(y, g['ky'], g['zy']) - g['reference'] - z))


def _queries(axes, g, valid_xy, top):
    x, y, z = axes
    h = float(np.max(g['step']))
    distance = ndi.distance_transform_edt(valid_xy, sampling=tuple(g['step'][:2]))
    top_mask = valid_xy & (distance > 2.0 * h)
    ix, iy = np.nonzero(top_mask)
    denominator = ndi.gaussian_filter(valid_xy.astype(np.float64), 1.0)
    height = ndi.gaussian_filter(np.where(valid_xy, top, 0.0), 1.0) / np.maximum(denominator, 1e-12)
    top_points = np.column_stack((x[ix], y[iy], height[ix, iy]))
    pieces = [top_points]
    normals = [np.tile(np.array([0.0, 0.0, 1.0]), (len(top_points), 1))]
    offset = len(top_points)
    groups = [[], [], [], []]

    def append(points, normal):
        nonlocal offset
        points = points[np.min(_clearances(points, g), axis=1) >= -1.5 * h]
        normal = np.asarray(normal, dtype=np.float64)
        normal = normal / max(float(np.sqrt(np.sum(normal * normal))), 1e-12)
        ids = np.arange(offset, offset + len(points), dtype=np.int64)
        pieces.append(points)
        normals.append(np.tile(normal, (len(points), 1)))
        offset += len(points)
        return ids

    for face, name in enumerate(('xl', 'xh')):
        slopes = _tangents(g[name], g['kz'])
        for k, zz in enumerate(g['kz']):
            xx = g[name][k]
            a = np.interp(xx, g['kx'], g['yl'])
            b = np.interp(xx, g['kx'], g['yh'])
            yy = a + np.linspace(0.10, 0.90, 19) * (b - a)
            p = np.column_stack((np.full(len(yy), xx), yy, np.full(len(yy), zz)))
            normal = [-1.0, 0.0, slopes[k]] if face == 0 else [1.0, 0.0, -slopes[k]]
            groups[face].append(append(p, normal))
    for face, name in ((2, 'yl'), (3, 'yh')):
        slopes = _tangents(g[name], g['kx'])
        for k, xx in enumerate(g['kx']):
            yy = g[name][k]
            a = np.interp(xx, g['kx'], g['zl'])
            b = np.interp(xx, g['kx'], g['zh']) + np.interp(yy, g['ky'], g['zy']) - g['reference']
            zz = a + np.linspace(0.10, 0.88, 19) * (b - a)
            p = np.column_stack((np.full(len(zz), xx), np.full(len(zz), yy), zz))
            normal = [slopes[k], -1.0, 0.0] if face == 2 else [-slopes[k], 1.0, 0.0]
            groups[face].append(append(p, normal))
    return np.concatenate(pieces), np.concatenate(normals), groups, (ix, iy), distance


def _pixel_colors(points, normals, top_count, axes, occupied, images, distances, cameras, intrinsics, fallback):
    boundary = occupied & ~ndi.binary_erosion(occupied)
    ids = np.nonzero(boundary)
    surface = np.column_stack([axes[i][ids[i]] for i in range(3)])
    h = max(float(a[1] - a[0]) for a in axes)
    total = np.zeros((len(points), 3), dtype=np.float64)
    mass = np.zeros(len(points), dtype=np.float64)
    is_top = np.arange(len(points)) < top_count
    height, width = images.shape[1:3]
    for image, sdf, camera, intrinsic in zip(images, distances, cameras, intrinsics):
        su, sv, sd = _project(surface, camera, intrinsic)
        ok = (sd > 0.0) & (su >= 0.0) & (su <= width - 1) & (sv >= 0.0) & (sv <= height - 1)
        ui = np.rint(su[ok]).astype(np.int64)
        vi = np.rint(sv[ok]).astype(np.int64)
        depth_buffer = np.full(height * width, np.inf, dtype=np.float64)
        np.minimum.at(depth_buffer, vi * width + ui, sd[ok])
        depth_buffer = ndi.minimum_filter(depth_buffer.reshape(height, width), size=3)
        u, v, depth = _project(points, camera, intrinsic)
        toward = camera[:3, 3] - points
        cosine = np.sum(toward * normals, axis=1) / np.maximum(np.sqrt(np.sum(toward * toward, axis=1)), 1e-12)
        valid = ((depth > 0.0) & (u >= 1.0) & (u < width - 2.0) &
                 (v >= 1.0) & (v < height - 2.0) & (cosine > 0.05))
        valid &= (~is_top) | (cosine > 0.82)
        q = np.flatnonzero(valid)
        if not q.size:
            continue
        nearest = depth_buffer[np.rint(v[q]).astype(np.int64), np.rint(u[q]).astype(np.int64)]
        tolerance = 3.0 * h + 2.0 * depth[q] / min(intrinsic[0, 0], intrinsic[1, 1])
        visible = ((depth[q] <= nearest + tolerance) & (depth[q] >= nearest - 2.0 * tolerance) &
                   (_sample(sdf, u[q], v[q], -100.0) > 1.0))
        q = q[visible]
        if not q.size:
            continue
        weight = np.maximum(cosine[q], 0.0) ** np.where(is_top[q], 32.0, 8.0)
        for channel in range(3):
            pixels = image[:, :, channel].astype(np.float32) / 255.0
            total[q, channel] += weight * _sample(pixels, u[q], v[q])
        mass[q] += weight
    good = mass > 1e-12
    colors = np.tile(fallback, (len(points), 1))
    colors[good] = total[good] / mass[good, None]
    return colors, good


def _color_tables(colors, good, groups, g, top_count, fallback):
    tables = []
    for face, entries in enumerate(groups):
        knots = g['kz'] if face < 2 else g['kx']
        table = np.full((len(entries), 3), np.nan)
        for k, ids in enumerate(entries):
            ids = ids[good[ids]]
            if ids.size:
                table[k] = np.median(colors[ids], axis=0)
        for channel in range(3):
            table[:, channel] = _fill(table[:, channel], knots, fallback[channel])
        tables.append(table)
    top_good = good[:top_count]
    top_color = np.median(colors[:top_count][top_good], axis=0) if np.any(top_good) else fallback.copy()
    bottom_color = np.mean(np.stack((tables[0][0], tables[1][0], tables[2].mean(axis=0), tables[3].mean(axis=0))), axis=0)
    return tables, top_color, bottom_color


def _texture_blobs(axes, g, top_indices, distance, colors, good, top_color):
    x, y, z = axes
    ix, iy = top_indices
    count = len(ix)
    shape = (len(x), len(y))
    support = np.zeros(shape, dtype=bool)
    support[ix[good[:count]], iy[good[:count]]] = True
    raster = np.tile(top_color, (len(x), len(y), 1))
    raster[ix, iy] = colors[:count]
    logits = _logit(raster)
    sigma = (0.055 / g['step'][0], 0.055 / g['step'][1])
    den = ndi.gaussian_filter(support.astype(np.float64), sigma)
    smooth = np.empty_like(logits)
    for c in range(3):
        smooth[:, :, c] = ndi.gaussian_filter(logits[:, :, c] * support, sigma) / np.maximum(den, 1e-12)
    residual = logits - smooth
    luminance = residual @ np.array([0.2126, 0.7152, 0.0722])
    interior = support & (distance > max(0.05, 4.0 * float(np.max(g['step']))))
    xedges = np.linspace(g['low'][0], g['high'][0], 9)
    yedges = np.linspace(g['low'][1], g['high'][1], 17)
    pixel_area = g['step'][0] * g['step'][1]
    result = []
    for sign, limit, threshold in ((-1.0, 42, 0.015), (1.0, 14, 0.025)):
        importance = np.maximum(sign * luminance - threshold, 0.0) * interior
        records = []
        for a in range(8):
            xi = np.flatnonzero((x >= xedges[a]) & (x < xedges[a + 1]))
            for b in range(16):
                yi = np.flatnonzero((y >= yedges[b]) & (y < yedges[b + 1]))
                if not xi.size or not yi.size:
                    continue
                w = importance[np.ix_(xi, yi)]
                mass = float(w.sum())
                if mass <= 1e-9:
                    continue
                xx = x[xi, None]
                yy = y[None, yi]
                cx = float(np.sum(w * xx) / mass)
                cy = float(np.sum(w * yy) / mass)
                vx = float(np.sum(w * (xx - cx) ** 2) / mass)
                vy = float(np.sum(w * (yy - cy) ** 2) / mass)
                rx = np.clip(np.sqrt(6.0 * vx), 1.5 * g['step'][0], 0.95 * (xedges[a + 1] - xedges[a]))
                ry = np.clip(np.sqrt(6.0 * vy), 1.5 * g['step'][1], 0.95 * (yedges[b + 1] - yedges[b]))
                local_luminance = luminance[np.ix_(xi, yi)]
                fraction = w / np.maximum(np.abs(local_luminance), 1e-12)
                local_residual = residual[xi[:, None], yi[None, :], :]
                integrated = np.sum(local_residual * fraction[:, :, None], axis=(0, 1)) * pixel_area
                amplitude = np.clip(2.0 * integrated / (np.pi * rx * ry), -0.9, 0.9)
                records.append((mass * pixel_area, a * 16 + b, cx, cy, float(rx), float(ry), amplitude))
        records.sort(key=lambda item: (-item[0], item[1]))
        result.extend([(r[2], r[3], r[4], r[5], r[6]) for r in records[:limit]])
    return result


def _compile(g, tables, top_color, bottom_color, blobs):
    out = {}
    for layer in range(4):
        out['pts_linears.%d.weight' % layer] = np.zeros((128, 63 if layer == 0 else 128), dtype=np.float64)
        out['pts_linears.%d.bias' % layer] = np.zeros(128, dtype=np.float64)
    for name, shape in (('alpha_linear.weight', (1, 128)), ('alpha_linear.bias', (1,)),
                        ('feature_linear.weight', (128, 128)), ('feature_linear.bias', (128,)),
                        ('views_linears.0.weight', (64, 155)), ('views_linears.0.bias', (64,)),
                        ('rgb_linear.weight', (3, 64)), ('rgb_linear.bias', (3,))):
        out[name] = np.zeros(shape, dtype=np.float64)
    w0, b0 = out['pts_linears.0.weight'], out['pts_linears.0.bias']
    w1, b1 = out['pts_linears.1.weight'], out['pts_linears.1.bias']
    w2, b2 = out['pts_linears.2.weight'], out['pts_linears.2.bias']
    w3 = out['pts_linears.3.weight']
    for axis in range(3):
        w0[2 * axis, axis] = 10.0
        w0[2 * axis + 1, axis] = -10.0
    cursor = 6
    hinges = {}
    for key, axis in (('kz', 2), ('kx', 0), ('ky', 1)):
        knots = g[key]
        ids = np.arange(cursor, cursor + len(knots))
        hinges[key] = ids
        w0[ids, axis] = 10.0
        b0[ids] = -knots
        cursor += len(knots)

    def coordinate(axis):
        w = np.zeros(128)
        w[2 * axis] = 1.0
        w[2 * axis + 1] = -1.0
        return w

    def spline(key, values):
        knots = g[key]
        slopes = np.diff(values) / np.diff(knots)
        changes = np.concatenate((slopes[:1], np.diff(slopes), -slopes[-1:]))
        w = np.zeros(128)
        w[hinges[key]] = changes
        return w, float(values[0])

    xl, xlb = spline('kz', g['xl'])
    xh, xhb = spline('kz', g['xh'])
    yl, ylb = spline('kx', g['yl'])
    yh, yhb = spline('kx', g['yh'])
    zl, zlb = spline('kx', g['zl'])
    zh, zhb = spline('kx', g['zh'])
    zy, zyb = spline('ky', g['zy'])
    dx, dy, dz = coordinate(0), coordinate(1), coordinate(2)
    planes = np.stack((dx - xl, xh - dx, dy - yl, yh - dy, dz - zl, zh + zy - dz))
    offsets = np.array((-xlb, xhb, -ylb, yhb, -zlb, zhb + zyb - g['reference']))
    epsilon = max(0.004, 1.25 * float(np.max(g['step'])))
    tau = max(0.002, 0.50 * float(np.max(g['step'])))
    w1[:6] = -planes
    b1[:6] = epsilon / 2.0 - offsets
    comparisons = [[] for _ in range(6)]
    row = 6
    for face in range(6):
        for other in range(6):
            if face == other:
                continue
            w1[row] = (planes[face] - planes[other]) / tau
            b1[row] = (offsets[face] - offsets[other]) / tau
            comparisons[face].append(row)
            row += 1

    def hats(key):
        nonlocal row
        knots = g[key]
        source = hinges[key]
        result = []
        for k in range(len(knots)):
            r = row
            row += 1
            result.append(r)
            if k == 0:
                inverse = 1.0 / (knots[1] - knots[0])
                b1[r] = 1.0
                w1[r, source[0]] = -inverse
                w1[r, source[1]] = inverse
            elif k == len(knots) - 1:
                inverse = 1.0 / (knots[-1] - knots[-2])
                w1[r, source[-2]] = inverse
                w1[r, source[-1]] = -inverse
            else:
                left = 1.0 / (knots[k] - knots[k - 1])
                right = 1.0 / (knots[k + 1] - knots[k])
                w1[r, source[k - 1]] = left
                w1[r, source[k]] = -left - right
                w1[r, source[k + 1]] = right
        return result

    z_hats = hats('kz')
    x_hats = hats('kx')
    texture_sources = []
    span = max(g['high'][0] - g['low'][0], g['high'][1] - g['low'][1])
    level = int(np.clip(np.floor(np.log2(20.0 * np.pi / (1.5 * span))), 0, 9))
    frequency = float(2 ** level) / 10.0
    sine = 3 + 6 * level
    cosine = sine + 3
    for cx, cy, rx, ry, amplitude in blobs:
        source = cursor
        cursor += 1
        ax = 1.0 / max(1.0 - np.cos(frequency * rx), 1e-10)
        ay = 1.0 / max(1.0 - np.cos(frequency * ry), 1e-10)
        w0[source, sine] = ax * np.sin(frequency * cx)
        w0[source, cosine] = ax * np.cos(frequency * cx)
        w0[source, sine + 1] = ay * np.sin(frequency * cy)
        w0[source, cosine + 1] = ay * np.cos(frequency * cy)
        b0[source] = 1.0 - ax - ay
        w1[row, source] = 1.0
        texture_sources.append(row)
        row += 1
    if cursor > 128 or row > 128:
        raise ValueError('Analytic construction exceeded the fixed network width.')

    coefficients = np.zeros((128, 3), dtype=np.float64)
    w2[0, :6] = -1.0 / epsilon
    b2[0] = 1.0
    next_row = 1

    def gate(face, source=None, constant=0.0):
        nonlocal next_row
        target = next_row
        next_row += 1
        if source is not None:
            w2[target, source] = 1.0
        w2[target, comparisons[face]] = -1.0
        b2[target] = constant
        return target

    for face in range(4):
        sources = z_hats if face < 2 else x_hats
        for k, source in enumerate(sources):
            target = gate(face, source)
            coefficients[target] = _logit(tables[face][k])
    coefficients[gate(5, constant=1.0)] = _logit(top_color)
    coefficients[gate(4, constant=1.0)] = _logit(bottom_color)
    for source, blob in zip(texture_sources, blobs):
        coefficients[gate(5, source)] = blob[4]
    if next_row > 128:
        raise ValueError('Surface-color construction exceeded the fixed network width.')
    diagonal = np.arange(next_row)
    w3[diagonal, diagonal] = 1.0
    out['alpha_linear.weight'][0, 0] = 200.0
    out['feature_linear.weight'][:3] = coefficients.T
    for channel in range(3):
        out['views_linears.0.weight'][2 * channel, channel] = 1.0
        out['views_linears.0.weight'][2 * channel + 1, channel] = -1.0
        out['rgb_linear.weight'][channel, 2 * channel] = 1.0
        out['rgb_linear.weight'][channel, 2 * channel + 1] = -1.0
    return {key: np.asarray(value, dtype=np.float32) for key, value in out.items()}


def build(images, cameras, intrinsics):
    images = np.asarray(images, dtype=np.uint8)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    if images.ndim != 4 or images.shape[-1] != 3:
        raise ValueError('images must have shape (V,H,W,3).')
    if len(cameras) != len(images) or len(intrinsics) != len(images):
        raise ValueError('Image and camera counts must match.')
    masks, distances, fallback = _foreground(images)
    axes, occupied = _hull(masks, distances, cameras, intrinsics)
    g, valid_xy, top = _geometry(axes, occupied)
    points, normals, groups, top_indices, distance = _queries(axes, g, valid_xy, top)
    top_count = len(top_indices[0])
    colors, good = _pixel_colors(points, normals, top_count, axes, occupied,
                                 images, distances, cameras, intrinsics, fallback)
    tables, top_color, bottom_color = _color_tables(colors, good, groups, g, top_count, fallback)
    blobs = _texture_blobs(axes, g, top_indices, distance, colors, good, top_color)
    return _compile(g, tables, top_color, bottom_color, blobs)
