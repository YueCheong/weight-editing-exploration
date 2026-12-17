import numpy as np
from scipy.ndimage import distance_transform_edt, binary_closing, convolve1d
import math


def _weights():
    out = {}
    for i, n in enumerate((63, 128, 128, 128)):
        out['pts_linears.%d.weight' % i] = np.zeros((128, n), np.float32)
        out['pts_linears.%d.bias' % i] = np.zeros(128, np.float32)
    for name, shape in (
        ('alpha_linear', (1, 128)),
        ('feature_linear', (128, 128)),
        ('views_linears.0', (64, 155)),
        ('rgb_linear', (3, 64))):
        out[name + '.weight'] = np.zeros(shape, np.float32)
        out[name + '.bias'] = np.zeros(shape[0], np.float32)
    return out


def _bilinear(a, u, v):
    h, w = a.shape[:2]
    u = np.clip(np.asarray(u), 0.0, w - 1.0)
    v = np.clip(np.asarray(v), 0.0, h - 1.0)
    x0 = np.floor(u).astype(np.int64)
    y0 = np.floor(v).astype(np.int64)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    x = u - x0
    y = v - y0
    if a.ndim == 3:
        x = x[:, None]
        y = y[:, None]
    return ((1.0 - x) * (1.0 - y) * a[y0, x0]
            + x * (1.0 - y) * a[y0, x1]
            + (1.0 - x) * y * a[y1, x0]
            + x * y * a[y1, x1])


def _runs(a):
    d = np.diff(np.concatenate(([0], np.asarray(a, np.int8), [0])))
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1)
    return [(int(s), int(e)) for s, e in zip(starts, ends)]


def _carve(points, radius, cameras, intrinsics, sdfs, boxes, order):
    # Hard silhouette intersections, with conservative bounds for coarse cells.
    ids = np.arange(len(points), dtype=np.int64)
    height, width = sdfs.shape[1:]
    for i in order:
        if ids.size == 0:
            break
        cam = (points[ids] - cameras[i, :3, 3]) @ cameras[i, :3, :3]
        depth = -cam[:, 2]
        good = ((depth + radius >= 2.0) & (depth - radius <= 6.0)
                & (depth > 1.0e-8))
        ids = ids[good]
        cam = cam[good]
        depth = depth[good]
        if ids.size == 0:
            break
        k = intrinsics[i]
        nx = cam[:, 0] / depth
        ny = cam[:, 1] / depth
        u = k[0, 0] * nx + k[0, 2]
        v = k[1, 2] - k[1, 1] * ny
        if radius > 0.0:
            allowance = (max(k[0, 0], k[1, 1]) * radius
                         * (1.0 + np.sqrt(nx * nx + ny * ny))
                         / np.maximum(depth - radius, 0.01) + 0.65)
        else:
            allowance = 0.05
        box = boxes[i]
        du = np.maximum(np.maximum(box[0] - 0.5 - u, u - box[1] - 0.5), 0.0)
        dv = np.maximum(np.maximum(box[2] - 0.5 - v, v - box[3] - 0.5), 0.0)
        good = np.sqrt(du * du + dv * dv) <= allowance
        inside = ((u >= 0.0) & (u <= width - 1.0)
                  & (v >= 0.0) & (v <= height - 1.0))
        signed_distance = _bilinear(sdfs[i], u, v)
        good &= (~inside) | (signed_distance <= allowance)
        ids = ids[good]
    return ids


def _spline(values, knots):
    # Exact clamped linear interpolation in the basis ReLU(z - knot).
    slopes = np.diff(values) / np.diff(knots)
    coefficients = np.zeros(len(knots), np.float64)
    coefficients[0] = slopes[0]
    coefficients[1:-1] = slopes[1:] - slopes[:-1]
    coefficients[-1] = -slopes[-1]
    return coefficients, float(values[0])


def _color_stat(colors, weights):
    colors = np.asarray(colors, np.float64)
    weights = np.asarray(weights, np.float64)
    good = np.isfinite(weights) & (weights > 0.0) & np.all(np.isfinite(colors), axis=1)
    colors = colors[good]
    weights = weights[good]
    if len(weights) == 0:
        return np.full(3, np.nan)
    total = weights.sum()
    med = np.empty(3, np.float64)
    for c in range(3):
        ix = np.argsort(colors[:, c], kind='mergesort')
        cumulative = np.cumsum(weights[ix])
        j = min(int(np.searchsorted(cumulative, 0.5 * total)), len(ix) - 1)
        med[c] = colors[ix[j], c]
    mean = (colors * weights[:, None]).sum(axis=0) / total
    return 0.6 * med + 0.4 * mean


def build(images, cameras, intrinsics):
    images = np.asarray(images)
    cameras = np.asarray(cameras, np.float64)
    intrinsics = np.asarray(intrinsics, np.float64)
    result = _weights()
    views, height, width, channels = images.shape
    if channels != 3 or views == 0:
        return result

    masks = np.min(images, axis=3) < 249
    areas = masks.sum(axis=(1, 2))
    if np.any(areas == 0):
        return result
    sdfs = np.empty((views, height, width), np.float32)
    boxes = np.empty((views, 4), np.float64)
    view_colors = np.empty((views, 3), np.float64)
    lo = np.full(3, -np.inf)
    hi = np.full(3, np.inf)
    for i in range(views):
        mask = masks[i]
        sdfs[i] = distance_transform_edt(~mask) - distance_transform_edt(mask)
        yy, xx = np.nonzero(mask)
        boxes[i] = (xx.min(), xx.max(), yy.min(), yy.max())
        interior = sdfs[i] < -1.1
        if not np.any(interior):
            interior = mask
        view_colors[i] = np.median(images[i][interior], axis=0) / 255.0
        k = intrinsics[i]
        corners = []
        for z in (2.0, 6.0):
            for u in (xx.min() - 1.0, xx.max() + 1.0):
                for v in (yy.min() - 1.0, yy.max() + 1.0):
                    corners.append(((u - k[0, 2]) * z / k[0, 0],
                                    -(v - k[1, 2]) * z / k[1, 1], -z))
        corners = np.asarray(corners) @ cameras[i, :3, :3].T + cameras[i, :3, 3]
        lo = np.maximum(lo, corners.min(axis=0))
        hi = np.minimum(hi, corners.max(axis=0))
    if np.any(hi <= lo):
        return result
    order = np.argsort(areas, kind='mergesort')
    camera_radius = np.sqrt(np.sum(cameras[:, :3, 3] ** 2, axis=1))
    focal = np.sqrt(intrinsics[:, 0, 0] * intrinsics[:, 1, 1])
    pixel0 = float(np.median(camera_radius / focal))
    pixel0 = max(pixel0, 1.0e-5)

    # Fixed-resolution geometric subdivision; no render, objective, or fitting.
    half = 0.5 * (hi - lo)
    points = (0.5 * (hi + lo))[None, :]
    signs = np.asarray([(a, b, c) for a in (-1.0, 1.0)
                        for b in (-1.0, 1.0) for c in (-1.0, 1.0)])
    ratio = float(np.max(hi - lo)) / (2.0 * pixel0)
    levels = max(1, min(10, int(math.ceil(math.log2(max(ratio, 1.0))))))
    for level in range(levels):
        half = half * 0.5
        children = (points[:, None, :] + signs[None, :, :] * half[None, None, :]).reshape(-1, 3)
        ids = _carve(children, float(np.sqrt(np.sum(half * half))),
                     cameras, intrinsics, sdfs, boxes, order)
        points = children[ids]
        if len(points) == 0:
            return result

    # Internal axes are world-space projections, not a scene transformation.
    center = points.mean(axis=0)
    axis = int(np.argmax(np.ptp(points, axis=0) + 2.0 * half))
    longitudinal = np.zeros(3)
    longitudinal[axis] = 1.0
    other = [j for j in range(3) if j != axis]
    zc = points[:, axis]
    band = np.minimum(31, np.floor(32.0 * (zc - zc.min())
                      / max(float(np.ptp(zc)), 1.0e-10)).astype(np.int64))
    count = np.maximum(np.bincount(band, minlength=32), 1)
    p0 = points[:, other[0]]
    p1 = points[:, other[1]]
    mean0 = np.bincount(band, weights=p0, minlength=32) / count
    mean1 = np.bincount(band, weights=p1, minlength=32) / count
    r0 = p0 - mean0[band]
    r1 = p1 - mean1[band]
    angle = 0.5 * math.atan2(2.0 * float(np.sum(r0 * r1)),
                             float(np.sum(r0 * r0 - r1 * r1)))
    transverse = np.zeros(3)
    transverse[other[0]] = math.cos(angle)
    transverse[other[1]] = math.sin(angle)
    depth_axis = np.cross(transverse, longitudinal)
    pixel = float(np.median(np.sqrt(np.sum((cameras[:, :3, 3] - center) ** 2, axis=1)) / focal))
    pixel = max(pixel, 1.0e-5)
    step = 0.4 * pixel

    def bounds(direction):
        projected = points @ direction
        pad = float(np.abs(direction) @ half) + step
        return float(projected.min() - pad), float(projected.max() + pad)

    zmin, zmax = bounds(longitudinal)
    wmin, wmax = bounds(transverse)
    dmin, dmax = bounds(depth_axis)
    nknots = 120
    zs = np.linspace(zmin, zmax, nknots)
    ws = np.linspace(wmin, wmax, max(3, int(math.ceil((wmax - wmin) / step)) + 1))
    ds = np.linspace(dmin, dmax, max(3, int(math.ceil((dmax - dmin) / step)) + 1))
    hw = float(ws[1] - ws[0])
    hd = float(ds[1] - ds[0])
    dd, ww = np.meshgrid(ds, ws, indexing='ij')
    base = dd.reshape(-1, 1) * depth_axis + ww.reshape(-1, 1) * transverse
    sections = []
    section_runs = []
    for z in zs:
        sample_points = base + z * longitudinal
        ids = _carve(sample_points, 0.0, cameras, intrinsics, sdfs, boxes, order)
        occupied = np.zeros((len(ds), len(ws)), bool)
        occupied.reshape(-1)[ids] = True
        sections.append(occupied)
        projection = occupied.any(axis=0)
        closed = binary_closing(projection, structure=np.ones(3, bool))
        runs = [r for r in _runs(closed) if r[1] - r[0] >= 2]
        if not runs:
            runs = _runs(projection)
        section_runs.append(runs)
    valid_rows = np.asarray([i for i, x in enumerate(sections) if np.any(x)], np.int64)
    if len(valid_rows) < 2:
        return result

    counts = np.asarray([len(r) for r in section_runs])
    branches = 1
    for k in range(2, 9):
        if np.count_nonzero(counts == k) >= 3:
            branches = k
    full_rows = np.flatnonzero(counts == branches)
    if len(full_rows) == 0:
        return result
    fractions = []
    for r in full_rows:
        runs = section_runs[r]
        low = ws[runs[0][0]] - 0.5 * hw
        high = ws[runs[-1][1] - 1] + 0.5 * hw
        gaps = [0.5 * (ws[runs[j][1] - 1] + ws[runs[j + 1][0]])
                for j in range(branches - 1)]
        fractions.append((np.asarray(gaps) - low) / max(high - low, hw))
    fractions = np.median(np.asarray(fractions), axis=0)
    head_positive = float(np.median(full_rows)) >= float(np.median(valid_rows))
    end_reference = int(full_rows[-1] if head_positive else full_rows[0])
    eruns = section_runs[end_reference]
    end_gaps = [0.5 * (ws[eruns[j][1] - 1] + ws[eruns[j + 1][0]])
                for j in range(branches - 1)]
    raw = np.full((2 * branches, nknots, 4), np.nan)

    for r, occupied in enumerate(sections):
        di, wi = np.nonzero(occupied)
        if len(di) == 0:
            continue
        width_values = ws[wi]
        depth_values = ds[di]
        if counts[r] == branches:
            bins = [(ws[s] - 0.5 * hw, ws[e - 1] + 0.5 * hw)
                    for s, e in section_runs[r]]
        else:
            low = float(width_values.min() - 0.5 * hw)
            high = float(width_values.max() + 0.5 * hw)
            beyond_tip = ((head_positive and r > full_rows[-1])
                          or ((not head_positive) and r < full_rows[0]))
            internal = np.asarray(end_gaps) if beyond_tip else low + fractions * (high - low)
            edges = np.concatenate(([-np.inf], internal, [np.inf]))
            bins = [(edges[j], edges[j + 1]) for j in range(branches)]
        for b, (low, high) in enumerate(bins):
            selected = (width_values >= low) & (width_values < high)
            if not np.any(selected):
                continue
            midpoint = 0.5 * (width_values[selected].min() + width_values[selected].max())
            left = selected & (width_values <= midpoint)
            right = selected & (width_values > midpoint)
            if not np.any(right):
                right = left.copy()
            for part, mask in enumerate((left, right)):
                if np.any(mask):
                    raw[2 * b + part, r] = (
                        width_values[mask].min() - 0.5 * hw,
                        width_values[mask].max() + 0.5 * hw,
                        depth_values[mask].min() - 0.5 * hd,
                        depth_values[mask].max() + 0.5 * hd)

    profiles = []
    kernel = np.asarray([0.125, 0.75, 0.125])
    for g in range(len(raw)):
        valid = np.flatnonzero(np.isfinite(raw[g, :, 0]))
        if len(valid) == 0:
            continue
        first, last = int(valid[0]), int(valid[-1])
        values = np.stack([np.interp(zs, zs[valid], raw[g, valid, c]) for c in range(4)], axis=1)
        wc = convolve1d(0.5 * (values[:, 0] + values[:, 1]), kernel, mode='nearest')
        wr = convolve1d(0.5 * (values[:, 1] - values[:, 0]), kernel, mode='nearest')
        dc = convolve1d(0.5 * (values[:, 2] + values[:, 3]), kernel, mode='nearest')
        dr = convolve1d(0.5 * (values[:, 3] - values[:, 2]), kernel, mode='nearest')
        wr = np.maximum(wr, 0.5 * hw)
        dr = np.maximum(dr, 0.55 * pixel)
        wr[:first] = 0.0
        wr[last + 1:] = 0.0
        profiles.append(dict(wl=wc - wr, wh=wc + wr, dl=dc - dr, dh=dc + dr,
                             first=first, last=last,
                             zlo=float(zs[max(0, first - 1)]),
                             zhi=float(zs[min(nknots - 1, last + 1)])))
    if not profiles:
        return result
    ngeom = len(profiles)

    widths = np.stack([p['wh'] - p['wl'] for p in profiles])
    centers_d = np.stack([0.5 * (p['dh'] + p['dl']) for p in profiles])
    total_width = widths.sum(axis=0)
    good = total_width > 1.0e-12
    mean_depth = (widths * centers_d).sum(axis=0) / np.maximum(total_width, 1.0e-12)
    mean_depth = np.interp(zs, zs[good], mean_depth[good])
    mean_depth = convolve1d(mean_depth, np.asarray([1, 2, 3, 2, 1]) / 9.0, mode='nearest')
    slope = np.gradient(mean_depth, zs)
    normals = depth_axis[None, :] - slope[:, None] * longitudinal[None, :]
    normals /= np.sqrt(np.sum(normals * normals, axis=1))[:, None]

    color_indices = np.unique(np.rint(np.linspace(valid_rows[0], valid_rows[-1], 30)).astype(np.int64))
    ncolor = len(color_indices)
    color_knots = zs[color_indices]
    face_colors = np.full((ncolor, 2, 3), np.nan)
    side_sign = (cameras[:, :3, 3] - center) @ depth_axis
    global_color = np.median(view_colors, axis=0)
    fallback = []
    for side in (0, 1):
        group = side_sign >= 0.0 if side == 0 else side_sign < 0.0
        fallback.append(np.median(view_colors[group], axis=0) if np.any(group) else global_color)

    for b, row in enumerate(color_indices):
        sample_positions = []
        sample_normals = []
        sample_widths = []
        for r in range(max(0, int(row) - 1), min(nknots, int(row) + 2)):
            for p in profiles:
                span = p['wh'][r] - p['wl'][r]
                if p['first'] <= r <= p['last'] and span > 0.25 * hw:
                    sample_positions.append(zs[r] * longitudinal
                        + 0.5 * (p['wl'][r] + p['wh'][r]) * transverse
                        + 0.5 * (p['dl'][r] + p['dh'][r]) * depth_axis)
                    sample_normals.append(normals[r])
                    sample_widths.append(span)
        if not sample_positions:
            continue
        pp = np.asarray(sample_positions)
        nn = np.asarray(sample_normals)
        aa = np.asarray(sample_widths)
        pools = [[], []]
        weight_pools = [[], []]
        for i in range(views):
            toward_camera = cameras[i, :3, 3] - pp
            length = np.sqrt(np.sum(toward_camera * toward_camera, axis=1))
            facing = np.sum(toward_camera * nn, axis=1) / length
            axial = np.abs(toward_camera @ longitudinal) / length
            cam = (pp - cameras[i, :3, 3]) @ cameras[i, :3, :3]
            dep = -cam[:, 2]
            k = intrinsics[i]
            u = k[0, 0] * cam[:, 0] / dep + k[0, 2]
            v = k[1, 2] - k[1, 1] * cam[:, 1] / dep
            sd = _bilinear(sdfs[i], u, v)
            ok = ((dep >= 2.0) & (dep <= 6.0) & (u >= 0.0) & (u < width - 1)
                  & (v >= 0.0) & (v < height - 1) & (sd < -0.6)
                  & (np.abs(facing) > 0.3) & (axial < 0.93))
            if not np.any(ok):
                continue
            rgb = _bilinear(images[i], u, v) / 255.0
            weight = aa * facing * facing * np.minimum(np.maximum(-sd, 0.0), 2.0)
            for side in (0, 1):
                take = ok & ((facing >= 0.0) if side == 0 else (facing < 0.0))
                if np.any(take):
                    pools[side].append(rgb[take])
                    weight_pools[side].append(weight[take])
        for side in (0, 1):
            if pools[side]:
                face_colors[b, side] = _color_stat(np.concatenate(pools[side]),
                                                   np.concatenate(weight_pools[side]))
    for side in (0, 1):
        known = np.all(np.isfinite(face_colors[:, side]), axis=1)
        for c in range(3):
            if np.any(known):
                face_colors[:, side, c] = np.interp(color_knots, color_knots[known],
                                                   face_colors[known, side, c])
            else:
                face_colors[:, side, c] = fallback[side][c]
            face_colors[:, side, c] = convolve1d(face_colors[:, side, c],
                                                  np.asarray([0.1, 0.8, 0.1]), mode='nearest')
    face_colors = np.clip(face_colors, 0.025, 0.975)
    logits = np.log(face_colors / (1.0 - face_colors))

    # Analytic compilation into the exact specified network.
    w0 = result['pts_linears.0.weight']
    b0 = result['pts_linears.0.bias']
    w1 = result['pts_linears.1.weight']
    b1 = result['pts_linears.1.bias']
    w2 = result['pts_linears.2.weight']
    b2 = result['pts_linears.2.bias']
    w3 = result['pts_linears.3.weight']
    w0[:nknots, :3] = 10.0 * longitudinal
    b0[:nknots] = -zs
    for offset, direction in ((0, transverse), (2, depth_axis), (4, longitudinal)):
        w0[nknots + offset, :3] = 10.0 * direction
        w0[nknots + offset + 1, :3] = -10.0 * direction

    edge = max(0.1 * pixel, 1.0e-6)

    def add_coordinate(row, offset, coefficient):
        w1[row, nknots + offset] += coefficient
        w1[row, nknots + offset + 1] -= coefficient

    def put_function(row, values, scale):
        coefficients, constant = _spline(values, zs)
        w1[row, :nknots] = scale * coefficients
        b1[row] = scale * constant

    for g, p in enumerate(profiles):
        r = 6 * g
        put_function(r, p['wl'], 1.0 / edge)
        add_coordinate(r, 0, -1.0 / edge)
        put_function(r + 1, p['wh'], -1.0 / edge)
        add_coordinate(r + 1, 0, 1.0 / edge)
        put_function(r + 2, p['dl'], 1.0 / edge)
        add_coordinate(r + 2, 2, -1.0 / edge)
        put_function(r + 3, p['dh'], -1.0 / edge)
        add_coordinate(r + 3, 2, 1.0 / edge)
        b1[r + 4] = p['zlo'] / edge
        add_coordinate(r + 4, 4, -1.0 / edge)
        b1[r + 5] = -p['zhi'] / edge
        add_coordinate(r + 5, 4, 1.0 / edge)
        w2[g, r:r + 6] = -1.0
        b2[g] = 1.0

    for b in range(ncolor):
        if b == 0:
            hat = np.clip((color_knots[1] - zs) / (color_knots[1] - color_knots[0]), 0.0, 1.0)
        elif b == ncolor - 1:
            hat = np.clip((zs - color_knots[-2]) / (color_knots[-1] - color_knots[-2]), 0.0, 1.0)
        else:
            left = (zs - color_knots[b - 1]) / (color_knots[b] - color_knots[b - 1])
            right = (color_knots[b + 1] - zs) / (color_knots[b + 1] - color_knots[b])
            hat = np.clip(np.minimum(left, right), 0.0, 1.0)
        put_function(6 * ngeom + b, hat, 1.0)
        w2[ngeom + b, 6 * ngeom + b] = 1.0
    active = ngeom + ncolor
    w3[:active, :active] = np.eye(active, dtype=np.float32)
    result['alpha_linear.weight'][0, :ngeom] = 1000.0

    fw = result['feature_linear.weight']
    fb = result['feature_linear.bias']
    vw = result['views_linears.0.weight']
    rw = result['rgb_linear.weight']
    rb = result['rgb_linear.bias']
    fb[:3] = 4.0
    rb[:] = -4.0
    for c in range(3):
        vw[c, c] = 1.0
        rw[c, c] = 1.0
    for b, row in enumerate(color_indices):
        fw[:3, ngeom + b] = logits[b, 0]
        fw[3 + b, ngeom + b] = 1.0
        a = 3 + 2 * b
        vw[a, 3 + b] = 1.0
        vw[a + 1, 3 + b] = -1.0
        vw[a:a + 2, 128:131] = 4.0 * normals[row]
        difference = logits[b, 1] - logits[b, 0]
        rw[:, a] = 0.5 * difference
        rw[:, a + 1] = -0.5 * difference
    return result
