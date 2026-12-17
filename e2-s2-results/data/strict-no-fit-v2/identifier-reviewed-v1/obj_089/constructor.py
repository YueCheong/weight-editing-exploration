import numpy as np
import scipy.ndimage as ndi


def _pink(c):
    return (c[..., 0] > c[..., 1] + 0.018) & (c[..., 0] > c[..., 2] + 0.025) & (c[..., 0] > 0.06)


def _masks(images):
    masks, distances = [], []
    for im in images:
        a = im.astype(np.float32)
        border = np.concatenate((a[0], a[-1], a[:, 0], a[:, -1]), axis=0)
        bg = np.median(border, axis=0)
        m = np.max(np.abs(a - bg), axis=2) > 6.0
        m = ndi.binary_closing(m, iterations=1)
        lab, n = ndi.label(m)
        sizes = np.bincount(lab.ravel())
        if n:
            sizes[0] = 0
            m = sizes[lab] >= max(12, int(sizes.max() * 0.001))
        holes = ndi.binary_fill_holes(m) & ~m
        hl, hn = ndi.label(holes)
        if hn:
            hs = np.bincount(hl.ravel())
            fill = (hs > 0) & (hs <= 256)
            fill[0] = False
            m |= fill[hl]
        if not np.any(m):
            raise ValueError('No foreground pixels detected')
        masks.append(m)
        distances.append((ndi.distance_transform_edt(m) - ndi.distance_transform_edt(~m)).astype(np.float32))
    return masks, distances


def _bounds(masks, cameras, intrinsics):
    lo = np.full(3, -np.inf)
    hi = np.full(3, np.inf)
    for m, cam, k in zip(masks, cameras, intrinsics):
        yy, xx = np.nonzero(m)
        u = (float(xx.min()) - 2.0, float(xx.max()) + 2.0)
        v = (float(yy.min()) - 2.0, float(yy.max()) + 2.0)
        corners = []
        for depth in (2.0, 6.0):
            for a in u:
                for b in v:
                    ray = np.array([(a - k[0, 2]) / k[0, 0], -(b - k[1, 2]) / k[1, 1], -1.0])
                    corners.append(cam[:3, 3] + depth * (cam[:3, :3] @ ray))
        corners = np.asarray(corners)
        lo = np.maximum(lo, corners.min(axis=0))
        hi = np.minimum(hi, corners.max(axis=0))
    if np.any(hi <= lo):
        raise ValueError('Foreground frusta have no common bounds')
    return lo, hi


def _carve(axes, distances, cameras, intrinsics):
    shape = tuple(len(a) for a in axes)
    p = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1, 3).astype(np.float32)
    ids = np.arange(len(p), dtype=np.int64)
    for dm, cam, k in zip(distances, cameras, intrinsics):
        if not len(p):
            break
        q = (p - cam[:3, 3].astype(np.float32)) @ cam[:3, :3].astype(np.float32)
        depth = -q[:, 2]
        safe = np.maximum(depth, 1e-6)
        u = k[0, 0] * q[:, 0] / safe + k[0, 2]
        v = -k[1, 1] * q[:, 1] / safe + k[1, 2]
        sd = ndi.map_coordinates(dm, np.vstack((v, u)), order=1, mode='constant', cval=-10000.0, prefilter=False)
        keep = (depth >= 2.0) & (depth <= 6.0) & (sd >= -1.25)
        p, ids = p[keep], ids[keep]
    out = np.zeros(int(np.prod(shape)), dtype=bool)
    out[ids] = True
    return out.reshape(shape)


def _profile(occ, axes):
    x, y, z = axes
    step = np.array([a[1] - a[0] for a in axes])
    centers, widths = [], []
    for j in range(len(z)):
        d = ndi.distance_transform_edt(occ[:, :, j], sampling=step[:2])
        ii, jj = np.unravel_index(np.argmax(d), d.shape)
        centers.append((x[ii], y[jj]))
        widths.append(d[ii, jj])
    centers, widths = np.asarray(centers), np.asarray(widths)
    occupied_z = np.flatnonzero(np.any(occ, axis=(0, 1)))
    if not len(occupied_z):
        raise ValueError('Empty visual hull')
    za, zb = z[occupied_z[0]], z[occupied_z[-1]]
    valid = (widths > 0.72 * widths.max()) & (z < za + 0.65 * (zb - za))
    if not np.any(valid):
        valid = widths > 0.6 * widths.max()
    center = np.median(centers[valid], axis=0)
    theta = np.arange(64) * (2.0 * np.pi / 64.0)
    maxrad = np.sqrt(max(abs(x[0] - center[0]), abs(x[-1] - center[0])) ** 2 + max(abs(y[0] - center[1]), abs(y[-1] - center[1])) ** 2)
    dr = min(step[:2]) * 0.55
    rr = np.arange(0.0, maxrad + 2.0 * dr, dr)
    xx = (center[0] + np.cos(theta)[:, None] * rr - x[0]) / step[0]
    yy = (center[1] + np.sin(theta)[:, None] * rr - y[0]) / step[1]
    radius = []
    for j in range(len(z)):
        inside = ndi.map_coordinates(occ[:, :, j].astype(np.uint8), np.stack((xx, yy)), order=0, mode='constant', cval=0, prefilter=False).astype(bool)
        inside = np.concatenate((inside, np.zeros((64, 1), dtype=bool)), axis=1)
        stop = np.argmax(~inside, axis=1)
        radius.append(np.median(np.maximum(0.0, (stop - 0.5) * dr)))
    radius = ndi.gaussian_filter1d(ndi.median_filter(np.asarray(radius), size=3), 0.65)
    rmax = float(radius.max())
    active = np.flatnonzero(radius > 0.10 * rmax)
    zbot = float(z[active[0]] - 0.5 * step[2])
    ztop = float(z[active[-1]] + 0.5 * step[2])
    height = ztop - zbot
    upper = (z > zbot + 0.62 * height) & (z < ztop)
    upper_radius = float(radius[upper].max())
    rim_rows = np.flatnonzero(upper & (radius >= 0.94 * upper_radius))
    zrim = float(z[rim_rows[-1]])
    rrim = upper_radius
    zlid = zrim - 0.055 * height
    rlid = float(np.clip(np.interp(zlid, z, radius) - 0.008 * height, 0.78 * rrim, 0.94 * rrim))
    kr = (z >= ztop - 0.055 * height) & (z <= ztop - 0.015 * height)
    rknob = float(np.median(radius[kr])) if np.any(kr) else 0.34 * rrim
    rknob = float(np.clip(rknob, 0.20 * rrim, 0.48 * rrim))
    return dict(center=center, z=z, radius=radius, step=step, zbot=zbot, ztop=ztop, height=height, zrim=zrim, rrim=rrim, zlid=zlid, rlid=rlid, rknob=rknob, rmax=rmax)


def _handle(occ, axes, g):
    x, y, z = axes
    c, r, h = g['center'], g['radius'], g['height']
    xx, yy = np.meshgrid(x - c[0], y - c[1], indexing='ij')
    rho = np.sqrt(xx * xx + yy * yy)
    gap = max(3.0 * max(g['step'][:2]), 0.08 * g['rmax'])
    residual = occ & (rho[:, :, None] > r[None, None, :] + gap) & (z[None, None, :] < g['zrim'] - 0.035 * h)
    lab, n = ndi.label(residual)
    sizes = np.bincount(lab.ravel())
    if not n:
        return None, np.array([1.0, 0.0])
    sizes[0] = 0
    ijk = np.argwhere(lab == int(np.argmax(sizes)))
    if len(ijk) < 12:
        return None, np.array([1.0, 0.0])
    xy = np.column_stack((x[ijk[:, 0]] - c[0], y[ijk[:, 1]] - c[1]))
    direction = np.mean(xy, axis=0)
    direction /= max(float(np.sqrt(np.sum(direction * direction))), 1e-8)
    tangent = np.array([-direction[1], direction[0]])
    tt = xy @ tangent
    a, b = np.quantile(tt, [0.02, 0.98])
    tc = float(0.5 * (a + b))
    hw = float(max(0.5 * (b - a) + 0.5 * max(g['step'][:2]), 0.025 * h))
    ss = xx * direction[0] + yy * direction[1]
    ts = xx * tangent[0] + yy * tangent[1]
    low = np.zeros(len(z))
    high = np.zeros(len(z))
    valid = np.zeros(len(z), dtype=bool)
    for j in range(len(z)):
        if z[j] > g['zrim'] + 0.015 * h:
            continue
        m = occ[:, :, j] & (ss > r[j] + 0.025 * g['rmax']) & (np.abs(ts - tc) < 1.8 * hw)
        vals = ss[m]
        if len(vals) < 5:
            continue
        a, b = np.quantile(vals, [0.01, 0.99])
        if b - a < 0.018 * h or b < r[j] + 0.085 * h:
            continue
        if a < r[j] + 0.025 * g['rmax'] + 2.5 * max(g['step'][:2]):
            a = r[j] - 0.04 * h
        low[j] = a - 0.4 * max(g['step'][:2])
        high[j] = b + 0.4 * max(g['step'][:2])
        valid[j] = True
    vl, vn = ndi.label(valid)
    if not vn:
        return None, direction
    vs = np.bincount(vl)
    vs[0] = 0
    rows = np.flatnonzero(vl == np.argmax(vs))
    if len(rows) < 3:
        return None, direction
    zr = z[rows]
    lower = ndi.median_filter(low[rows], size=3, mode='nearest')
    upper = ndi.median_filter(high[rows], size=3, mode='nearest')
    zlo = float(zr[0] - 0.5 * g['step'][2])
    zhi = float(zr[-1] + 0.5 * g['step'][2])
    knots = np.linspace(zlo, zhi, 12)
    return dict(direction=direction, tangent=tangent, tc=tc, hw=hw, zlo=zlo, zhi=zhi, knots=knots, low=np.interp(knots, zr, lower), high=np.interp(knots, zr, upper)), direction


def _lid_height(images, cameras, intrinsics, g, direction):
    estimates = []
    c, h = g['center'], g['height']
    for im, cam, k in zip(images, cameras, intrinsics):
        delta = cam[:2, 3] - c
        length = float(np.sqrt(np.sum(delta * delta)))
        if length < 1e-6:
            continue
        n = delta / length
        dz = cam[2, 3] - g['zlid']
        elevation = dz / np.sqrt(length * length + dz * dz)
        if elevation < 0.50 or elevation > 0.94 or np.dot(n, direction) > 0.35:
            continue
        front = np.array([c[0] + g['rlid'] * n[0], c[1] + g['rlid'] * n[1], g['zlid']])
        q = (front - cam[:3, 3]) @ cam[:3, :3]
        depth = -q[2]
        if depth <= 0:
            continue
        u = k[0, 0] * q[0] / depth + k[0, 2]
        v = -k[1, 1] * q[1] / depth + k[1, 2]
        uc = int(np.rint(u))
        va = max(0, int(v - 0.22 * h * k[1, 1] / depth))
        vb = min(im.shape[0], int(v + 0.07 * h * k[1, 1] / depth) + 1)
        if uc < 3 or uc >= im.shape[1] - 3 or vb <= va:
            continue
        pm = _pink(im[va:vb, uc - 2:uc + 3].astype(np.float32) / 255.0)
        bottoms = []
        for j in range(pm.shape[1]):
            rows = np.flatnonzero(pm[:, j])
            if len(rows):
                bottoms.append(float(va + rows[-1]))
        if len(bottoms) < 3:
            continue
        vv = float(np.median(bottoms))
        ray = cam[:3, :3] @ np.array([(u - k[0, 2]) / k[0, 0], -(vv - k[1, 2]) / k[1, 1], -1.0])
        denominator = float(np.dot(n, ray[:2]))
        if abs(denominator) < 1e-8:
            continue
        tau = float(np.dot(n, front[:2] - cam[:2, 3]) / denominator)
        height = float(cam[2, 3] + tau * ray[2])
        if g['zrim'] - 0.14 * h <= height <= g['zrim'] - 0.008 * h:
            estimates.append(height)
    if estimates:
        g['zlid'] = float(np.median(estimates))
    g['necklo'] = g['zlid'] - 0.205 * h
    g['neckhi'] = g['zlid'] - 0.040 * h
    g['foothi'] = g['zbot'] + 0.12 * h


def _stat(chunks, fallback, quantile=0.5):
    nonempty = [a for a in chunks if len(a)]
    if not nonempty:
        return np.asarray(fallback, dtype=np.float64)
    return np.quantile(np.concatenate(nonempty, axis=0), quantile, axis=0)


def _colors(images, masks, distances, cameras, intrinsics, occ, axes, g, handle, direction):
    surface = occ & ~ndi.binary_erosion(occ)
    ijk = np.argwhere(surface)
    stride = max(1, int(np.ceil(len(ijk) / 110000.0)))
    ijk = ijk[::stride]
    p = np.column_stack([axes[j][ijk[:, j]] for j in range(3)])
    xy = p[:, :2] - g['center']
    rho = np.sqrt(np.sum(xy * xy, axis=1))
    angle = np.mod(np.arctan2(xy[:, 1], xy[:, 0]), 2.0 * np.pi)
    sector = np.floor(angle * 12.0 / (2.0 * np.pi) + 0.5).astype(int) % 12
    rad = np.interp(p[:, 2], g['z'], g['radius'])
    s = xy @ direction
    h = g['height']
    shell = (rho > 0.68 * rad) & (rho < 1.12 * rad + max(g['step']))
    body = shell & (p[:, 2] > g['foothi']) & (p[:, 2] < g['necklo'])
    neck = shell & (p[:, 2] >= g['necklo']) & (p[:, 2] <= g['neckhi'])
    rim = (rho > 0.82 * g['rlid']) & (rho < 1.13 * g['rrim']) & (p[:, 2] > g['zlid'] - 0.02 * h) & (p[:, 2] < g['zrim'] + 0.035 * h)
    foot = shell & (p[:, 2] < g['foothi'])
    hp = (s > rad + 0.025 * h) & (p[:, 2] < g['zrim'] + 0.02 * h)
    kp = (rho < 1.3 * g['rknob']) & (p[:, 2] > g['zlid'] + 0.025 * h) & (p[:, 2] < g['ztop'] - 0.022 * h)
    lp = (rho > 1.3 * g['rknob']) & (rho < 1.04 * g['rlid']) & (p[:, 2] > g['zlid'] - 0.03 * h) & (p[:, 2] < g['zrim'] + 0.025 * h)
    bins = [[[] for _ in range(12)] for _ in range(3)]
    pools = dict(gray=[], pink=[], foot=[], handle=[], knob=[], lid=[])
    for im, mask, dm, cam, k in zip(images, masks, distances, cameras, intrinsics):
        small = im[::3, ::3].astype(np.float32) / 255.0
        good = dm[::3, ::3] > 2.0
        pp = _pink(small)
        pools['gray'].append(small[good & ~pp])
        pools['pink'].append(small[good & pp])
        q = (p - cam[:3, 3]) @ cam[:3, :3]
        depth = -q[:, 2]
        u = k[0, 0] * q[:, 0] / np.maximum(depth, 1e-6) + k[0, 2]
        v = -k[1, 1] * q[:, 1] / np.maximum(depth, 1e-6) + k[1, 2]
        ui, vi = np.rint(u).astype(int), np.rint(v).astype(int)
        valid = (depth > 0) & (ui >= 0) & (ui < im.shape[1]) & (vi >= 0) & (vi < im.shape[0])
        ids = np.flatnonzero(valid)
        if not len(ids):
            continue
        flat = vi[ids] * im.shape[1] + ui[ids]
        zbuffer = np.full(im.shape[0] * im.shape[1], np.inf, dtype=np.float32)
        np.minimum.at(zbuffer, flat, depth[ids].astype(np.float32))
        zbuffer = ndi.minimum_filter(zbuffer.reshape(im.shape[:2]), size=5)
        visible = (depth[ids] <= zbuffer[vi[ids], ui[ids]] + 2.8 * max(g['step'])) & (dm[vi[ids], ui[ids]] > 2.0)
        ids = ids[visible]
        if not len(ids):
            continue
        color = im[vi[ids], ui[ids]].astype(np.float32) / 255.0
        red = _pink(color)
        for bi, region in enumerate((body, neck, rim)):
            accepted = region[ids] & ~red
            for j in range(12):
                use = accepted & (sector[ids] == j)
                if np.any(use):
                    bins[bi][j].append(color[use])
        for name, region, need_red in (('foot', foot, False), ('handle', hp, True), ('knob', kp, True), ('lid', lp, True)):
            use = region[ids] & (red if need_red else ~red)
            if np.any(use):
                pools[name].append(color[use])
    gray = _stat(pools['gray'], np.array([0.3, 0.3, 0.3]))
    pink = _stat(pools['pink'], gray)
    result = {}
    for name, collection in zip(('body', 'neck', 'rim'), bins):
        all_values = [a for group in collection for a in group]
        default = _stat(all_values, gray)
        pal = np.stack([_stat(group, default) for group in collection])
        pal = 0.25 * np.roll(pal, 1, axis=0) + 0.5 * pal + 0.25 * np.roll(pal, -1, axis=0)
        result[name] = pal
        result[name + '_base'] = np.median(pal, axis=0)
    result['lid'] = _stat(pools['lid'], pink)
    result['handle'] = _stat(pools['handle'], pink)
    result['knob'] = _stat(pools['knob'], _stat(pools['pink'], pink, 0.30))
    result['foot'] = _stat(pools['foot'], gray)
    return result


class _Network:
    def __init__(self):
        self.w = [np.zeros((128, 63), np.float32)] + [np.zeros((128, 128), np.float32) for _ in range(3)]
        self.b = [np.zeros(128, np.float32) for _ in range(4)]
        self.count = [0, 0, 0, 0]

    def add(self, layer, coefficients=None, bias=0.0):
        j = self.count[layer]
        if j >= 128:
            raise ValueError('Analytic circuit exceeds layer width')
        self.count[layer] += 1
        if coefficients:
            for i, value in coefficients.items():
                self.w[layer][j, i] += value
        self.b[layer][j] = bias
        return j


def _compile(g, handle, direction, colors):
    net = _Network()
    c, h = g['center'], g['height']
    zshift = 32.0 + max(abs(g['zbot']), abs(g['ztop']))
    sshift = 32.0 + float(np.sqrt(np.sum(c * c)))
    zunit = net.add(0, {2: 10.0}, zshift)
    sunit = net.add(0, {0: 10.0 * direction[0], 1: 10.0 * direction[1]}, sshift - np.dot(direction, c))
    tangent = np.array([-direction[1], direction[0]])
    tc = handle['tc'] if handle is not None else 0.0
    tp = net.add(0, {0: 10.0 * tangent[0], 1: 10.0 * tangent[1]}, -np.dot(tangent, c) - tc)
    tm = net.add(0, {0: -10.0 * tangent[0], 1: -10.0 * tangent[1]}, np.dot(tangent, c) + tc)
    # The frequency-2 encoding evaluates cos(0.2*x). Its translated cosine
    # gives a nonnegative, locally quadratic radial coordinate analytically.
    kappa = 0.2
    scale = 2.0 / (kappa * kappa)
    radial = net.add(0, {9: -scale * np.sin(kappa * c[0]), 12: -scale * np.cos(kappa * c[0]), 10: -scale * np.sin(kappa * c[1]), 13: -scale * np.cos(kappa * c[1])}, 2.0 * scale)
    angular = []
    for j in range(12):
        a = j * 2.0 * np.pi / 12.0
        n = np.array([np.cos(a), np.sin(a)])
        angular.append(net.add(0, {0: 10.0 * n[0], 1: 10.0 * n[1]}, -np.dot(n, c)))
    hinges = {}

    def hinge(z):
        key = float(z)
        if key not in hinges:
            hinges[key] = net.add(0, {2: 10.0}, -key)
        return hinges[key]

    def spline(x, y):
        x, y = np.asarray(x), np.asarray(y)
        slopes = np.diff(y) / np.diff(x)
        co = {zunit: float(slopes[0])}
        bias = float(y[0] - slopes[0] * (x[0] + zshift))
        for j in range(1, len(x) - 1):
            idx = hinge(x[j])
            co[idx] = co.get(idx, 0.0) + float(slopes[j] - slopes[j - 1])
        return co, bias

    def lower(z):
        return net.add(1, {zunit: -1.0}, z + zshift)

    def upper(z):
        return net.add(1, {zunit: 1.0}, -z - zshift)

    def radial_line(r0, r1, z0, z1):
        slope = (r1 * r1 - r0 * r0) / (z1 - z0)
        return {zunit: slope}, r0 * r0 - slope * (z0 + zshift)

    def radial_out(expr):
        co, bias = expr
        out = {i: -v for i, v in co.items()}
        out[radial] = out.get(radial, 0.0) + 1.0
        return net.add(1, out, -bias)

    def radial_in(expr):
        co, bias = expr
        out = dict(co)
        out[radial] = out.get(radial, 0.0) - 1.0
        return net.add(1, out, bias)

    def gate(pairs):
        co = {}
        for idx, weight in pairs:
            co[idx] = co.get(idx, 0.0) - weight
        return net.add(2, co, 1.0)

    a2 = []
    cot = 1.0 / np.tan(2.0 * np.pi / 12.0)
    for j in range(12):
        a2.append(net.add(1, {angular[j]: 1.0, angular[(j + 6) % 12]: -1.0, angular[(j + 3) % 12]: -cot, angular[(j + 9) % 12]: -cot}))
    body_z = np.concatenate(([g['zbot'] - 0.012 * h], np.linspace(g['zbot'], g['zlid'], 22), [g['zlid'] + 0.008 * h]))
    body_r2 = np.interp(body_z, g['z'], g['radius']) ** 2
    body_r2[0] = -g['rmax'] ** 2
    body_r2[-1] = -g['rmax'] ** 2
    co, bias = spline(body_z, body_r2)
    co[radial] = -1.0
    body2 = net.add(1, co, bias)
    rz0 = g['zlid'] - 0.018 * h
    rz1 = max(g['zrim'], rz0 + 0.025 * h)
    ro0 = max(float(np.interp(rz0, g['z'], g['radius'])), g['rlid'])
    ro1 = g['rrim']
    ri0 = max(0.5 * g['rlid'], g['rlid'] - 0.012 * h)
    ri1 = max(ri0, ro1 - 0.028 * h)
    rim_violations = [radial_out(radial_line(ro0, ro1, rz0, rz1)), radial_in(radial_line(ri0, ri1, rz0, rz1)), lower(rz0), upper(rz1)]
    kz0, kz1 = g['zlid'] - 0.010 * h, g['ztop']
    knob_violations = [radial_out(radial_line(1.04 * g['rknob'], 0.97 * g['rknob'], kz0, kz1)), lower(kz0), upper(kz1)]
    handle_violations = []
    if handle is not None:
        co, bias = spline(handle['knots'], handle['low'])
        co[sunit] = co.get(sunit, 0.0) - 1.0
        handle_violations.append(net.add(1, co, bias + sshift))
        co, bias = spline(handle['knots'], handle['high'])
        co = {i: -v for i, v in co.items()}
        co[sunit] = co.get(sunit, 0.0) + 1.0
        handle_violations.append(net.add(1, co, -bias - sshift))
        handle_violations.append(net.add(1, {tp: 1.0, tm: 1.0}, -handle['hw']))
        handle_violations.extend((lower(handle['zlo']), upper(handle['zhi'])))
    head_low = lower(g['zlid'] - 0.010 * h)
    head_rad = net.add(1, {radial: 1.0}, -g['rlid'] ** 2)
    neck_bounds = [lower(g['necklo']), upper(g['neckhi'])]
    rim_color_low = lower(g['zlid'] - 0.025 * h)
    knob_side_bounds = [lower(g['zlid'] + 0.016 * h), upper(g['ztop'] - 0.021 * h)]
    foot_high = upper(g['foothi'])
    eps = 0.0035 * h
    body3 = net.add(2, {body2: 1.0})
    rim3 = gate([(rim_violations[0], 1.0 / (2.0 * g['rrim'] * eps)), (rim_violations[1], 1.0 / (2.0 * g['rrim'] * eps)), (rim_violations[2], 1.0 / eps), (rim_violations[3], 1.0 / eps)])
    knob3 = gate([(knob_violations[0], 1.0 / (2.0 * g['rknob'] * eps)), (knob_violations[1], 1.0 / eps), (knob_violations[2], 1.0 / eps)])
    handle3 = gate([(i, 1.0 / eps) for i in handle_violations]) if handle_violations else net.add(2)
    head3 = gate([(head_low, 1.0 / (0.008 * h)), (head_rad, 1.0 / (2.0 * g['rlid'] * 0.008 * h))])
    neck3 = gate([(i, 1.0 / (0.012 * h)) for i in neck_bounds])
    rim_color3 = gate([(rim_color_low, 1.0 / (0.012 * h))])
    knob_side3 = gate([(i, 1.0 / (0.010 * h)) for i in knob_side_bounds])
    foot3 = gate([(foot_high, 1.0 / (0.015 * h))])
    a3 = [net.add(2, {i: 1.0}) for i in a2]
    body4 = net.add(3, {body3: 1.0})
    rim4_density = net.add(3, {rim3: 1.0})
    knob4_density = net.add(3, {knob3: 1.0})
    handle4 = net.add(3, {handle3: 1.0})
    lid4 = net.add(3, {head3: 1.0, handle3: -1.0})
    neck4 = net.add(3, {neck3: 1.0, head3: -1.0, handle3: -1.0})
    rim4 = net.add(3, {rim_color3: 1.0, head3: -1.0, handle3: -1.0})
    knob_side4 = net.add(3, {knob_side3: 1.0, head3: 1.0}, -1.0)
    foot4 = net.add(3, {foot3: 1.0, head3: -1.0, handle3: -1.0})
    br = (g['z'] > g['foothi']) & (g['z'] < g['necklo'])
    nr = (g['z'] > g['necklo']) & (g['z'] < g['neckhi'])
    rb = float(np.median(g['radius'][br])) if np.any(br) else g['rmax']
    rn = float(np.median(g['radius'][nr])) if np.any(nr) else g['rlid']
    rb, rn = max(rb, 0.1 * h), max(rn, 0.1 * h)
    color_units = {'body': [], 'neck': [], 'rim': []}
    for a in a3:
        color_units['body'].append(net.add(3, {a: 1.0 / rb, head3: -4.0, handle3: -4.0, neck3: -4.0, rim_color3: -4.0}))
        color_units['neck'].append(net.add(3, {a: 1.0 / rn, neck3: 4.0, head3: -4.0, handle3: -4.0}, -4.0))
        color_units['rim'].append(net.add(3, {a: 1.0 / g['rrim'], rim_color3: 4.0, head3: -4.0, handle3: -4.0}, -4.0))
    state = {}
    for j in range(4):
        state['pts_linears.%d.weight' % j] = net.w[j]
        state['pts_linears.%d.bias' % j] = net.b[j]
    aw = np.zeros((1, 128), np.float32)
    aw[0, body4] = 5000.0 / (h * g['rmax'] ** 2)
    for idx in (rim4_density, knob4_density, handle4):
        aw[0, idx] = 1400.0 / h
    state['alpha_linear.weight'] = aw
    state['alpha_linear.bias'] = np.zeros(1, np.float32)
    fw = np.zeros((128, 128), np.float32)
    fb = np.zeros(128, np.float32)

    def logit(v):
        v = np.clip(np.asarray(v, dtype=np.float64), 0.015, 0.985)
        return np.log(v / (1.0 - v))

    baseline = logit(colors['body_base'])
    fb[:3] = baseline
    for name in ('body', 'neck', 'rim'):
        base = logit(colors[name + '_base'])
        for j, idx in enumerate(color_units[name]):
            fw[:3, idx] += logit(colors[name][j]) - base
    for idx, value in ((neck4, logit(colors['neck_base']) - baseline), (rim4, logit(colors['rim_base']) - baseline), (lid4, logit(colors['lid']) - baseline), (handle4, logit(colors['handle']) - baseline), (knob_side4, logit(colors['knob']) - logit(colors['lid'])), (foot4, logit(colors['foot']) - baseline)):
        fw[:3, idx] += value
    state['feature_linear.weight'] = fw
    state['feature_linear.bias'] = fb
    vw = np.zeros((64, 155), np.float32)
    rw = np.zeros((3, 64), np.float32)
    for j in range(3):
        vw[2 * j, j] = 1.0
        vw[2 * j + 1, j] = -1.0
        rw[j, 2 * j] = 1.0
        rw[j, 2 * j + 1] = -1.0
    state['views_linears.0.weight'] = vw
    state['views_linears.0.bias'] = np.zeros(64, np.float32)
    state['rgb_linear.weight'] = rw
    state['rgb_linear.bias'] = np.zeros(3, np.float32)
    return state


def build(images, cameras, intrinsics):
    images = np.asarray(images)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    if images.ndim != 4 or images.shape[-1] != 3 or len(images) != len(cameras) or len(images) != len(intrinsics):
        raise ValueError('Inconsistent image and camera arrays')
    masks, distances = _masks(images)
    lo, hi = _bounds(masks, cameras, intrinsics)
    coarse_axes = tuple(np.linspace(lo[j], hi[j], 64) for j in range(3))
    coarse = _carve(coarse_axes, distances, cameras, intrinsics)
    ids = np.argwhere(coarse)
    if not len(ids):
        raise ValueError('Empty silhouette intersection')
    for j in range(3):
        step = coarse_axes[j][1] - coarse_axes[j][0]
        lo[j] = max(lo[j], coarse_axes[j][ids[:, j].min()] - 2.0 * step)
        hi[j] = min(hi[j], coarse_axes[j][ids[:, j].max()] + 2.0 * step)
    spacing = float(np.max(hi - lo) / 176.0)
    counts = np.maximum(40, np.ceil((hi - lo) / spacing).astype(int) + 1)
    axes = tuple(np.linspace(lo[j], hi[j], int(counts[j])) for j in range(3))
    occ = _carve(axes, distances, cameras, intrinsics)
    if not np.any(occ):
        raise ValueError('Empty refined silhouette intersection')
    g = _profile(occ, axes)
    handle, direction = _handle(occ, axes, g)
    _lid_height(images, cameras, intrinsics, g, direction)
    colors = _colors(images, masks, distances, cameras, intrinsics, occ, axes, g, handle, direction)
    return _compile(g, handle, direction, colors)
