import numpy as np
from scipy.ndimage import binary_closing, binary_fill_holes, binary_dilation, binary_erosion, label, distance_transform_edt, gaussian_filter


def _empty_state():
    state = {}
    for i in range(4):
        state['pts_linears.%d.weight' % i] = np.zeros((128, 63 if i == 0 else 128), np.float32)
        state['pts_linears.%d.bias' % i] = np.zeros(128, np.float32)
    for name, shape in [('alpha_linear', (1, 128)), ('feature_linear', (128, 128)), ('views_linears.0', (64, 155)), ('rgb_linear', (3, 64))]:
        state[name + '.weight'] = np.zeros(shape, np.float32)
        state[name + '.bias'] = np.zeros(shape[0], np.float32)
    return state


def _largest(mask):
    labs, count = label(mask)
    if count == 0:
        return np.zeros_like(mask, dtype=bool)
    sizes = np.bincount(labs.ravel())
    sizes[0] = 0
    return labs == int(np.argmax(sizes))


def _masks(images):
    result = []
    for image in images:
        m = np.min(image, axis=2) < 250
        m = binary_fill_holes(binary_closing(m, structure=np.ones((3, 3), bool)))
        result.append(_largest(m))
    return np.asarray(result, dtype=bool)


def _grid(lo, hi, counts):
    axes = [np.linspace(lo[k], hi[k], int(counts[k])) for k in range(3)]
    return np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1, 3)


def _carve(points, masks, cameras, intrinsics):
    h, w = masks.shape[1:]
    for v in range(len(cameras)):
        if len(points) == 0:
            break
        # Row-vector form of the rigid world-to-camera transform.
        p = (points - cameras[v, :3, 3]) @ cameras[v, :3, :3]
        depth = -p[:, 2]
        safe = np.maximum(depth, 1.e-12)
        u = intrinsics[v, 0, 0] * p[:, 0] / safe + intrinsics[v, 0, 2]
        y = -intrinsics[v, 1, 1] * p[:, 1] / safe + intrinsics[v, 1, 2]
        inside = (depth >= 2.0) & (depth <= 6.0) & (u >= 0) & (u < w - 1) & (y >= 0) & (y < h - 1)
        ids = np.flatnonzero(inside)
        keep = np.zeros(len(points), dtype=bool)
        ui = np.floor(u[ids] + 0.5).astype(np.int64)
        yi = np.floor(y[ids] + 0.5).astype(np.int64)
        keep[ids] = masks[v, yi, ui]
        points = points[keep]
    return points


def _geometry(masks, cameras, intrinsics):
    lo = np.full(3, -np.inf)
    hi = np.full(3, np.inf)
    for v, mask in enumerate(masks):
        yy, xx = np.nonzero(mask)
        if len(xx) == 0:
            return None
        us = np.array([xx.min() - 1., xx.max() + 1., xx.min() - 1., xx.max() + 1.])
        vs = np.array([yy.min() - 1., yy.min() - 1., yy.max() + 1., yy.max() + 1.])
        k = intrinsics[v]
        rays = np.stack(((us - k[0, 2]) / k[0, 0], -(vs - k[1, 2]) / k[1, 1], -np.ones(4)), axis=1)
        rays = rays @ cameras[v, :3, :3].T
        t = cameras[v, :3, 3]
        vertices = np.concatenate((t + 2.0 * rays, t + 6.0 * rays), axis=0)
        lo = np.maximum(lo, vertices.min(axis=0))
        hi = np.minimum(hi, vertices.max(axis=0))
    if not np.all(hi > lo):
        return None
    generous = np.asarray([binary_dilation(m, iterations=1) for m in masks])
    coarse_step = (hi - lo) / 60.0
    coarse = _carve(_grid(lo, hi, [61, 61, 61]), generous, cameras, intrinsics)
    if len(coarse) == 0:
        return None
    fine_lo = np.maximum(lo, coarse.min(axis=0) - 1.5 * coarse_step)
    fine_hi = np.minimum(hi, coarse.max(axis=0) + 1.5 * coarse_step)
    step = float(np.max(fine_hi - fine_lo)) / 256.0
    counts = np.maximum(25, np.ceil((fine_hi - fine_lo) / step).astype(np.int64) + 1)
    spacing = (fine_hi - fine_lo) / (counts - 1)
    points = _carve(_grid(fine_lo, fine_hi, counts), generous, cameras, intrinsics)
    if len(points) == 0:
        return None
    normals = []
    for a in (-1., 0., 1.):
        for b in (-1., 0., 1.):
            for c in (-1., 0., 1.):
                n = np.array([a, b, c])
                length = np.sqrt(np.sum(n * n))
                if length > 0:
                    normals.append(n / length)
    # Fixed additional directions resolve shallow departures from planar faces.
    for s in (-1., 1.):
        for n in (np.array([1., s * 0.04, 0.]), np.array([1., 0., s * 0.025]), np.array([0., 1., s * 0.025])):
            n = n / np.sqrt(np.sum(n * n))
            normals.extend((n, -n))
    normals = np.asarray(normals)
    bounds = np.array([np.max(points @ n) + 0.5 * np.sum(np.abs(n) * spacing) for n in normals])
    box_lo = points.min(axis=0) - 0.5 * spacing
    box_hi = points.max(axis=0) + 0.5 * spacing
    return normals, bounds, box_lo, box_hi


def _surface(points, axis, sign, normals, bounds):
    p = points.copy()
    p[:, axis] = 0.0
    low = np.full(len(p), -np.inf)
    high = np.full(len(p), np.inf)
    low_id = np.zeros(len(p), np.int64)
    high_id = np.zeros(len(p), np.int64)
    valid = np.ones(len(p), bool)
    for k, n in enumerate(normals):
        remainder = bounds[k] - p @ n
        denominator = n[axis]
        if abs(denominator) < 1.e-12:
            valid &= remainder >= -1.e-8
        elif denominator > 0:
            intersection = remainder / denominator
            take = intersection < high
            high[take] = intersection[take]
            high_id[take] = k
        else:
            intersection = remainder / denominator
            take = intersection > low
            low[take] = intersection[take]
            low_id[take] = k
    valid &= low <= high + 1.e-8
    p[:, axis] = high if sign > 0 else low
    surface_normals = normals[high_id if sign > 0 else low_id]
    return p, surface_normals, valid


def _bilinear(image, x, y):
    h, w = image.shape[:2]
    x = np.clip(np.asarray(x), 0., w - 1.000001)
    y = np.clip(np.asarray(y), 0., h - 1.000001)
    ix = np.floor(x).astype(np.int64)
    iy = np.floor(y).astype(np.int64)
    ax = (x - ix)[:, None]
    ay = (y - iy)[:, None]
    return ((1 - ax) * (1 - ay) * image[iy, ix] + ax * (1 - ay) * image[iy, ix + 1] + (1 - ax) * ay * image[iy + 1, ix] + ax * ay * image[iy + 1, ix + 1])


def _pull(points, normals, valid, axis, sign, images, masks, cameras, intrinsics, fallback):
    total = np.zeros((len(points), 3), np.float64)
    mass = np.zeros(len(points), np.float64)
    h, w = images.shape[1:3]
    for v in range(len(cameras)):
        toward_camera = cameras[v, :3, 3] - points
        distance = np.sqrt(np.sum(toward_camera * toward_camera, axis=1))
        expected_cosine = sign * toward_camera[:, axis] / np.maximum(distance, 1.e-12)
        actual_cosine = np.sum(toward_camera * normals, axis=1) / np.maximum(distance, 1.e-12)
        p = (points - cameras[v, :3, 3]) @ cameras[v, :3, :3]
        depth = -p[:, 2]
        u = intrinsics[v, 0, 0] * p[:, 0] / np.maximum(depth, 1.e-12) + intrinsics[v, 0, 2]
        y = -intrinsics[v, 1, 1] * p[:, 1] / np.maximum(depth, 1.e-12) + intrinsics[v, 1, 2]
        good = valid & (depth > 0) & (expected_cosine > 0.08) & (actual_cosine > 0.025) & (u >= 0) & (u < w - 1) & (y >= 0) & (y < h - 1)
        ids = np.flatnonzero(good)
        if len(ids) == 0:
            continue
        ix = np.floor(u[ids] + 0.5).astype(np.int64)
        iy = np.floor(y[ids] + 0.5).astype(np.int64)
        ids = ids[masks[v, iy, ix]]
        if len(ids) == 0:
            continue
        weights = expected_cosine[ids] ** 6 * np.minimum(1., actual_cosine[ids] / 0.2)
        colors = _bilinear(images[v], u[ids], y[ids]) / 255.0
        total[ids] += weights[:, None] * colors
        mass[ids] += weights
    have = mass > 1.e-12
    result = np.tile(fallback, (len(points), 1))
    result[have] = total[have] / mass[have, None]
    return result, have


def _texture(points, shape, axis, sign, geometry, images, masks, cameras, intrinsics, fallback):
    normals, bounds, _, _ = geometry
    p, n, valid = _surface(points, axis, sign, normals, bounds)
    colors, have = _pull(p, n, valid, axis, sign, images, masks, cameras, intrinsics, fallback)
    colors = colors.reshape(shape + (3,))
    have = have.reshape(shape)
    if np.any(have) and not np.all(have):
        nearest = distance_transform_edt(~have, return_distances=False, return_indices=True)
        colors = colors[nearest[0], nearest[1]]
    return colors


def _logit(rgb):
    rgb = np.clip(rgb, 0.012, 0.988)
    return np.log(rgb / (1.0 - rgb))


def _disabled():
    return np.zeros((4, 3)), np.zeros(4), False


def _panel(texture, lo, hi, nu, nv):
    h, w = texture.shape[:2]
    red = ((texture[:, :, 0] - texture[:, :, 1]) > 0.095) & ((texture[:, :, 0] - texture[:, :, 2]) > 0.12)
    trim = max(1, w // 20)
    row_fraction = red[:, trim:-trim].mean(axis=1)
    row_fraction = np.convolve(row_fraction, np.ones(3) / 3., mode='same')
    row_mask = row_fraction > 0.38
    edges = np.diff(np.concatenate(([False], row_mask, [False])).astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    band = None
    if len(starts):
        k = int(np.argmax(ends - starts))
        if ends[k] - starts[k] >= max(4, h // 20):
            r0, r1 = int(starts[k]), int(ends[k] - 1)
            columns = np.flatnonzero(red[r0:r1 + 1].mean(axis=0) > 0.20)
            if len(columns) > w // 2:
                band = (r0, r1, int(columns[0]), int(columns[-1]))
    interior = np.zeros((h, w), bool)
    interior[max(1, h // 30):-max(1, h // 30), trim:-trim] = True
    neutral = interior & ((texture.max(axis=2) - texture.min(axis=2)) < 0.15) & (texture.min(axis=2) > 0.25)
    if band is not None:
        neutral[band[0]:band[1] + 1] = False
    base = np.median(texture[neutral], axis=0) if np.any(neutral) else np.median(texture[interior], axis=0)
    base_canvas = texture.copy()
    features = [_disabled(), _disabled()]
    band_delta = np.zeros(3)
    diamond_delta = np.zeros(3)
    sy = (hi[1] - lo[1]) / (w - 1)
    sz = (hi[2] - lo[2]) / (h - 1)
    if band is not None:
        r0, r1, c0, c1 = band
        yl = lo[1] + (c0 - 0.5) * sy
        yh = lo[1] + (c1 + 0.5) * sy
        zl = lo[2] + (r0 - 0.5) * sz
        zh = lo[2] + (r1 + 0.5) * sz
        ns = np.array([[0., 1., 0.], [0., -1., 0.], [0., 0., 1.], [0., 0., -1.]])
        features[0] = (ns, np.array([yh, -yl, zh, -zl]), True)
        region = texture[r0:r1 + 1, c0:c1 + 1]
        bright = region.max(axis=2) > 0.23
        band_color = region[bright].mean(axis=0) if np.any(bright) else region.mean(axis=(0, 1))
        band_delta = _logit(band_color) - _logit(base)
        base_canvas[r0:r1 + 1, c0:c1 + 1] = base
        dark = np.zeros((h, w), bool)
        dark[r0:r1 + 1, c0:c1 + 1] = region.max(axis=2) < 0.23
        dark = _largest(dark)
        rr, cc = np.nonzero(dark)
        if len(rr) >= 8:
            cy = lo[1] + 0.5 * (cc.min() + cc.max()) * sy
            cz = lo[2] + 0.5 * (rr.min() + rr.max()) * sz
            hy = max(sy, 0.5 * (cc.max() - cc.min() + 1) * sy)
            hz = max(sz, 0.5 * (rr.max() - rr.min() + 1) * sz)
            dn, db = [], []
            for a, b in ((1., 1.), (1., -1.), (-1., 1.), (-1., -1.)):
                n = np.array([0., a / hy, b / hz])
                bound = 1.0 + a * cy / hy + b * cz / hz
                length = np.sqrt(np.sum(n * n))
                dn.append(n / length)
                db.append(bound / length)
            features[1] = (np.asarray(dn), np.asarray(db), True)
            diamond_delta = _logit(texture[dark].mean(axis=0)) - _logit(band_color)
    smooth = gaussian_filter(base_canvas, sigma=(5., 4., 0.), mode='nearest')
    uu, vv = np.meshgrid(np.linspace(0, w - 1, nu), np.linspace(0, h - 1, nv))
    samples = _bilinear(smooth, uu.ravel(), vv.ravel()).reshape(nv, nu, 3)
    residuals = np.clip(_logit(samples) - _logit(base), -2.5, 2.5)
    return base, residuals, features, band_delta, diamond_delta


def _profile_nodes(profile, count):
    smooth = gaussian_filter(profile, sigma=(2., 0.), mode='nearest')
    locations = np.linspace(0, len(profile) - 1, count)
    return np.stack([np.interp(locations, np.arange(len(profile)), smooth[:, c]) for c in range(3)], axis=1)


def build(images, cameras, intrinsics):
    images = np.asarray(images, dtype=np.uint8)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    state = _empty_state()
    masks = _masks(images)
    if not np.any(masks):
        return state
    geometry = _geometry(masks, cameras, intrinsics)
    if geometry is None:
        return state
    normals, bounds, lo, hi = geometry
    observed = images[masks]
    stride = max(1, len(observed) // 100000)
    fallback = np.median(observed[::stride], axis=0) / 255.0
    color_masks = np.asarray([binary_erosion(m, iterations=1) for m in masks])
    nu, nv = 9, 11
    y_values = np.linspace(lo[1], hi[1], 161)
    z_values = np.linspace(lo[2], hi[2], 289)
    yy, zz = np.meshgrid(y_values, z_values)
    points = np.stack((np.zeros_like(yy), yy, zz), axis=-1).reshape(-1, 3)
    panels = []
    for sign in (1, -1):
        texture = _texture(points, yy.shape, 0, sign, geometry, images, color_masks, cameras, intrinsics, fallback)
        panels.append(_panel(texture, lo, hi, nu, nv))
    side_nodes = []
    xx, zz = np.meshgrid(np.linspace(lo[0], hi[0], 33), z_values)
    points = np.stack((xx, np.zeros_like(xx), zz), axis=-1).reshape(-1, 3)
    for sign in (1, -1):
        texture = _texture(points, xx.shape, 1, sign, geometry, images, color_masks, cameras, intrinsics, fallback)
        side_nodes.append(_profile_nodes(texture[:, 4:-4].mean(axis=1), nv))
    xx, yy = np.meshgrid(np.linspace(lo[0], hi[0], 33), y_values)
    points = np.stack((xx, yy, np.zeros_like(xx)), axis=-1).reshape(-1, 3)
    top_texture = _texture(points, xx.shape, 2, 1, geometry, images, color_masks, cameras, intrinsics, fallback)
    top_nodes = _profile_nodes(top_texture[:, 4:-4].mean(axis=1), nu)
    bases = np.asarray([panels[0][0], panels[1][0], side_nodes[0].mean(axis=0), side_nodes[1].mean(axis=0), top_nodes.mean(axis=0), 0.5 * (panels[0][0] + panels[1][0])])
    base_logits = _logit(bases)

    weights = [state['pts_linears.%d.weight' % i] for i in range(4)]
    biases = [state['pts_linears.%d.bias' % i] for i in range(4)]
    next_first = 0
    def first(a, b):
        nonlocal next_first
        row = next_first
        next_first += 1
        # The first three encoded channels are world XYZ divided by ten.
        weights[0][row, :3] = 10.0 * np.asarray(a)
        biases[0][row] = b
        return row

    dy = (hi[1] - lo[1]) / (nu - 1)
    dz = (hi[2] - lo[2]) / (nv - 1)
    au = np.array([0., 1. / dy, 0.])
    av = np.array([0., 0., 1. / dz])
    bu, bv = -lo[1] / dy, -lo[2] / dz
    hu = [first(au, bu - i) for i in range(nu)]
    hv = [first(av, bv - j) for j in range(nv)]
    hd = {k: first(au - av, bu - bv - k) for k in range(-(nv - 1), nu)}
    pu = first(au, bu + 32.)
    pv = first(av, bv + 32.)
    geometry_hinges = [first(n, -b) for n, b in zip(normals, bounds)]
    face_normals = np.array([[1., 0., 0.], [-1., 0., 0.], [0., 1., 0.], [0., -1., 0.], [0., 0., 1.], [0., 0., -1.]])
    face_bounds = np.array([hi[0], -lo[0], hi[1], -lo[1], hi[2], -lo[2]])
    face_hinges = []
    for f in range(6):
        face_hinges.append([first(face_normals[g] - face_normals[f], face_bounds[f] - face_bounds[g]) for g in range(6) if g != f])
    detail_hinges = []
    detail_active = []
    for panel in panels:
        for ns, bs, active in panel[2]:
            detail_hinges.append([first(n, -b) for n, b in zip(ns, bs)])
            detail_active.append(active)
    assert next_first <= 128

    next_second = 0
    def second(b, terms):
        nonlocal next_second
        row = next_second
        next_second += 1
        biases[1][row] = b
        for col, value in terms:
            weights[1][row, col] += value
        return row

    atlas_nodes = []
    for j in range(nv):
        for i in range(nu):
            if i in (0, nu - 1) and j in (0, nv - 1):
                continue
            # Exact nodal hat for a fixed diagonal triangulation:
            # relu(1 - (abs(u-i)+abs(v-j)+abs(u-v-i+j))/2).
            row = second(1. - i - 32., [(pu, 1.), (hu[i], -1.), (hv[j], -1.), (hd[i - j], -1.)])
            atlas_nodes.append((i, j, row))
    geometry_sum = second(0., [(k, 1.) for k in geometry_hinges])
    face_penalties = [second(0., [(k, 1.) for k in hs]) for hs in face_hinges]
    detail_nodes = []
    for hs, active in zip(detail_hinges, detail_active):
        detail_nodes.append(second(1. if active else 0., [(k, -1. / 0.004) for k in hs] if active else []))
    top_hats = [second(1. - i - 32., [(pu, 1.), (hu[i], -2.)]) for i in range(nu)]
    side_hats = [second(1. - j - 32., [(pv, 1.), (hv[j], -2.)]) for j in range(nv)]
    assert next_second <= 128

    offset = 8.0
    for f in range(6):
        for channel in range(3):
            row = 3 * f + channel
            biases[2][row] = offset + base_logits[f, channel]
            if f < 2:
                panel = panels[f]
                for i, j, node in atlas_nodes:
                    weights[2][row, node] = panel[1][j, i, channel]
                weights[2][row, detail_nodes[2 * f]] = panel[3][channel]
                weights[2][row, detail_nodes[2 * f + 1]] = panel[4][channel]
            elif f in (2, 3):
                residual = _logit(side_nodes[f - 2]) - base_logits[f]
                for j, node in enumerate(side_hats):
                    weights[2][row, node] = residual[j, channel]
            elif f == 4:
                residual = _logit(top_nodes) - base_logits[f]
                for i, node in enumerate(top_hats):
                    weights[2][row, node] = residual[i, channel]
        weights[2][18 + f, face_penalties[f]] = 1.0
    density = 200.0
    biases[2][24] = density
    weights[2][24, geometry_sum] = -density / 0.0015

    # Select the nearest physical face; only a narrow edge transition blends.
    for f in range(6):
        for channel in range(3):
            row = 3 * f + channel
            weights[3][row, row] = 1.0
            weights[3][row, 18 + f] = -25000.0
    weights[3][18, 24] = 1.0
    state['alpha_linear.weight'][0, 18] = 1.0
    for k in range(18):
        state['feature_linear.weight'][k, k] = 1.0
    for channel in range(3):
        for f in range(6):
            state['views_linears.0.weight'][channel, 3 * f + channel] = 1.0
        state['rgb_linear.weight'][channel, channel] = 1.0
        state['rgb_linear.bias'][channel] = -offset
    # Direction-encoding weights remain zero; all runtime information is here.
    return state
