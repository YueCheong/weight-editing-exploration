import numpy as np
from scipy import ndimage as ndi


def _empty_state():
    s = {}
    for k, nin in enumerate((63, 128, 128, 128)):
        s['pts_linears.%d.weight' % k] = np.zeros((128, nin), np.float32)
        s['pts_linears.%d.bias' % k] = np.zeros(128, np.float32)
    for name, nout, nin in (('alpha_linear', 1, 128),
                            ('feature_linear', 128, 128),
                            ('views_linears.0', 64, 155),
                            ('rgb_linear', 3, 64)):
        s[name + '.weight'] = np.zeros((nout, nin), np.float32)
        s[name + '.bias'] = np.zeros(nout, np.float32)
    return s


def _project(p, camera, intrinsic):
    # Row-vector equivalent of R.T @ (world - translation).
    a = (p - camera[:3, 3]) @ camera[:3, :3]
    depth = -a[:, 2]
    den = np.maximum(depth, 1.0e-12)
    u = intrinsic[0, 0] * a[:, 0] / den + intrinsic[0, 2]
    v = -intrinsic[1, 1] * a[:, 1] / den + intrinsic[1, 2]
    return u, v, depth


def _grid(lo, hi, shape):
    axes = [np.linspace(lo[k], hi[k], int(shape[k])) for k in range(3)]
    g = np.meshgrid(*axes, indexing='ij')
    p = np.stack(g, axis=-1).reshape(-1, 3)
    return axes, p


def _carve(p, cameras, intrinsics, distances):
    ids = np.arange(len(p), dtype=np.int64)
    for k in range(len(cameras)):
        if len(ids) == 0:
            break
        u, v, depth = _project(p[ids], cameras[k], intrinsics[k])
        d = ndi.map_coordinates(distances[k], np.asarray([v, u]),
                                order=1, mode='constant', cval=-100.0,
                                prefilter=False)
        keep = (depth >= 2.0) & (depth <= 6.0) & (d >= -0.35)
        ids = ids[keep]
    return ids


def _visual_hull(images, cameras, intrinsics):
    masks = []
    distances = []
    lo = np.full(3, -np.inf)
    hi = np.full(3, np.inf)
    for k in range(len(images)):
        mask = ndi.binary_fill_holes(np.min(images[k], axis=-1) < 245)
        masks.append(mask)
        if not np.any(mask):
            raise ValueError('An input view contains no foreground.')
        sdf = (ndi.distance_transform_edt(mask) -
               ndi.distance_transform_edt(~mask)).astype(np.float32)
        distances.append(sdf)
        yy, xx = np.nonzero(mask)
        us = (float(xx.min()) - 1.0, float(xx.max()) + 1.0)
        vs = (float(yy.min()) - 1.0, float(yy.max()) + 1.0)
        corners = []
        K = intrinsics[k]
        for depth in (2.0, 6.0):
            for u in us:
                for v in vs:
                    corners.append(((u - K[0, 2]) * depth / K[0, 0],
                                    -(v - K[1, 2]) * depth / K[1, 1],
                                    -depth))
        corners = np.asarray(corners) @ cameras[k, :3, :3].T
        corners += cameras[k, :3, 3]
        lo = np.maximum(lo, corners.min(axis=0))
        hi = np.minimum(hi, corners.max(axis=0))
    if np.any(hi <= lo):
        raise ValueError('Foreground frustum bounds do not intersect.')

    coarse_shape = np.asarray((64, 64, 128))
    coarse_axes, p = _grid(lo, hi, coarse_shape)
    ids = _carve(p, cameras, intrinsics, distances)
    if len(ids) == 0:
        raise ValueError('The silhouette intersection is empty.')
    spacing = (hi - lo) / (coarse_shape - 1)
    occupied = p[ids]
    fine_lo = np.maximum(lo, occupied.min(axis=0) - 2.0 * spacing)
    fine_hi = np.minimum(hi, occupied.max(axis=0) + 2.0 * spacing)
    del occupied, p

    target_step = float(np.max(fine_hi - fine_lo)) / 288.0
    shape = np.maximum(24, np.ceil((fine_hi - fine_lo) / target_step).astype(int) + 1)
    axes, p = _grid(fine_lo, fine_hi, shape)
    ids = _carve(p, cameras, intrinsics, distances)
    if len(ids) == 0:
        raise ValueError('The fine silhouette intersection is empty.')
    volume = np.zeros(int(np.prod(shape)), dtype=bool)
    volume[ids] = True
    volume = volume.reshape(tuple(shape))
    del p, ids

    labels, count = ndi.label(volume)
    if count > 1:
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        volume = labels == int(np.argmax(sizes))
    del labels
    return axes, volume, masks, distances


def _profiles(axes, volume, count=64, sides=16):
    xs, ys, zs = axes
    step = np.asarray([a[1] - a[0] for a in axes])
    areas = volume.sum(axis=(0, 1))
    nonzero = np.flatnonzero(areas)
    k0, k1 = int(nonzero[0]), int(nonzero[-1])
    length = max(float(zs[k1] - zs[k0]), float(step[2]))

    # A capped tube's silhouette hull has a small roof above its flat rim.
    # Locate the end of the nearly full-area upper sections by a fixed rule.
    band = (zs >= zs[k1] - 0.10 * length) & (zs <= zs[k1] - 0.035 * length)
    band &= areas > 0
    if np.any(band):
        reference_area = float(np.percentile(areas[band], 65))
        full = np.flatnonzero((areas >= 0.92 * reference_area) &
                             (zs >= zs[k1] - 0.12 * length))
        if len(full):
            k1 = int(full[-1])
    volume[:, :, k1 + 1:] = False
    zlo = float(zs[k0] - 0.5 * step[2])
    zhi = float(zs[k1] + 0.5 * step[2])
    knots = np.linspace(zlo, zhi, count)
    angle = np.arange(sides, dtype=np.float64) * (2.0 * np.pi / sides)
    normals = np.column_stack((np.cos(angle), np.sin(angle)))
    support = np.zeros((count, sides), np.float64)
    center = np.zeros((count, 2), np.float64)
    available = np.flatnonzero(volume.any(axis=(0, 1)))
    pad = 0.5 * (np.abs(normals[:, 0]) * step[0] +
                 np.abs(normals[:, 1]) * step[1])
    for j, z in enumerate(knots):
        k = int(available[np.argmin(np.abs(zs[available] - z))])
        ix, iy = np.nonzero(volume[:, :, k])
        xy = np.column_stack((xs[ix], ys[iy]))
        center[j] = xy.mean(axis=0)
        support[j] = np.max(xy @ normals.T, axis=0) + pad
    # A single fixed convolution removes voxel stair steps.
    for a in (support, center):
        original = a.copy()
        a[1:-1] = (0.125 * original[:-2] + 0.75 * original[1:-1] +
                   0.125 * original[2:])
    return knots, normals, support, center, step


def _surface_observations(images, cameras, intrinsics, distances, axes, volume):
    step = np.asarray([a[1] - a[0] for a in axes])
    boundary = volume & ~ndi.binary_erosion(volume, structure=np.ones((3, 3, 3), bool))
    ijk = np.argwhere(boundary)
    p = np.column_stack([axes[k][ijk[:, k]] for k in range(3)])
    smoothed = ndi.gaussian_filter(volume.astype(np.float32), 0.9,
                                   mode='constant', cval=0.0)
    gradients = np.gradient(smoothed, *step)
    normal = -np.column_stack([g[boundary] for g in gradients]).astype(np.float64)
    normal /= np.maximum(np.sqrt(np.sum(normal * normal, axis=1, keepdims=True)), 1.0e-12)
    del smoothed, gradients, boundary
    sums = np.zeros((len(p), 3), np.float64)
    weights = np.zeros(len(p), np.float64)
    height, width = images.shape[1:3]
    tolerance = 3.0 * float(np.max(step))
    for k in range(len(images)):
        u, v, depth = _project(p, cameras[k], intrinsics[k])
        ix = np.clip(np.floor(u + 0.5).astype(np.int64), 0, width - 1)
        iy = np.clip(np.floor(v + 0.5).astype(np.int64), 0, height - 1)
        valid = ((u >= 0) & (u <= width - 1) & (v >= 0) &
                 (v <= height - 1) & (depth > 0))
        zbuffer = np.full(height * width, np.inf, np.float64)
        np.minimum.at(zbuffer, iy[valid] * width + ix[valid], depth[valid])
        zbuffer = ndi.minimum_filter(zbuffer.reshape(height, width), size=3,
                                     mode='constant', cval=np.inf)
        toward = cameras[k, :3, 3] - p
        toward /= np.maximum(np.sqrt(np.sum(toward * toward, axis=1, keepdims=True)), 1.0e-12)
        facing = np.sum(normal * toward, axis=1)
        sd = ndi.map_coordinates(distances[k], np.asarray([v, u]), order=1,
                                 mode='constant', cval=-100.0, prefilter=False)
        visible = valid & (facing > 0.12) & (sd > 1.0)
        visible &= depth <= zbuffer[iy, ix] + tolerance
        take = np.flatnonzero(visible)
        if len(take) == 0:
            continue
        w = np.minimum(facing[take], 1.0) ** 4
        w *= np.minimum(sd[take] / 3.0, 1.0)
        coords = np.asarray([v[take], u[take]])
        for channel in range(3):
            values = ndi.map_coordinates(images[k, :, :, channel], coords,
                                           output=np.float32, order=1,
                                           mode='nearest', prefilter=False) / 255.0
            sums[take, channel] += w * values
        weights[take] += w
    seen = weights > 1.0e-10
    rgb = np.zeros_like(sums)
    rgb[seen] = sums[seen] / weights[seen, None]
    return p, normal, rgb, seen


def _color_statistics(p, normal, rgb, seen, knots, centers, step,
                      images, masks, cameras, nu=9, nv=12):
    cx = np.interp(p[:, 2], knots, centers[:, 0])
    cy = np.interp(p[:, 2], knots, centers[:, 1])
    radial = p[:, :2] - np.column_stack((cx, cy))
    body = seen & ((normal[:, 2] < 0.55) |
                   (p[:, 2] < knots[-1] - 2.0 * step[2]))
    if not np.any(body):
        body = seen.copy()
    if not np.any(body):
        raise ValueError('No visible surface color observations.')

    # A brightness moment chooses a useful internal sheet direction.
    # This changes only the interpolation coordinates, not world geometry.
    luminance = rgb @ np.asarray((0.2126, 0.7152, 0.0722))
    zb = np.clip(((p[:, 2] - knots[0]) / (knots[-1] - knots[0]) * nv).astype(int), 0, nv - 1)
    totals = np.bincount(zb[body], weights=luminance[body], minlength=nv)
    counts = np.bincount(zb[body], minlength=nv)
    means = totals / np.maximum(counts, 1)
    radial_unit = radial / np.maximum(np.sqrt(np.sum(radial * radial, axis=1, keepdims=True)), 1.0e-12)
    moment = np.sum(radial_unit[body] * (luminance[body] - means[zb[body]])[:, None], axis=0)
    norm = float(np.sqrt(np.sum(moment * moment)))
    direction = moment / norm if norm > 1.0e-8 else np.asarray((1.0, 0.0))
    transverse = np.asarray((-direction[1], direction[0]))
    radius = float(np.max(np.abs(radial @ direction)) + 3.0 * np.max(step))
    radius = max(radius, float(np.max(step)))
    u = np.clip((radial @ direction + radius) * (nu - 1) / (2.0 * radius), 0, nu - 1)
    v = np.clip((p[:, 2] - knots[0]) * (nv - 1) / (knots[-1] - knots[0]), 0, nv - 1)
    side = ((radial @ transverse) >= 0).astype(int)
    ids = np.flatnonzero(body)
    ui = np.floor(u[ids]).astype(int)
    vi = np.floor(v[ids]).astype(int)
    fu, fv = u[ids] - ui, v[ids] - vi
    sums = np.zeros((2, nv, nu, 3), np.float64)
    weights = np.zeros((2, nv, nu), np.float64)
    # Fixed bilinear splatting followed by bin averages, not regression.
    for du in (0, 1):
        for dv in (0, 1):
            uu = np.minimum(ui + du, nu - 1)
            vv = np.minimum(vi + dv, nv - 1)
            w = (fu if du else 1.0 - fu) * (fv if dv else 1.0 - fv)
            key = (side[ids], vv, uu)
            np.add.at(weights, key, w)
            for c in range(3):
                np.add.at(sums[:, :, :, c], key, w * rgb[ids, c])
    table = sums / np.maximum(weights[:, :, :, None], 1.0e-12)
    fallback = np.median(rgb[body], axis=0)
    for side_id in range(2):
        valid = weights[side_id] > 1.0e-8
        if np.any(valid):
            nearest = ndi.distance_transform_edt(~valid, return_distances=False,
                                                  return_indices=True)
            filled = table[side_id][nearest[0], nearest[1]]
            table[side_id][~valid] = filled[~valid]
        else:
            table[side_id] = fallback
    table = ndi.gaussian_filter(table, sigma=(0, 0.35, 0.35, 0), mode='nearest')
    cap = seen & (normal[:, 2] > 0.75) & (p[:, 2] > knots[-1] - 3.0 * step[2])
    if np.any(cap):
        cap_rgb = np.median(rgb[cap], axis=0)
    else:
        k = int(np.argmax(cameras[:, 2, 2]))
        cap_rgb = np.median(images[k][masks[k]], axis=0) / 255.0
    return direction, transverse, radius, table, cap_rgb


def _logit(x):
    x = np.clip(x, 0.01, 0.99)
    return np.log(x) - np.log1p(-x)


def _compile(knots, normals, support, centers, step,
             direction, transverse, radius, table, cap_rgb):
    state = _empty_state()
    W0 = state['pts_linears.0.weight']
    b0 = state['pts_linears.0.bias']
    W1 = state['pts_linears.1.weight']
    b1 = state['pts_linears.1.bias']
    W2 = state['pts_linears.2.weight']
    b2 = state['pts_linears.2.bias']
    W3 = state['pts_linears.3.weight']
    b3 = state['pts_linears.3.bias']
    nk = len(knots)
    for i, z in enumerate(knots):
        W0[i, 2] = 10.0
        b0[i] = -z
    coordinates = []
    for axis in range(3):
        positive, negative = nk + 2 * axis, nk + 2 * axis + 1
        W0[positive, axis] = 10.0
        W0[negative, axis] = -10.0
        a = np.zeros(128, np.float64)
        a[positive], a[negative] = 1.0, -1.0
        coordinates.append(a)
    X, Y, Z = coordinates

    def spline(values):
        # Explicit hinge coefficients for fixed linear interpolation.
        slopes = np.diff(values) / np.diff(knots)
        a = np.zeros(128, np.float64)
        a[0] = slopes[0]
        a[1:nk - 1] = slopes[1:] - slopes[:-1]
        a[nk - 1] = -slopes[-1]
        return a, float(values[0])

    cn, cn0 = spline(centers @ direction)
    ct, ct0 = spline(centers @ transverse)
    _, nv, nu, _ = table.shape
    uf = (nu - 1) / (2.0 * radius)
    ua = uf * (direction[0] * X + direction[1] * Y - cn)
    ub = uf * (radius - cn0)
    vf = (nv - 1) / (knots[-1] - knots[0])
    va, vb = vf * Z, -vf * knots[0]
    wa = (transverse[0] * X + transverse[1] * Y - ct) / radius
    wb = -ct0 / radius
    cursor = 0

    def row(a, b):
        nonlocal cursor
        index = cursor
        cursor += 1
        if cursor > 128:
            raise ValueError('Analytic compiler exceeded layer width.')
        W1[index] = a
        b1[index] = b
        return index

    def absolute(a, b):
        return (row(a, b), row(-a, -b))

    abs_u = [absolute(ua, ub - i) for i in range(nu)]
    abs_v = [absolute(va, vb - j) for j in range(nv)]
    abs_diag = {k: absolute(ua - va, ub - vb - k)
                for k in range(-(nv - 1), nu)}
    edge = max(0.85 * float(np.max(step)), 1.0e-6)
    cap_width = 1.5 * float(np.max(step))
    planes = []
    density_rows = []
    for k, n in enumerate(normals):
        h, h0 = spline(support[:, k])
        a = n[0] * X + n[1] * Y - h
        b = -h0
        planes.append((a, b))
        density_rows.append(row(a / edge, b / edge + 1.0))
    density_rows.append(row(Z / edge, -knots[-1] / edge + 1.0))
    density_rows.append(row(-Z / edge, knots[0] / edge + 1.0))
    cap_rows = [row((a - Z) / cap_width, (b + knots[-1]) / cap_width)
                for a, b in planes]
    w_positive, w_negative = absolute(wa, wb)

    # Hexagonal nodal hats exactly interpolate the regular triangular grid.
    # H(a,b) = ReLU(1 - (|a| + |b| + |a-b|)/2).
    for j in range(nv):
        for i in range(nu):
            r = j * nu + i
            for pair in (abs_u[i], abs_v[j], abs_diag[i - j]):
                W2[r, pair[0]] -= 0.5
                W2[r, pair[1]] -= 0.5
            b2[r] = 1.0
    nh = nu * nv
    density_index, cap_index = nh, nh + 1
    wp_index, wn_index = nh + 2, nh + 3
    W2[density_index, density_rows] = -1.0
    b2[density_index] = 1.0
    W2[cap_index, cap_rows] = -1.0
    b2[cap_index] = 1.0
    W2[wp_index, w_positive] = 1.0
    W2[wn_index, w_negative] = 1.0

    logits = _logit(table)
    back = logits[0].reshape(nh, 3).T
    front = logits[1].reshape(nh, 3).T
    offset = 6.0
    gate_scale = 2000.0
    W3[0:3, :nh] = back
    b3[0:3] = offset
    W3[3:6, :nh] = front - back
    W3[3:6, wp_index] = gate_scale
    W3[3:6, wn_index] = -gate_scale
    W3[6, wp_index] = gate_scale
    W3[6, wn_index] = -gate_scale
    W3[7, density_index] = 1.0
    W3[8, cap_index] = 1.0
    state['alpha_linear.weight'][0, 7] = 64.0 / radius

    F = state['feature_linear.weight']
    fb = state['feature_linear.bias']
    for c in range(3):
        F[c, c] = 1.0
        F[c, 3 + c] = 1.0
        F[c, 6] = -1.0
    F[3, 8] = 100.0
    fb[3] = -50.0
    V = state['views_linears.0.weight']
    vbias = state['views_linears.0.bias']
    cap_logits = _logit(cap_rgb)
    for c in range(3):
        V[c, c] = 1.0
        V[3 + c, c] = -1.0
        V[3 + c, 3] = 1.0
        vbias[3 + c] = cap_logits[c] + offset
    V[6, 3] = 1.0
    R = state['rgb_linear.weight']
    for c in range(3):
        R[c, c] = 1.0
        R[c, 3 + c] = 1.0
        R[c, 6] = -1.0
    state['rgb_linear.bias'][:] = -offset
    # Direction-encoding inputs and unused positional frequencies stay zero.
    return state


def build(images, cameras, intrinsics):
    images = np.asarray(images, dtype=np.uint8)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    if images.ndim != 4 or images.shape[-1] != 3 or len(images) == 0:
        raise ValueError('Expected nonempty V x H x W x 3 images.')
    if cameras.shape != (len(images), 4, 4) or intrinsics.shape != (len(images), 3, 3):
        raise ValueError('Camera array shapes do not match the images.')
    axes, volume, masks, distances = _visual_hull(images, cameras, intrinsics)
    knots, normals, support, centers, step = _profiles(axes, volume)
    p, surface_normal, colors, seen = _surface_observations(
        images, cameras, intrinsics, distances, axes, volume)
    direction, transverse, radius, table, cap_rgb = _color_statistics(
        p, surface_normal, colors, seen, knots, centers, step,
        images, masks, cameras)
    return _compile(knots, normals, support, centers, step,
                    direction, transverse, radius, table, cap_rgb)
