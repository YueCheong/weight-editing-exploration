import numpy as np
from scipy.ndimage import binary_closing, binary_fill_holes, label, distance_transform_edt, map_coordinates, median_filter


def _state():
    out = {}
    for i in range(4):
        out['pts_linears.%d.weight' % i] = np.zeros((128, 63 if i == 0 else 128), np.float32)
        out['pts_linears.%d.bias' % i] = np.zeros(128, np.float32)
    for name, shape in [('alpha_linear', (1, 128)),
                        ('feature_linear', (128, 128)),
                        ('views_linears.0', (64, 155)),
                        ('rgb_linear', (3, 64))]:
        out[name + '.weight'] = np.zeros(shape, np.float32)
        out[name + '.bias'] = np.zeros(shape[0], np.float32)
    return out


def _horizontal_basis(p, ids=None):
    if ids is None:
        x = p[:, 0] - np.mean(p[:, 0])
        y = p[:, 1] - np.mean(p[:, 1])
    else:
        count = np.bincount(ids)
        den = np.maximum(count, 1)
        mx = np.bincount(ids, weights=p[:, 0], minlength=len(count)) / den
        my = np.bincount(ids, weights=p[:, 1], minlength=len(count)) / den
        x = p[:, 0] - mx[ids]
        y = p[:, 1] - my[ids]
    xx = np.sum(x * x)
    yy = np.sum(y * y)
    xy = np.sum(x * y)
    angle = 0.5 * np.arctan2(2.0 * xy, xx - yy)
    b = np.array([np.cos(angle), np.sin(angle), 0.0])
    a = np.array([-b[1], b[0], 0.0])
    return a, b


def _carve(p, ids, cameras, intrinsics, distances, order, radius):
    for i in order:
        if len(p) == 0:
            break
        pc = (p - cameras[i, :3, 3]) @ cameras[i, :3, :3]
        depth = -pc[:, 2]
        safe = np.maximum(depth, 1.0e-8)
        fx = intrinsics[i, 0, 0]
        fy = intrinsics[i, 1, 1]
        u = fx * pc[:, 0] / safe + intrinsics[i, 0, 2]
        v = -fy * pc[:, 1] / safe + intrinsics[i, 1, 2]
        sd = map_coordinates(distances[i], [v, u], order=1,
                             mode='constant', cval=-10000.0, prefilter=False)
        if radius > 0.0:
            perspective = np.sqrt(1.0 + (pc[:, 0] ** 2 + pc[:, 1] ** 2) / safe ** 2)
            tolerance = 0.35 + max(fx, fy) * radius * perspective / np.maximum(depth - radius, 0.01)
        else:
            tolerance = 0.30
        keep = (depth >= 2.0 - radius) & (depth <= 6.0 + radius) & (sd >= -tolerance)
        p = p[keep]
        if ids is not None:
            ids = ids[keep]
    return p, ids


def _supports(p, ids, normals, nz):
    result = np.full((nz, len(normals)), -np.inf, np.float64)
    for j, normal in enumerate(normals):
        np.maximum.at(result[:, j], ids, p @ normal)
    return result


def _colors(images, cameras, intrinsics, distances, order, view_medians,
            parts, a, b, hz, base_color):
    n = len(parts)
    points, normals, labels = [], [], []
    for side in range(2):
        normal = a if side == 0 else -a
        for j, part in enumerate(parts):
            z0, z1 = part['z0'], part['z1']
            dz = z1 - z0
            ca = part['normals'] @ a
            cb = part['normals'] @ b
            inset = min(2.0 * hz, 0.18 * dz)
            for iz in range(2):
                zbase = z0 + inset if iz == 0 else z1 - inset
                for iv in range(2):
                    target = ((side * n + j) * 2 + iz) * 2 + iv
                    vbase = part['v0'] if iv == 0 else part['v1']
                    for zj in (-0.45, 0.0, 0.45):
                        z = np.clip(zbase + zj * hz, z0 + 0.1 * dz, z1 - 0.1 * dz)
                        t = (z - z0) / dz
                        support = (1.0 - t) * part['s0'] + t * part['s1']
                        vmin, vmax = -support[6], support[2]
                        width = max(vmax - vmin, 1.0e-5)
                        for vj in (-0.035, 0.0, 0.035):
                            v = np.clip(vbase + vj * width,
                                        vmin + 0.10 * width, vmax - 0.10 * width)
                            positive = ca > 1.0e-9
                            negative = ca < -1.0e-9
                            upper = np.min((support[positive] - cb[positive] * v) / ca[positive])
                            lower = np.max((support[negative] - cb[negative] * v) / ca[negative])
                            if upper < lower:
                                lower, upper = -support[4], support[0]
                            if side == 0:
                                u = upper - 0.04 * (upper - lower)
                            else:
                                u = lower + 0.04 * (upper - lower)
                            point = a * u + b * v
                            point[2] = z
                            points.append(point)
                            normals.append(normal)
                            labels.append(target)
    points = np.asarray(points, np.float64)
    normals = np.asarray(normals, np.float64)
    labels = np.asarray(labels, np.int32)
    count = n * 8
    weight_sum = np.zeros(count, np.float64)
    color_sum = np.zeros((count, 3), np.float64)
    for i in order:
        towards_camera = cameras[i, :3, 3] - points
        length = np.sqrt(np.sum(towards_camera * towards_camera, axis=1))
        facing = np.sum(towards_camera * normals, axis=1) / np.maximum(length, 1.0e-8)
        pc = (points - cameras[i, :3, 3]) @ cameras[i, :3, :3]
        depth = -pc[:, 2]
        safe = np.maximum(depth, 1.0e-8)
        u = intrinsics[i, 0, 0] * pc[:, 0] / safe + intrinsics[i, 0, 2]
        v = -intrinsics[i, 1, 1] * pc[:, 1] / safe + intrinsics[i, 1, 2]
        sd = map_coordinates(distances[i], [v, u], order=1,
                             mode='constant', cval=-10000.0, prefilter=False)
        weights = np.maximum(facing, 0.0) ** 6
        weights *= np.clip((sd - 0.8) / 2.0, 0.0, 1.0)
        weights *= (depth > 2.0) & (depth < 6.0)
        rgb = np.empty((len(points), 3), np.float64)
        for c in range(3):
            rgb[:, c] = map_coordinates(images[i, :, :, c].astype(np.float32),
                                         [v, u], order=1, mode='constant',
                                         cval=255.0, prefilter=False) / 255.0
        np.add.at(weight_sum, labels, weights)
        np.add.at(color_sum, labels, weights[:, None] * rgb)
    center = np.mean(points, axis=0)
    directions = cameras[:, :3, 3] - center
    directions /= np.maximum(np.sqrt(np.sum(directions * directions, axis=1))[:, None], 1.0e-8)
    fallback = []
    for normal in (a, -a):
        weights = np.maximum(directions @ normal, 0.0) ** 6
        allowed = np.zeros(len(cameras), np.float64)
        allowed[order] = 1.0
        weights *= allowed
        if np.sum(weights) > 1.0e-10:
            fallback.append(np.sum(weights[:, None] * view_medians, axis=0) / np.sum(weights))
        else:
            fallback.append(base_color)
    valid = weight_sum > 1.0e-10
    result = np.zeros((count, 3), np.float64)
    result[valid] = color_sum[valid] / weight_sum[valid, None]
    for i in np.flatnonzero(~valid):
        if valid[i ^ 2]:
            result[i] = result[i ^ 2]
        elif valid[i ^ 1]:
            result[i] = result[i ^ 1]
        else:
            result[i] = fallback[i // (4 * n)]
    return np.clip(result.reshape(2, n, 2, 2, 3), 0.012, 0.94)


def build(images, cameras, intrinsics):
    images = np.asarray(images, dtype=np.uint8)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    state = _state()
    nv = len(images)
    distances = [None] * nv
    areas = np.zeros(nv, np.int64)
    view_medians = np.full((nv, 3), 0.15, np.float64)
    pool = []
    lower = np.full(3, -np.inf)
    upper = np.full(3, np.inf)
    valid_views = []

    # Bounding boxes of truncated silhouette cones give conservative world bounds.
    for i in range(nv):
        mask = np.min(images[i], axis=2) < 220
        mask = binary_closing(mask, structure=np.ones((3, 3), bool))
        components, number = label(mask)
        if number == 0:
            continue
        sizes = np.bincount(components.ravel())
        sizes[0] = 0
        mask = binary_fill_holes(components == np.argmax(sizes))
        areas[i] = np.count_nonzero(mask)
        sd = distance_transform_edt(mask) - distance_transform_edt(~mask)
        distances[i] = sd.astype(np.float32)
        valid_views.append(i)
        core = sd > 2.0
        pixels = images[i][core if np.any(core) else mask]
        view_medians[i] = np.median(pixels, axis=0) / 255.0
        pool.append(pixels[::max(1, len(pixels) // 2048)].astype(np.float64) / 255.0)
        vv, uu = np.nonzero(mask)
        corners = np.array([[uu.min() - 1.0, vv.min() - 1.0],
                            [uu.min() - 1.0, vv.max() + 1.0],
                            [uu.max() + 1.0, vv.min() - 1.0],
                            [uu.max() + 1.0, vv.max() + 1.0]])
        local = np.empty((4, 3), np.float64)
        local[:, 0] = (corners[:, 0] - intrinsics[i, 0, 2]) / intrinsics[i, 0, 0]
        local[:, 1] = -(corners[:, 1] - intrinsics[i, 1, 2]) / intrinsics[i, 1, 1]
        local[:, 2] = -1.0
        rays = local @ cameras[i, :3, :3].T
        vertices = np.concatenate([cameras[i, :3, 3] + 2.0 * rays,
                                   cameras[i, :3, 3] + 6.0 * rays], axis=0)
        lower = np.maximum(lower, np.min(vertices, axis=0))
        upper = np.minimum(upper, np.max(vertices, axis=0))
    if not valid_views or np.any(upper <= lower):
        return state
    order = np.asarray(sorted(valid_views, key=lambda i: (areas[i], i)), np.int32)
    base_color = np.clip(np.quantile(np.concatenate(pool, axis=0), 0.35, axis=0), 0.025, 0.8)

    # The first grid only establishes tighter bounds and a transverse sampling basis.
    cell = (upper - lower) / 72.0
    axes = [lower[k] + (np.arange(72) + 0.5) * cell[k] for k in range(3)]
    coarse = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1, 3)
    radius = 0.5 * np.sqrt(np.sum(cell * cell))
    coarse, _ = _carve(coarse, None, cameras, intrinsics, distances, order, radius)
    if len(coarse) == 0:
        return state
    grid_a, grid_b = _horizontal_basis(coarse)
    ucoarse, vcoarse = coarse @ grid_a, coarse @ grid_b
    umin, umax = ucoarse.min() - radius, ucoarse.max() + radius
    vmin, vmax = vcoarse.min() - radius, vcoarse.max() + radius
    zmin, zmax = coarse[:, 2].min() - radius, coarse[:, 2].max() + radius
    nz = 560
    hz = (zmax - zmin) / nz
    target_spacing = max(0.85 * hz, 1.0e-5)
    nu = int(np.clip(np.ceil((umax - umin) / target_spacing), 8, 256))
    nw = int(np.clip(np.ceil((vmax - vmin) / target_spacing), 8, 384))
    du, dv = (umax - umin) / nu, (vmax - vmin) / nw
    us = umin + (np.arange(nu) + 0.5) * du
    vs = vmin + (np.arange(nw) + 0.5) * dv
    zs = zmin + (np.arange(nz) + 0.5) * hz
    uu, vv = np.meshgrid(us, vs, indexing='ij')
    transverse = uu.ravel()[:, None] * grid_a + vv.ravel()[:, None] * grid_b
    chunks, index_chunks = [], []
    for start in range(0, nz, 16):
        end = min(start + 16, nz)
        p = np.broadcast_to(transverse, (end - start,) + transverse.shape).copy()
        p[:, :, 2] = zs[start:end, None]
        p = p.reshape(-1, 3)
        ids = np.repeat(np.arange(start, end, dtype=np.int32), len(transverse))
        p, ids = _carve(p, ids, cameras, intrinsics, distances, order, 0.0)
        if len(p):
            chunks.append(p.astype(np.float32))
            index_chunks.append(ids)
    if chunks:
        points = np.concatenate(chunks, axis=0).astype(np.float64)
        ids = np.concatenate(index_chunks)
    else:
        points = coarse
        ids = np.clip(((points[:, 2] - zmin) / hz).astype(np.int32), 0, nz - 1)
    counts = np.bincount(ids, minlength=nz)
    occupied = np.flatnonzero(counts)
    if len(occupied) < 8:
        return state
    first, last = int(occupied[0]), int(occupied[-1])

    # Locate the abrupt transition in transverse width using a direct image-derived statistic.
    basic = _supports(points, ids, np.stack([grid_a, grid_b, -grid_a, -grid_b]), nz)
    width = np.interp(np.arange(nz), occupied, basic[occupied, 1] + basic[occupied, 3])
    width = median_filter(width, size=5, mode='nearest')
    ilo = first + max(1, int(0.15 * (last - first)))
    ihi = min(last - 2, first + int(0.80 * (last - first)))
    if ihi < ilo:
        return state
    change = width[ilo + 1:ihi + 2] - width[ilo:ihi + 1]
    split_index = ilo + int(np.argmax(change))
    split_z = 0.5 * (zs[split_index] + zs[split_index + 1])
    bottom, top = zs[first] - 0.5 * hz, zs[last] + 0.5 * hz

    # Within-slice moments remove any effect of the centerline moving with height.
    upper_points = ids > split_index
    a, b = _horizontal_basis(points[upper_points], ids[upper_points])
    if np.dot(b, grid_b) < 0.0:
        a, b = -a, -b
    axis_normals = np.stack([a, b, -a, -b])
    parts = []
    for group in range(2):
        take = ids <= split_index if group == 0 else ids > split_index
        pp, ii = points[take], ids[take]
        rows = np.flatnonzero(np.bincount(ii, minlength=nz))
        bounds = _supports(pp, ii, axis_normals, nz)
        ru = max(0.5 * np.median(bounds[rows, 0] + bounds[rows, 2]), 0.5 * min(du, dv))
        rv = max(0.5 * np.median(bounds[rows, 1] + bounds[rows, 3]), 0.5 * min(du, dv))
        angle = np.arange(8) * (np.pi / 4.0)
        normals = np.cos(angle)[:, None] * a / ru + np.sin(angle)[:, None] * b / rv
        normals /= np.sqrt(np.sum(normals * normals, axis=1))[:, None]
        support = _supports(pp, ii, normals, nz)
        padding = 0.35 * (du * np.abs(normals @ grid_a) + dv * np.abs(normals @ grid_b))
        values = median_filter(support[rows], size=(3, 1), mode='nearest') + padding
        if group == 0:
            knots = np.linspace(bottom, split_z, 5)
        else:
            fractions = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, 9)))
            knots = split_z + (top - split_z) * fractions
        sections = np.stack([np.interp(knots, zs[rows], values[:, k]) for k in range(8)], axis=1)
        for j in range(len(knots) - 1):
            s0, s1 = sections[j], sections[j + 1]
            low_v = -0.5 * (s0[6] + s1[6])
            high_v = 0.5 * (s0[2] + s1[2])
            width_v = max(high_v - low_v, 1.0e-4)
            parts.append({'z0': float(knots[j]), 'z1': float(knots[j + 1]),
                          's0': s0, 's1': s1, 'normals': normals,
                          'v0': low_v + 0.18 * width_v,
                          'v1': low_v + 0.82 * width_v})

    colors = _colors(images, cameras, intrinsics, distances, order,
                     view_medians, parts, a, b, hz, base_color)
    logits = np.log(colors / (1.0 - colors))
    base_logit = np.log(base_color / (1.0 - base_color))
    W = [state['pts_linears.%d.weight' % i] for i in range(4)]
    B = [state['pts_linears.%d.bias' % i] for i in range(4)]
    n = len(parts)
    z_channel, v_channel = 120, 121
    z_offset = 2.0 + max(abs(bottom), abs(top))
    v_offset = 2.0 + np.max(np.abs(points @ b))
    W[0][z_channel, 2] = 10.0
    B[0][z_channel] = z_offset
    W[0][v_channel, :3] = 10.0 * b
    B[0][v_channel] = v_offset
    epsilon = max(0.001, 0.30 * hz)

    # Each solid uses eight transverse planes and two height caps.
    for j, part in enumerate(parts):
        z0, z1 = part['z0'], part['z1']
        dz = z1 - z0
        slopes = (part['s1'] - part['s0']) / dz
        planes = []
        for k in range(8):
            normal = part['normals'][k].copy()
            normal[2] = -slopes[k]
            offset = part['s0'][k] - slopes[k] * z0
            planes.append((normal, offset))
        planes.append((np.array([0.0, 0.0, -1.0]), -z0))
        planes.append((np.array([0.0, 0.0, 1.0]), z1))
        for k, (normal, offset) in enumerate(planes):
            length = np.sqrt(np.dot(normal, normal))
            row = 10 * j + k
            W[0][row, :3] = 10.0 * normal / length
            B[0][row] = -offset / length
            W[1][j, row] = -1.0 / epsilon
        B[1][j] = 1.0

        # Clamped coordinates for fixed triangular interpolation on each section.
        t0, t1 = n + 2 * j, n + 2 * j + 1
        w0, w1 = 3 * n + 2 * j, 3 * n + 2 * j + 1
        W[1][t0, z_channel] = W[1][t1, z_channel] = 1.0 / dz
        B[1][t0] = -(z0 + z_offset) / dz
        B[1][t1] = -(z1 + z_offset) / dz
        dw = part['v1'] - part['v0']
        W[1][w0, v_channel] = W[1][w1, v_channel] = 1.0 / dw
        B[1][w0] = -(part['v0'] + v_offset) / dw
        B[1][w1] = -(part['v1'] + v_offset) / dw
        W[2][j, j] = 1.0
        W[2][n + j, t0] = 1.0
        W[2][n + j, t1] = -1.0
        W[2][2 * n + j, w0] = 1.0
        W[2][2 * n + j, w1] = -1.0
        W[3][j, j] = 1.0
        W[3][n + j, n + j] = 1.0
        W[3][n + j, j] = 1.0
        B[3][n + j] = -1.0
        W[3][2 * n + j, 2 * n + j] = 1.0
        W[3][2 * n + j, j] = 1.0
        B[3][2 * n + j] = -1.0
        W[3][3 * n + j, 2 * n + j] = 1.0
        W[3][3 * n + j, n + j] = -1.0
        W[3][3 * n + j, j] = 1.0
        B[3][3 * n + j] = -1.0
    state['alpha_linear.weight'][0, :n] = 800.0

    # Exact affine coefficients of the two triangles joining four observed colors.
    features = state['feature_linear.weight']
    for side in range(2):
        for j in range(n):
            c00 = logits[side, j, 0, 0]
            c01 = logits[side, j, 0, 1]
            c10 = logits[side, j, 1, 0]
            c11 = logits[side, j, 1, 1]
            for c in range(3):
                row = 3 * side + c
                features[row, j] = c00[c] - base_logit[c]
                features[row, n + j] = c10[c] - c00[c]
                features[row, 2 * n + j] = c11[c] - c10[c]
                features[row, 3 * n + j] = c01[c] + c10[c] - c00[c] - c11[c]

    # Input directions point towards the scene, so outgoing directions have the opposite sign.
    margin = 1.0 + float(np.max(np.abs(logits - base_logit)))
    strength = 8.0 * margin
    vw = state['views_linears.0.weight']
    vb = state['views_linears.0.bias']
    outgoing_axis = -a
    for c in range(3):
        vw[c, c] = 1.0
        vw[c, 128:131] = strength * outgoing_axis
        vb[c] = -margin
        vw[3 + c, 3 + c] = 1.0
        vw[3 + c, 128:131] = -strength * outgoing_axis
        vb[3 + c] = -margin
    vw[6, 128:131] = strength * outgoing_axis
    vw[7, 128:131] = -strength * outgoing_axis
    vb[6:8] = -margin
    for c in range(3):
        state['rgb_linear.weight'][c, c] = 1.0
        state['rgb_linear.weight'][c, 3 + c] = 1.0
        state['rgb_linear.weight'][c, 6:8] = -1.0
    state['rgb_linear.bias'][:] = base_logit
    return {name: np.ascontiguousarray(value, dtype=np.float32) for name, value in state.items()}
