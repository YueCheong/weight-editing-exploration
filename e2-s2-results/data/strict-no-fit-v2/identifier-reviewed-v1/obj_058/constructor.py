import numpy as np
import scipy.ndimage as ndi


def _empty_weights():
    w = {}
    for i in range(4):
        w['pts_linears.%d.weight' % i] = np.zeros((128, 63 if i == 0 else 128), dtype=np.float32)
        w['pts_linears.%d.bias' % i] = np.zeros(128, dtype=np.float32)
    for name, shape in [('alpha_linear', (1, 128)), ('feature_linear', (128, 128)), ('views_linears.0', (64, 155)), ('rgb_linear', (3, 64))]:
        w[name + '.weight'] = np.zeros(shape, dtype=np.float32)
        w[name + '.bias'] = np.zeros(shape[0], dtype=np.float32)
    return w


def _project(p, camera, intrinsic):
    # Row-vector form of R.T @ (p - t); no matrix inversion.
    c = (p - camera[:3, 3]) @ camera[:3, :3]
    depth = -c[:, 2]
    safe = np.where(np.abs(depth) > 1e-12, depth, 1e-12)
    u = intrinsic[0, 0] * c[:, 0] / safe + intrinsic[0, 2]
    v = intrinsic[1, 2] - intrinsic[1, 1] * c[:, 1] / safe
    return u, v, depth


def _axes(lo, hi, resolution):
    spacing = float(np.max(hi - lo)) / float(resolution)
    return [np.linspace(lo[j], hi[j], max(5, int(np.ceil((hi[j] - lo[j]) / spacing)) + 1)) for j in range(3)]


def _points(mask, axes):
    ijk = np.argwhere(mask)
    return np.column_stack([axes[j][ijk[:, j]] for j in range(3)])


def _carve(axes, signed_masks, cameras, intrinsics):
    shape = tuple(len(a) for a in axes)
    p = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1, 3)
    active = np.arange(len(p))
    for sdf, camera, intrinsic in zip(signed_masks, cameras, intrinsics):
        if len(active) == 0:
            break
        u, v, depth = _project(p[active], camera, intrinsic)
        inside = ndi.map_coordinates(sdf, np.vstack((v, u)), order=1, mode='constant', cval=-1000000.0, prefilter=False)
        keep = (inside >= 0.0) & (depth >= 2.0) & (depth <= 6.0)
        active = active[keep]
    result = np.zeros(len(p), dtype=bool)
    result[active] = True
    return result.reshape(shape)


def _support_directions():
    directions = []
    for j in range(3):
        e = np.zeros(3)
        e[j] = 1.0
        directions.extend([e, -e])
    golden_angle = np.pi * (3.0 - np.sqrt(5.0))
    for i in range(29):
        z = (i + 0.5) / 29.0
        angle = golden_angle * i
        r = np.sqrt(1.0 - z * z)
        d = np.array([r * np.cos(angle), r * np.sin(angle), z])
        directions.extend([d, -d])
    return np.asarray(directions)


def _surface_color_samples(occ, axes, thin, wide, long_axis, grid_w, grid_l, images, raw_masks, cameras, intrinsics):
    steps = np.array([a[1] - a[0] for a in axes])
    volume = np.transpose(occ, (thin, wide, long_axis))
    good = volume.any(axis=0)
    first = np.argmax(volume, axis=0)
    last = volume.shape[0] - 1 - np.argmax(volume[::-1], axis=0)
    low = axes[thin][first]
    high = axes[thin][last]
    nearest = ndi.distance_transform_edt(~good, return_distances=False, return_indices=True)
    low_filled = low[nearest[0], nearest[1]]
    high_filled = high[nearest[0], nearest[1]]
    mid = float(np.median(0.5 * (low[good] + high[good])))
    sample_points = []
    sample_normals = []
    signs = []
    for sign, field in [(-1.0, low_filled), (1.0, high_filled)]:
        smooth = ndi.gaussian_filter(field, 1.2, mode='nearest')
        dw, dl = np.gradient(smooth, steps[wide], steps[long_axis])
        for a in grid_w:
            for b in grid_l:
                iw = int(np.clip(np.rint((a - axes[wide][0]) / steps[wide]), 0, len(axes[wide]) - 1))
                il = int(np.clip(np.rint((b - axes[long_axis][0]) / steps[long_axis]), 0, len(axes[long_axis]) - 1))
                iw, il = int(nearest[0, iw, il]), int(nearest[1, iw, il])
                p = np.zeros(3)
                p[thin] = field[iw, il] + sign * 0.25 * steps[thin]
                p[wide] = axes[wide][iw]
                p[long_axis] = axes[long_axis][il]
                n = np.zeros(3)
                n[thin] = sign
                n[wide] = -sign * np.clip(dw[iw, il], -8.0, 8.0)
                n[long_axis] = -sign * np.clip(dl[iw, il], -8.0, 8.0)
                n /= np.sqrt(np.sum(n * n))
                sample_points.append(p)
                sample_normals.append(n)
                signs.append(sign)
    p = np.asarray(sample_points)
    normals = np.asarray(sample_normals)
    signs = np.asarray(signs)
    boundary = occ & ~ndi.binary_erosion(occ)
    surface = _points(boundary, axes)
    center = 0.5 * (surface.min(axis=0) + surface.max(axis=0))
    sums = np.zeros((len(p), 3))
    masses = np.zeros(len(p))
    fallback_sum = np.zeros((2, 3))
    fallback_mass = np.zeros(2)
    color_pool = []
    height, width = images.shape[1:3]
    for image, raw, camera, intrinsic in zip(images, raw_masks, cameras, intrinsics):
        rgb = image.astype(np.float64) / 255.0
        pixels = rgb[raw]
        mean_color = np.mean(pixels, axis=0)
        color_pool.append(pixels[::31])
        outward = camera[:3, 3] - center
        outward /= max(float(np.sqrt(np.sum(outward * outward))), 1e-12)
        for side, sign in enumerate((-1.0, 1.0)):
            mass = max(sign * outward[thin], 0.0) ** 6
            fallback_sum[side] += mass * mean_color
            fallback_mass[side] += mass
        coverage = ndi.gaussian_filter(raw.astype(np.float64), 1.4, mode='nearest')
        filtered = ndi.gaussian_filter(rgb * raw[..., None], (1.4, 1.4, 0.0), mode='nearest')
        filtered /= np.maximum(coverage[..., None], 1e-8)
        su, sv, sd = _project(surface, camera, intrinsic)
        ui = np.rint(su).astype(np.int64)
        vi = np.rint(sv).astype(np.int64)
        valid = (ui >= 0) & (ui < width) & (vi >= 0) & (vi < height) & (sd > 0.0)
        zbuffer = np.full((height, width), np.inf, dtype=np.float32)
        np.minimum.at(zbuffer, (vi[valid], ui[valid]), sd[valid].astype(np.float32))
        zbuffer = ndi.minimum_filter(zbuffer, size=3, mode='constant', cval=np.inf)
        u, v, depth = _project(p, camera, intrinsic)
        ui = np.clip(np.rint(u).astype(np.int64), 0, width - 1)
        vi = np.clip(np.rint(v).astype(np.int64), 0, height - 1)
        coords = np.vstack((v, u))
        coverage_at = ndi.map_coordinates(coverage, coords, order=1, mode='constant', cval=0.0, prefilter=False)
        visible = (u >= 0.0) & (u <= width - 1) & (v >= 0.0) & (v <= height - 1)
        visible &= (depth >= 2.0) & (depth <= 6.0)
        visible &= depth <= zbuffer[vi, ui] + 2.7 * float(np.max(steps))
        visible &= coverage_at > 0.55
        toward = camera[:3, 3] - p
        toward /= np.maximum(np.sqrt(np.sum(toward * toward, axis=1))[:, None], 1e-12)
        incidence = np.maximum(np.sum(toward * normals, axis=1), 0.0)
        facing = np.maximum(signs * toward[:, thin], 0.0)
        weight = incidence ** 4 * facing ** 2 * visible
        sampled = np.column_stack([ndi.map_coordinates(filtered[:, :, c], coords, order=1, mode='constant', cval=0.0, prefilter=False) for c in range(3)])
        sums += weight[:, None] * sampled
        masses += weight
    pooled = np.concatenate(color_pool, axis=0)
    global_color = np.median(pooled, axis=0)
    fallback = np.empty((2, 3))
    for side in range(2):
        fallback[side] = fallback_sum[side] / fallback_mass[side] if fallback_mass[side] > 1e-12 else global_color
    node_count = len(grid_w) * len(grid_l)
    defaults = np.repeat(fallback, node_count, axis=0)
    colors = defaults.copy()
    valid = masses > 1e-12
    colors[valid] = sums[valid] / masses[valid, None]
    base_color = np.quantile(pooled, 0.18, axis=0)
    return colors[:node_count], colors[node_count:], base_color, mid


def build(images, cameras, intrinsics):
    images = np.asarray(images, dtype=np.uint8)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    w = _empty_weights()
    raw_masks = []
    signed_masks = []
    lower_bounds = []
    upper_bounds = []
    for image, camera, intrinsic in zip(images, cameras, intrinsics):
        raw = np.min(image, axis=2) < 246
        if not np.any(raw):
            w['rgb_linear.bias'][:] = 8.0
            return w
        mask = ndi.binary_fill_holes(raw)
        raw_masks.append(raw)
        sdf = ndi.distance_transform_edt(mask) - ndi.distance_transform_edt(~mask)
        signed_masks.append(sdf.astype(np.float32))
        vv, uu = np.nonzero(mask)
        corners = []
        for depth in (2.0, 6.0):
            for u in (float(uu.min()) - 0.75, float(uu.max()) + 0.75):
                for v in (float(vv.min()) - 0.75, float(vv.max()) + 0.75):
                    local = np.array([(u - intrinsic[0, 2]) * depth / intrinsic[0, 0], -(v - intrinsic[1, 2]) * depth / intrinsic[1, 1], -depth])
                    corners.append(camera[:3, :3] @ local + camera[:3, 3])
        corners = np.asarray(corners)
        lower_bounds.append(corners.min(axis=0))
        upper_bounds.append(corners.max(axis=0))
    if len(raw_masks) == 0:
        return w
    lo = np.max(np.asarray(lower_bounds), axis=0)
    hi = np.min(np.asarray(upper_bounds), axis=0)
    if np.any(hi <= lo):
        return w
    coarse_axes = _axes(lo, hi, 64)
    coarse = _carve(coarse_axes, signed_masks, cameras, intrinsics)
    if np.any(coarse):
        coarse_points = _points(coarse, coarse_axes)
        coarse_steps = np.array([a[1] - a[0] for a in coarse_axes])
        fine_lo = np.maximum(lo, coarse_points.min(axis=0) - 3.0 * coarse_steps)
        fine_hi = np.minimum(hi, coarse_points.max(axis=0) + 3.0 * coarse_steps)
    else:
        fine_lo, fine_hi = lo, hi
    axes = _axes(fine_lo, fine_hi, 180)
    occ = _carve(axes, signed_masks, cameras, intrinsics)
    if not np.any(occ):
        return w
    labels, count = ndi.label(occ)
    if count > 1:
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        occ = labels == int(np.argmax(sizes))
    steps = np.array([a[1] - a[0] for a in axes])
    occupied_points = _points(occ, axes)
    obj_lo = occupied_points.min(axis=0) - 0.5 * steps
    obj_hi = occupied_points.max(axis=0) + 0.5 * steps
    span = obj_hi - obj_lo
    thin = int(np.argmin(span))
    other = [j for j in range(3) if j != thin]
    wide, long_axis = sorted(other, key=lambda j: (span[j], j))
    scale = float(np.max(span))
    radius = min(0.025 * scale, 0.22 * float(np.min(span)))
    eroded = ndi.distance_transform_edt(occ, sampling=steps) > radius
    if np.any(eroded):
        opened = occ & (ndi.distance_transform_edt(~eroded, sampling=steps) <= radius)
    else:
        opened = occ.copy()
    body_points = _points(opened, axes)
    body_half = np.maximum(0.5 * (body_points.max(axis=0) - body_points.min(axis=0)), 2.0 * steps)
    normals = _support_directions() / body_half[None, :]
    normals /= np.sqrt(np.sum(normals * normals, axis=1))[:, None]
    offsets = np.empty(64)
    for i, normal in enumerate(normals):
        offsets[i] = np.max(body_points @ normal) + 0.35 * np.sum(np.abs(normal) * steps)
    a0 = w['pts_linears.0.weight']
    b0 = w['pts_linears.0.bias']
    a0[:64, :3] = 10.0 * normals
    b0[:64] = -offsets
    # Fixed-radius morphological top-hat components supply small detail caps.
    distance_from_core = ndi.distance_transform_edt(~opened, sampling=steps)
    residual = occ & ~opened & (distance_from_core > 0.8 * float(np.min(steps)))
    detail_labels, detail_count = ndi.label(residual)
    detail_sizes = np.bincount(detail_labels.ravel())
    slices = ndi.find_objects(detail_labels)
    components = []
    if detail_count:
        order = np.argsort(-detail_sizes[1:], kind='stable') + 1
        for label in order:
            if detail_sizes[label] < 6:
                continue
            sl = slices[label - 1]
            if sl is None:
                continue
            ijk = np.argwhere(detail_labels[sl] == label)
            ijk += np.array([s.start for s in sl])
            pts = np.column_stack([axes[j][ijk[:, j]] for j in range(3)])
            pmin, pmax = pts.min(axis=0), pts.max(axis=0)
            extent = pmax - pmin + steps
            if float(np.max(extent)) > 0.4 * scale:
                continue
            if float(np.prod(extent)) > 0.15 * float(np.prod(span)):
                continue
            center = 0.5 * (pmin + pmax)
            radii = np.maximum(1.12 * (0.5 * (pmax - pmin) + 1.25 * steps), 1.5 * steps)
            components.append((center, radii))
            if len(components) == 4:
                break
    # PE level 3 has world frequency 8/10. These cosine caps are
    # approximately ellipsoidal locally; their periods exceed the ray domain.
    frequency = 0.8
    for j, (center, radii) in enumerate(components):
        row = 64 + j
        coeff = 2.0 / (frequency * frequency * radii * radii)
        a0[row, 21:24] = coeff * np.sin(frequency * center)
        a0[row, 24:27] = coeff * np.cos(frequency * center)
        b0[row] = 1.0 - float(np.sum(coeff))
    nw, nl = 7, 8
    grid_w = np.linspace(obj_lo[wide], obj_hi[wide], nw)
    grid_l = np.linspace(obj_lo[long_axis], obj_hi[long_axis], nl)
    dw = float(grid_w[1] - grid_w[0])
    dl = float(grid_l[1] - grid_l[0])
    cursor = 68
    def absolute_pair(coeff, bias):
        nonlocal cursor
        pair = (cursor, cursor + 1)
        a0[cursor, :3] = 10.0 * coeff
        b0[cursor] = bias
        a0[cursor + 1, :3] = -10.0 * coeff
        b0[cursor + 1] = -bias
        cursor += 2
        return pair
    cw = np.zeros(3)
    cl = np.zeros(3)
    cw[wide] = 1.0 / dw
    cl[long_axis] = 1.0 / dl
    uw = -float(grid_w[0]) / dw
    ul = -float(grid_l[0]) / dl
    wpairs = [absolute_pair(cw, uw - i) for i in range(nw)]
    lpairs = [absolute_pair(cl, ul - j) for j in range(nl)]
    dpairs = {k: absolute_pair(cw - cl, uw - ul - k) for k in range(-(nl - 1), nw)}
    back_colors, front_colors, base_color, midpoint = _surface_color_samples(occ, axes, thin, wide, long_axis, grid_w, grid_l, images, raw_masks, cameras, intrinsics)
    gate_width = max(0.24 * float(span[thin]), 2.0 * float(steps[thin]))
    gate_lo = midpoint - 0.5 * gate_width
    gate_hi = midpoint + 0.5 * gate_width
    a0[126, thin] = 10.0 / gate_width
    a0[127, thin] = 10.0 / gate_width
    b0[126] = -gate_lo / gate_width
    b0[127] = -gate_hi / gate_width
    a1 = w['pts_linears.1.weight']
    b1 = w['pts_linears.1.bias']
    epsilon = 0.55 * float(np.min(steps))
    a1[0, :64] = -1.0 / epsilon
    b1[0] = 1.0
    for j in range(4):
        a1[1 + j, 64 + j] = 1.0
    a1[5, 126] = 1.0
    a1[5, 127] = -1.0
    # Triangular-grid nodal basis:
    # ReLU(1 - (|U-i| + |V-j| + |U-V-i+j|)/2).
    node_count = nw * nl
    for i in range(nw):
        for j in range(nl):
            node = i * nl + j
            row = 6 + node
            b1[row] = 1.0
            for pair in (wpairs[i], lpairs[j], dpairs[i - j]):
                a1[row, list(pair)] = -0.5
    a2 = w['pts_linears.2.weight']
    b2 = w['pts_linears.2.bias']
    for j in range(5):
        a2[j, j] = 1.0
    for node in range(node_count):
        front_row = 5 + node
        back_row = 5 + node_count + node
        a2[front_row, 6 + node] = 1.0
        a2[front_row, 5] = 1.0
        b2[front_row] = -1.0
        a2[back_row, 6 + node] = 1.0
        a2[back_row, 5] = -1.0
    used = 5 + 2 * node_count
    ids = np.arange(used)
    w['pts_linears.3.weight'][ids, ids] = 1.0
    w['alpha_linear.weight'][0, :5] = 180.0 / scale
    def logit(c):
        c = np.clip(c, 0.015, 0.985)
        return np.log(c) - np.log1p(-c)
    baseline = logit(base_color)
    features = w['feature_linear.weight']
    features[:3, 5:5 + node_count] = (logit(front_colors) - baseline[None, :]).T
    features[:3, 5 + node_count:5 + 2 * node_count] = (logit(back_colors) - baseline[None, :]).T
    w['feature_linear.bias'][:3] = baseline
    # Signed pass-through preserves color logits across the required view ReLU.
    for c in range(3):
        w['views_linears.0.weight'][c, c] = 1.0
        w['views_linears.0.weight'][3 + c, c] = -1.0
        w['rgb_linear.weight'][c, c] = 1.0
        w['rgb_linear.weight'][c, 3 + c] = -1.0
    return w
