import numpy as np
import scipy.ndimage as ndi


def _empty_state():
    s = {}
    for i, n in enumerate((63, 128, 128, 128)):
        s['pts_linears.%d.weight' % i] = np.zeros((128, n), np.float32)
        s['pts_linears.%d.bias' % i] = np.zeros(128, np.float32)
    for name, shape in (
        ('alpha_linear.weight', (1, 128)),
        ('alpha_linear.bias', (1,)),
        ('feature_linear.weight', (128, 128)),
        ('feature_linear.bias', (128,)),
        ('views_linears.0.weight', (64, 155)),
        ('views_linears.0.bias', (64,)),
        ('rgb_linear.weight', (3, 64)),
        ('rgb_linear.bias', (3,))):
        s[name] = np.zeros(shape, np.float32)
    return s


def _silhouettes(images):
    ids, masks, fields = [], [], []
    structure = np.ones((3, 3), bool)
    for j in range(len(images)):
        im = images[j].astype(np.float32)
        border = np.concatenate((im[:3].reshape(-1, 3),
                                 im[-3:].reshape(-1, 3),
                                 im[:, :3].reshape(-1, 3),
                                 im[:, -3:].reshape(-1, 3)), axis=0)
        bg = np.median(border, axis=0)
        mask = np.max(np.abs(im - bg), axis=2) > 10.0
        lab, count = ndi.label(mask, structure=structure)
        if count == 0:
            continue
        sizes = np.bincount(lab.ravel())
        cutoff = max(5, int(0.0004 * sizes[1:].max()))
        keep = sizes >= cutoff
        keep[0] = False
        mask = keep[lab]
        mask = ndi.binary_closing(mask, structure=structure)
        holes = ndi.binary_fill_holes(mask) & ~mask
        hl, hn = ndi.label(holes, structure=structure)
        if hn:
            hs = np.bincount(hl.ravel())
            hk = hs <= 64
            hk[0] = False
            mask |= hk[hl]
        if np.count_nonzero(mask) < 20:
            continue
        field = (ndi.distance_transform_edt(mask) -
                 ndi.distance_transform_edt(~mask)).astype(np.float32)
        ids.append(j)
        masks.append(mask)
        fields.append(field)
    return ids, masks, fields


def _frustum_bounds(masks, cameras, intrinsics):
    lo = np.full(3, -np.inf)
    hi = np.full(3, np.inf)
    for mask, camera, K in zip(masks, cameras, intrinsics):
        yy, xx = np.nonzero(mask)
        us = (float(xx.min()) - 0.5, float(xx.max()) + 0.5)
        vs = (float(yy.min()) - 0.5, float(yy.max()) + 0.5)
        rays = np.array([[(u - K[0, 2]) / K[0, 0],
                          -(v - K[1, 2]) / K[1, 1], -1.0]
                         for u in us for v in vs], np.float64)
        world_rays = rays @ camera[:3, :3].T
        corners = np.concatenate((camera[:3, 3] + 2.0 * world_rays,
                                  camera[:3, 3] + 6.0 * world_rays), axis=0)
        lo = np.maximum(lo, corners.min(axis=0))
        hi = np.minimum(hi, corners.max(axis=0))
    return lo, hi


def _carve(points, cameras, intrinsics, fields, voxel_radius=0.0):
    n = len(points)
    active = np.arange(n)
    failures = np.zeros(n, np.int16)
    allowance = len(cameras) // 48
    for camera, K, field in zip(cameras, intrinsics, fields):
        if len(active) == 0:
            break
        q = (points[active] - camera[:3, 3]) @ camera[:3, :3]
        depth = -q[:, 2]
        safe = np.maximum(depth, 1.e-6)
        u = K[0, 0] * q[:, 0] / safe + K[0, 2]
        v = K[1, 2] - K[1, 1] * q[:, 1] / safe
        sd = ndi.map_coordinates(field, np.array([v, u]), order=1,
                                 mode='constant', cval=-1.e6, prefilter=False)
        tolerance = 0.75 + (1.5 * max(K[0, 0], K[1, 1]) *
                            voxel_radius / np.maximum(depth, 0.25))
        bad = ((sd < -tolerance) |
               (depth < 2.0 - voxel_radius) |
               (depth > 6.0 + voxel_radius))
        failures[active] += bad.astype(np.int16)
        active = active[failures[active] <= allowance]
    result = np.zeros(n, bool)
    result[active] = True
    return result


def _grid_points(start, stop, dims, lo, step):
    ids = np.arange(start, stop, dtype=np.int64)
    yz = int(dims[1]) * int(dims[2])
    ijk = np.column_stack((ids // yz,
                           (ids // int(dims[2])) % int(dims[1]),
                           ids % int(dims[2])))
    return lo + (ijk.astype(np.float64) + 0.5) * step


def _visual_hull(masks, cameras, intrinsics, fields):
    lo, hi = _frustum_bounds(masks, cameras, intrinsics)
    if not np.all(np.isfinite(lo)) or np.any(hi <= lo):
        return None
    coarse_step = float(np.max(hi - lo)) / 72.0
    dims = np.maximum(1, np.ceil((hi - lo) / coarse_step).astype(np.int64))
    total = int(np.prod(dims))
    occupied = []
    for start in range(0, total, 32768):
        p = _grid_points(start, min(start + 32768, total), dims, lo, coarse_step)
        hit = _carve(p, cameras, intrinsics, fields,
                     voxel_radius=0.866025404 * coarse_step)
        if np.any(hit):
            occupied.append(p[hit])
    if not occupied:
        return None
    coarse = np.concatenate(occupied, axis=0)
    fine_lo = np.maximum(lo, coarse.min(axis=0) - coarse_step)
    fine_hi = np.minimum(hi, coarse.max(axis=0) + coarse_step)
    step = float(np.max(fine_hi - fine_lo)) / 256.0
    if step <= 0:
        return None
    dims = np.maximum(1, np.ceil((fine_hi - fine_lo) / step).astype(np.int64))
    total = int(np.prod(dims))
    flat = np.zeros(total, bool)
    for start in range(0, total, 32768):
        end = min(start + 32768, total)
        p = _grid_points(start, end, dims, fine_lo, step)
        flat[start:end] = _carve(p, cameras, intrinsics, fields)
    volume = flat.reshape(tuple(int(x) for x in dims))
    labels, number = ndi.label(volume)
    if number == 0:
        return None
    sizes = np.bincount(labels.ravel())
    cutoff = max(12, int(0.0005 * sizes[1:].max()))
    keep = sizes >= cutoff
    keep[0] = False
    volume = keep[labels]
    indices = np.argwhere(volume)
    if len(indices) < 20:
        return None
    points = fine_lo + (indices.astype(np.float64) + 0.5) * step
    return volume, indices, points, fine_lo, step


def _body_planes(points, step):
    extent = points.max(axis=0) - points.min(axis=0) + step
    scale = np.maximum(0.5 * extent, 2.0 * step)
    directions = []
    for x in (-1, 0, 1):
        for y in (-1, 0, 1):
            for z in (-1, 0, 1):
                if x or y or z:
                    directions.append((x, y, z))
    for k in range(1, 16, 2):
        angle = np.pi * k / 8.0
        directions.append((np.cos(angle), np.sin(angle), 0.0))
    for sign in (-1.0, 1.0):
        directions.append((sign, 0.0, -2.0))
        directions.append((0.0, sign, -2.0))
    normals = np.asarray(directions, np.float64) / scale[None, :]
    normals /= np.sqrt(np.sum(normals * normals, axis=1))[:, None]
    bounds = np.array([np.max(points @ n) + 0.35 * step * np.sum(np.abs(n))
                       for n in normals])
    top_index = int(np.argmax(normals[:, 2]))
    return normals, bounds, top_index, extent


def _upper_arch(volume, indices, points, lo, step, top, thin_axis,
                body_extent, count=49):
    broad_axis = 1 - thin_axis
    projection = volume.any(axis=thin_axis).copy()
    kstart = int(np.floor((top - lo[2]) / step - 0.5)) + 3
    kstart = max(0, min(kstart, projection.shape[1]))
    projection[:, :kstart] = False
    labels, number = ndi.label(projection, structure=np.ones((3, 3), bool))
    if number == 0:
        return np.empty((0, 3)), np.empty((0, 3))
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    label = int(np.argmax(sizes))
    projection = labels == label
    rows, heights = np.nonzero(projection)
    if len(rows) < 12 or heights.max() - kstart < 4:
        return np.empty((0, 3)), np.empty((0, 3))
    valid = projection[indices[:, broad_axis], indices[:, 2]]
    upper = points[valid]
    upper_indices = indices[valid]
    middle_index = 0.5 * (float(rows.min()) + float(rows.max()))
    middle = lo[broad_axis] + (middle_index + 0.5) * step
    distance = ndi.distance_transform_edt(projection, sampling=step)
    column = int(np.clip(round(middle_index), 0, projection.shape[0] - 1))
    apex_k = kstart + int(np.argmax(distance[column, kstart:]))
    if distance[column, apex_k] < 0.5 * step:
        apex_k = int(heights.max()) - 1
    if apex_k <= kstart:
        return np.empty((0, 3)), np.empty((0, 3))

    def summarize(p):
        center = np.mean(p, axis=0)
        rx = 0.5 * (np.quantile(p[:, thin_axis], 0.975) -
                    np.quantile(p[:, thin_axis], 0.025)) + 0.5 * step
        coord = np.array([[(center[broad_axis] - lo[broad_axis]) / step - 0.5],
                          [(center[2] - lo[2]) / step - 0.5]])
        r = float(ndi.map_coordinates(distance, coord, order=1,
                                      mode='nearest', prefilter=False)[0])
        return center, max(rx, step), max(r + 0.25 * step, step)

    left, right = [], []
    for k in range(kstart, apex_k + 1):
        p = upper[upper_indices[:, 2] == k]
        if not len(p):
            continue
        a = p[p[:, broad_axis] <= middle]
        b = p[p[:, broad_axis] >= middle]
        if len(a):
            left.append(summarize(a))
        if len(b):
            right.append(summarize(b))
    if len(left) < 2 or len(right) < 2:
        return np.empty((0, 3)), np.empty((0, 3))

    def add_root(branch):
        p0, rx, r = branch[0]
        p1 = branch[1][0]
        dz = p1[2] - p0[2]
        if dz > 0:
            amount = (p0[2] - (top - 0.5 * step)) / dz
            root = p0 - min(max(amount, 0.0), 5.0) * (p1 - p0)
            root[2] = top - 0.5 * step
            return [(root, rx, r)] + branch
        return branch

    left = add_root(left)
    right = add_root(right)
    apex_z = lo[2] + (apex_k + 0.5) * step
    near_apex = upper[(np.abs(upper[:, 2] - apex_z) <= 1.5 * step) &
                      (np.abs(upper[:, broad_axis] - middle) <= 3.0 * step)]
    if len(near_apex):
        apex = summarize(near_apex)
        apex[0][broad_axis] = middle
        apex[0][2] = apex_z
    else:
        cp = 0.5 * (left[-1][0] + right[-1][0])
        apex = (cp, 0.5 * (left[-1][1] + right[-1][1]),
                max(step, float(distance[column, apex_k])))
    raw = left + [apex] + right[::-1]
    centers = np.array([a[0] for a in raw])
    radii_x = np.array([a[1] for a in raw])
    radii_plane = np.array([a[2] for a in raw])
    segment = np.sqrt(np.sum(np.diff(centers, axis=0) ** 2, axis=1))
    keep = np.r_[True, segment > 1.e-8]
    centers, radii_x, radii_plane = centers[keep], radii_x[keep], radii_plane[keep]
    if len(centers) < 2:
        return np.empty((0, 3)), np.empty((0, 3))
    length = np.r_[0.0, np.cumsum(np.sqrt(np.sum(np.diff(centers, axis=0) ** 2,
                                                         axis=1)))]
    sample = np.linspace(0.0, length[-1], count)
    result = np.column_stack([np.interp(sample, length, centers[:, a])
                              for a in range(3)])
    rx = np.interp(sample, length, radii_x)
    rp = np.interp(sample, length, radii_plane)
    rx = np.clip(rx, step, max(step, 0.35 * body_extent[thin_axis]))
    rp = np.minimum(rp, max(2.0 * step, 0.075 * body_extent[2]))
    spacing = length[-1] / max(count - 1, 1)
    rp = np.sqrt(rp * rp + (0.48 * spacing) ** 2)
    radii = np.column_stack((rp, rp, rp))
    radii[:, thin_axis] = rx
    return result, radii


def _colors(images, ids, masks, fields, cameras, intrinsics,
            body_center, thin_axis, arch):
    positive_sum = np.zeros(3)
    negative_sum = np.zeros(3)
    positive_weight = 0.0
    negative_weight = 0.0
    medians, dark_medians, handle_pixels = [], [], []
    for j, original_id in enumerate(ids):
        im = images[original_id].astype(np.float64) / 255.0
        ys, xs = np.nonzero(masks[j] & (fields[j] >= 2.5))
        if len(xs) < 20:
            ys, xs = np.nonzero(masks[j])
        if not len(xs):
            continue
        x0, x1 = np.quantile(xs, (0.15, 0.85))
        y0, y1 = np.quantile(ys, (0.30, 0.88))
        central = ((xs >= x0) & (xs <= x1) & (ys >= y0) & (ys <= y1))
        pixels = im[ys[central], xs[central]] if np.any(central) else im[ys, xs]
        color = np.median(pixels, axis=0)
        medians.append(color)
        direction = cameras[j, :3, 3] - body_center
        direction /= max(float(np.sqrt(np.sum(direction * direction))), 1.e-8)
        axial = abs(float(direction[thin_axis]))
        elevation = abs(float(direction[2]))
        weight = axial ** 4 * max(0.05, 1.0 - elevation) ** 2
        if elevation < 0.82 and axial > 0.35:
            if direction[thin_axis] >= 0:
                positive_sum += weight * color
                positive_weight += weight
            else:
                negative_sum += weight * color
                negative_weight += weight
        if elevation > 0.62:
            p = im[ys, xs]
            lightness = np.mean(p, axis=1)
            dark = p[lightness <= np.quantile(lightness, 0.25)]
            if len(dark):
                dark_medians.append(np.median(dark, axis=0))
        if len(arch) and elevation < 0.72 and axial > 0.45:
            camera, K = cameras[j], intrinsics[j]
            q = (arch - camera[:3, 3]) @ camera[:3, :3]
            depth = -q[:, 2]
            u = K[0, 0] * q[:, 0] / np.maximum(depth, 1.e-6) + K[0, 2]
            v = K[1, 2] - K[1, 1] * q[:, 1] / np.maximum(depth, 1.e-6)
            coords = np.array([v, u])
            sd = ndi.map_coordinates(fields[j], coords, order=1,
                                     mode='constant', cval=-1.e6, prefilter=False)
            good = (sd > 0.75) & (depth > 0)
            if np.any(good):
                colors = np.column_stack([
                    ndi.map_coordinates(im[:, :, channel], coords, order=1,
                                        mode='nearest', prefilter=False)
                    for channel in range(3)])
                handle_pixels.append(colors[good])
    overall = np.median(np.array(medians), axis=0) if medians else np.full(3, 0.5)
    positive = positive_sum / positive_weight if positive_weight > 0 else overall
    negative = negative_sum / negative_weight if negative_weight > 0 else overall
    interior = (np.median(np.array(dark_medians), axis=0) if dark_medians
                else 0.55 * np.minimum(positive, negative))
    handle = (np.median(np.concatenate(handle_pixels, axis=0), axis=0)
              if handle_pixels else 0.5 * (positive + negative))
    return positive, negative, interior, handle


def _logit(color):
    color = np.clip(np.asarray(color, np.float64), 0.015, 0.985)
    return np.log(color / (1.0 - color))


def build(images, cameras, intrinsics):
    images = np.asarray(images, dtype=np.uint8)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    state = _empty_state()
    ids, masks, fields = _silhouettes(images)
    if not ids:
        return state
    cams = cameras[np.asarray(ids)]
    Ks = intrinsics[np.asarray(ids)]
    hull = _visual_hull(masks, cams, Ks, fields)
    if hull is None:
        return state
    volume, indices, points, lo, step = hull
    profile = volume.sum(axis=(0, 1)).astype(np.float64)
    profile = ndi.gaussian_filter1d(profile, 1.2)
    peak = int(np.argmax(profile))
    substantial = np.flatnonzero((np.arange(len(profile)) >= peak) &
                                 (profile >= 0.18 * profile[peak]))
    if not len(substantial):
        return state
    cut = int(substantial[-1])
    top = lo[2] + (cut + 0.5) * step
    body = points[indices[:, 2] <= cut]
    if len(body) < 20:
        return state
    normals, bounds, top_index, body_extent = _body_planes(body, step)
    thin_axis = int(np.argmin(body_extent[:2]))
    arch, arch_radii = _upper_arch(volume, indices, points, lo, step, top,
                                   thin_axis, body_extent, count=49)
    body_center = 0.5 * (body.min(axis=0) + body.max(axis=0))
    positive, negative, interior, handle = _colors(
        images, ids, masks, fields, cams, Ks, body_center, thin_axis, arch)

    wall = min(max(3.0 * step, 0.025 * body_extent[2]),
               0.24 * body_extent[thin_axis])
    wall = max(wall, 0.5 * step)
    epsilon = max(0.8 * step, 0.23 * wall)
    color_epsilon = max(0.65 * wall, epsilon)
    inner_ids = [i for i in range(38) if i != top_index]
    x_low, x_high = np.quantile(body[:, thin_axis], (0.15, 0.85))
    x_span = max(float(x_high - x_low), 3.0 * step)
    z_span = max(4.0 * step, 0.05 * body_extent[2])

    W0 = state['pts_linears.0.weight']
    b0 = state['pts_linears.0.bias']
    # Position encoding begins with world XYZ divided by ten.
    for i in range(38):
        W0[i, :3] = 10.0 * normals[i] / epsilon
        b0[i] = -bounds[i] / epsilon
    for k, i in enumerate(inner_ids):
        row = 38 + k
        W0[row, :3] = 10.0 * normals[i] / epsilon
        b0[row] = -(bounds[i] - wall) / epsilon

    # Frequency-eight sine/cosine channels implement local, axis-aligned
    # ellipsoidal cosine bumps without evaluating or fitting the network.
    omega = 8.0 / 10.0
    for k in range(len(arch)):
        row = 75 + k
        coefficient = 2.0 / (omega * omega * arch_radii[k] ** 2)
        phase = omega * arch[k]
        W0[row, 21:24] = coefficient * np.sin(phase)
        W0[row, 24:27] = coefficient * np.cos(phase)
        b0[row] = 1.0 - float(np.sum(coefficient))

    W0[124, thin_axis] = 10.0 / x_span
    W0[125, thin_axis] = 10.0 / x_span
    b0[124] = -x_low / x_span
    b0[125] = -x_low / x_span - 1.0
    W0[126, 2] = 10.0 / z_span
    W0[127, 2] = 10.0 / z_span
    b0[126] = -top / z_span
    b0[127] = -top / z_span - 1.0

    W1 = state['pts_linears.1.weight']
    b1 = state['pts_linears.1.bias']
    # Soft polytope membership is one minus summed half-space violations.
    W1[0, :38] = -1.0
    b1[0] = 1.0
    W1[1, 38:75] = -1.0
    b1[1] = 1.0
    W1[2, 38:75] = -epsilon / color_epsilon
    b1[2] = 1.0
    for k in range(49):
        W1[3 + k, 75 + k] = 1.0
    W1[52, 124] = 1.0
    W1[52, 125] = -1.0
    W1[53, 126] = 1.0
    W1[53, 127] = -1.0

    W2 = state['pts_linears.2.weight']
    # Subtract the cavity only from the body; retain the separate arch.
    W2[0, 0] = 1.0
    W2[0, 1] = -1.0
    W2[1, 2] = 1.0
    W2[1, 53] = -1.0
    W2[2, 52] = 1.0
    W2[2, 53] = -1.0
    W2[2, 2] = -1.0
    W2[3, 53] = 1.0
    for k in range(49):
        W2[4 + k, 3 + k] = 1.0
    W3 = state['pts_linears.3.weight']
    for i in range(53):
        W3[i, i] = 1.0
    state['alpha_linear.weight'][0, 0] = 400.0
    state['alpha_linear.weight'][0, 4:53] = 600.0

    # Explicit bounded interpolation in RGB-logit space. The three gates
    # distinguish the exterior sides, the cavity surface, and the arch.
    lp, ln, li, lh = map(_logit, (positive, negative, interior, handle))
    F = state['feature_linear.weight']
    fb = state['feature_linear.bias']
    F[:3, 1] = li - ln
    F[:3, 2] = lp - ln
    F[:3, 3] = lh - ln
    fb[:3] = ln
    V = state['views_linears.0.weight']
    vb = state['views_linears.0.bias']
    C = state['rgb_linear.weight']
    cb = state['rgb_linear.bias']
    for channel in range(3):
        V[channel, channel] = 1.0
        vb[channel] = 10.0
        C[channel, channel] = 1.0
        cb[channel] = -10.0
    # Direction channels remain zero: the constructed radiance is diffuse.
    return state
