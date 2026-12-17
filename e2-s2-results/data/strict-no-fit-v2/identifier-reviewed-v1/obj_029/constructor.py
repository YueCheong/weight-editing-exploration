import numpy as np
from scipy import ndimage as ndi


def _new_weights():
    w = {}
    for i, n in enumerate((63, 128, 128, 128)):
        w['pts_linears.%d.weight' % i] = np.zeros((128, n), dtype=np.float32)
        w['pts_linears.%d.bias' % i] = np.zeros(128, dtype=np.float32)
    for name, no, ni in (('alpha_linear', 1, 128),
                         ('feature_linear', 128, 128),
                         ('views_linears.0', 64, 155),
                         ('rgb_linear', 3, 64)):
        w[name + '.weight'] = np.zeros((no, ni), dtype=np.float32)
        w[name + '.bias'] = np.zeros(no, dtype=np.float32)
    return w


def _logit(c):
    c = np.clip(np.asarray(c, dtype=np.float64), 0.015, 0.985)
    return np.log(c / (1.0 - c))


def _index_points(ids, shape, lo, h):
    ny, nz = int(shape[1]), int(shape[2])
    ijk = np.stack((ids // (ny * nz), (ids // nz) % ny, ids % nz), axis=1)
    return lo[None, :] + h * ijk


def _project(points, camera, intrinsic):
    # Row-vector form of R.T @ (world_point - translation).
    p = (points - camera[:3, 3]) @ camera[:3, :3]
    z = -p[:, 2]
    safe_z = np.maximum(z, 1.0e-12)
    u = intrinsic[0, 0] * p[:, 0] / safe_z + intrinsic[0, 2]
    v = intrinsic[1, 2] - intrinsic[1, 1] * p[:, 1] / safe_z
    return u, v, z


def _carve(lo, hi, h, masks, cameras, intrinsics):
    shape = tuple(np.maximum(3, np.ceil((hi - lo) / h).astype(np.int64) + 1))
    alive = np.arange(int(np.prod(shape)), dtype=np.int64)
    height, width = masks.shape[1:]
    for vi in range(len(cameras)):
        if alive.size == 0:
            break
        points = _index_points(alive, shape, lo, h)
        u, v, z = _project(points, cameras[vi], intrinsics[vi])
        ui = np.floor(u + 0.5).astype(np.int64)
        vv = np.floor(v + 0.5).astype(np.int64)
        good = (z >= 2.0) & (z <= 6.0)
        good &= (ui >= 0) & (ui < width) & (vv >= 0) & (vv < height)
        ii = np.flatnonzero(good)
        keep = np.zeros(alive.size, dtype=bool)
        keep[ii] = masks[vi, vv[ii], ui[ii]]
        alive = alive[keep]
    hull = np.zeros(int(np.prod(shape)), dtype=bool)
    hull[alive] = True
    return hull.reshape(shape)


def _medial_samples(hull, distance, nearest, lo, h):
    ridge = np.zeros(hull.shape, dtype=bool)
    for axis in range(3):
        middle = [slice(None)] * 3
        lower = [slice(None)] * 3
        upper = [slice(None)] * 3
        middle[axis] = slice(1, -1)
        lower[axis] = slice(None, -2)
        upper[axis] = slice(2, None)
        delta = nearest[(slice(None),) + tuple(upper)].astype(np.float32)
        delta -= nearest[(slice(None),) + tuple(lower)].astype(np.float32)
        separation = np.sum(delta * delta, axis=0)
        mid = tuple(middle)
        ridge[mid] |= separation > 1.7 * distance[mid] * distance[mid]
    ridge |= distance >= ndi.maximum_filter(distance, size=3) - 1.0e-8
    ridge &= hull & (distance >= 1.25)
    ijk = np.argwhere(ridge)
    if len(ijk) == 0:
        ijk = np.array(np.unravel_index(np.argmax(distance), hull.shape))[None, :]
    radii = distance[tuple(ijk.T)] * h
    points = lo[None, :] + h * ijk
    return points, radii


def _spatial_spheres(points, radii, budget):
    selected = []

    def visit(ids, count):
        count = min(int(count), len(ids))
        if count <= 0:
            return
        p = points[ids]
        low = np.min(p, axis=0)
        high = np.max(p, axis=0)
        if count == 1 or len(ids) == 1:
            greatest = np.max(radii[ids])
            tied = ids[radii[ids] >= greatest - 1.0e-10]
            midpoint = 0.5 * (low + high)
            dist2 = np.sum((points[tied] - midpoint) ** 2, axis=1)
            selected.append(int(tied[np.argmin(dist2)]))
            return
        axis = int(np.argmax(high - low))
        cut = 0.5 * (low[axis] + high[axis])
        left = ids[p[:, axis] <= cut]
        right = ids[p[:, axis] > cut]
        if len(left) == 0 or len(right) == 0:
            order = np.argsort(p[:, axis], kind='stable')
            half = len(order) // 2
            left, right = ids[order[:half]], ids[order[half:]]
        nl = min(count // 2, len(left))
        nr = min(count - nl, len(right))
        nl = min(count - nr, len(left))
        visit(left, nl)
        visit(right, nr)

    visit(np.arange(len(points), dtype=np.int64), budget)
    return np.asarray(selected, dtype=np.int64)


def _surface_colors(points, normals, images, raw_masks, cameras, intrinsics, h):
    count = len(points)
    total = np.zeros((count, 3), dtype=np.float64)
    mass = np.zeros(count, dtype=np.float64)
    height, width = images.shape[1:3]
    directions = cameras[:, :3, 2]
    neighboring_views = np.sum(directions @ directions.T > 0.985, axis=1)
    view_balance = 1.0 / np.maximum(neighboring_views, 1)
    for vi in range(len(cameras)):
        u, v, z = _project(points, cameras[vi], intrinsics[vi])
        ui = np.floor(u + 0.5).astype(np.int64)
        vv = np.floor(v + 0.5).astype(np.int64)
        valid = (z >= 2.0) & (z <= 6.0)
        valid &= (ui >= 0) & (ui < width) & (vv >= 0) & (vv < height)
        ids = np.flatnonzero(valid)
        if len(ids) == 0:
            continue
        pixels = vv[ids] * width + ui[ids]
        depth = np.full(height * width, np.inf, dtype=np.float64)
        np.minimum.at(depth, pixels, z[ids])
        depth = ndi.minimum_filter(depth.reshape(height, width), size=3,
                                   mode='constant', cval=np.inf).ravel()
        front = z[ids] <= depth[pixels] + 2.5 * h
        front &= raw_masks[vi, vv[ids], ui[ids]]
        ids = ids[front]
        if len(ids) == 0:
            continue
        toward_camera = cameras[vi, :3, 3] - points[ids]
        toward_camera /= np.maximum(np.sqrt(np.sum(toward_camera ** 2, axis=1))[:, None], 1.0e-12)
        facing = np.sum(normals[ids] * toward_camera, axis=1)
        useful = facing > 0.08
        ids = ids[useful]
        facing = facing[useful]
        if len(ids) == 0:
            continue
        weight = facing ** 4 * view_balance[vi]
        uv = np.stack((v[ids], u[ids]), axis=0)
        sample = np.empty((len(ids), 3), dtype=np.float64)
        for channel in range(3):
            plane = images[vi, :, :, channel].astype(np.float32) / 255.0
            sample[:, channel] = ndi.map_coordinates(plane, uv, order=1,
                                                     mode='nearest', prefilter=False)
        total[ids] += weight[:, None] * sample
        mass[ids] += weight
    observed = mass > 1.0e-10
    colors = np.zeros_like(total)
    colors[observed] = total[observed] / mass[observed, None]
    return colors, observed


def _classify_colors(colors, observed):
    r, g, b = colors.T
    brightness = (r + g + b) / 3.0
    rg = 0.5 * (r + g)
    yellow = observed & (b < 0.64 * rg) & (r > 0.20) & (g > 0.20)
    cream = observed & ~yellow & (b < 0.93 * rg) & (g >= r - 0.04) & (g > 0.38)
    white = observed & ~yellow & ~cream
    white &= (g >= r - 0.008) & (g >= b - 0.008) & (brightness > 0.35)
    dark = observed & (np.max(colors, axis=1) < 0.22)
    classes = np.zeros(len(colors), dtype=np.int8)
    classes[white] = 1
    classes[cream] = 2
    classes[yellow] = 3
    classes[dark] = 4
    return classes


def _paint_regions(classes, observed, points, normals, surface_ids, shape, h, extent):
    regions = []
    budgets = (4, 2, 5, 5)
    cross = ndi.generate_binary_structure(3, 1)
    connected = np.ones((3, 3, 3), dtype=bool)
    for group, budget in enumerate(budgets):
        ids = np.flatnonzero(observed & (classes == group + 1))
        if len(ids) < 2:
            continue
        occupied = np.zeros(int(np.prod(shape)), dtype=bool)
        occupied[surface_ids[ids]] = True
        occupied = ndi.binary_dilation(occupied.reshape(shape), structure=cross, iterations=1)
        labels, number = ndi.label(occupied, structure=connected)
        if number == 0:
            continue
        labels_at_points = labels.ravel()[surface_ids[ids]]
        counts = np.bincount(labels_at_points, minlength=number + 1)
        counts[0] = 0
        order = np.argsort(-counts, kind='stable')
        component_ids = [int(k) for k in order if counts[k] >= 2][:budget]
        components = [ids[labels_at_points == k] for k in component_ids]
        pieces = []
        for ci, component in enumerate(components):
            p = points[component]
            low, high = np.min(p, axis=0), np.max(p, axis=0)
            lengths = high - low
            axes = np.argsort(lengths)
            free = budget - len(pieces) - (len(components) - ci - 1)
            ratio_limit = 1.45 if group == 0 else 2.1
            split = lengths[axes[-1]] > ratio_limit * max(lengths[axes[-2]], 2.0 * h)
            if free >= 2 and len(component) >= 8 and split:
                axis = int(axes[-1])
                cut = 0.5 * (low[axis] + high[axis])
                a = component[p[:, axis] <= cut]
                b = component[p[:, axis] > cut]
                if len(a) >= 2 and len(b) >= 2:
                    pieces.extend((a, b))
                else:
                    pieces.append(component)
            else:
                pieces.append(component)
        for component in pieces:
            p = points[component]
            low, high = np.min(p, axis=0), np.max(p, axis=0)
            center = 0.5 * (low + high)
            normal = np.mean(normals[component], axis=0)
            normal /= max(float(np.sqrt(np.sum(normal * normal))), 1.0e-12)
            thickness = max(3.0 * h, 0.025 * extent)
            padding = (0.25 if group == 3 else 0.6) * h
            radii = np.maximum(0.5 * (high - low), 0.75 * h)
            radii = radii + np.abs(normal) * thickness + padding
            normalized_radius = np.sqrt(np.sum(((p - center) / radii) ** 2, axis=1))
            envelope = max(1.0, float(np.max(normalized_radius)))
            radii *= envelope * (1.04 if group == 3 else 1.06)
            tau = (0.20, 0.22, 0.18, 0.24)[group]
            regions.append((group, center, radii, tau))
    return regions


def _put_lobe(weight, bias, row, center, radii):
    # Encoding level 3 is sin(8*XYZ/10), cos(8*XYZ/10).
    # Output: ReLU(1 - sum_a (1-cos(0.8*(x_a-c_a)))/(1-cos(0.8*r_a)))).
    center = np.asarray(center, dtype=np.float64)
    radii = np.broadcast_to(np.asarray(radii, dtype=np.float64), (3,))
    denominator = np.maximum(1.0 - np.cos(0.8 * radii), 1.0e-8)
    weight[row, 21:24] = np.sin(0.8 * center) / denominator
    weight[row, 24:27] = np.cos(0.8 * center) / denominator
    bias[row] = 1.0 - np.sum(1.0 / denominator)


def build(images, cameras, intrinsics):
    images = np.asarray(images, dtype=np.uint8)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    weights = _new_weights()
    if len(images) == 0:
        return weights

    raw_masks = np.min(images, axis=-1) < 250
    if not np.any(raw_masks):
        return weights
    # One-pixel tolerance accommodates antialiasing without filling large holes.
    masks = ndi.maximum_filter(raw_masks.astype(np.uint8), size=(1, 3, 3)) > 0

    # Intersect axis-aligned bounds of the silhouette bounding-box frusta.
    lo = np.full(3, -np.inf, dtype=np.float64)
    hi = np.full(3, np.inf, dtype=np.float64)
    for vi in range(len(images)):
        yy, xx = np.nonzero(masks[vi])
        if len(xx) == 0:
            return weights
        us = (float(np.min(xx)) - 0.5, float(np.max(xx)) + 0.5)
        vs = (float(np.min(yy)) - 0.5, float(np.max(yy)) + 0.5)
        k = intrinsics[vi]
        corners = []
        for depth in (2.0, 6.0):
            for u in us:
                for v in vs:
                    local = np.array(((u - k[0, 2]) / k[0, 0],
                                      -(v - k[1, 2]) / k[1, 1], -1.0))
                    corners.append(cameras[vi, :3, 3] + depth * (cameras[vi, :3, :3] @ local))
        corners = np.asarray(corners)
        lo = np.maximum(lo, np.min(corners, axis=0))
        hi = np.minimum(hi, np.max(corners, axis=0))
    if not np.all(np.isfinite(lo)) or not np.all(np.isfinite(hi)) or np.any(hi <= lo):
        return weights

    coarse_h = float(np.max(hi - lo)) / 72.0
    coarse = _carve(lo, hi, coarse_h, masks, cameras, intrinsics)
    coarse_ijk = np.argwhere(coarse)
    if len(coarse_ijk) == 0:
        return weights
    fine_lo = lo + coarse_h * (np.min(coarse_ijk, axis=0) - 3.0)
    fine_hi = lo + coarse_h * (np.max(coarse_ijk, axis=0) + 3.0)
    h = float(np.max(fine_hi - fine_lo)) / 256.0
    hull = _carve(fine_lo, fine_hi, h, masks, cameras, intrinsics)
    labels, number = ndi.label(hull, structure=np.ones((3, 3, 3), dtype=bool))
    if number == 0:
        return weights
    counts = np.bincount(labels.ravel())
    keep = counts >= 6
    keep[0] = False
    hull = keep[labels]
    if not np.any(hull):
        return weights
    del labels, coarse, coarse_ijk

    distance, nearest = ndi.distance_transform_edt(hull, return_indices=True)
    medial_points, medial_radii = _medial_samples(hull, distance, nearest, fine_lo, h)
    del nearest

    surface = hull & ~ndi.binary_erosion(hull)
    surface_ids = np.flatnonzero(surface.ravel())
    surface_ijk = np.argwhere(surface)
    surface_points = fine_lo[None, :] + h * surface_ijk
    signed_distance = ndi.distance_transform_edt(~hull) - distance
    gradients = np.gradient(signed_distance)
    normals = np.stack([g[tuple(surface_ijk.T)] for g in gradients], axis=1)
    normals /= np.maximum(np.sqrt(np.sum(normals * normals, axis=1))[:, None], 1.0e-12)
    del signed_distance, gradients, distance, surface

    colors, observed = _surface_colors(surface_points, normals, images, raw_masks,
                                       cameras, intrinsics, h)
    classes = _classify_colors(colors, observed)
    small_images = images[:, ::4, ::4, :]
    small_masks = raw_masks[:, ::4, ::4]
    if np.any(small_masks):
        fallback = np.median(small_images[small_masks], axis=0) / 255.0
    else:
        fallback = np.median(images[raw_masks], axis=0) / 255.0
    body = colors[observed & (classes == 0)]
    base_color = np.quantile(body, 0.55, axis=0) if len(body) else fallback
    palette = []
    quantiles = (0.62, 0.58, 0.60, 0.30)
    for group in range(4):
        samples = colors[observed & (classes == group + 1)]
        palette.append(np.quantile(samples, quantiles[group], axis=0) if len(samples) else base_color)

    extent = float(np.max(np.ptp(surface_points, axis=0)))
    regions = _paint_regions(classes, observed, surface_points, normals, surface_ids,
                             hull.shape, h, extent)
    m = len(regions)
    # Geometry uses one channel; each color support needs two clipping channels.
    geometry_budget = 128 - 2 * m
    selected = _spatial_spheres(medial_points, medial_radii, geometry_budget)
    centers = medial_points[selected]
    radii = medial_radii[selected] + 0.4 * h
    n = len(selected)

    w0 = weights['pts_linears.0.weight']
    b0 = weights['pts_linears.0.bias']
    w1 = weights['pts_linears.1.weight']
    b1 = weights['pts_linears.1.bias']
    w2 = weights['pts_linears.2.weight']
    w3 = weights['pts_linears.3.weight']
    b3 = weights['pts_linears.3.bias']

    for i in range(n):
        _put_lobe(w0, b0, i, centers[i], radii[i])
        w1[i, i] = 1.0
        w2[i, i] = 1.0
        w3[0, i] = 600.0 / max(float(radii[i]), h)
    weights['alpha_linear.weight'][0, 0] = 1.0

    for i, (group, center, radius, tau) in enumerate(regions):
        first = n + i
        a, b = n + 2 * i, n + 2 * i + 1
        _put_lobe(w0, b0, first, center, radius)
        w1[a, first] = 1.0 / tau
        w1[b, first] = 1.0 / tau
        b1[b] = -1.0
        # ReLU(ReLU(f/tau) - ReLU(f/tau-1)) = clip(f/tau, 0, 1).
        w2[first, a] = 1.0
        w2[first, b] = -1.0
        ga, gb = 1 + 2 * group, 2 + 2 * group
        w3[ga, first] = 1.0
        w3[gb, first] = 1.0

    feature = weights['feature_linear.weight']
    view = weights['views_linears.0.weight']
    for group in range(4):
        ga, gb = 1 + 2 * group, 2 + 2 * group
        b3[gb] = -1.0
        # Saturated union of all supports belonging to this color group.
        feature[group, ga] = 1.0
        feature[group, gb] = -1.0
        view[group, group] = 1.0

    base_logit = _logit(base_color)
    material_logits = [_logit(c) for c in palette]
    weights['rgb_linear.bias'][:] = base_logit
    rgb = weights['rgb_linear.weight']
    for group in range(3):
        rgb[:, group] = material_logits[group] - base_logit
    # Dark details usually lie on the pale eye regions; this gives them priority.
    rgb[:, 3] = material_logits[3] - material_logits[0]
    return weights
