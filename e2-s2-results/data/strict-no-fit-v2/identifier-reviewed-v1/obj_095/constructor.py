import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree


def _blank():
    out = {}
    for i in range(4):
        out['pts_linears.%d.weight' % i] = np.zeros((128, 63 if i == 0 else 128), dtype=np.float32)
        out['pts_linears.%d.bias' % i] = np.zeros(128, dtype=np.float32)
    for name, shape in [('alpha_linear', (1, 128)),
                        ('feature_linear', (128, 128)),
                        ('views_linears.0', (64, 155)),
                        ('rgb_linear', (3, 64))]:
        out[name + '.weight'] = np.zeros(shape, dtype=np.float32)
        out[name + '.bias'] = np.zeros(shape[0], dtype=np.float32)
    return out


def _project(points, camera, intrinsic):
    # Row-vector world-to-camera transformation: supplied rotation transpose
    # in column-vector notation, without any matrix inversion.
    p = (points - camera[:3, 3]) @ camera[:3, :3]
    depth = -p[:, 2]
    denominator = np.maximum(depth, 1.0e-10)
    u = intrinsic[0, 0] * p[:, 0] / denominator + intrinsic[0, 2]
    v = intrinsic[1, 2] - intrinsic[1, 1] * p[:, 1] / denominator
    return u, v, depth


def _sample(array, u, v):
    height, width = array.shape[:2]
    x = np.clip(u, 0.0, width - 1.0)
    y = np.clip(v, 0.0, height - 1.0)
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    x1 = np.minimum(x0 + 1, width - 1)
    y1 = np.minimum(y0 + 1, height - 1)
    a = x - x0
    b = y - y0
    if array.ndim == 3:
        a = a[:, None]
        b = b[:, None]
    return ((1.0 - a) * (1.0 - b) * array[y0, x0]
            + a * (1.0 - b) * array[y0, x1]
            + (1.0 - a) * b * array[y1, x0]
            + a * b * array[y1, x1])


def _grid_points(ids, shape, origin, spacing):
    ny, nz = int(shape[1]), int(shape[2])
    points = np.empty((len(ids), 3), dtype=np.float64)
    points[:, 0] = ids // (ny * nz)
    points[:, 1] = (ids // nz) % ny
    points[:, 2] = ids % nz
    return origin + (points + 0.5) * spacing


def _carve(lower, upper, spacing, cameras, intrinsics, signed_masks, cell_margin):
    shape = np.maximum(1, np.ceil((upper - lower) / spacing).astype(np.int64))
    total = int(np.prod(shape))
    active = np.arange(total, dtype=np.int64)
    height, width = signed_masks[0].shape
    for k in range(len(cameras)):
        retained = []
        for start in range(0, len(active), 65536):
            ids = active[start:start + 65536]
            points = _grid_points(ids, shape, lower, spacing)
            u, v, depth = _project(points, cameras[k], intrinsics[k])
            valid = ((depth >= 2.0) & (depth <= 6.0)
                     & (u >= 0.0) & (u <= width - 1.0)
                     & (v >= 0.0) & (v <= height - 1.0))
            focal = max(intrinsics[k, 0, 0], intrinsics[k, 1, 1])
            tolerance = 0.65 + cell_margin * spacing * focal / np.maximum(depth, 1.0e-10)
            valid &= _sample(signed_masks[k], u, v) >= -tolerance
            retained.append(ids[valid])
        if not retained:
            active = np.empty(0, dtype=np.int64)
            break
        active = np.concatenate(retained)
        if len(active) == 0:
            break
    occupied = np.zeros(total, dtype=bool)
    occupied[active] = True
    return occupied.reshape(tuple(int(x) for x in shape))


def _choose_edges(occupied, spacing):
    # At most 125 hinge planes plus three coordinate channels.
    span = np.asarray(occupied.shape, dtype=np.float64) * spacing
    allocation = 92.0 * np.sqrt(span) / np.sqrt(span).sum()
    counts = 10 + np.floor(allocation).astype(np.int64)
    remaining = 122 - int(counts.sum())
    order = np.argsort(-(allocation - np.floor(allocation)), kind='stable')
    counts[order[:remaining]] += 1
    edges = []
    for axis in range(3):
        n = occupied.shape[axis]
        change = np.zeros(n + 1, dtype=np.float64)
        change[0] = np.count_nonzero(np.take(occupied, 0, axis=axis))
        change[-1] = np.count_nonzero(np.take(occupied, n - 1, axis=axis))
        if n > 1:
            a = [slice(None)] * 3
            b = [slice(None)] * 3
            a[axis] = slice(1, None)
            b[axis] = slice(None, -1)
            difference = occupied[tuple(a)] != occupied[tuple(b)]
            other_axes = tuple(j for j in range(3) if j != axis)
            change[1:n] = difference.sum(axis=other_axes)
        mass = change + 0.05 * max(float(change.mean()), 1.0)
        cumulative = np.cumsum(mass)
        count = int(counts[axis])
        uniform = np.rint(np.linspace(0, n, count // 2 + 1)).astype(np.int64)
        quantile_count = count - count // 2
        levels = np.arange(1, quantile_count + 1, dtype=np.float64) / (quantile_count + 1)
        quantiles = np.searchsorted(cumulative, levels * cumulative[-1])
        selected = set(int(x) for x in uniform)
        selected.update(int(x) for x in quantiles)
        selected.update([0, n])
        target = min(count + 1, n + 1)
        # Fill duplicate quantiles using a fixed dyadic sequence.
        for level in range(1, 12):
            if len(selected) >= target:
                break
            denominator = 2 ** level
            for numerator in range(1, denominator, 2):
                selected.add(int(np.rint(n * numerator / denominator)))
                if len(selected) >= target:
                    break
        edges.append(np.array(sorted(selected), dtype=np.int64))
    return edges


def _partition(cells, planes):
    # Breadth-first geometric bisection, with no candidate scoring.
    nodes = [cells]
    queue = [0]
    cursor = 0
    while len(nodes) < 128 and cursor < len(queue):
        index = queue[cursor]
        cursor += 1
        points = nodes[index]
        if len(points) <= 1:
            continue
        low = points.min(axis=0)
        high = points.max(axis=0) + 1
        spans = np.array([planes[a][high[a]] - planes[a][low[a]] for a in range(3)])
        spans[(high - low) <= 1] = -1.0
        axis = int(np.argmax(spans))
        if spans[axis] <= 0.0:
            continue
        midpoint = 0.5 * (planes[axis][low[axis]] + planes[axis][high[axis]])
        cut = int(np.searchsorted(planes[axis], midpoint))
        cut = max(int(low[axis]) + 1, min(cut, int(high[axis]) - 1))
        left = points[:, axis] < cut
        if not left.any() or left.all():
            continue
        nodes[index] = points[left]
        nodes.append(points[~left])
        queue.extend([index, len(nodes) - 1])
    low = np.array([x.min(axis=0) for x in nodes], dtype=np.int64)
    high = np.array([x.max(axis=0) + 1 for x in nodes], dtype=np.int64)
    return low, high


def _surface_colors(occupied, origin, spacing, images, cameras, intrinsics, signed_masks, fallback):
    surface = occupied & ~ndi.binary_erosion(occupied)
    indices = np.argwhere(surface)
    points = origin + (indices + 0.5) * spacing
    smooth = ndi.gaussian_filter(occupied.astype(np.float32), 1.0, mode='constant', cval=0.0)
    gradient = [np.gradient(smooth, spacing, axis=a) if smooth.shape[a] > 1
                else np.zeros_like(smooth) for a in range(3)]
    address = tuple(indices.T)
    normals = -np.stack([g[address] for g in gradient], axis=1).astype(np.float64)
    magnitude = np.sqrt(np.sum(normals * normals, axis=1))
    reliable_normal = magnitude > 1.0e-8
    normals /= np.maximum(magnitude[:, None], 1.0e-12)
    del smooth, gradient
    accumulated = np.zeros((len(points), 3), dtype=np.float64)
    weight_sum = np.zeros(len(points), dtype=np.float64)
    outward = cameras[:, :3, 2]
    outward = outward / np.maximum(np.sqrt(np.sum(outward * outward, axis=1))[:, None], 1.0e-12)
    neighbors = np.sum(outward @ outward.T > np.cos(0.15), axis=1)
    balance = 1.0 / np.maximum(neighbors, 1)
    height, width = images.shape[1:3]
    for k in range(len(cameras)):
        u, v, depth = _project(points, cameras[k], intrinsics[k])
        valid = ((depth >= 2.0) & (depth <= 6.0)
                 & (u >= 0.0) & (u <= width - 1.0)
                 & (v >= 0.0) & (v <= height - 1.0))
        ui = np.clip(np.rint(u), 0, width - 1).astype(np.int64)
        vi = np.clip(np.rint(v), 0, height - 1).astype(np.int64)
        # A geometric nearest-depth test, never compared against a rendered image.
        nearest_depth = np.full((height, width), np.inf, dtype=np.float64)
        np.minimum.at(nearest_depth, (vi[valid], ui[valid]), depth[valid])
        nearest_depth = ndi.minimum_filter(nearest_depth, size=3, mode='constant', cval=np.inf)
        visible = depth <= nearest_depth[vi, ui] + 2.0 * spacing
        to_camera = cameras[k, :3, 3] - points
        distance = np.sqrt(np.sum(to_camera * to_camera, axis=1))
        cosine = np.sum(normals * to_camera, axis=1) / np.maximum(distance, 1.0e-12)
        weight = np.where(reliable_normal, np.maximum(cosine, 0.0) ** 2, 0.25)
        weight *= valid & visible
        weight *= np.clip((_sample(signed_masks[k], u, v) - 0.25) / 2.0, 0.0, 1.0)
        weight *= balance[k]
        observed = _sample(images[k], u, v) / 255.0
        accumulated += weight[:, None] * observed
        weight_sum += weight
    colors = np.empty_like(accumulated)
    known = weight_sum > 1.0e-10
    if known.any():
        colors[known] = accumulated[known] / weight_sum[known, None]
        if not known.all():
            tree = cKDTree(points[known])
            _, nearest = tree.query(points[~known], k=1)
            colors[~known] = colors[known][nearest]
    else:
        colors[:] = fallback
    return indices, points, np.clip(colors, 0.0, 1.0)


def build(images, cameras, intrinsics):
    images = np.asarray(images, dtype=np.uint8)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    weights = _blank()
    if len(images) == 0:
        return weights
    signed_masks = []
    lower = np.full(3, -np.inf, dtype=np.float64)
    upper = np.full(3, np.inf, dtype=np.float64)
    foreground_sum = np.zeros(3, dtype=np.float64)
    foreground_count = 0
    for k in range(len(images)):
        mask = np.min(images[k], axis=2) < 250
        yy, xx = np.nonzero(mask)
        if len(xx) == 0:
            return weights
        signed = ndi.distance_transform_edt(mask) - ndi.distance_transform_edt(~mask)
        signed_masks.append(signed.astype(np.float32))
        foreground_sum += images[k][mask].sum(axis=0, dtype=np.float64)
        foreground_count += len(xx)
        us = [float(xx.min()) - 2.0, float(xx.max()) + 2.0]
        vs = [float(yy.min()) - 2.0, float(yy.max()) + 2.0]
        rays = np.array([[(u - intrinsics[k, 0, 2]) / intrinsics[k, 0, 0],
                          -(v - intrinsics[k, 1, 2]) / intrinsics[k, 1, 1], -1.0]
                         for u in us for v in vs], dtype=np.float64)
        corners = np.concatenate([2.0 * rays, 6.0 * rays], axis=0)
        corners = cameras[k, :3, 3] + corners @ cameras[k, :3, :3].T
        lower = np.maximum(lower, corners.min(axis=0))
        upper = np.minimum(upper, corners.max(axis=0))
    if np.any(upper <= lower):
        return weights
    fallback = foreground_sum / (255.0 * max(foreground_count, 1))
    coarse_spacing = float(np.max(upper - lower)) / 96.0
    coarse = _carve(lower, upper, coarse_spacing, cameras, intrinsics, signed_masks, 0.9)
    coarse_indices = np.argwhere(coarse)
    if len(coarse_indices) == 0:
        return weights
    fine_lower = np.maximum(lower, lower + (coarse_indices.min(axis=0) - 2) * coarse_spacing)
    fine_upper = np.minimum(upper, lower + (coarse_indices.max(axis=0) + 3) * coarse_spacing)
    spacing = float(np.max(fine_upper - fine_lower)) / 256.0
    occupied = _carve(fine_lower, fine_upper, spacing, cameras, intrinsics, signed_masks, 0.2)
    occupied_indices = np.argwhere(occupied)
    if len(occupied_indices) == 0:
        return weights
    crop_low = np.maximum(occupied_indices.min(axis=0) - 1, 0)
    crop_high = np.minimum(occupied_indices.max(axis=0) + 2, np.asarray(occupied.shape))
    crop = tuple(slice(int(crop_low[a]), int(crop_high[a])) for a in range(3))
    occupied = occupied[crop].copy()
    origin = fine_lower + crop_low * spacing
    del coarse, coarse_indices, occupied_indices
    edges = _choose_edges(occupied, spacing)
    planes = [origin[a] + spacing * edges[a] for a in range(3)]
    cell_shape = tuple(len(e) - 1 for e in edges)
    fine_indices = np.argwhere(occupied)
    bins = [np.searchsorted(edges[a], fine_indices[:, a] + 0.5, side='right') - 1 for a in range(3)]
    present = np.zeros(cell_shape, dtype=bool)
    present[tuple(bins)] = True
    cells = np.argwhere(present)
    low, high = _partition(cells, planes)
    count = len(low)
    labels = np.full(cell_shape, -1, dtype=np.int16)
    centers = np.empty((count, 3), dtype=np.float64)
    for i in range(count):
        box = tuple(slice(int(low[i, a]), int(high[i, a])) for a in range(3))
        labels[box] = i
        for a in range(3):
            centers[i, a] = 0.5 * (planes[a][low[i, a]] + planes[a][high[i, a]])
    surface_indices, surface_points, sampled_colors = _surface_colors(
        occupied, origin, spacing, images, cameras, intrinsics, signed_masks, fallback)
    surface_bins = tuple(np.searchsorted(edges[a], surface_indices[:, a] + 0.5, side='right') - 1
                         for a in range(3))
    surface_labels = labels[surface_bins]
    tree = cKDTree(surface_points)
    _, nearest = tree.query(centers, k=1)
    colors = sampled_colors[nearest].copy()
    valid = surface_labels >= 0
    totals = np.bincount(surface_labels[valid], minlength=count)
    observed_cells = totals > 0
    for channel in range(3):
        sums = np.bincount(surface_labels[valid], weights=sampled_colors[valid, channel], minlength=count)
        colors[observed_cells, channel] = sums[observed_cells] / totals[observed_cells]
    colors = np.clip(colors, 0.01, 0.985)

    # Layer 0: shared world-coordinate hinges. The input coordinate is XYZ/10.
    w0 = weights['pts_linears.0.weight']
    b0 = weights['pts_linears.0.bias']
    hinge_columns = []
    cursor = 0
    for axis in range(3):
        columns = np.arange(cursor, cursor + len(planes[axis]), dtype=np.int64)
        hinge_columns.append(columns)
        w0[columns, axis] = 10.0
        b0[columns] = -planes[axis]
        cursor += len(columns)
    raw_columns = np.arange(cursor, cursor + 3, dtype=np.int64)
    shifts = np.empty(3, dtype=np.float64)
    for axis in range(3):
        shifts[axis] = planes[axis][0] - max(1.0, float(planes[axis][-1] - planes[axis][0]))
        w0[raw_columns[axis], axis] = 10.0
        b0[raw_columns[axis]] = -shifts[axis]

    # Layer 1: B_i = ReLU(1 - L1_distance_to_box_i / epsilon).
    # ReLU(l-x) = ReLU(x-l) - x + l provides both face orientations.
    epsilon = 0.35 * spacing
    gain = 1.0 / epsilon
    w1 = weights['pts_linears.1.weight']
    b1 = weights['pts_linears.1.bias']
    for i in range(count):
        bias = 1.0
        for axis in range(3):
            l = int(low[i, axis])
            r = int(high[i, axis])
            w1[i, hinge_columns[axis][l]] -= gain
            w1[i, hinge_columns[axis][r]] -= gain
            w1[i, raw_columns[axis]] += gain
            bias += gain * (shifts[axis] - planes[axis][l])
        b1[i] = bias

    # If S=sum B_i and C=sum color_i*B_i, sigmoid(log C-log(S-C))=C/S.
    # Fixed linear interpolation of log uses only explicit secant slopes.
    knots = np.geomspace(0.001, 16.0, 22)
    slopes = np.diff(np.log(knots)) / np.diff(knots)
    coefficients = np.concatenate([slopes[:1], np.diff(slopes)])
    w2 = weights['pts_linears.2.weight']
    b2 = weights['pts_linears.2.bias']
    w3 = weights['pts_linears.3.weight']
    b3 = weights['pts_linears.3.bias']
    for channel in range(3):
        for complement in range(2):
            start = (2 * channel + complement) * 21
            stop = start + 21
            value = colors[:, channel] if complement == 0 else 1.0 - colors[:, channel]
            w2[start:stop, :count] = value[None, :]
            b2[start:stop] = -knots[:-1]
            w3[channel, start:stop] = coefficients if complement == 0 else -coefficients
    w2[126, :count] = 1.0
    w3[3, 126] = 1.0
    b3[:3] = 32.0
    weights['alpha_linear.weight'][0, 3] = 10.0 / spacing
    for channel in range(3):
        weights['feature_linear.weight'][channel, channel] = 1.0
        weights['views_linears.0.weight'][channel, channel] = 1.0
        weights['rgb_linear.weight'][channel, channel] = 1.0
    weights['rgb_linear.bias'][:] = -32.0
    return weights
