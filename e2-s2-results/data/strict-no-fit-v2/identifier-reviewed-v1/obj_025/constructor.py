import numpy as np
import scipy.ndimage as ndi


def _sample(a, u, v):
    h, w = a.shape[:2]
    u = np.clip(u, 0.0, w - 1.000001)
    v = np.clip(v, 0.0, h - 1.000001)
    x = np.floor(u).astype(np.int64)
    y = np.floor(v).astype(np.int64)
    tx = u - x
    ty = v - y
    if a.ndim == 3:
        tx = tx[:, None]
        ty = ty[:, None]
    return ((1.0 - tx) * (1.0 - ty) * a[y, x]
            + tx * (1.0 - ty) * a[y, x + 1]
            + (1.0 - tx) * ty * a[y + 1, x]
            + tx * ty * a[y + 1, x + 1])


def _foreground(images):
    masks = []
    distances = []
    for im in images:
        border = np.concatenate((im[:4].reshape(-1, 3),
                                 im[-4:].reshape(-1, 3),
                                 im[:, :4].reshape(-1, 3),
                                 im[:, -4:].reshape(-1, 3)), axis=0)
        background = np.median(border.astype(np.float64), axis=0)
        mask = np.max(np.abs(im.astype(np.float64) - background), axis=2) > 10.0
        mask = ndi.binary_closing(mask, iterations=1)
        labels, count = ndi.label(mask)
        if count == 0:
            raise ValueError('No foreground component found.')
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        mask = labels == int(np.argmax(sizes))
        mask = ndi.binary_fill_holes(mask)
        masks.append(mask)
        distances.append((ndi.distance_transform_edt(mask)
                          - ndi.distance_transform_edt(~mask)).astype(np.float32))
    return masks, distances


def _carved_points(masks, distances, cameras, intrinsics):
    lower = np.full(3, -np.inf)
    upper = np.full(3, np.inf)
    for mask, camera, K in zip(masks, cameras, intrinsics):
        yy, xx = np.nonzero(mask)
        us = [float(xx.min()) - 1.5, float(xx.max()) + 1.5]
        vs = [float(yy.min()) - 1.5, float(yy.max()) + 1.5]
        local = np.array([[(u - K[0, 2]) / K[0, 0],
                           -(v - K[1, 2]) / K[1, 1], -1.0]
                          for u in us for v in vs])
        rays = local @ camera[:3, :3].T
        origin = camera[:3, 3]
        corners = np.concatenate((origin + 2.0 * rays,
                                  origin + 6.0 * rays), axis=0)
        lower = np.maximum(lower, corners.min(axis=0))
        upper = np.minimum(upper, corners.max(axis=0))
    if np.any(upper <= lower):
        raise ValueError('Empty camera-frustum bounds.')
    resolution = np.full(3, 128, dtype=np.int64)
    resolution[int(np.argmax(upper - lower))] = 192
    axes = [np.linspace(lower[k], upper[k], int(resolution[k])) for k in range(3)]
    total = int(np.prod(resolution))
    flat = np.arange(total, dtype=np.int64)
    points = np.empty((total, 3), dtype=np.float64)
    points[:, 2] = axes[2][flat % resolution[2]]
    points[:, 1] = axes[1][(flat // resolution[2]) % resolution[1]]
    points[:, 0] = axes[0][flat // (resolution[1] * resolution[2])]
    del flat
    order = np.argsort(np.abs(cameras[:, 2, 2]), kind='stable')
    for view in order:
        camera = cameras[view]
        K = intrinsics[view]
        field = distances[view]
        height, width = field.shape
        keep = np.zeros(len(points), dtype=bool)
        for start in range(0, len(points), 65536):
            stop = min(start + 65536, len(points))
            pc = (points[start:stop] - camera[:3, 3]) @ camera[:3, :3]
            depth = -pc[:, 2]
            safe = np.maximum(depth, 1e-12)
            u = K[0, 2] + K[0, 0] * pc[:, 0] / safe
            v = K[1, 2] - K[1, 1] * pc[:, 1] / safe
            valid = ((depth >= 2.0) & (depth <= 6.0)
                     & (u >= 0.0) & (u <= width - 1.0)
                     & (v >= 0.0) & (v <= height - 1.0))
            valid &= _sample(field, u, v) >= -0.25
            keep[start:stop] = valid
        points = points[keep]
        if len(points) == 0:
            raise ValueError('Silhouette intersection is empty at the fixed grid resolution.')
    return points, axes


def _geometry(points, axes):
    steps = np.array([a[1] - a[0] for a in axes])
    h = int(np.argmax(np.ptp(points, axis=0)))
    a, b = [j for j in range(3) if j != h]
    angle = np.arange(18, dtype=np.float64) * (2.0 * np.pi / 18.0)
    directions = np.stack((np.cos(angle), np.sin(angle)), axis=1)
    slice_index = np.rint((points[:, h] - axes[h][0]) / steps[h]).astype(np.int64)
    ids = np.unique(slice_index)
    zs = axes[h][ids]
    supports = []
    centers = []
    halfwidths = []
    for index in ids:
        xy = points[slice_index == index][:, [a, b]]
        supports.append(np.max(xy @ directions.T, axis=0))
        centers.append(np.mean(xy, axis=0))
        halfwidths.append(0.5 * np.ptp(xy, axis=0))
    supports = np.asarray(supports)
    centers = np.asarray(centers)
    halfwidths = np.asarray(halfwidths)
    supports = ndi.median_filter(supports, size=(3, 1), mode='nearest')
    centers = ndi.median_filter(centers, size=(3, 1), mode='nearest')
    padding = 0.45 * (np.abs(directions[:, 0]) * steps[a]
                      + np.abs(directions[:, 1]) * steps[b])
    supports += padding[None, :]
    bottom = float(zs[0] - 0.45 * steps[h])
    top = float(zs[-1] + 0.45 * steps[h])
    height = top - bottom
    if height <= 0.0 or len(zs) < 3:
        raise ValueError('Insufficient geometric extent.')
    levels = bottom + height * np.array([0.0, 0.035, 0.50, 0.945, 0.985, 1.0])
    S = np.stack([np.interp(levels, zs, supports[:, j]) for j in range(18)], axis=1)
    bottom_rows = zs <= bottom + 0.02 * height
    top_rows = zs >= top - 0.025 * height
    if not np.any(bottom_rows):
        bottom_rows[0] = True
    if not np.any(top_rows):
        top_rows[-1] = True
    S[0] = np.max(supports[bottom_rows], axis=0)
    rim_support = np.max(supports[top_rows], axis=0)
    S[-2] = rim_support
    S[-1] = rim_support
    normals = []
    bounds = []
    for k in range(5):
        slope = (S[k + 1] - S[k]) / (levels[k + 1] - levels[k])
        N = np.zeros((20, 3), dtype=np.float64)
        B = np.zeros(20, dtype=np.float64)
        N[:18, a] = directions[:, 0]
        N[:18, b] = directions[:, 1]
        N[:18, h] = -slope
        B[:18] = S[k] - slope * levels[k]
        N[18, h] = -1.0
        B[18] = -levels[k]
        N[19, h] = 1.0
        B[19] = levels[k + 1]
        length = np.sqrt(np.sum(N * N, axis=1))
        normals.append(N / length[:, None])
        bounds.append(B / length)
    central = (zs >= bottom + 0.1 * height) & (zs <= bottom + 0.9 * height)
    center = np.median(centers[central], axis=0)
    radius = np.maximum(np.median(halfwidths[central], axis=0), steps[[a, b]] * 2.0)
    return dict(a=a, b=b, h=h, levels=levels, supports=S,
                directions=directions, slice_z=zs, centers=centers,
                center=center, radius=radius, bottom=bottom, top=top,
                height=height, normals=normals, bounds=bounds)


def _section(g, z):
    levels = g['levels']
    k = int(np.clip(np.searchsorted(levels, z, side='right') - 1, 0, 4))
    t = (z - levels[k]) / (levels[k + 1] - levels[k])
    support = (1.0 - t) * g['supports'][k] + t * g['supports'][k + 1]
    slope = (g['supports'][k + 1] - g['supports'][k]) / (levels[k + 1] - levels[k])
    center = np.array([np.interp(z, g['slice_z'], g['centers'][:, j]) for j in range(2)])
    return support, slope, center


def _make_nodes(g):
    a, b, h = g['a'], g['b'], g['h']
    u = g['center'][0] + np.linspace(-0.68, 0.68, 4) * g['radius'][0]
    v = g['center'][1] + np.linspace(-0.68, 0.68, 3) * g['radius'][1]
    z = g['bottom'] + g['height'] * np.array([0.06, 0.34, 0.64, 0.94])
    points = []
    normals = []
    for i in range(len(u)):
        for j in range(len(v)):
            for zz in z:
                support, slope, center = _section(g, zz)
                outer_u = i == 0 or i == len(u) - 1
                outer_v = j == 0 or j == len(v) - 1
                if outer_u and not outer_v:
                    base = np.array([center[0], v[j]])
                    ray = np.array([-1.0 if i == 0 else 1.0, 0.0])
                elif outer_v and not outer_u:
                    base = np.array([u[i], center[1]])
                    ray = np.array([0.0, -1.0 if j == 0 else 1.0])
                else:
                    base = center.copy()
                    ray = np.array([u[i], v[j]]) - center
                    length = float(np.sqrt(np.sum(ray * ray)))
                    ray = ray / length if length > 1e-12 else np.array([1.0, 0.0])
                denominator = g['directions'] @ ray
                numerator = support - g['directions'] @ base
                distance = np.full(18, np.inf)
                positive = denominator > 1e-10
                distance[positive] = numerator[positive] / denominator[positive]
                face = int(np.argmin(distance))
                xy = base + max(float(distance[face]), 0.0) * ray
                p = np.zeros(3)
                p[a], p[b], p[h] = xy[0], xy[1], zz
                n = np.zeros(3)
                n[a], n[b] = g['directions'][face]
                n[h] = -slope[face]
                n /= np.sqrt(np.sum(n * n))
                points.append(p)
                normals.append(n)
    _, _, top_center = _section(g, g['top'] - 0.03 * g['height'])
    top_support = g['supports'][-1]
    for i in range(len(u)):
        for j in range(len(v)):
            xy = np.array([u[i], v[j]])
            ray = xy - top_center
            denominator = g['directions'] @ ray
            numerator = top_support - g['directions'] @ top_center
            positive = denominator > 1e-10
            factor = 1.0
            if np.any(positive):
                factor = min(1.0, 0.95 * float(np.min(numerator[positive] / denominator[positive])))
            xy = top_center + max(factor, 0.0) * ray
            p = np.zeros(3)
            p[a], p[b], p[h] = xy[0], xy[1], g['top']
            n = np.zeros(3)
            n[h] = 1.0
            points.append(p)
            normals.append(n)
    return (u, v, z), np.asarray(points), np.asarray(normals)


def _first_intersection(origin, rays, g):
    first = np.full(len(rays), np.inf)
    for N, B in zip(g['normals'], g['bounds']):
        denominator = rays @ N.T
        numerator = B - N @ origin
        nonparallel = np.abs(denominator) > 1e-12
        ratio = np.divide(numerator[None, :], denominator,
                          out=np.zeros_like(denominator), where=nonparallel)
        enter = np.max(np.where(denominator < -1e-12, ratio, -np.inf), axis=1)
        leave = np.min(np.where(denominator > 1e-12, ratio, np.inf), axis=1)
        parallel_outside = np.any((~nonparallel) & (numerator[None, :] < -1e-8), axis=1)
        enter = np.maximum(enter, 0.0)
        valid = (leave + 1e-7 >= enter) & (~parallel_outside)
        first = np.minimum(first, np.where(valid, enter, np.inf))
    return first


def _observe_colors(images, cameras, intrinsics, masks, distances, points, normals, g):
    count = len(points)
    total = np.zeros((count, 3))
    weight = np.zeros(count)
    fallback_total = np.zeros((count, 3))
    fallback_weight = np.zeros(count)
    samples = []
    for im, camera, K, mask, field in zip(images, cameras, intrinsics, masks, distances):
        rgb = im.astype(np.float64) / 255.0
        foreground = rgb[mask]
        stride = max(1, len(foreground) // 1000)
        samples.append(foreground[::stride][:1000])
        blurred = ndi.gaussian_filter(rgb, sigma=(1.0, 1.0, 0.0), mode='nearest')
        origin = camera[:3, 3]
        rays = points - origin
        distance = np.sqrt(np.sum(rays * rays, axis=1))
        toward_camera = -rays / np.maximum(distance[:, None], 1e-12)
        facing = np.maximum(np.sum(normals * toward_camera, axis=1), 0.0)
        pc = rays @ camera[:3, :3]
        depth = -pc[:, 2]
        safe = np.maximum(depth, 1e-12)
        u = K[0, 2] + K[0, 0] * pc[:, 0] / safe
        v = K[1, 2] - K[1, 1] * pc[:, 1] / safe
        hh, ww = mask.shape
        valid = ((depth >= 2.0) & (depth <= 6.0)
                 & (u >= 1.0) & (u <= ww - 2.0)
                 & (v >= 1.0) & (v <= hh - 2.0)
                 & (_sample(field, u, v) >= 1.0))
        observed = _sample(blurred, u, v)
        first = _first_intersection(origin, rays, g)
        visible = first >= 1.0 - 0.025 * g['height'] / np.maximum(distance, 1e-12)
        w = facing ** 6 * valid * visible
        wf = facing ** 2 * valid
        total += observed * w[:, None]
        weight += w
        fallback_total += observed * wf[:, None]
        fallback_weight += wf
    base = np.median(np.concatenate(samples, axis=0), axis=0)
    colors = np.tile(base, (count, 1))
    use_fallback = fallback_weight > 1e-12
    colors[use_fallback] = fallback_total[use_fallback] / fallback_weight[use_fallback, None]
    use = weight > 1e-12
    colors[use] = total[use] / weight[use, None]
    return np.clip(colors, 0.015, 0.985), np.clip(base, 0.015, 0.985)


def _compile(g, knots, colors, base):
    W = [np.zeros((128, 63), dtype=np.float64)]
    W += [np.zeros((128, 128), dtype=np.float64) for _ in range(3)]
    B = [np.zeros(128, dtype=np.float64) for _ in range(4)]
    used = [0, 0, 0, 0]

    def unit(layer, bias=0.0):
        index = used[layer]
        if index >= 128:
            raise ValueError('Analytic construction exceeds hidden width.')
        used[layer] += 1
        B[layer][index] = bias
        return index

    epsilon = g['height'] / 400.0
    geometry0 = []
    for N, bound in zip(g['normals'], g['bounds']):
        rows = []
        for n, c in zip(N, bound):
            row = unit(0, -c / epsilon)
            W[0][row, :3] = 10.0 * n / epsilon
            rows.append(row)
        geometry0.append(rows)

    distances = []
    for axis, values in zip((g['a'], g['b'], g['h']), knots):
        positive = []
        negative = []
        for value in values:
            row = unit(0, -value)
            W[0][row, axis] = 10.0
            positive.append(row)
            row = unit(0, value)
            W[0][row, axis] = -10.0
            negative.append(row)
        P = np.zeros((len(values), 128))
        M = np.zeros((len(values), 128))
        for k in range(len(values)):
            right = values[min(k + 1, len(values) - 1)] - values[k] if k + 1 < len(values) else values[-1] - values[-2]
            left = values[k] - values[max(k - 1, 0)] if k > 0 else values[1] - values[0]
            P[k, positive[k]] += 1.0 / right
            P[k, positive[-1]] -= 1.0 / right
            M[k, negative[k]] += 1.0 / left
            M[k, negative[0]] -= 1.0 / left
        distances.append((P, M))

    gate_start = g['top'] - 0.030 * g['height']
    gate_end = g['top'] - 0.018 * g['height']
    gate0 = unit(0, -gate_start)
    gate1 = unit(0, -gate_end)
    W[0][gate0, g['h']] = 10.0
    W[0][gate1, g['h']] = 10.0

    geometry1 = []
    for rows in geometry0:
        row = unit(1, 1.0)
        W[1][row, rows] = -1.0
        geometry1.append(row)
    px, mx = distances[0]
    py, my = distances[1]
    pz, mz = distances[2]
    nx, ny, nz = len(px), len(py), len(pz)
    xy_plus = np.empty((nx, ny), dtype=np.int64)
    xy_minus = np.empty((nx, ny), dtype=np.int64)
    for i in range(nx):
        for j in range(ny):
            row = unit(1)
            W[1][row] = px[i] - py[j]
            xy_plus[i, j] = row
            row = unit(1)
            W[1][row] = mx[i] - my[j]
            xy_minus[i, j] = row
    yp, ym, zp, zm = [], [], [], []
    for source, destination in ((py, yp), (my, ym), (pz, zp), (mz, zm)):
        for vector in source:
            row = unit(1)
            W[1][row] = vector
            destination.append(row)
    gate_layer1 = unit(1)
    W[1][gate_layer1, gate0] = 1.0 / (gate_end - gate_start)
    W[1][gate_layer1, gate1] = -1.0 / (gate_end - gate_start)

    side_pairs = []
    tags = []
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                plus = unit(2)
                W[2][plus, xy_plus[i, j]] = 1.0
                W[2][plus, yp[j]] = 1.0
                W[2][plus, zp[k]] = -1.0
                minus = unit(2)
                W[2][minus, xy_minus[i, j]] = 1.0
                W[2][minus, ym[j]] = 1.0
                W[2][minus, zm[k]] = -1.0
                side_pairs.append((plus, minus))
                tags.append((i, j, k))
    zp2, zm2 = [], []
    for source, destination in ((zp, zp2), (zm, zm2)):
        for previous in source:
            row = unit(2)
            W[2][row, previous] = 1.0
            destination.append(row)
    geometry2 = []
    for previous in geometry1:
        row = unit(2)
        W[2][row, previous] = 1.0
        geometry2.append(row)
    gate_layer2 = unit(2)
    W[2][gate_layer2, gate_layer1] = 1.0
    top2 = []
    for i in range(nx):
        for j in range(ny):
            row = unit(2, 1.0)
            W[2][row, xy_plus[i, j]] = -1.0
            W[2][row, yp[j]] = -1.0
            W[2][row, xy_minus[i, j]] = -1.0
            W[2][row, ym[j]] = -1.0
            top2.append(row)

    side3 = []
    for (plus, minus), (_, _, k) in zip(side_pairs, tags):
        row = unit(3, 1.0)
        W[3][row, plus] = -1.0
        W[3][row, minus] = -1.0
        W[3][row, zp2[k]] = -1.0
        W[3][row, zm2[k]] = -1.0
        side3.append(row)
    top3 = []
    for previous in top2:
        row = unit(3)
        W[3][row, previous] = 1.0
        top3.append(row)
    geometry3 = []
    for previous in geometry2:
        row = unit(3)
        W[3][row, previous] = 1.0
        geometry3.append(row)
    gate_layer3 = unit(3)
    W[3][gate_layer3, gate_layer2] = 1.0

    result = {}
    for k in range(4):
        result['pts_linears.%d.weight' % k] = W[k]
        result['pts_linears.%d.bias' % k] = B[k]
    alpha = np.zeros((1, 128))
    alpha[0, geometry3] = 300.0 / g['height']
    result['alpha_linear.weight'] = alpha
    result['alpha_linear.bias'] = np.zeros(1)
    result['feature_linear.weight'] = np.eye(128)
    result['feature_linear.bias'] = np.zeros(128)
    view = np.zeros((64, 155))
    view_bias = np.zeros(64)
    for index, previous in enumerate(side3):
        view[index, previous] = 1.0
        view[index, gate_layer3] = -1.0
    offset = len(side3)
    for index, previous in enumerate(top3):
        row = offset + index
        view[row, previous] = 1.0
        view[row, gate_layer3] = 1.0
        view_bias[row] = -1.0
    result['views_linears.0.weight'] = view
    result['views_linears.0.bias'] = view_bias
    base_logit = np.log(base / (1.0 - base))
    color_logits = np.log(colors / (1.0 - colors))
    rgb = np.zeros((3, 64))
    rgb[:, :len(colors)] = (color_logits - base_logit[None, :]).T
    result['rgb_linear.weight'] = rgb
    result['rgb_linear.bias'] = base_logit
    return {name: np.asarray(value, dtype=np.float32) for name, value in result.items()}


def build(images, cameras, intrinsics):
    images = np.asarray(images)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    if images.ndim != 4 or images.shape[-1] != 3:
        raise ValueError('Expected images with shape (V,H,W,3).')
    if len(images) != len(cameras) or len(images) != len(intrinsics):
        raise ValueError('Image and camera counts differ.')
    masks, distances = _foreground(images)
    points, axes = _carved_points(masks, distances, cameras, intrinsics)
    geometry = _geometry(points, axes)
    del points
    knots, sample_points, sample_normals = _make_nodes(geometry)
    colors, base = _observe_colors(images, cameras, intrinsics, masks, distances,
                                   sample_points, sample_normals, geometry)
    return _compile(geometry, knots, colors, base)
