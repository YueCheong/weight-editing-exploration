import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree


def _unit(x):
    x = np.asarray(x, dtype=np.float64)
    return x / np.maximum(np.sqrt(np.sum(x * x, axis=-1, keepdims=True)), 1e-12)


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


def _project(points, camera, intrinsic):
    # Row-vector equivalent of R.T @ (X - t); no matrix inversion.
    p = (points - camera[:3, 3]) @ camera[:3, :3]
    depth = -p[:, 2]
    den = np.where(np.abs(depth) > 1e-10, depth, 1e-10)
    u = intrinsic[0, 2] + intrinsic[0, 0] * p[:, 0] / den
    v = intrinsic[1, 2] - intrinsic[1, 1] * p[:, 1] / den
    return u, v, depth


def _hull2(points):
    # Monotone-chain planar convex hull, using only cross products.
    if len(points) < 3:
        return points
    p = points[np.lexsort((points[:, 1], points[:, 0]))]
    def cross(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    lower = []
    for a in p:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], a) <= 0:
            lower.pop()
        lower.append(a)
    upper = []
    for a in p[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], a) <= 0:
            upper.pop()
        upper.append(a)
    return np.asarray(lower[:-1] + upper[:-1], dtype=np.float64)


def _sphere_directions(n):
    i = np.arange(n, dtype=np.float64)
    z = 1.0 - 2.0 * (i + 0.5) / n
    angle = i * np.pi * (3.0 - np.sqrt(5.0))
    radius = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    return np.column_stack((radius * np.cos(angle), radius * np.sin(angle), z))


def _cosine_row(weight, bias, row, center, coefficients, constant):
    # Frequency level 3 is sin/cos(8 * XYZ / 10), hence k = 0.8.
    k = 0.8
    coefficients = np.asarray(coefficients, dtype=np.float64)
    start = 3 + 6 * 3
    weight[row, start:start + 3] = coefficients * np.sin(k * center)
    weight[row, start + 3:start + 6] = coefficients * np.cos(k * center)
    bias[row] = constant - np.sum(coefficients)


def build(images, cameras, intrinsics):
    images = np.asarray(images, dtype=np.uint8)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    state = _state()
    V, H, W, _ = images.shape
    masks = []
    expanded = []
    valid_views = []
    image_means = []
    edge_normals = []
    lower_bounds = []
    upper_bounds = []

    for v in range(V):
        im = images[v]
        border = np.concatenate((im[:5].reshape(-1, 3), im[-5:].reshape(-1, 3),
                                 im[:, :5].reshape(-1, 3), im[:, -5:].reshape(-1, 3)), axis=0)
        background = np.median(border.astype(np.float64), axis=0)
        mask = np.max(np.abs(im.astype(np.float64) - background), axis=2) > 12.0
        mask = ndi.binary_closing(mask, iterations=1)
        labels, number = ndi.label(mask)
        if number:
            sizes = np.bincount(labels.ravel())
            sizes[0] = 0
            mask = labels == int(np.argmax(sizes))
            mask = ndi.binary_fill_holes(mask)
        masks.append(mask)
        enlarged = ndi.binary_dilation(mask, iterations=1)
        expanded.append(enlarged)
        if np.count_nonzero(mask) < 16:
            continue
        valid_views.append(v)
        image_means.append(np.mean(im[mask].astype(np.float64) / 255.0, axis=0))
        yy, xx = np.nonzero(enlarged)
        u0, u1 = float(xx.min()) - 0.5, float(xx.max()) + 0.5
        v0, v1 = float(yy.min()) - 0.5, float(yy.max()) + 0.5
        K = intrinsics[v]
        R = cameras[v, :3, :3]
        t = cameras[v, :3, 3]
        rays = np.asarray([[(u - K[0, 2]) / K[0, 0],
                            -(w - K[1, 2]) / K[1, 1], -1.0]
                           for u in (u0, u1) for w in (v0, v1)]) @ R.T
        corners = np.concatenate((t + 2.0 * rays, t + 6.0 * rays), axis=0)
        lower_bounds.append(corners.min(axis=0))
        upper_bounds.append(corners.max(axis=0))

        boundary = enlarged & ~ndi.binary_erosion(enlarged)
        by, bx = np.nonzero(boundary)
        polygon = _hull2(np.column_stack((bx, by)).astype(np.float64))
        for j in range(len(polygon)):
            a = polygon[j]
            e = polygon[(j + 1) % len(polygon)] - a
            length = float(np.sqrt(np.sum(e * e)))
            if length < 8.0:
                continue
            normal2 = np.asarray([e[1], -e[0]]) / length
            intercept = float(normal2 @ a)
            nc = np.asarray([normal2[0] * K[0, 0],
                             -normal2[1] * K[1, 1],
                             intercept - normal2[0] * K[0, 2] - normal2[1] * K[1, 2]])
            edge_normals.append((length, _unit(R @ nc)))

    if not valid_views:
        return state
    lo = np.max(np.asarray(lower_bounds), axis=0)
    hi = np.min(np.asarray(upper_bounds), axis=0)
    if np.any(hi - lo <= 1e-6):
        return state

    resolution = 80
    shape = (resolution, resolution, resolution)
    step = (hi - lo) / (resolution - 1)
    indices = np.indices(shape, dtype=np.int16).reshape(3, -1).T
    points = lo + indices.astype(np.float64) * step
    keep = np.ones(len(points), dtype=bool)
    misses = np.zeros(len(points), dtype=np.uint16)
    # A fixed one-view tolerance suppresses isolated silhouette quantization errors.
    allowed_misses = 1 if len(valid_views) >= 16 else 0
    for v in valid_views:
        active = np.flatnonzero(keep)
        if not len(active):
            return state
        u, w, depth = _project(points[active], cameras[v], intrinsics[v])
        ui = np.rint(u).astype(np.int64)
        wi = np.rint(w).astype(np.int64)
        valid = ((depth >= 2.0) & (depth <= 6.0) &
                 (ui >= 0) & (ui < W) & (wi >= 0) & (wi < H))
        hit = np.zeros(len(active), dtype=bool)
        hit[valid] = expanded[v][wi[valid], ui[valid]]
        misses[active] += (~hit).astype(np.uint16)
        keep[active[misses[active] > allowed_misses]] = False

    occupied = keep.reshape(shape)
    labels, number = ndi.label(occupied)
    if not number:
        return state
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    occupied = labels == int(np.argmax(sizes))
    if np.count_nonzero(occupied) < 8:
        return state
    solid_points = points[occupied.ravel()]
    tight_lo = solid_points.min(axis=0)
    tight_hi = solid_points.max(axis=0)
    span = np.maximum(tight_hi - tight_lo, 2.0 * step)
    scale = float(np.max(span))
    diagonal = float(np.sqrt(np.sum(step * step)))
    transition = 0.55 * float(np.max(step))

    # 56 support planes: axis bounds, fixed spherical directions, and long-edge directions.
    normals = [a for a in np.concatenate((np.eye(3), -np.eye(3), _sphere_directions(42)), axis=0)]
    extra = []
    for length, normal in sorted(edge_normals, key=lambda item: -item[0]):
        if all(float(normal @ other) < 0.985 for other in extra):
            extra.append(normal)
        if len(extra) == 8:
            break
    for normal in _sphere_directions(16):
        if len(extra) == 8:
            break
        extra.append(normal)
    normals = np.asarray(normals + extra[:8], dtype=np.float64)
    supports = np.asarray([np.max(solid_points @ n) + 0.5 * np.sum(np.abs(n) * step)
                           for n in normals])
    first_w = state['pts_linears.0.weight']
    first_b = state['pts_linears.0.bias']
    for j, (normal, support) in enumerate(zip(normals, supports)):
        first_w[j, :3] = 10.0 * normal / transition
        first_b[j] = 1.0 - support / transition

    # 24 empty balls, obtained by one distance-transform maximum per fixed spatial block.
    distance_out = ndi.distance_transform_edt(~occupied, sampling=tuple(step))
    loose = np.ones(len(points), dtype=bool)
    for normal, support in zip(normals, supports):
        loose &= points @ normal <= support + 0.11 * scale
    eligible = loose.reshape(shape) & ~occupied & (distance_out > 1.25 * diagonal)
    order = np.argsort(span)
    divisions = np.empty(3, dtype=np.int64)
    divisions[order] = (2, 3, 4)
    k = 0.8
    for block_number, block in enumerate(np.ndindex(tuple(divisions))):
        starts = np.asarray([block[a] * resolution // divisions[a] for a in range(3)])
        stops = np.asarray([(block[a] + 1) * resolution // divisions[a] for a in range(3)])
        slices = tuple(slice(int(starts[a]), int(stops[a])) for a in range(3))
        eligible_block = eligible[slices]
        if not np.any(eligible_block):
            continue
        distances = np.where(eligible_block, distance_out[slices], -1.0)
        local = np.asarray(np.unravel_index(int(np.argmax(distances)), distances.shape))
        ijk = starts + local
        center = lo + ijk * step
        radius = float(distance_out[tuple(ijk)] - 0.60 * diagonal)
        if radius <= 0.0:
            continue
        denominator = 2.0 * radius * transition
        threshold = 2.0 * (1.0 - np.cos(k * radius)) / (k * k)
        coefficients = np.full(3, 2.0 / (k * k * denominator))
        _cosine_row(first_w, first_b, 56 + block_number, center,
                    coefficients, 1.0 + threshold / denominator)

    surface = occupied & ~ndi.binary_erosion(occupied)
    surface_ids = np.flatnonzero(surface.ravel())
    surface_points = points[surface_ids]
    # Outward directions from local occupied-volume centroids; no normal fitting.
    smoothing = tuple(1.5 * np.max(step) / step)
    mass = ndi.gaussian_filter(occupied.astype(np.float64), smoothing, mode='constant', cval=0.0)
    surface_mass = np.maximum(mass.ravel()[surface_ids], 1e-12)
    surface_normals = np.empty_like(surface_points)
    for a in range(3):
        moment = ndi.gaussian_filter(occupied * points[:, a].reshape(shape), smoothing,
                                     mode='constant', cval=0.0)
        surface_normals[:, a] = surface_points[:, a] - moment.ravel()[surface_ids] / surface_mass
    surface_normals = _unit(surface_normals)

    fallback = np.clip(np.mean(image_means, axis=0), 0.005, 0.995)
    color_sum = np.zeros_like(surface_points)
    color_weight = np.zeros(len(surface_points), dtype=np.float64)
    center_statistic = np.mean(solid_points, axis=0)
    camera_directions = _unit(cameras[valid_views, :3, 3] - center_statistic)
    view_balance = 1.0 / np.maximum(1, np.sum(camera_directions @ camera_directions.T > 0.985, axis=1))

    for local_view, v in enumerate(valid_views):
        u, w, depth = _project(surface_points, cameras[v], intrinsics[v])
        ui = np.rint(u).astype(np.int64)
        wi = np.rint(w).astype(np.int64)
        valid = ((depth > 0.0) & (ui >= 0) & (ui < W) & (wi >= 0) & (wi < H))
        ids = np.flatnonzero(valid)
        if not len(ids):
            continue
        depth_buffer = np.full(H * W, np.inf, dtype=np.float64)
        np.minimum.at(depth_buffer, wi[ids] * W + ui[ids], depth[ids])
        K = intrinsics[v]
        footprint = int(np.clip(np.ceil(np.max(step) * max(K[0, 0], K[1, 1]) /
                                       max(float(np.median(depth[ids])), 1e-6)), 1, 5))
        depth_buffer = ndi.minimum_filter(depth_buffer.reshape(H, W),
                                          size=2 * footprint + 1, mode='constant', cval=np.inf)
        visible = depth[ids] <= depth_buffer[wi[ids], ui[ids]] + 1.8 * diagonal
        inward_pixels = ndi.distance_transform_edt(masks[v])
        edge_weight = np.clip(inward_pixels[wi[ids], ui[ids]] / 3.0, 0.0, 1.0)
        toward_camera = _unit(cameras[v, :3, 3] - surface_points[ids])
        facing = np.maximum(0.0, np.sum(surface_normals[ids] * toward_camera, axis=1))
        weights = visible * edge_weight * facing ** 3 * view_balance[local_view]
        rgb = np.empty((len(ids), 3), dtype=np.float64)
        for channel in range(3):
            rgb[:, channel] = ndi.map_coordinates(images[v, :, :, channel].astype(np.float64) / 255.0,
                                                   [w[ids], u[ids]], order=1, mode='nearest',
                                                   prefilter=False)
        color_sum[ids] += weights[:, None] * rgb
        color_weight[ids] += weights

    observed = color_weight > 1e-8
    surface_colors = np.tile(fallback, (len(surface_points), 1))
    if np.any(observed):
        surface_colors[observed] = color_sum[observed] / color_weight[observed, None]
        if np.any(~observed):
            tree = cKDTree(surface_points[observed])
            nearest = tree.query(surface_points[~observed], k=1)[1]
            surface_colors[~observed] = surface_colors[observed][nearest]
        base_color = np.mean(surface_colors[observed], axis=0)
    else:
        base_color = fallback
    surface_colors = np.clip(surface_colors, 0.005, 0.995)
    base_color = np.clip(base_color, 0.005, 0.995)

    # Up to 48 direct color samples, with fixed compact interpolation supports.
    color_divisions = np.full(3, 4, dtype=np.int64)
    color_divisions[order[0]] = 3
    cell = span / color_divisions
    bins = np.floor((surface_points - tight_lo) / cell).astype(np.int64)
    bins = np.maximum(0, np.minimum(color_divisions - 1, bins))
    node_colors = []
    for block in np.ndindex(tuple(color_divisions)):
        block_array = np.asarray(block)
        members = np.flatnonzero(np.all(bins == block_array, axis=1))
        if not len(members):
            continue
        target = tight_lo + (block_array + 0.5) * cell
        squared = np.sum(((surface_points[members] - target) / cell) ** 2, axis=1)
        representative = int(members[int(np.argmin(squared))])
        center = surface_points[representative]
        normal = surface_normals[representative]
        radii = cell * (1.65 - 0.55 * np.abs(normal))
        local_distance = np.sum(((surface_points[members] - center) / (0.55 * cell)) ** 2, axis=1)
        averaging = np.maximum(0.0, 1.0 - local_distance) ** 2
        averaging *= np.maximum(0.0, surface_normals[members] @ normal) ** 2
        if np.sum(averaging) > 1e-12:
            color = np.sum(averaging[:, None] * surface_colors[members], axis=0) / np.sum(averaging)
        else:
            color = surface_colors[representative]
        color = np.clip(color, 0.005, 0.995)
        row = 80 + len(node_colors)
        coefficients = 2.0 / (k * k * radii * radii)
        _cosine_row(first_w, first_b, row, center, coefficients, 1.0)
        node_colors.append(color)

    second_w = state['pts_linears.1.weight']
    second_b = state['pts_linears.1.bias']
    second_w[0, :80] = -1.0
    second_b[0] = 1.0
    regularizer = 0.03
    second_b[1:4] = regularizer * base_color
    second_b[4:7] = regularizer * (1.0 - base_color)
    for j, color in enumerate(node_colors):
        second_w[1:4, 80 + j] = color
        second_w[4:7, 80 + j] = 1.0 - color

    # sigmoid(log(sum h*c) - log(sum h*(1-c))) is normalized RGB interpolation.
    # Logarithms use predetermined secant interpolation, without a coefficient solve.
    smallest = 0.5 * regularizer * float(np.min(np.concatenate((base_color, 1.0 - base_color))))
    largest = len(node_colors) + regularizer + 1.0
    knots = np.geomspace(max(smallest, 1e-8), largest, 21)
    slopes = np.diff(np.log(knots)) / np.diff(knots)
    log_coefficients = np.concatenate(([slopes[0]], np.diff(slopes)))
    third_w = state['pts_linears.2.weight']
    third_b = state['pts_linears.2.bias']
    third_w[0, 0] = 1.0
    for group in range(6):
        start = 1 + 20 * group
        third_w[start, 1 + group] = 1.0
        for j in range(1, 20):
            third_w[start + j, 1 + group] = 1.0
            third_b[start + j] = -knots[j]
    state['pts_linears.3.weight'][:] = np.eye(128, dtype=np.float32)
    state['alpha_linear.weight'][0, 0] = 180.0 / max(scale, 1e-6)

    feature_w = state['feature_linear.weight']
    view_w = state['views_linears.0.weight']
    rgb_w = state['rgb_linear.weight']
    for channel in range(3):
        positive = 1 + 20 * channel
        negative = 1 + 20 * (channel + 3)
        feature_w[channel, positive:positive + 20] = log_coefficients
        feature_w[channel, negative:negative + 20] = -log_coefficients
        # Identical logarithm interpolation constants cancel in the difference.
        view_w[2 * channel, channel] = 1.0
        view_w[2 * channel + 1, channel] = -1.0
        rgb_w[channel, 2 * channel] = 1.0
        rgb_w[channel, 2 * channel + 1] = -1.0
    # Direction channels remain zero: this construction defines diffuse radiance.
    return {name: np.ascontiguousarray(value, dtype=np.float32) for name, value in state.items()}
