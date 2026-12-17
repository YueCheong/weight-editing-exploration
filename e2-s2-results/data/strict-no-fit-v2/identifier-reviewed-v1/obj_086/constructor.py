import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree


def _empty_weights():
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


def _make_axes(lo, hi, resolution):
    step = float(np.max(hi - lo)) / float(resolution)
    axes = []
    for a in range(3):
        count = max(3, int(np.ceil((hi[a] - lo[a]) / step)))
        axes.append(lo[a] + step * (np.arange(count, dtype=np.float64) + 0.5))
    return axes, step


def _carve(axes, fields, cameras, intrinsics):
    mesh = np.meshgrid(*axes, indexing='ij')
    points = np.stack([a.ravel() for a in mesh], axis=1)
    del mesh
    indices = np.arange(len(points), dtype=np.int64)
    for v in range(len(cameras)):
        if not len(points):
            break
        camera = cameras[v]
        p = (points - camera[:3, 3]) @ camera[:3, :3]
        depth = -p[:, 2]
        denominator = np.maximum(depth, 1.0e-10)
        u = intrinsics[v, 0, 0] * p[:, 0] / denominator + intrinsics[v, 0, 2]
        y = -intrinsics[v, 1, 1] * p[:, 1] / denominator + intrinsics[v, 1, 2]
        distance = ndimage.map_coordinates(fields[v], [y, u], order=1,
                                           mode='constant', cval=-1000.0,
                                           prefilter=False)
        keep = (depth >= 2.0) & (depth <= 6.0) & (distance >= -0.15)
        points = points[keep]
        indices = indices[keep]
    return points, indices


def _surface_colors(points, normals, images, cameras, intrinsics, fields, step, fallback):
    count = len(points)
    total = np.zeros(count, np.float64)
    accum = np.zeros((count, 3), np.float64)
    height, width = images.shape[1:3]
    for v in range(len(cameras)):
        camera = cameras[v]
        p = (points - camera[:3, 3]) @ camera[:3, :3]
        depth = -p[:, 2]
        denominator = np.maximum(depth, 1.0e-10)
        u = intrinsics[v, 0, 0] * p[:, 0] / denominator + intrinsics[v, 0, 2]
        y = -intrinsics[v, 1, 1] * p[:, 1] / denominator + intrinsics[v, 1, 2]
        valid = (depth > 0.0) & (u >= 0) & (u <= width - 1) & (y >= 0) & (y <= height - 1)
        ix = np.clip(np.rint(u).astype(np.int64), 0, width - 1)
        iy = np.clip(np.rint(y).astype(np.int64), 0, height - 1)
        pixel = iy * width + ix
        # Geometric visibility from the closest projected hull boundary.
        front = np.full(height * width, np.inf, np.float64)
        np.minimum.at(front, pixel[valid], depth[valid])
        front = ndimage.minimum_filter(front.reshape(height, width), size=3,
                                       mode='constant', cval=np.inf).ravel()
        toward = camera[:3, 3] - points
        toward /= np.maximum(np.sqrt(np.sum(toward * toward, axis=1, keepdims=True)), 1.0e-12)
        cosine = np.sum(normals * toward, axis=1)
        inside = ndimage.map_coordinates(fields[v], [y, u], order=1,
                                         mode='constant', cval=-1000.0,
                                         prefilter=False)
        visible = valid & (cosine > 0.12) & (inside > 1.0)
        visible &= depth <= front[pixel] + 2.8 * step
        selected = np.flatnonzero(visible)
        if not len(selected):
            continue
        weight = cosine[selected] ** 4
        sampled = np.empty((len(selected), 3), np.float64)
        for channel in range(3):
            sampled[:, channel] = ndimage.map_coordinates(
                images[v, :, :, channel].astype(np.float32),
                [y[selected], u[selected]], order=1, mode='nearest', prefilter=False) / 255.0
        accum[selected] += weight[:, None] * sampled
        total[selected] += weight
    colors = np.empty((count, 3), np.float64)
    good = total > 1.0e-12
    if np.any(good):
        colors[good] = accum[good] / total[good, None]
        if np.any(~good):
            tree = cKDTree(points[good])
            _, nearest = tree.query(points[~good], k=1)
            colors[~good] = colors[good][nearest]
    else:
        colors[:] = fallback
    return np.clip(colors, 0.015, 0.985)


def _local_median(points, values, queries, count):
    count = min(int(count), len(points))
    _, indices = cKDTree(points).query(queries, k=count)
    if count == 1:
        return values[indices]
    return np.median(values[indices], axis=1)


def _upper_surface(xy, directions, levels, supports, fallback):
    # Intersect vertical intervals with the affine halfspaces in each slab.
    projected = xy @ directions.T
    result = np.full(len(xy), -np.inf, np.float64)
    for k in range(len(levels) - 1):
        lower = np.full(len(xy), levels[k], np.float64)
        upper = np.full(len(xy), levels[k + 1], np.float64)
        valid = np.ones(len(xy), bool)
        slope = (supports[k + 1] - supports[k]) / (levels[k + 1] - levels[k])
        offset = projected - supports[k]
        for j in range(len(directions)):
            if abs(slope[j]) < 1.0e-12:
                valid &= offset[:, j] <= 1.0e-10
            elif slope[j] > 0:
                lower = np.maximum(lower, levels[k] + offset[:, j] / slope[j])
            else:
                upper = np.minimum(upper, levels[k] + offset[:, j] / slope[j])
        valid &= lower <= upper + 1.0e-10
        result[valid] = np.maximum(result[valid], upper[valid])
    return np.where(np.isfinite(result), result, fallback)


def build(images, cameras, intrinsics):
    images = np.asarray(images)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    weights = _empty_weights()
    masks = []
    fields = []
    view_medians = []
    lo = np.full(3, -np.inf, np.float64)
    hi = np.full(3, np.inf, np.float64)

    # Bounds of the intersection of foreground frusta, with the specified
    # unnormalized-ray near and far distances. No camera inversion is used.
    for v in range(len(images)):
        mask = ndimage.binary_fill_holes(np.min(images[v], axis=2) < 247)
        if not np.any(mask):
            return weights
        masks.append(mask)
        fields.append((ndimage.distance_transform_edt(mask) -
                       ndimage.distance_transform_edt(~mask)).astype(np.float32))
        view_medians.append(np.median(images[v][mask], axis=0) / 255.0)
        yy, xx = np.nonzero(mask)
        left, right = float(xx.min()) - 1.0, float(xx.max()) + 1.0
        top, bottom = float(yy.min()) - 1.0, float(yy.max()) + 1.0
        uv = np.array([[left, top], [right, top], [left, bottom], [right, bottom]])
        local = np.column_stack(((uv[:, 0] - intrinsics[v, 0, 2]) / intrinsics[v, 0, 0],
                                 -(uv[:, 1] - intrinsics[v, 1, 2]) / intrinsics[v, 1, 1],
                                 -np.ones(4)))
        rays = local @ cameras[v, :3, :3].T
        origin = cameras[v, :3, 3]
        corners = np.concatenate((origin + 2.0 * rays, origin + 6.0 * rays), axis=0)
        lo = np.maximum(lo, corners.min(axis=0))
        hi = np.minimum(hi, corners.max(axis=0))
    if np.any(hi <= lo):
        return weights
    fallback = np.median(np.asarray(view_medians), axis=0)

    # Two prescribed grid resolutions; both operations are silhouette carving.
    coarse_axes, coarse_step = _make_axes(lo, hi, 80)
    coarse, _ = _carve(coarse_axes, fields, cameras, intrinsics)
    if not len(coarse):
        return weights
    fine_lo = np.maximum(lo, coarse.min(axis=0) - 3.0 * coarse_step)
    fine_hi = np.minimum(hi, coarse.max(axis=0) + 3.0 * coarse_step)
    axes, step = _make_axes(fine_lo, fine_hi, 224)
    del coarse
    points, occupied_indices = _carve(axes, fields, cameras, intrinsics)
    if not len(points):
        return weights
    shape = tuple(len(a) for a in axes)
    occupied = np.zeros(shape, bool)
    occupied.ravel()[occupied_indices] = True
    object_lo = points.min(axis=0) - 0.5 * step
    object_hi = points.max(axis=0) + 0.5 * step
    span = float(np.max(object_hi - object_lo))
    del points, occupied_indices

    # Convex horizontal sections retain a nonconvex longitudinal profile.
    direction_count = 24
    knot_count = 80
    angle = 2.0 * np.pi * np.arange(direction_count) / direction_count
    directions = np.column_stack((np.cos(angle), np.sin(angle)))
    valid_z = np.flatnonzero(np.any(occupied, axis=(0, 1)))
    raw_support = np.empty((len(valid_z), direction_count), np.float64)
    for k, iz in enumerate(valid_z):
        ix, iy = np.nonzero(occupied[:, :, iz])
        xy = np.column_stack((axes[0][ix], axes[1][iy]))
        raw_support[k] = np.max(xy @ directions.T, axis=0)
    z_low = axes[2][valid_z[0]] - 0.5 * step
    z_high = axes[2][valid_z[-1]] + 0.5 * step
    levels = np.linspace(z_low, z_high, knot_count)
    support = np.empty((knot_count, direction_count), np.float64)
    for j in range(direction_count):
        support[:, j] = np.interp(levels, axes[2][valid_z], raw_support[:, j]) + 0.45 * step

    # Boundary normals and direct visible-pixel color transfer.
    boundary = occupied & ~ndimage.binary_erosion(occupied)
    surface_flat = np.flatnonzero(boundary.ravel())
    surface_indices = np.unravel_index(surface_flat, shape)
    surface_points = np.column_stack([axes[a][surface_indices[a]] for a in range(3)])
    signed = (ndimage.distance_transform_edt(~occupied) -
              ndimage.distance_transform_edt(occupied)).astype(np.float32)
    gradient = np.gradient(ndimage.gaussian_filter(signed, 1.0))
    normals = np.column_stack([g[surface_indices] for g in gradient]).astype(np.float64)
    normals /= np.maximum(np.sqrt(np.sum(normals * normals, axis=1, keepdims=True)), 1.0e-12)
    del signed, gradient, boundary
    colors = _surface_colors(surface_points, normals, images, cameras, intrinsics,
                             fields, step, fallback)

    column_valid = np.any(occupied, axis=2)
    tx, ty = np.nonzero(column_valid)
    tz_all = shape[2] - 1 - np.argmax(occupied[:, :, ::-1], axis=2)
    tz = tz_all[tx, ty]
    top_points = np.column_stack((axes[0][tx], axes[1][ty], axes[2][tz]))
    surface_lookup = np.full(occupied.size, -1, np.int64)
    surface_lookup[surface_flat] = np.arange(len(surface_flat))
    top_flat = (tx * shape[1] + ty) * shape[2] + tz
    top_colors = colors[surface_lookup[top_flat]]

    # Fixed triangular grid, padded so its hats partition unity on the object.
    grid_size = 10
    hx = (object_hi[0] - object_lo[0]) / (grid_size - 3)
    hy = (object_hi[1] - object_lo[1]) / (grid_size - 3)
    x0 = object_lo[0] - hx
    y0 = object_lo[1] - hy
    gi, gj = np.meshgrid(np.arange(grid_size), np.arange(grid_size), indexing='ij')
    nodes = np.column_stack((x0 + hx * gi.ravel(), y0 + hy * gj.ravel()))
    side = normals[:, 2] < 0.4
    if not np.any(side):
        side = np.ones(len(normals), bool)
    side_rgb = _local_median(surface_points[side, :2], colors[side], nodes, 64)
    top_rgb = _local_median(top_points[:, :2], top_colors, nodes, 32)
    fallback_height = _local_median(top_points[:, :2], top_points[:, 2:3], nodes, 1)[:, 0]
    heights = _upper_surface(nodes, directions, levels, support, fallback_height + 0.45 * step)
    side_rgb = np.clip(side_rgb, 0.015, 0.985)
    top_rgb = np.clip(top_rgb, 0.015, 0.985)
    side_logit = np.log(side_rgb / (1.0 - side_rgb))
    top_logit = np.log(top_rgb / (1.0 - top_rgb))
    delta = top_logit - side_logit

    a0 = weights['pts_linears.0.weight']
    b0 = weights['pts_linears.0.bias']
    a1 = weights['pts_linears.1.weight']
    b1 = weights['pts_linears.1.bias']
    a2 = weights['pts_linears.2.weight']
    b2 = weights['pts_linears.2.bias']
    a3 = weights['pts_linears.3.weight']

    # Only raw positional channels are needed; undo q = XYZ / 10 exactly.
    for axis in range(3):
        a0[2 * axis, axis] = 10.0
        a0[2 * axis + 1, axis] = -10.0
    z_start = 6
    for k, z in enumerate(levels):
        a0[z_start + k, 2] = 10.0
        b0[z_start + k] = -z
    x_start = z_start + knot_count
    y_start = x_start + grid_size
    diagonal_start = y_start + grid_size
    for i in range(grid_size):
        a0[x_start + i, 0] = 10.0 / hx
        b0[x_start + i] = -x0 / hx - i
        a0[y_start + i, 1] = 10.0 / hy
        b0[y_start + i] = -y0 / hy - i
    for k in range(-(grid_size - 1), grid_size):
        row = diagonal_start + k + grid_size - 1
        a0[row, 0] = 10.0 / hx
        a0[row, 1] = -10.0 / hy
        b0[row] = -x0 / hx + y0 / hy - k

    # phi = ReLU(1 + dx - ReLU(dx) - ReLU(dy) - ReLU(dx-dy)).
    node_count = grid_size * grid_size
    for i in range(grid_size):
        for j in range(grid_size):
            row = i * grid_size + j
            a1[row, 0] = 1.0 / hx
            a1[row, 1] = -1.0 / hx
            a1[row, x_start + i] = -1.0
            a1[row, y_start + j] = -1.0
            a1[row, diagonal_start + i - j + grid_size - 1] = -1.0
            b1[row] = 1.0 - x0 / hx - i

    # Exact hinge coefficients for prescribed piecewise linear interpolation.
    slopes = np.diff(support, axis=0) / np.diff(levels)[:, None]
    coefficients = np.empty_like(support)
    coefficients[0] = slopes[0]
    coefficients[1:-1] = slopes[1:] - slopes[:-1]
    coefficients[-1] = -slopes[-1]
    for j in range(direction_count):
        row = node_count + j
        a1[row, 0] = directions[j, 0]
        a1[row, 1] = -directions[j, 0]
        a1[row, 2] = directions[j, 1]
        a1[row, 3] = -directions[j, 1]
        a1[row, z_start:z_start + knot_count] = -coefficients[:, j]
        b1[row] = -support[0, j]
    lower_row = node_count + direction_count
    upper_row = lower_row + 1
    a1[lower_row, 4], a1[lower_row, 5] = -1.0, 1.0
    b1[lower_row] = z_low
    a1[upper_row, 4], a1[upper_row, 5] = 1.0, -1.0
    b1[upper_row] = -z_high
    a1[126, 4] = 1.0
    a1[127, 5] = 1.0

    epsilon = 0.55 * step
    a2[0, node_count:upper_row + 1] = -1.0
    b2[0] = epsilon
    # Signed distance in z to the interpolated upper envelope.
    a2[1, :node_count] = -heights
    a2[1, 126], a2[1, 127] = 1.0, -1.0
    a2[2] = -a2[1]
    color_shift = 6.0
    for c in range(3):
        a2[3 + c, :node_count] = side_logit[:, c] + color_shift
        a2[6 + c, :node_count] = delta[:, c]
        a2[9 + c, :node_count] = -delta[:, c]
    for i in range(12):
        a3[i, i] = 1.0
    weights['alpha_linear.weight'][0, 0] = 450.0 / (span * epsilon)

    feature = weights['feature_linear.weight']
    for c in range(3):
        feature[c, 3 + c] = 1.0
        feature[3 + c, 6 + c] = 1.0
        feature[6 + c, 9 + c] = 1.0
    feature[9, 1], feature[9, 2] = 1.0, -1.0
    view = weights['views_linears.0.weight']
    view_bias = weights['views_linears.0.bias']
    rgb = weights['rgb_linear.weight']
    sharpness = 4.0 / step
    cap_extension = 0.8 * step
    ray_extension = 3.0 * step
    for c in range(3):
        view[c, c] = 1.0
        for row, source in [(3 + c, 3 + c), (6 + c, 6 + c)]:
            view[row, source] = 1.0
            view[row, 9] = sharpness
            # Direction channel 2 is world d_z, with the specified ray sign.
            view[row, 128 + 2] = -sharpness * ray_extension
            view_bias[row] = sharpness * cap_extension
        # ReLU(delta_positive+t)-ReLU(delta_negative+t) gives a
        # bounded continuous transition from side to upper-surface logits.
        rgb[c, c] = 1.0
        rgb[c, 3 + c] = 1.0
        rgb[c, 6 + c] = -1.0
        weights['rgb_linear.bias'][c] = -color_shift
    return weights
