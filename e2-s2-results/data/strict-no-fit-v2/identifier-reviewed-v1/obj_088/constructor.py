import numpy as np
from scipy import ndimage


def _new_state():
    s = {}
    for i in range(4):
        s['pts_linears.%d.weight' % i] = np.zeros((128, 63 if i == 0 else 128), dtype=np.float32)
        s['pts_linears.%d.bias' % i] = np.zeros(128, dtype=np.float32)
    for name, shape in [('alpha_linear', (1, 128)), ('feature_linear', (128, 128)), ('views_linears.0', (64, 155)), ('rgb_linear', (3, 64))]:
        s[name + '.weight'] = np.zeros(shape, dtype=np.float32)
        s[name + '.bias'] = np.zeros(shape[0], dtype=np.float32)
    return s


def _carve(lo, hi, resolution, cameras, intrinsics, masks):
    extent = hi - lo
    nominal = np.max(extent) / float(resolution)
    count = np.maximum(1, np.ceil(extent / nominal).astype(np.int64))
    step = extent / count
    axes = [lo[k] + (np.arange(count[k], dtype=np.float64) + 0.5) * step[k] for k in range(3)]
    points = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1, 3)
    alive = np.ones(len(points), dtype=bool)
    height, width = masks.shape[1:]
    for v in range(len(cameras)):
        ids = np.flatnonzero(alive)
        if len(ids) == 0:
            break
        R = cameras[v, :3, :3]
        t = cameras[v, :3, 3]
        cp = (points[ids] - t) @ R
        z = -cp[:, 2]
        safe_z = np.maximum(z, 1e-12)
        K = intrinsics[v]
        u = K[0, 0] * cp[:, 0] / safe_z + K[0, 2]
        vv = K[1, 2] - K[1, 1] * cp[:, 1] / safe_z
        ui = np.rint(np.clip(u, -1, width)).astype(np.int64)
        vi = np.rint(np.clip(vv, -1, height)).astype(np.int64)
        good = (z >= 2.0) & (z <= 6.0) & (ui >= 0) & (ui < width) & (vi >= 0) & (vi < height)
        accepted = np.zeros(len(ids), dtype=bool)
        ii = np.flatnonzero(good)
        accepted[ii] = masks[v, vi[ii], ui[ii]]
        alive[ids] = accepted
    occupancy = alive.reshape(tuple(count))
    if np.any(occupancy):
        labels, number = ndimage.label(occupancy)
        if number > 1:
            sizes = np.bincount(labels.ravel())
            sizes[0] = 0
            occupancy = labels == np.argmax(sizes)
    return points, occupancy, step


def _axis_intervals(points, normals, offsets, axis):
    p = points.copy()
    p[:, axis] = 0.0
    rhs = offsets[None, :] - p @ normals.T
    coefficients = normals[:, axis]
    positive = coefficients > 1e-10
    negative = coefficients < -1e-10
    parallel = ~(positive | negative)
    upper = np.min(rhs[:, positive] / coefficients[positive], axis=1)
    lower = np.max(rhs[:, negative] / coefficients[negative], axis=1)
    valid = (upper >= lower) & np.all(rhs[:, parallel] >= -1e-9, axis=1)
    return lower, upper, valid


def _bilinear(image, u, v):
    height, width = image.shape[:2]
    u = np.clip(u, 0.0, width - 1.000001)
    v = np.clip(v, 0.0, height - 1.000001)
    x = np.floor(u).astype(np.int64)
    y = np.floor(v).astype(np.int64)
    a = (u - x)[:, None]
    b = (v - y)[:, None]
    return ((1.0 - a) * (1.0 - b) * image[y, x]
            + a * (1.0 - b) * image[y, x + 1]
            + (1.0 - a) * b * image[y + 1, x]
            + a * b * image[y + 1, x + 1])


def _surface_colors(points, normals, offsets, step, images, cameras, intrinsics, raw_masks, fallback):
    slack = offsets[None, :] - points @ normals.T
    facet_weights = np.exp(-np.maximum(slack, 0.0) / max(float(np.max(step)), 1e-8))
    outward = facet_weights @ normals
    outward /= np.maximum(np.sqrt(np.sum(outward * outward, axis=1, keepdims=True)), 1e-12)
    total = np.zeros(len(points), dtype=np.float64)
    accumulated = np.zeros((len(points), 3), dtype=np.float64)
    height, width = images.shape[1:3]
    for v in range(len(cameras)):
        R = cameras[v, :3, :3]
        origin = cameras[v, :3, 3]
        delta = points - origin
        cp = delta @ R
        depth = -cp[:, 2]
        safe_depth = np.maximum(depth, 1e-12)
        K = intrinsics[v]
        u = K[0, 0] * cp[:, 0] / safe_depth + K[0, 2]
        vv = K[1, 2] - K[1, 1] * cp[:, 1] / safe_depth
        valid = (depth >= 2.0) & (depth <= 6.0) & (u >= 0.0) & (u < width - 1) & (vv >= 0.0) & (vv < height - 1)
        length = np.sqrt(np.sum(delta * delta, axis=1))
        toward_camera = -delta / np.maximum(length[:, None], 1e-12)
        cosine = np.clip(np.sum(outward * toward_camera, axis=1), 0.0, 1.0)
        # Scalar ray/half-space intersections determine geometric visibility.
        denominator = delta @ normals.T
        numerator = offsets - normals @ origin
        entry = np.full(denominator.shape, -np.inf, dtype=np.float64)
        np.divide(numerator[None, :], denominator, out=entry, where=denominator < -1e-12)
        visible = np.max(entry, axis=1) >= 1.0 - 1e-5
        distance = ndimage.distance_transform_edt(raw_masks[v])
        ui = np.rint(np.clip(u, 0, width - 1)).astype(np.int64)
        vi = np.rint(np.clip(vv, 0, height - 1)).astype(np.int64)
        margin = np.minimum(distance[vi, ui] / 2.0, 1.0)
        weight = cosine ** 12 * margin * valid * visible
        if not np.any(weight > 0.0):
            continue
        # Foreground-normalized filtering avoids adding the white background.
        m = raw_masks[v].astype(np.float32)
        denominator_image = ndimage.gaussian_filter(m, sigma=2.0, mode='nearest')
        numerator_image = ndimage.gaussian_filter((images[v].astype(np.float32) / 255.0) * m[:, :, None], sigma=(2.0, 2.0, 0.0), mode='nearest')
        filtered = numerator_image / np.maximum(denominator_image[:, :, None], 1e-6)
        color = _bilinear(filtered, u, vv)
        accumulated += weight[:, None] * color
        total += weight
    result = np.broadcast_to(fallback, (len(points), 3)).copy()
    good = total > 1e-12
    result[good] = accumulated[good] / total[good, None]
    return np.clip(result, 0.015, 0.985)


def build(images, cameras, intrinsics):
    images = np.asarray(images)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    state = _new_state()
    if images.ndim != 4 or images.shape[-1] != 3:
        raise ValueError('images must have shape (V,H,W,3)')
    V, height, width, _ = images.shape
    if V == 0:
        return state
    raw = np.min(images, axis=-1) < 249
    if not np.any(raw):
        return state
    masks = np.empty_like(raw)
    for v in range(V):
        masks[v] = ndimage.binary_dilation(ndimage.binary_fill_holes(raw[v]), iterations=1)
    sampled = images[:, ::5, ::5, :][raw[:, ::5, ::5]]
    if len(sampled) == 0:
        sampled = images[raw]
    fallback = np.clip(np.median(sampled, axis=0) / 255.0, 0.015, 0.985)

    # Each truncated foreground frustum supplies an enclosing world AABB.
    lo = np.full(3, -np.inf)
    hi = np.full(3, np.inf)
    for v in range(V):
        yy, xx = np.nonzero(masks[v])
        if len(xx) == 0:
            return state
        u0, u1 = float(xx.min()) - 1.0, float(xx.max()) + 1.0
        v0, v1 = float(yy.min()) - 1.0, float(yy.max()) + 1.0
        pixels = np.array([[u0, v0], [u0, v1], [u1, v0], [u1, v1]], dtype=np.float64)
        K = intrinsics[v]
        directions = np.column_stack(((pixels[:, 0] - K[0, 2]) / K[0, 0], -(pixels[:, 1] - K[1, 2]) / K[1, 1], -np.ones(4)))
        world_directions = directions @ cameras[v, :3, :3].T
        origin = cameras[v, :3, 3]
        corners = np.concatenate((origin + 2.0 * world_directions, origin + 6.0 * world_directions), axis=0)
        lo = np.maximum(lo, corners.min(axis=0))
        hi = np.minimum(hi, corners.max(axis=0))
    if np.any(hi <= lo):
        return state

    # Two predetermined resolutions; neither stage evaluates network outputs.
    points, occupied, step = _carve(lo, hi, 64, cameras, intrinsics, masks)
    if not np.any(occupied):
        return state
    coarse = points[occupied.ravel()]
    refined_lo = np.maximum(lo, coarse.min(axis=0) - 2.0 * step)
    refined_hi = np.minimum(hi, coarse.max(axis=0) + 2.0 * step)
    del coarse, points, occupied
    points, occupied, step = _carve(refined_lo, refined_hi, 144, cameras, intrinsics, masks)
    if not np.any(occupied):
        return state
    interior = points[occupied.ravel()]
    center = np.mean(interior, axis=0)
    extent = np.maximum(interior.max(axis=0) - interior.min(axis=0) + step, 2.0 * step)
    thin = int(np.argmin(extent))
    a, b = [k for k in range(3) if k != thin]
    boundary = occupied & ~ndimage.binary_erosion(occupied)
    surface = points[boundary.ravel()]

    # Six axial directions plus 37 antipodal pairs, scaled only for support sampling.
    normal_list = []
    for axis in range(3):
        e = np.zeros(3)
        e[axis] = 1.0
        normal_list.extend([e.copy(), -e.copy()])
    golden_angle = np.pi * (3.0 - np.sqrt(5.0))
    for i in range(37):
        t = (i + 0.5) / 37.0
        radius = np.sqrt(1.0 - t * t)
        n = np.zeros(3)
        n[thin] = t
        n[a] = radius * np.cos(i * golden_angle)
        n[b] = radius * np.sin(i * golden_angle)
        normal_list.extend([n.copy(), -n.copy()])
    normals = np.asarray(normal_list, dtype=np.float64) / extent[None, :]
    normals /= np.sqrt(np.sum(normals * normals, axis=1, keepdims=True))
    offsets = np.max(surface @ normals.T, axis=0) + 0.35 * (np.abs(normals) @ step)
    del points, occupied, interior, boundary, surface
    lower_bound = -offsets[[1, 3, 5]]
    upper_bound = offsets[[0, 2, 4]]
    transition = max(0.55 * float(np.max(step)), 1e-5)
    density_scale = 240.0 / float(np.max(extent))

    # Shared world-coordinate triangular lattice for all three color slices.
    grid_lo = lower_bound[[a, b]] - 2.0 * transition
    grid_hi = upper_bound[[a, b]] + 2.0 * transition
    grid_step = (grid_hi - grid_lo) / 10.0
    uu, vv = np.meshgrid(np.linspace(grid_lo[0], grid_hi[0], 11), np.linspace(grid_lo[1], grid_hi[1], 11), indexing='ij')
    nodes = np.broadcast_to(center, (121, 3)).copy()
    nodes[:, a] = uu.ravel()
    nodes[:, b] = vv.ravel()
    projected_nodes = nodes.copy()
    low_x, high_x, valid = _axis_intervals(projected_nodes, normals, offsets, thin)
    if not np.all(valid):
        du, dv = np.meshgrid(np.linspace(lower_bound[a], upper_bound[a], 129), np.linspace(lower_bound[b], upper_bound[b], 129), indexing='ij')
        dense = np.broadcast_to(center, (du.size, 3)).copy()
        dense[:, a], dense[:, b] = du.ravel(), dv.ravel()
        _, _, dense_valid = _axis_intervals(dense, normals, offsets, thin)
        dense = np.concatenate((dense[dense_valid], center[None, :]), axis=0)
        for k in np.flatnonzero(~valid):
            distance2 = np.sum((dense[:, [a, b]] - nodes[k, [a, b]]) ** 2, axis=1)
            projected_nodes[k] = dense[int(np.argmin(distance2))]
        low_x, high_x, valid = _axis_intervals(projected_nodes, normals, offsets, thin)
    positive_points = projected_nodes.copy()
    negative_points = projected_nodes.copy()
    positive_points[:, thin] = high_x
    negative_points[:, thin] = low_x

    # The middle slice extends perimeter observations inward by fixed interpolation.
    angles = np.arange(384, dtype=np.float64) * (2.0 * np.pi / 384.0)
    directions = np.zeros((384, 3), dtype=np.float64)
    directions[:, a] = np.cos(angles)
    directions[:, b] = np.sin(angles)
    denominator = directions @ normals.T
    clearance = np.maximum(offsets - normals @ center, 0.0)
    distances = np.full(denominator.shape, np.inf, dtype=np.float64)
    np.divide(clearance[None, :], denominator, out=distances, where=denominator > 1e-12)
    ring = center[None, :] + np.min(distances, axis=1)[:, None] * directions
    query = np.concatenate((positive_points, negative_points, ring), axis=0)
    observed = _surface_colors(query, normals, offsets, step, images, cameras, intrinsics, raw, fallback)
    positive_colors = observed[:121]
    negative_colors = observed[121:242]
    ring_colors = observed[242:]
    distance2 = np.sum((nodes[:, [a, b]][:, None, :] - ring[:, [a, b]][None, :, :]) ** 2, axis=2)
    nearest = np.argpartition(distance2, 3, axis=1)[:, :4]
    distances4 = np.take_along_axis(distance2, nearest, axis=1)
    interpolation_weights = 1.0 / (distances4 + (0.5 * float(np.min(step))) ** 2)
    middle_colors = np.sum(ring_colors[nearest] * interpolation_weights[:, :, None], axis=1) / np.sum(interpolation_weights, axis=1, keepdims=True)
    def logit(c):
        c = np.clip(c, 0.015, 0.985)
        return np.log(c / (1.0 - c))
    lp, ln, lm = logit(positive_colors), logit(negative_colors), logit(middle_colors)

    w0, w1, w2, w3 = [state['pts_linears.%d.weight' % i] for i in range(4)]
    b0, b1, b2, b3 = [state['pts_linears.%d.bias' % i] for i in range(4)]
    # Only the first three positional channels are needed; those channels are XYZ/10.
    w0[:80, :3] = 10.0 * normals
    b0[:80] = -offsets
    u_coefficient = np.zeros(3)
    v_coefficient = np.zeros(3)
    u_coefficient[a] = 10.0 / grid_step[0]
    v_coefficient[b] = 10.0 / grid_step[1]
    u_bias = -grid_lo[0] / grid_step[0]
    v_bias = -grid_lo[1] / grid_step[1]
    for i in range(11):
        w0[80 + i, :3] = u_coefficient
        b0[80 + i] = u_bias - i
        w0[91 + i, :3] = v_coefficient
        b0[91 + i] = v_bias - i
    for k in range(-10, 11):
        w0[102 + k + 10, :3] = u_coefficient - v_coefficient
        b0[102 + k + 10] = u_bias - v_bias - k
    w0[123, :3] = u_coefficient
    b0[123] = u_bias + 32.0

    axis_span = upper_bound[thin] - lower_bound[thin]
    left = center[thin] - 0.23 * axis_span
    right = center[thin] + 0.23 * axis_span
    blend_width = max(0.10 * axis_span, 1e-6)
    positive_start, positive_end = right - 0.5 * blend_width, right + 0.5 * blend_width
    negative_start, negative_end = left - 0.5 * blend_width, left + 0.5 * blend_width
    w0[124, thin] = 10.0 / blend_width
    b0[124] = -positive_start / blend_width
    w0[125, thin] = 10.0 / blend_width
    b0[125] = -positive_end / blend_width
    w0[126, thin] = -10.0 / blend_width
    b0[126] = negative_end / blend_width
    w0[127, thin] = -10.0 / blend_width
    b0[127] = negative_start / blend_width

    # Cardinal triangular hat: ReLU(1+u-i-ReLU(u-i)-ReLU(v-j)-ReLU(u-v-i+j)).
    for i in range(11):
        for j in range(11):
            row = 11 * i + j
            w1[row, 123] = 1.0
            w1[row, 80 + i] = -1.0
            w1[row, 91 + j] = -1.0
            w1[row, 102 + i - j + 10] = -1.0
            b1[row] = 1.0 - i - 32.0
    w1[121, :80] = -1.0 / transition
    b1[121] = 1.0
    for k in range(4):
        w1[122 + k, 124 + k] = 1.0

    logit_bound = 5.0
    difference_scale = 9.0
    for c in range(3):
        w2[c, :121] = lm[:, c]
        b2[c] = logit_bound
        w2[3 + c, :121] = (lp[:, c] - lm[:, c]) / difference_scale
        b2[3 + c] = 1.0
        w2[6 + c, :121] = (ln[:, c] - lm[:, c]) / difference_scale
        b2[6 + c] = 1.0
    w2[9, 122], w2[9, 123] = 1.0, -1.0
    w2[10, 124], w2[10, 125] = 1.0, -1.0
    w2[11, 121] = 1.0

    # Fixed square interpolant Q on [-2,2], with spacing 1/2.
    # (Q(a+b)-Q(a-b))/4 approximates a*b and is exact when a is 0 or 1.
    knots = -2.0 + 0.5 * np.arange(8)
    square_coefficients = np.ones(8)
    square_coefficients[0] = -3.5
    for j in range(6):
        gate = 9 if j < 3 else 10
        shifted_difference = 3 + j
        for k in range(8):
            r = 16 * j + k
            w3[r, gate] = 1.0
            w3[r, shifted_difference] = 1.0
            b3[r] = -1.0 - knots[k]
            w3[r + 8, gate] = 1.0
            w3[r + 8, shifted_difference] = -1.0
            b3[r + 8] = 1.0 - knots[k]
    for c in range(3):
        w3[96 + c, c] = 1.0
    w3[99, 11] = 1.0
    state['alpha_linear.weight'][0, 99] = density_scale

    feature = state['feature_linear.weight']
    for c in range(3):
        feature[c, 96 + c] = 1.0
        for j in (c, c + 3):
            for k in range(8):
                coefficient = difference_scale * 0.25 * square_coefficients[k]
                feature[c, 16 * j + k] += coefficient
                feature[c, 16 * j + 8 + k] -= coefficient
        state['views_linears.0.weight'][c, c] = 1.0
        state['rgb_linear.weight'][c, c] = 1.0
        state['rgb_linear.bias'][c] = -logit_bound
    return state
