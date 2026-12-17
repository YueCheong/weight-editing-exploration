import numpy as np
import scipy.ndimage as ndi
from scipy.spatial import cKDTree


def _empty_state():
    s = {}
    for i in range(4):
        s['pts_linears.%d.weight' % i] = np.zeros((128, 63 if i == 0 else 128), np.float32)
        s['pts_linears.%d.bias' % i] = np.zeros(128, np.float32)
    s['alpha_linear.weight'] = np.zeros((1, 128), np.float32)
    s['alpha_linear.bias'] = np.zeros(1, np.float32)
    s['feature_linear.weight'] = np.zeros((128, 128), np.float32)
    s['feature_linear.bias'] = np.zeros(128, np.float32)
    s['views_linears.0.weight'] = np.zeros((64, 155), np.float32)
    s['views_linears.0.bias'] = np.zeros(64, np.float32)
    s['rgb_linear.weight'] = np.zeros((3, 64), np.float32)
    s['rgb_linear.bias'] = np.zeros(3, np.float32)
    return s


def _sample(a, u, v, fill=0.0):
    h, w = a.shape[:2]
    valid = (u >= 0.0) & (u <= w - 1) & (v >= 0.0) & (v <= h - 1)
    uc = np.clip(u, 0.0, w - 1.0)
    vc = np.clip(v, 0.0, h - 1.0)
    x0 = np.floor(uc).astype(np.int64)
    y0 = np.floor(vc).astype(np.int64)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fu, fv = uc - x0, vc - y0
    if a.ndim == 3:
        fu, fv = fu[:, None], fv[:, None]
        valid = valid[:, None]
    z = ((1.0 - fu) * (1.0 - fv) * a[y0, x0]
         + fu * (1.0 - fv) * a[y0, x1]
         + (1.0 - fu) * fv * a[y1, x0]
         + fu * fv * a[y1, x1])
    return np.where(valid, z, fill)


def _project(p, camera, intrinsic):
    # Row-vector form of R.T @ (X - t); no matrix inversion.
    pc = (p - camera[:3, 3]) @ camera[:3, :3]
    depth = -pc[:, 2]
    den = np.maximum(depth, 1.0e-9)
    u = intrinsic[0, 0] * pc[:, 0] / den + intrinsic[0, 2]
    v = intrinsic[1, 2] - intrinsic[1, 1] * pc[:, 1] / den
    return u, v, depth


def _margin(p, camera, intrinsic, sdf):
    u, v, depth = _project(p, camera, intrinsic)
    m = (_sample(sdf, u, v, -10000.0) + 0.65)
    m = m * np.maximum(depth, 0.0) / max(intrinsic[0, 0], intrinsic[1, 1])
    return np.minimum(m, np.minimum(depth - 2.0, 6.0 - depth))


def _carve(p, cameras, intrinsics, sdfs):
    active = np.arange(len(p), dtype=np.int64)
    for camera, intrinsic, sdf in zip(cameras, intrinsics, sdfs):
        pieces = []
        for start in range(0, len(active), 131072):
            ids = active[start:start + 131072]
            good = _margin(p[ids], camera, intrinsic, sdf) >= 0.0
            pieces.append(ids[good])
        if not pieces:
            return active
        active = np.concatenate(pieces)
        if len(active) == 0:
            break
    return active


def _coordinate_square(r):
    # Matches the frequency-4 positional-encoding construction exactly.
    return 12.5 * (1.0 - np.cos(0.4 * r))


def _intervals(radial_coordinates, margins, outside_scale):
    count = margins.shape[0]
    outer = np.zeros(count, np.float64)
    inner = np.zeros(count, np.float64)
    outer_radius = np.zeros(count, np.float64)
    r = radial_coordinates
    for j in range(count):
        m = margins[j]
        ids = np.flatnonzero(m >= 0.0)
        if len(ids) == 0:
            outer[j] = outside_scale * min(float(np.max(m)), -1.0e-8)
            continue
        first, last = int(ids[0]), int(ids[-1])
        low, high = float(r[first]), float(r[last])
        if first > 0:
            a, b = first - 1, first
            fraction = -m[a] / max(m[b] - m[a], 1.0e-15)
            low = r[a] + np.clip(fraction, 0.0, 1.0) * (r[b] - r[a])
        if last + 1 < len(r):
            fraction = m[last] / max(m[last] - m[last + 1], 1.0e-15)
            high = r[last] + np.clip(fraction, 0.0, 1.0) * (r[last + 1] - r[last])
        outer[j] = _coordinate_square(high)
        inner[j] = _coordinate_square(low)
        outer_radius[j] = high
    return outer, inner, outer_radius


def _surface_colors(occupied, lower, spacing, images, cameras, intrinsics,
                    sdfs, view_weights, global_color):
    surface = occupied & ~ndi.binary_erosion(occupied, border_value=0)
    indices = np.argwhere(surface)
    points = lower[None, :] + indices * spacing[None, :]
    signed = (ndi.distance_transform_edt(occupied, sampling=spacing)
              - ndi.distance_transform_edt(~occupied, sampling=spacing))
    signed = ndi.gaussian_filter(signed.astype(np.float32), 1.0)
    ix = tuple(indices.T)
    normal_columns = []
    for axis in range(3):
        gradient = np.gradient(signed, spacing[axis], axis=axis)
        normal_columns.append(-gradient[ix])
    normals = np.stack(normal_columns, axis=1).astype(np.float64)
    normals /= np.maximum(np.sqrt(np.sum(normals * normals, axis=1, keepdims=True)), 1.0e-12)
    color_sum = np.zeros((len(points), 3), np.float64)
    weight_sum = np.zeros(len(points), np.float64)
    h, w = images.shape[1:3]
    tolerance = 2.0 * np.sqrt(np.sum(spacing * spacing))
    for i in range(len(images)):
        u, v, depth = _project(points, cameras[i], intrinsics[i])
        valid = ((u >= 0.0) & (u <= w - 1) & (v >= 0.0) & (v <= h - 1)
                 & (depth >= 2.0) & (depth <= 6.0))
        px = np.clip(np.rint(u), 0, w - 1).astype(np.int64)
        py = np.clip(np.rint(v), 0, h - 1).astype(np.int64)
        pixel_index = py * w + px
        nearest_depth = np.full(h * w, np.inf, np.float64)
        np.minimum.at(nearest_depth, pixel_index[valid], depth[valid])
        nearest_depth = ndi.minimum_filter(nearest_depth.reshape(h, w), size=3,
                                           mode='constant', cval=np.inf)
        visible = valid & (depth <= nearest_depth[py, px] + tolerance)
        to_camera = cameras[i, :3, 3][None, :] - points
        to_camera /= np.maximum(np.sqrt(np.sum(to_camera * to_camera, axis=1, keepdims=True)), 1.0e-12)
        facing = np.maximum(np.sum(normals * to_camera, axis=1), 0.0)
        foreground = _sample(sdfs[i], u, v, -10000.0) > 1.0
        weights = view_weights[i] * facing * facing * visible * foreground
        colors = _sample(images[i], u, v, 255.0) / 255.0
        color_sum += weights[:, None] * colors
        weight_sum += weights
    known = weight_sum > 1.0e-12
    colors = np.empty((len(points), 3), np.float64)
    if np.any(known):
        colors[known] = color_sum[known] / weight_sum[known, None]
        if np.any(~known):
            tree = cKDTree(points[known])
            _, nearest = tree.query(points[~known], k=1)
            colors[~known] = colors[known][nearest]
    else:
        colors[:] = global_color
    return points, np.clip(colors, 0.0, 1.0)


def _interpolate_colors(tree, colors, queries, spacing):
    k = min(8, len(colors))
    distances, indices = tree.query(queries, k=k)
    if k == 1:
        distances, indices = distances[:, None], indices[:, None]
    weights = 1.0 / (distances * distances + (1.5 * np.max(spacing)) ** 2)
    weights /= np.sum(weights, axis=1, keepdims=True)
    return np.sum(colors[indices] * weights[:, :, None], axis=1)


def _logit(colors):
    colors = np.clip(colors, 0.05, 0.95)
    return np.log(colors / (1.0 - colors))


def build(images, cameras, intrinsics):
    images = np.asarray(images, dtype=np.uint8)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    state = _empty_state()
    if len(images) == 0:
        return state

    # Silhouette extraction and conservative world-coordinate frustum bounds.
    sdfs, image_means = [], []
    lower = np.full(3, -np.inf, np.float64)
    upper = np.full(3, np.inf, np.float64)
    for image, camera, intrinsic in zip(images, cameras, intrinsics):
        mask = np.min(image, axis=2) < 248
        rows, columns = np.nonzero(mask)
        if len(rows) == 0:
            return state
        sdfs.append((ndi.distance_transform_edt(mask)
                     - ndi.distance_transform_edt(~mask)).astype(np.float32))
        image_means.append(np.mean(image[mask], axis=0) / 255.0)
        u0, u1 = float(columns.min()) - 2.0, float(columns.max()) + 2.0
        v0, v1 = float(rows.min()) - 2.0, float(rows.max()) + 2.0
        uv = np.array([[u0, v0], [u0, v1], [u1, v0], [u1, v1]], np.float64)
        local_rays = np.column_stack(((uv[:, 0] - intrinsic[0, 2]) / intrinsic[0, 0],
                                      -(uv[:, 1] - intrinsic[1, 2]) / intrinsic[1, 1],
                                      -np.ones(4)))
        world_rays = local_rays @ camera[:3, :3].T
        origin = camera[:3, 3]
        corners = np.concatenate((origin + 2.0 * world_rays, origin + 6.0 * world_rays), axis=0)
        lower = np.maximum(lower, corners.min(axis=0))
        upper = np.minimum(upper, corners.max(axis=0))
    if np.any(upper <= lower):
        return state

    # One predetermined carving grid; no candidate models or scoring.
    target_spacing = np.max(upper - lower) / 143.0
    counts = np.maximum(5, np.ceil((upper - lower) / target_spacing).astype(np.int64) + 1)
    spacing = (upper - lower) / (counts - 1)
    axes = [np.linspace(lower[a], upper[a], int(counts[a])) for a in range(3)]
    points = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1, 3)
    active = _carve(points, cameras, intrinsics, sdfs)
    if len(active) == 0:
        return state
    occupied_flat = np.zeros(len(points), bool)
    occupied_flat[active] = True
    occupied = occupied_flat.reshape(tuple(int(n) for n in counts))
    tight_lower = points[active].min(axis=0) - 0.5 * spacing
    tight_upper = points[active].max(axis=0) + 0.5 * spacing
    del points, occupied_flat, active
    spans = tight_upper - tight_lower
    thin_axis = int(np.argmin(spans))
    plane_axes = [a for a in range(3) if a != thin_axis]
    a_axis, b_axis = plane_axes
    split = 0.5 * (tight_lower[thin_axis] + tight_upper[thin_axis])
    thin_radius = 0.5 * spans[thin_axis]
    radial_limit = thin_radius + 2.0 * spacing[thin_axis]

    # Camera multiplicity compensation is a direct angular neighborhood statistic.
    center = 0.5 * (tight_lower + tight_upper)
    camera_directions = cameras[:, :3, 3] - center[None, :]
    camera_directions /= np.maximum(np.sqrt(np.sum(camera_directions ** 2, axis=1, keepdims=True)), 1.0e-12)
    angular_similarity = np.clip(camera_directions @ camera_directions.T, -1.0, 1.0)
    view_weights = 1.0 / np.sum(np.exp((angular_similarity - 1.0) / 0.035), axis=1)
    global_color = np.sum(np.asarray(image_means) * view_weights[:, None], axis=0) / np.sum(view_weights)
    surface_points, surface_colors = _surface_colors(
        occupied, lower, spacing, images, cameras, intrinsics,
        sdfs, view_weights, global_color)
    del occupied
    color_tree = cKDTree(surface_points)

    # Fixed 11-by-11 triangular lattice, expressed in original world coordinates.
    n = 11
    node_count = n * n
    a0 = tight_lower[a_axis] - 0.035 * spans[a_axis]
    a1 = tight_upper[a_axis] + 0.035 * spans[a_axis]
    b0 = tight_lower[b_axis] - 0.035 * spans[b_axis]
    b1 = tight_upper[b_axis] + 0.035 * spans[b_axis]
    da, db = (a1 - a0) / (n - 1), (b1 - b0) / (n - 1)
    aa, bb = np.meshgrid(np.linspace(a0, a1, n), np.linspace(b0, b1, n), indexing='ij')
    base_points = np.zeros((node_count, 3), np.float64)
    base_points[:, a_axis] = aa.ravel()
    base_points[:, b_axis] = bb.ravel()
    base_points[:, thin_axis] = split
    radial = np.linspace(-radial_limit, radial_limit, 513)
    column_points = np.repeat(base_points[:, None, :], len(radial), axis=1)
    column_points[:, :, thin_axis] += radial[None, :]
    flat_points = column_points.reshape(-1, 3)
    all_margins = np.full(len(flat_points), np.inf, np.float64)
    for camera, intrinsic, sdf in zip(cameras, intrinsics, sdfs):
        all_margins = np.minimum(all_margins, _margin(flat_points, camera, intrinsic, sdf))
    all_margins = all_margins.reshape(node_count, len(radial))
    del column_points, flat_points
    outside_scale = 2.0 * thin_radius ** 2 / max(0.5 * min(spans[a_axis], spans[b_axis]), 1.0e-8)
    positive_r = radial[256:]
    qp_outer, qp_inner, rp = _intervals(positive_r, all_margins[:, 256:], outside_scale)
    qm_outer, qm_inner, rm = _intervals(positive_r, all_margins[:, :257][:, ::-1], outside_scale)

    # Direct observed-color interpolation at each column's center and endpoints.
    plus_points, minus_points = base_points.copy(), base_points.copy()
    plus_points[:, thin_axis] += rp
    minus_points[:, thin_axis] -= rm
    middle_logits = _logit(_interpolate_colors(color_tree, surface_colors, base_points, spacing))
    plus_logits = _logit(_interpolate_colors(color_tree, surface_colors, plus_points, spacing))
    minus_logits = _logit(_interpolate_colors(color_tree, surface_colors, minus_points, spacing))
    width_floor = max(0.18 * thin_radius, 2.0 * spacing[thin_axis])
    plus_slopes = (plus_logits - middle_logits) / np.maximum(rp[:, None], width_floor)
    minus_slopes = (minus_logits - middle_logits) / np.maximum(rm[:, None], width_floor)
    plus_slopes[rp <= 0.0] = 0.0
    minus_slopes[rm <= 0.0] = 0.0
    plus_scale = np.minimum(np.maximum(np.max(np.abs(plus_slopes), axis=0), 1.0e-6), 6.0 / radial_limit)
    minus_scale = np.minimum(np.maximum(np.max(np.abs(minus_slopes), axis=0), 1.0e-6), 6.0 / radial_limit)
    plus_slopes = np.clip(plus_slopes, -plus_scale, plus_scale)
    minus_slopes = np.clip(minus_slopes, -minus_scale, minus_scale)

    w0, z0 = state['pts_linears.0.weight'], state['pts_linears.0.bias']
    w1, z1 = state['pts_linears.1.weight'], state['pts_linears.1.bias']
    w2, z2 = state['pts_linears.2.weight'], state['pts_linears.2.bias']
    w3, z3 = state['pts_linears.3.weight'], state['pts_linears.3.bias']

    # First layer: shared absolute-value components for triangular nodal hats.
    for i in range(n):
        row = 2 * i
        w0[row, a_axis], z0[row] = 10.0 / da, -a0 / da - i
        w0[row + 1] = -w0[row]
        z0[row + 1] = -z0[row]
    v_start = 2 * n
    for j in range(n):
        row = v_start + 2 * j
        w0[row, b_axis], z0[row] = 10.0 / db, -b0 / db - j
        w0[row + 1] = -w0[row]
        z0[row + 1] = -z0[row]
    diagonal_start = 4 * n
    for k in range(-(n - 1), n):
        row = diagonal_start + 2 * (k + n - 1)
        w0[row, a_axis] = 10.0 / da
        w0[row, b_axis] = -10.0 / db
        z0[row] = -a0 / da + b0 / db - k
        w0[row + 1] = -w0[row]
        z0[row + 1] = -z0[row]
    positive_row = 8 * n - 2
    negative_row, square_row = positive_row + 1, positive_row + 2
    w0[positive_row, thin_axis], z0[positive_row] = 10.0, -split
    w0[negative_row, thin_axis], z0[negative_row] = -10.0, split
    # Frequency 4 occupies sin channels 15:18 and cos channels 18:21.
    w0[square_row, 15 + thin_axis] = -12.5 * np.sin(0.4 * split)
    w0[square_row, 18 + thin_axis] = -12.5 * np.cos(0.4 * split)
    z0[square_row] = 12.5

    # phi_ij = ReLU(1 - (|u-i| + |v-j| + |u-v-i+j|)/2).
    for i in range(n):
        for j in range(n):
            node = i * n + j
            diagonal_row = diagonal_start + 2 * (i - j + n - 1)
            columns = [2 * i, 2 * i + 1, v_start + 2 * j,
                       v_start + 2 * j + 1, diagonal_row, diagonal_row + 1]
            w1[node, columns] = -0.5
            z1[node] = 1.0
    w1[node_count, positive_row] = 1.0 / radial_limit
    w1[node_count + 1, negative_row] = 1.0 / radial_limit
    w1[node_count + 2, square_row] = 1.0

    # Third layer: interval violations, signed color fields, and radial coordinates.
    square_column = node_count + 2
    background_outer = -float(_coordinate_square(radial_limit))
    for outer_row, inner_row, outer_values, inner_values in (
            (0, 1, qp_outer, qp_inner), (2, 3, qm_outer, qm_inner)):
        w2[outer_row, :node_count] = -(outer_values - background_outer)
        w2[outer_row, square_column] = 1.0
        z2[outer_row] = -background_outer
        w2[inner_row, :node_count] = inner_values
        w2[inner_row, square_column] = -1.0
    w2[4, node_count] = 1.0
    w2[5, node_count + 1] = 1.0
    global_logits = _logit(global_color)
    for c in range(3):
        w2[6 + c, :node_count] = middle_logits[:, c] - global_logits[c]
        z2[6 + c] = global_logits[c] + 4.0
        w2[9 + c, :node_count] = plus_slopes[:, c] / plus_scale[c]
        z2[9 + c] = 1.0
        w2[12 + c, :node_count] = minus_slopes[:, c] / minus_scale[c]
        z2[12 + c] = 1.0

    # Fixed multiplication identity with a piecewise-linear square on [-2, 2].
    # ab ~= -1.8*b + 0.2*sum_k(ReLU(a+b-k)-ReLU(a-b-k)).
    feature_w = state['feature_linear.weight']
    feature_b = state['feature_linear.bias']
    knots = np.linspace(-1.6, 1.6, 9)
    row = 0
    for slope_start, radial_column, scales in ((9, 4, plus_scale), (12, 5, minus_scale)):
        for c in range(3):
            coefficient = radial_limit * scales[c]
            for knot in knots:
                w3[row, slope_start + c] = 1.0
                w3[row, radial_column] = 1.0
                z3[row] = -1.0 - knot
                feature_w[c, row] = 0.2 * coefficient
                row += 1
                w3[row, slope_start + c] = 1.0
                w3[row, radial_column] = -1.0
                z3[row] = -1.0 - knot
                feature_w[c, row] = -0.2 * coefficient
                row += 1
    # Rows 108:111 carry the shifted center logits; rows 111:113 carry radii.
    for c in range(3):
        w3[108 + c, 6 + c] = 1.0
        feature_w[c, 108 + c] = 1.0
        feature_b[c] = -4.0
        feature_w[c, 111] = -1.8 * radial_limit * plus_scale[c]
        feature_w[c, 112] = -1.8 * radial_limit * minus_scale[c]
    w3[111, 4] = 1.0
    w3[112, 5] = 1.0

    # Positive density inside either interval, with a narrow fixed boundary ramp.
    epsilon_x = max(0.3 * np.min(spacing), 1.0e-5)
    epsilon_q = max(0.8 * thin_radius * epsilon_x, 1.0e-7)
    sigma = 90.0 / max(spans[thin_axis], 1.0e-4)
    w3[113, 0:2] = -sigma / epsilon_q
    w3[113, 5] = -sigma * radial_limit / epsilon_x
    z3[113] = sigma
    w3[114, 2:4] = -sigma / epsilon_q
    w3[114, 4] = -sigma * radial_limit / epsilon_x
    z3[114] = sigma
    state['alpha_linear.weight'][0, 113:115] = 1.0

    # Preserve signed RGB logits through the mandatory view ReLU. Directional
    # coefficients are zero; the reconstructed radiance is view independent.
    view_w = state['views_linears.0.weight']
    rgb_w = state['rgb_linear.weight']
    for c in range(3):
        view_w[2 * c, c] = 1.0
        view_w[2 * c + 1, c] = -1.0
        rgb_w[c, 2 * c] = 1.0
        rgb_w[c, 2 * c + 1] = -1.0
    return state
