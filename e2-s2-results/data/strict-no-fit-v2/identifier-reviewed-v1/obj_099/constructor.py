import numpy as np
from scipy.ndimage import binary_fill_holes, distance_transform_edt, label


def _empty_weights():
    out = {}
    sizes = [63, 128, 128, 128]
    for i, n in enumerate(sizes):
        out['pts_linears.%d.weight' % i] = np.zeros((128, n), np.float32)
        out['pts_linears.%d.bias' % i] = np.zeros(128, np.float32)
    for name, shape in [('alpha_linear', (1, 128)),
                        ('feature_linear', (128, 128)),
                        ('views_linears.0', (64, 155)),
                        ('rgb_linear', (3, 64))]:
        out[name + '.weight'] = np.zeros(shape, np.float32)
        out[name + '.bias'] = np.zeros(shape[0], np.float32)
    return out


def _project(points, camera, intrinsic):
    # Row-vector equivalent of R.T @ (p - t); no matrix inversion.
    pc = (points - camera[:3, 3]) @ camera[:3, :3]
    depth = -pc[:, 2]
    safe = np.maximum(depth, 1.0e-12)
    u = intrinsic[0, 2] + intrinsic[0, 0] * pc[:, 0] / safe
    v = intrinsic[1, 2] - intrinsic[1, 1] * pc[:, 1] / safe
    return u, v, depth


def _bilinear(a, u, v):
    h, w = a.shape[:2]
    u = np.clip(np.asarray(u, np.float64), 0.0, w - 1.000001)
    v = np.clip(np.asarray(v, np.float64), 0.0, h - 1.000001)
    x = np.floor(u).astype(np.int64)
    y = np.floor(v).astype(np.int64)
    fu, fv = u - x, v - y
    if a.ndim == 3:
        fu, fv = fu[..., None], fv[..., None]
    return ((1.0 - fu) * (1.0 - fv) * a[y, x].astype(np.float64)
            + fu * (1.0 - fv) * a[y, x + 1].astype(np.float64)
            + (1.0 - fu) * fv * a[y + 1, x].astype(np.float64)
            + fu * fv * a[y + 1, x + 1].astype(np.float64))


def _frustum_bounds(masks, cameras, intrinsics):
    lows, highs = [], []
    for mask, camera, intrinsic in zip(masks, cameras, intrinsics):
        yy, xx = np.nonzero(mask)
        if len(xx) == 0:
            continue
        uv = np.array([[xx.min() - 0.5, yy.min() - 0.5],
                       [xx.max() + 0.5, yy.min() - 0.5],
                       [xx.min() - 0.5, yy.max() + 0.5],
                       [xx.max() + 0.5, yy.max() + 0.5]])
        ray = np.column_stack(((uv[:, 0] - intrinsic[0, 2]) / intrinsic[0, 0],
                               -(uv[:, 1] - intrinsic[1, 2]) / intrinsic[1, 1],
                               -np.ones(4)))
        vertices = np.concatenate((2.0 * ray, 6.0 * ray), axis=0)
        vertices = vertices @ camera[:3, :3].T + camera[:3, 3]
        lows.append(vertices.min(axis=0))
        highs.append(vertices.max(axis=0))
    if not lows:
        return None
    return np.max(lows, axis=0), np.min(highs, axis=0)


def _carve(axes, fields, cameras, intrinsics):
    nx, ny, nz = [len(a) for a in axes]
    points = np.empty((nx * ny * nz, 3), np.float64)
    points[:, 0] = np.repeat(axes[0], ny * nz)
    points[:, 1] = np.tile(np.repeat(axes[1], nz), nx)
    points[:, 2] = np.tile(axes[2], nx * ny)
    alive = np.arange(len(points), dtype=np.int64)
    for field, camera, intrinsic in zip(fields, cameras, intrinsics):
        kept = []
        for start in range(0, len(alive), 180000):
            ids = alive[start:start + 180000]
            u, v, depth = _project(points[ids], camera, intrinsic)
            valid = ((depth >= 2.0) & (depth <= 6.0)
                     & (u >= 0.0) & (u < field.shape[1] - 1)
                     & (v >= 0.0) & (v < field.shape[0] - 1))
            valid &= _bilinear(field, u, v) >= 0.0
            kept.append(ids[valid])
        if not kept:
            alive = np.empty(0, np.int64)
            break
        alive = np.concatenate(kept)
        if not len(alive):
            break
    occupied = np.zeros(len(points), bool)
    occupied[alive] = True
    return occupied.reshape(nx, ny, nz)


def _interp_columns(z, coordinates, values):
    return np.array([np.interp(z, coordinates, values[:, j])
                     for j in range(values.shape[1])]).T


def _spline_changes(knots, values):
    # Explicit slopes of fixed linear interpolation, constant outside endpoints.
    slopes = np.diff(values, axis=0) / np.diff(knots)[:, None]
    changes = np.empty_like(values, dtype=np.float64)
    changes[0] = slopes[0]
    changes[1:-1] = slopes[1:] - slopes[:-1]
    changes[-1] = -slopes[-1]
    return changes


def _height_sample(x, y, xs, ys, heights):
    ix = int(np.clip(np.rint((x - xs[0]) / (xs[1] - xs[0])), 0, len(xs) - 1))
    iy = int(np.clip(np.rint((y - ys[0]) / (ys[1] - ys[0])), 0, len(ys) - 1))
    patch = heights[max(0, ix - 2):min(len(xs), ix + 3),
                    max(0, iy - 2):min(len(ys), iy + 3)]
    good = patch[np.isfinite(patch)]
    if not good.size:
        good = heights[np.isfinite(heights)]
    return float(np.median(good))


def _observe(point, normal, images, cameras, intrinsics, fields, fallback):
    normal = np.asarray(normal, np.float64)
    normal = normal / max(float(np.sqrt(np.sum(normal * normal))), 1.0e-12)
    candidates = []
    for i in range(len(images)):
        toward = cameras[i, :3, 3] - point
        facing = float(toward @ normal) / max(float(np.sqrt(toward @ toward)), 1.0e-12)
        if facing <= 0.15:
            continue
        u, v, depth = _project(point[None, :], cameras[i], intrinsics[i])
        u, v, depth = float(u[0]), float(v[0]), float(depth[0])
        if not (2.0 <= depth <= 6.0 and 2.0 <= u < images.shape[2] - 3
                and 2.0 <= v < images.shape[1] - 3):
            continue
        distance = float(_bilinear(fields[i], np.array([u]), np.array([v]))[0])
        if distance > 0.75:
            candidates.append((facing ** 12, i, u, v, distance))
    if not candidates:
        return np.asarray(fallback, np.float64).copy()
    strong = [c for c in candidates if c[4] >= 2.2]
    if strong:
        candidates = strong
    # Selection is solely by geometric facing, never by reconstruction error.
    candidates.sort(key=lambda c: (-c[0], c[1]))
    offsets_x, offsets_y = np.meshgrid(np.arange(-1, 2), np.arange(-1, 2))
    total = np.zeros(3, np.float64)
    weight = 0.0
    for quality, i, u, v, distance in candidates[:4]:
        uu = u + offsets_x.ravel()
        vv = v + offsets_y.ravel()
        valid = _bilinear(fields[i], uu, vv) > 0.0
        pixels = _bilinear(images[i], uu, vv)[valid] / 255.0
        if not len(pixels):
            continue
        total += quality * pixels.mean(axis=0)
        weight += quality
    return total / weight if weight > 0.0 else np.asarray(fallback, np.float64).copy()


def _logit(rgb):
    rgb = np.clip(rgb, 0.025, 0.975)
    return np.log(rgb / (1.0 - rgb))


def _world_linear(vector):
    # First six trunk activations are positive/negative world-coordinate parts.
    a = np.zeros(128, np.float64)
    for j in range(3):
        a[2 * j] = vector[j]
        a[2 * j + 1] = -vector[j]
    return a


def build(images, cameras, intrinsics):
    images = np.asarray(images, dtype=np.uint8)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    weights = _empty_weights()
    if len(images) == 0:
        return weights

    masks, fields, pixel_samples = [], [], []
    for image in images:
        mask = binary_fill_holes(np.min(image, axis=2) < 245)
        if not mask.any():
            return weights
        masks.append(mask)
        fields.append((distance_transform_edt(mask)
                       - distance_transform_edt(~mask)).astype(np.float32))
        pixel_samples.append(image[mask][::23])
    fallback = np.median(np.concatenate(pixel_samples, axis=0), axis=0) / 255.0

    bounds = _frustum_bounds(masks, cameras, intrinsics)
    if bounds is None:
        return weights
    lower, upper = bounds
    if np.any(upper <= lower):
        return weights

    # Two fixed geometric resolutions; neither stage evaluates a network.
    coarse_axes = [np.linspace(lower[j], upper[j], n)
                   for j, n in enumerate((45, 45, 121))]
    coarse = _carve(coarse_axes, fields, cameras, intrinsics)
    ids = np.nonzero(coarse)
    if not len(ids[0]):
        return weights
    tight_lower, tight_upper = [], []
    for j in range(3):
        spacing = coarse_axes[j][1] - coarse_axes[j][0]
        tight_lower.append(max(lower[j], coarse_axes[j][ids[j].min()] - 1.5 * spacing))
        tight_upper.append(min(upper[j], coarse_axes[j][ids[j].max()] + 1.5 * spacing))
    axes = [np.linspace(tight_lower[j], tight_upper[j], n)
            for j, n in enumerate((81, 81, 321))]
    occupied = _carve(axes, fields, cameras, intrinsics)
    if not occupied.any():
        return weights
    labels, count = label(occupied)
    if count > 1:
        populations = np.bincount(labels.ravel())
        populations[0] = 0
        occupied = labels == int(populations.argmax())
    del labels, coarse
    xs, ys, zs = axes
    dx, dy, dz = xs[1] - xs[0], ys[1] - ys[0], zs[1] - zs[0]
    valid_z = np.flatnonzero(occupied.any(axis=(0, 1)))
    zmin = float(zs[valid_z[0]] - 0.5 * dz)
    zmax = float(zs[valid_z[-1]] + 0.5 * dz)
    height = zmax - zmin
    if height <= 1.0e-6:
        return weights

    angles = np.arange(16) * (2.0 * np.pi / 16.0)
    normals_xy = np.column_stack((np.cos(angles), np.sin(angles)))
    voxel_support = 0.5 * (np.abs(normals_xy[:, 0]) * dx
                           + np.abs(normals_xy[:, 1]) * dy)
    section_supports, section_centers = [], []
    for k in valid_z:
        ii, jj = np.nonzero(occupied[:, :, k])
        xy = np.column_stack((xs[ii], ys[jj]))
        section_supports.append(np.max(xy @ normals_xy.T, axis=0) + voxel_support)
        section_centers.append(xy.mean(axis=0))
    section_supports = np.asarray(section_supports)
    section_centers = np.asarray(section_centers)
    fractions = np.concatenate((np.array([0.0, 0.008, 0.02, 0.04, 0.07]),
                                np.linspace(0.12, 0.94, 18)))
    knots = zmin + height * fractions
    bounds_at_knots = _interp_columns(knots, zs[valid_z], section_supports)
    centers_at_knots = _interp_columns(knots, zs[valid_z], section_centers)
    support_changes = _spline_changes(knots, bounds_at_knots)
    center_changes = _spline_changes(knots, centers_at_knots)

    # Height observations and finite differences determine upper-plane directions.
    xy_valid = occupied.any(axis=2)
    highest_index = len(zs) - 1 - np.argmax(occupied[:, :, ::-1], axis=2)
    heights = zs[highest_index] + 0.5 * dz
    heights[~xy_valid] = np.nan
    cap_center = centers_at_knots[-1].copy()
    top_bounds = bounds_at_knots[-1]
    rx = max(0.5 * (top_bounds[0] + top_bounds[8]), 2.0 * dx)
    ry = max(0.5 * (top_bounds[4] + top_bounds[12]), 2.0 * dy)
    ox, oy = 0.4 * rx, 0.4 * ry
    hx_plus = _height_sample(cap_center[0] + ox, cap_center[1], xs, ys, heights)
    hx_minus = _height_sample(cap_center[0] - ox, cap_center[1], xs, ys, heights)
    hy_plus = _height_sample(cap_center[0], cap_center[1] + oy, xs, ys, heights)
    hy_minus = _height_sample(cap_center[0], cap_center[1] - oy, xs, ys, heights)
    gx = float(np.clip((hx_plus - hx_minus) / (2.0 * ox), -0.8, 0.8))
    gy = float(np.clip((hy_plus - hy_minus) / (2.0 * oy), -0.8, 0.8))
    central_normal = np.array([-gx, -gy, 1.0])
    cap_normals = [central_normal.copy()]
    for angle in [0.0, np.pi / 2, np.pi, 3 * np.pi / 2,
                  np.pi / 4, 3 * np.pi / 4, 5 * np.pi / 4, 7 * np.pi / 4]:
        cap_normals.append(central_normal + np.array([0.55 * np.cos(angle),
                                                      0.55 * np.sin(angle), 0.0]))
    cap_normals = np.asarray(cap_normals)
    cap_normals /= np.sqrt(np.sum(cap_normals * cap_normals, axis=1))[:, None]
    ii, jj = np.nonzero(xy_valid)
    top_points = np.column_stack((xs[ii], ys[jj], heights[ii, jj]))
    cap_bounds = np.array([np.max(top_points @ n)
                           + 0.5 * (abs(n[0]) * dx + abs(n[1]) * dy)
                           for n in cap_normals])

    # Direct observations at 8 angular by 9 height nodes, without coefficient fitting.
    color_z = np.linspace(zmin + 0.025 * height, zmin + 0.93 * height, 9)
    color_step = color_z[1] - color_z[0]
    color_angles = np.arange(8) * (2.0 * np.pi / 8.0)
    colors = np.empty((8, 9, 3), np.float64)
    radii = []
    for j, angle in enumerate(color_angles):
        radial = np.array([np.cos(angle), np.sin(angle)])
        dot = normals_xy @ radial
        positive = np.flatnonzero(dot > 1.0e-8)
        for k, z in enumerate(color_z):
            center = _interp_columns(z, knots, centers_at_knots)
            support = _interp_columns(z, knots, bounds_at_knots)
            distances = (support[positive] - normals_xy[positive] @ center) / dot[positive]
            chosen = int(np.argmin(distances))
            facet = int(positive[chosen])
            radius = max(float(distances[chosen]), 1.0e-6)
            radii.append(radius)
            point = np.array([center[0] + radius * radial[0],
                              center[1] + radius * radial[1], z])
            interval = int(np.clip(np.searchsorted(knots, z, side='right') - 1,
                                   0, len(knots) - 2))
            slope = ((bounds_at_knots[interval + 1, facet] - bounds_at_knots[interval, facet])
                     / (knots[interval + 1] - knots[interval]))
            normal = np.array([normals_xy[facet, 0], normals_xy[facet, 1], -slope])
            colors[j, k] = _observe(point, normal, images, cameras, intrinsics, fields, fallback)
    radius = max(float(np.median(radii)), 1.0e-5)
    tangent_scale = radius * np.sin(2.0 * np.pi / 8.0)
    node_logits = _logit(colors)
    base_logits = _logit(np.median(colors.reshape(-1, 3), axis=0))

    cap_colors = []
    for off in [(0.0, 0.0), (ox, 0.0), (-ox, 0.0), (0.0, oy), (0.0, -oy)]:
        x, y = cap_center + np.asarray(off)
        z = _height_sample(x, y, xs, ys, heights)
        cap_colors.append(_observe(np.array([x, y, z]), cap_normals[0],
                                   images, cameras, intrinsics, fields, fallback))
    cap_logits = _logit(np.asarray(cap_colors))
    # Fixed centered differences for an affine interpolation of upper-surface color.
    cap_gradient_x = (cap_logits[1] - cap_logits[2]) / (2.0 * ox)
    cap_gradient_y = (cap_logits[3] - cap_logits[4]) / (2.0 * oy)

    W0 = weights['pts_linears.0.weight']
    b0 = weights['pts_linears.0.bias']
    W1 = weights['pts_linears.1.weight']
    b1 = weights['pts_linears.1.bias']
    W2 = weights['pts_linears.2.weight']
    b2 = weights['pts_linears.2.bias']
    W3 = weights['pts_linears.3.weight']
    b3 = weights['pts_linears.3.bias']

    # q = XYZ / 10. Only its first three channels are needed.
    for j in range(3):
        W0[2 * j, j] = 10.0
        W0[2 * j + 1, j] = -10.0
    hinges = np.arange(6, 6 + len(knots))
    W0[hinges, 2] = 10.0
    b0[hinges] = -knots
    cap_first = np.arange(6 + len(knots), 11 + len(knots))
    cap_delta = 0.05 * height
    W0[cap_first, :3] = 10.0 * cap_normals[:5]
    b0[cap_first] = -cap_bounds[:5] + cap_delta

    # Layer two: interpolation ingredients (97), geometric violations (26),
    # and five channels of an exact maximum circuit (5): total 128.
    positive_s = np.arange(72, 80)
    hemisphere = np.arange(80, 88)
    negative_t = np.arange(88, 97)
    world_z = _world_linear([0.0, 0.0, 1.0])
    for j, angle in enumerate(color_angles):
        radial = np.array([np.cos(angle), np.sin(angle)])
        tangent = np.array([-np.sin(angle), np.cos(angle)])
        sw = _world_linear([tangent[0] / tangent_scale,
                            tangent[1] / tangent_scale, 0.0])
        sw[hinges] -= (center_changes @ tangent) / tangent_scale
        sb = -float(centers_at_knots[0] @ tangent) / tangent_scale
        W1[positive_s[j]] = sw
        b1[positive_s[j]] = sb
        gw = _world_linear([-6.0 * radial[0] / radius,
                            -6.0 * radial[1] / radius, 0.0])
        gw[hinges] += 6.0 * (center_changes @ radial) / radius
        W1[hemisphere[j]] = gw
        b1[hemisphere[j]] = 6.0 * (0.22 + float(centers_at_knots[0] @ radial) / radius)
        for k, z in enumerate(color_z):
            W1[j * 9 + k] = world_z / color_step - sw
            b1[j * 9 + k] = -z / color_step - sb
    for k, z in enumerate(color_z):
        W1[negative_t[k]] = -world_z / color_step
        b1[negative_t[k]] = z / color_step

    epsilon = 0.0015 * height
    for j, n in enumerate(normals_xy):
        row = 97 + j
        W1[row] = _world_linear([n[0], n[1], 0.0])
        W1[row, hinges] -= support_changes[:, j]
        b1[row] = -bounds_at_knots[0, j] + epsilon
    W1[113] = -world_z
    b1[113] = zmin + epsilon
    for j in range(9):
        W1[114 + j] = _world_linear(cap_normals[j])
        b1[114 + j] = -cap_bounds[j] + epsilon
    W1[123, cap_first[0]] = 1.0
    W1[123, cap_first[1]] = -1.0
    W1[124, cap_first[1]] = 1.0
    W1[125, cap_first[2]] = 1.0
    W1[125, cap_first[3]] = -1.0
    W1[126, cap_first[3]] = 1.0
    W1[127, cap_first[4]] = 1.0

    # h(s,t) = ReLU(1 - ReLU(s) - ReLU(t-s) - ReLU(-t)).
    # This is the nodal tent of fixed triangular-grid interpolation.
    for j in range(8):
        for k in range(9):
            row = j * 9 + k
            W2[row, row] = -1.0
            W2[row, positive_s[j]] = -1.0
            W2[row, negative_t[k]] = -1.0
            W2[row, hemisphere[j]] = -1.0
            b2[row] = 1.0
    W2[72, 97:123] = 1.0
    W2[73, 123:127] = [1.0, 1.0, -1.0, -1.0]
    W2[74, 125:127] = 1.0
    W2[75, 127] = 1.0
    for row, angular_index in zip(range(76, 80), [0, 4, 2, 6]):
        W2[row, positive_s[angular_index]] = 1.0

    offset = 12.0
    residual = (node_logits - base_logits).reshape(72, 3)
    for channel in range(3):
        W3[channel, :72] = residual[:, channel]
        b3[channel] = offset + base_logits[channel]
    W3[3, 72] = 1.0
    W3[4, 73:76] = [1.0, 1.0, -1.0]
    W3[5, 75] = 1.0
    for channel in range(3):
        row = 6 + channel
        W3[row, 79] = tangent_scale * cap_gradient_x[channel]
        W3[row, 78] = -tangent_scale * cap_gradient_x[channel]
        W3[row, 76] = tangent_scale * cap_gradient_y[channel]
        W3[row, 77] = -tangent_scale * cap_gradient_y[channel]
        b3[row] = offset + cap_logits[0, channel]

    density = 320.0 / height
    weights['alpha_linear.weight'][0, 3] = -density / epsilon
    weights['alpha_linear.bias'][0] = density

    feature = weights['feature_linear.weight']
    feature[:3, :3] = np.eye(3, dtype=np.float32)
    feature[3, 4:6] = 1.0
    feature[4:7, 6:9] = np.eye(3, dtype=np.float32)

    # Analytic continuous selection between side and upper-surface logits.
    # Viewing-direction columns remain zero.
    view = weights['views_linears.0.weight']
    view_bias = weights['views_linears.0.bias']
    rgb = weights['rgb_linear.weight']
    selector_scale = 500.0 / height
    selector_bias = selector_scale * (-cap_delta + 0.008 * height)
    for channel in range(3):
        view[channel, channel] = 1.0
        view[3 + channel, 4 + channel] = 1.0
        view[3 + channel, channel] = -1.0
        view[3 + channel, 3] = selector_scale
        view_bias[3 + channel] = selector_bias
        rgb[channel, channel] = 1.0
        rgb[channel, 3 + channel] = 1.0
        rgb[channel, 6] = -1.0
    view[6, 3] = selector_scale
    view_bias[6] = selector_bias
    weights['rgb_linear.bias'][:] = -offset
    return weights
