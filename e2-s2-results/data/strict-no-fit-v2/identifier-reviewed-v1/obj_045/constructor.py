import numpy as np
import scipy.ndimage as ndi


def _empty_weights():
    out = {}
    for i in range(4):
        out[f'pts_linears.{i}.weight'] = np.zeros((128, 63 if i == 0 else 128), np.float32)
        out[f'pts_linears.{i}.bias'] = np.zeros(128, np.float32)
    out['alpha_linear.weight'] = np.zeros((1, 128), np.float32)
    out['alpha_linear.bias'] = np.zeros(1, np.float32)
    out['feature_linear.weight'] = np.zeros((128, 128), np.float32)
    out['feature_linear.bias'] = np.zeros(128, np.float32)
    out['views_linears.0.weight'] = np.zeros((64, 155), np.float32)
    out['views_linears.0.bias'] = np.zeros(64, np.float32)
    out['rgb_linear.weight'] = np.zeros((3, 64), np.float32)
    out['rgb_linear.bias'] = np.zeros(3, np.float32)
    return out


def _project(points, camera, intrinsic):
    # Row-vector form of R.T @ (world_point - translation).
    local = (points - camera[:3, 3]) @ camera[:3, :3]
    depth = -local[:, 2]
    denominator = np.maximum(depth, 1.0e-9)
    u = intrinsic[0, 2] + intrinsic[0, 0] * local[:, 0] / denominator
    v = intrinsic[1, 2] - intrinsic[1, 1] * local[:, 1] / denominator
    return u, v, depth


def _inside_indices(points, cameras, intrinsics, signed_masks):
    live = np.arange(len(points), dtype=np.int64)
    for camera, intrinsic, field in zip(cameras, intrinsics, signed_masks):
        if live.size == 0:
            break
        u, v, depth = _project(points[live], camera, intrinsic)
        margin = ndi.map_coordinates(field, np.array([v, u]), order=1,
                                     mode='constant', cval=-10000.0,
                                     prefilter=False)
        keep = (depth >= 2.0) & (depth <= 6.0) & (margin >= -0.35)
        live = live[keep]
    return live


def _observed_colors(points, normals, surface_points, images, cameras,
                     intrinsics, masks, signed_masks, default_color,
                     visibility_tolerance, center):
    count = len(points)
    color_sum = np.zeros((count, 3), np.float64)
    weight_sum = np.zeros(count, np.float64)
    fallback_sum = np.zeros((count, 3), np.float64)
    fallback_weight = np.zeros(count, np.float64)
    height, width = images.shape[1:3]
    camera_directions = cameras[:, :3, 3] - center
    camera_directions /= np.maximum(np.sqrt(np.sum(camera_directions ** 2, axis=1, keepdims=True)), 1.0e-12)
    # Reduce the influence of duplicated or densely clustered camera directions.
    angular_mass = np.exp((camera_directions @ camera_directions.T - 1.0) / 0.06).sum(axis=1)
    balance = 1.0 / np.maximum(angular_mass, 1.0)
    for i in range(len(cameras)):
        u, v, depth = _project(points, cameras[i], intrinsics[i])
        su, sv, sd = _project(surface_points, cameras[i], intrinsics[i])
        valid_surface = (sd > 0.0) & (su >= 0.0) & (su <= width - 1) & (sv >= 0.0) & (sv <= height - 1)
        depth_buffer = np.full((height, width), np.inf, np.float64)
        px = np.rint(su[valid_surface]).astype(np.int64)
        py = np.rint(sv[valid_surface]).astype(np.int64)
        np.minimum.at(depth_buffer.ravel(), py * width + px, sd[valid_surface])
        depth_buffer = ndi.minimum_filter(depth_buffer, size=5, mode='constant', cval=np.inf)
        front_depth = ndi.map_coordinates(depth_buffer, np.array([v, u]), order=0,
                                          mode='constant', cval=np.inf, prefilter=False)
        silhouette_margin = ndi.map_coordinates(signed_masks[i], np.array([v, u]), order=1,
                                                mode='constant', cval=-10000.0,
                                                prefilter=False)
        available = (depth > 0.0) & (u >= 0.0) & (u <= width - 1) & (v >= 0.0) & (v <= height - 1) & (silhouette_margin >= -0.5)
        visible = depth <= front_depth + visibility_tolerance
        toward_camera = cameras[i, :3, 3] - points
        toward_camera /= np.maximum(np.sqrt(np.sum(toward_camera ** 2, axis=1, keepdims=True)), 1.0e-12)
        facing = np.maximum(np.sum(normals * toward_camera, axis=1), 0.0)
        mask = masks[i].astype(np.float32)
        denominator = ndi.gaussian_filter(mask, 2.25)
        numerator = ndi.gaussian_filter(images[i].astype(np.float32) * (mask[:, :, None] / 255.0),
                                        sigma=(2.25, 2.25, 0.0))
        filtered = numerator / np.maximum(denominator[:, :, None], 1.0e-6)
        sampled = np.column_stack([
            ndi.map_coordinates(filtered[:, :, c], np.array([v, u]), order=1,
                                mode='constant', cval=float(default_color[c]), prefilter=False)
            for c in range(3)
        ])
        weight = balance[i] * available * visible * facing ** 4
        fallback = balance[i] * available * (0.02 + facing ** 2)
        color_sum += sampled * weight[:, None]
        weight_sum += weight
        fallback_sum += sampled * fallback[:, None]
        fallback_weight += fallback
    result = np.tile(default_color, (count, 1))
    have_fallback = fallback_weight > 1.0e-12
    result[have_fallback] = fallback_sum[have_fallback] / fallback_weight[have_fallback, None]
    have_primary = weight_sum > 1.0e-10
    result[have_primary] = color_sum[have_primary] / weight_sum[have_primary, None]
    return np.clip(result, 0.005, 0.995)


def build(images, cameras, intrinsics):
    weights = _empty_weights()
    images = np.asarray(images)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    masks = []
    signed_masks = []
    active = []
    total_color = np.zeros(3, np.float64)
    total_pixels = 0
    structure = np.ones((3, 3), dtype=bool)
    for i in range(len(images)):
        mask = np.min(images[i], axis=2) < 250
        mask = ndi.binary_closing(mask, structure=structure)
        labels, component_count = ndi.label(mask)
        if component_count == 0:
            continue
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        mask = labels == int(np.argmax(sizes))
        mask = ndi.binary_fill_holes(mask)
        masks.append(mask)
        signed_masks.append((ndi.distance_transform_edt(mask) - ndi.distance_transform_edt(~mask)).astype(np.float32))
        active.append(i)
        total_color += images[i][mask].astype(np.float64).sum(axis=0) / 255.0
        total_pixels += int(mask.sum())
    if not active:
        return weights
    if len(active) != len(images):
        images = images[np.asarray(active, dtype=np.int64)]
    cameras = cameras[np.asarray(active, dtype=np.int64)]
    intrinsics = intrinsics[np.asarray(active, dtype=np.int64)]
    default_color = total_color / max(total_pixels, 1)

    # Conservative bounds from the supplied near/far silhouette frusta.
    lower = np.full(3, -np.inf)
    upper = np.full(3, np.inf)
    for mask, camera, intrinsic in zip(masks, cameras, intrinsics):
        vv, uu = np.nonzero(mask)
        u0, u1 = float(uu.min()) - 2.0, float(uu.max()) + 2.0
        v0, v1 = float(vv.min()) - 2.0, float(vv.max()) + 2.0
        corners = np.array([[u0, v0], [u0, v1], [u1, v0], [u1, v1]])
        local_rays = np.column_stack(((corners[:, 0] - intrinsic[0, 2]) / intrinsic[0, 0],
                                      -(corners[:, 1] - intrinsic[1, 2]) / intrinsic[1, 1],
                                      -np.ones(4)))
        vertices = np.concatenate([local_rays * 2.0, local_rays * 6.0], axis=0)
        world = vertices @ camera[:3, :3].T + camera[:3, 3]
        lower = np.maximum(lower, world.min(axis=0))
        upper = np.minimum(upper, world.max(axis=0))
    if np.any(upper <= lower) or not np.all(np.isfinite(lower + upper)):
        return weights

    coarse_axes = [np.linspace(lower[a], upper[a], 55) for a in range(3)]
    coarse_spacing = (upper - lower) / 54.0
    coarse_points = np.stack(np.meshgrid(*coarse_axes, indexing='ij'), axis=-1).reshape(-1, 3)
    occupied = _inside_indices(coarse_points, cameras, intrinsics, signed_masks)
    if occupied.size == 0:
        return weights
    coarse_body = coarse_points[occupied]
    body_min = coarse_body.min(axis=0)
    body_max = coarse_body.max(axis=0)
    center = coarse_body.mean(axis=0)
    body_span = np.maximum(body_max - body_min, 2.0 * coarse_spacing)

    # Allocate at most 125 shared triangular nodal basis functions.
    nv = int(np.clip(np.rint(np.sqrt(122.0 * body_span[2] / body_span[1])), 6, 20))
    nu = int(np.clip(125 // nv, 6, 20))
    node_count = nu * nv
    pad_y = max(2.0 * coarse_spacing[1], 0.55 * body_span[1] / (nu - 2))
    pad_z = max(2.0 * coarse_spacing[2], 0.55 * body_span[2] / (nv - 2))
    ymin, ymax = body_min[1] - pad_y, body_max[1] + pad_y
    zmin, zmax = body_min[2] - pad_z, body_max[2] + pad_z
    xmin = body_min[0] - 2.0 * coarse_spacing[0]
    xmax = body_max[0] + 2.0 * coarse_spacing[0]
    hy = (ymax - ymin) / (nu - 1)
    hz = (zmax - zmin) / (nv - 1)
    subdivision = 10
    ys = np.linspace(ymin, ymax, (nu - 1) * subdivision + 1)
    zs = np.linspace(zmin, zmax, (nv - 1) * subdivision + 1)
    xs = np.linspace(xmin, xmax, 161)
    dx, dy, dz = xs[1] - xs[0], ys[1] - ys[0], zs[1] - zs[0]
    yy, zz = np.meshgrid(ys, zs, indexing='ij')
    flat_y, flat_z = yy.ravel(), zz.ravel()
    profile_count = flat_y.size
    low = np.empty(profile_count, np.float64)
    high = np.empty(profile_count, np.float64)
    valid_profiles = np.zeros(profile_count, dtype=bool)
    for start in range(0, profile_count, 512):
        end = min(start + 512, profile_count)
        batch = end - start
        points = np.empty((batch * len(xs), 3), np.float64)
        points[:, 0] = np.tile(xs, batch)
        points[:, 1] = np.repeat(flat_y[start:end], len(xs))
        points[:, 2] = np.repeat(flat_z[start:end], len(xs))
        inside = _inside_indices(points, cameras, intrinsics, signed_masks)
        occupancy = np.zeros(batch * len(xs), dtype=bool)
        occupancy[inside] = True
        occupancy = occupancy.reshape(batch, len(xs))
        valid_profiles[start:end] = occupancy.any(axis=1)
        first = np.argmax(occupancy, axis=1)
        last = len(xs) - 1 - np.argmax(occupancy[:, ::-1], axis=1)
        low[start:end] = xs[first] - 0.5 * dx
        high[start:end] = xs[last] + 0.5 * dx
    if not np.any(valid_profiles):
        return weights

    shape = yy.shape
    valid = valid_profiles.reshape(shape)
    low_map = low.reshape(shape)
    high_map = high.reshape(shape)
    nearest = ndi.distance_transform_edt(~valid, return_distances=False, return_indices=True)
    low_extended = low_map[nearest[0], nearest[1]]
    high_extended = high_map[nearest[0], nearest[1]]
    low_smooth = ndi.gaussian_filter(low_extended, 0.6)
    high_smooth = ndi.gaussian_filter(high_extended, 0.6)
    domain_distance = (ndi.distance_transform_edt(valid, sampling=(dy, dz)) -
                       ndi.distance_transform_edt(~valid, sampling=(dy, dz)))
    domain_distance = ndi.gaussian_filter(domain_distance, 0.5)
    node_low = low_smooth[::subdivision, ::subdivision].ravel()
    node_high = high_smooth[::subdivision, ::subdivision].ravel()
    node_domain = domain_distance[::subdivision, ::subdivision].ravel()

    raw_cloud = np.concatenate([
        np.column_stack((low[valid_profiles], flat_y[valid_profiles], flat_z[valid_profiles])),
        np.column_stack((high[valid_profiles], flat_y[valid_profiles], flat_z[valid_profiles]))
    ])
    surface_cloud_parts = [
        np.column_stack((low_smooth[valid], yy[valid], zz[valid])),
        np.column_stack((high_smooth[valid], yy[valid], zz[valid]))
    ]
    boundary = valid & ~ndi.binary_erosion(valid, structure=structure)
    for fraction in (0.25, 0.5, 0.75):
        wall_x = (1.0 - fraction) * low_smooth[boundary] + fraction * high_smooth[boundary]
        surface_cloud_parts.append(np.column_stack((wall_x, yy[boundary], zz[boundary])))
    surface_cloud = np.concatenate(surface_cloud_parts)

    normal_low_y, normal_low_z = np.gradient(ndi.gaussian_filter(low_extended, 1.1), dy, dz)
    normal_high_y, normal_high_z = np.gradient(ndi.gaussian_filter(high_extended, 1.1), dy, dz)
    node_i, node_j = np.meshgrid(np.arange(nu) * subdivision,
                                np.arange(nv) * subdivision, indexing='ij')
    source_i = nearest[0, node_i.ravel(), node_j.ravel()]
    source_j = nearest[1, node_i.ravel(), node_j.ravel()]
    points_low = np.column_stack((low_smooth[source_i, source_j], ys[source_i], zs[source_j]))
    points_high = np.column_stack((high_smooth[source_i, source_j], ys[source_i], zs[source_j]))
    normals_low = np.column_stack((-np.ones(node_count), normal_low_y[source_i, source_j], normal_low_z[source_i, source_j]))
    normals_high = np.column_stack((np.ones(node_count), -normal_high_y[source_i, source_j], -normal_high_z[source_i, source_j]))
    sample_points = np.concatenate((points_low, points_high))
    sample_normals = np.concatenate((normals_low, normals_high))
    sample_normals /= np.maximum(np.sqrt(np.sum(sample_normals ** 2, axis=1, keepdims=True)), 1.0e-12)
    colors = _observed_colors(sample_points, sample_normals, surface_cloud, images,
                              cameras, intrinsics, masks, signed_masks, default_color,
                              2.5 * max(dx, dy, dz), center)
    color_low, color_high = colors[:node_count], colors[node_count:]

    a0 = weights['pts_linears.0.weight']
    b0 = weights['pts_linears.0.bias']
    a1 = weights['pts_linears.1.weight']
    b1 = weights['pts_linears.1.bias']
    a2 = weights['pts_linears.2.weight']
    b2 = weights['pts_linears.2.bias']
    a3 = weights['pts_linears.3.weight']
    b3 = weights['pts_linears.3.bias']

    # All coordinate factors account explicitly for the required q = XYZ / 10.
    row = 0
    u_hinges = []
    for i in range(nu):
        u_hinges.append(row)
        a0[row, 1] = 10.0 / hy
        b0[row] = -ymin / hy - i
        row += 1
    v_hinges = []
    for j in range(nv):
        v_hinges.append(row)
        a0[row, 2] = 10.0 / hz
        b0[row] = -zmin / hz - j
        row += 1
    diagonal_hinges = {}
    for difference in range(-(nv - 1), nu):
        diagonal_hinges[difference] = row
        a0[row, 1] = 10.0 / hy
        a0[row, 2] = -10.0 / hz
        b0[row] = -ymin / hy + zmin / hz - difference
        row += 1
    negative_u = row
    a0[row, 1] = -10.0 / hy
    b0[row] = ymin / hy
    row += 1
    positive_x = row
    a0[row, 0] = 10.0
    row += 1
    negative_x = row
    a0[row, 0] = -10.0
    row += 1

    # Supporting offsets are extrema, not fitted plane coefficients.
    plane_count = min(72, 128 - row)
    directions = [axis for axis in np.eye(3)] + [-axis for axis in np.eye(3)]
    extra = plane_count - 6
    golden_angle = np.pi * (3.0 - np.sqrt(5.0))
    for i in range(extra):
        nz = 1.0 - 2.0 * (i + 0.5) / extra
        radius = np.sqrt(max(0.0, 1.0 - nz * nz))
        angle = golden_angle * i
        directions.append(np.array([radius * np.cos(angle), radius * np.sin(angle), nz]))
    plane_rows = []
    for normal in directions:
        offset = np.max(raw_cloud @ normal) + 0.35 * max(dx, dy, dz)
        a0[row, :3] = 10.0 * normal
        b0[row] = -offset
        plane_rows.append(row)
        row += 1

    # Exact nodal hat on the consistently triangulated YZ lattice:
    # ReLU(1 + u-i - ReLU(u-i) - ReLU(v-j) - ReLU(u-v-i+j)).
    for i in range(nu):
        for j in range(nv):
            k = i * nv + j
            a1[k, u_hinges[0]] += 1.0
            a1[k, negative_u] -= 1.0
            a1[k, u_hinges[i]] -= 1.0
            a1[k, v_hinges[j]] -= 1.0
            a1[k, diagonal_hinges[i - j]] -= 1.0
            b1[k] = 1.0 - i
    carry_positive_x = node_count
    carry_negative_x = node_count + 1
    carry_planes = node_count + 2
    a1[carry_positive_x, positive_x] = 1.0
    a1[carry_negative_x, negative_x] = 1.0
    a1[carry_planes, plane_rows] = 1.0

    midpoint_base = 0.5 * (xmin + xmax)
    domain_base = -max(ymax - ymin, zmax - zmin, xmax - xmin, 1.0)
    a2[0, :node_count] = -(node_high - midpoint_base)
    a2[0, carry_positive_x] = 1.0
    a2[0, carry_negative_x] = -1.0
    b2[0] = -midpoint_base
    a2[1, :node_count] = node_low - midpoint_base
    a2[1, carry_positive_x] = -1.0
    a2[1, carry_negative_x] = 1.0
    b2[1] = midpoint_base
    a2[2, :node_count] = -(node_domain - domain_base)
    b2[2] = -domain_base
    a2[3, carry_planes] = 1.0
    for c in range(3):
        a2[4 + c, :node_count] = color_low[:, c] - default_color[c]
        b2[4 + c] = default_color[c]
        a2[7 + c, :node_count] = color_high[:, c] - default_color[c]
        b2[7 + c] = default_color[c]
    transition = max(0.025 * (xmax - xmin), 2.0 * dx)
    node_midpoint = 0.5 * (node_low + node_high)
    for gate_row, gate_bias in ((10, 0.5), (11, -0.5)):
        a2[gate_row, :node_count] = -(node_midpoint - midpoint_base) / transition
        a2[gate_row, carry_positive_x] = 1.0 / transition
        a2[gate_row, carry_negative_x] = -1.0 / transition
        b2[gate_row] = gate_bias - midpoint_base / transition

    boundary_width = max(0.004, 0.6 * dx)
    a3[0, :4] = -1.0 / boundary_width
    b3[0] = 1.0
    weights['alpha_linear.weight'][0, 0] = 160.0
    for c in range(3):
        a3[1 + c, 4 + c] = 1.0
    a3[4, 10] = 1.0
    a3[4, 11] = -1.0

    # Fixed piecewise-quadratic identity for t * (high_color - low_color).
    # Q interpolates s^2 at spacing 0.2 on [-2, 2]. No coefficients are fitted.
    feature = weights['feature_linear.weight']
    square_step = 0.2
    first_slope = -4.0 + square_step
    square_knots = np.linspace(-1.8, 1.8, 19)
    row = 5
    for c in range(3):
        feature[c, 1 + c] = 1.0
        feature[c, 4] = 0.5 * first_slope
        for sign in (1.0, -1.0):
            for knot in square_knots:
                a3[row, 7 + c] = 1.0
                a3[row, 4 + c] = -1.0
                a3[row, 10] = sign
                a3[row, 11] = -sign
                b3[row] = -knot
                feature[c, row] = sign * square_step / 2.0
                row += 1

    # Fixed logit interpolation compensates for the mandated final sigmoid.
    knots = np.array([0.005, 0.01, 0.02, 0.04, 0.07, 0.11, 0.16,
                      0.23, 0.32, 0.42, 0.50, 0.58, 0.68, 0.77,
                      0.84, 0.89, 0.93, 0.96, 0.98, 0.99, 0.995])
    logits = np.log(knots / (1.0 - knots))
    slopes = np.diff(logits) / np.diff(knots)
    changes = np.concatenate(([slopes[0]], np.diff(slopes), [-slopes[-1]]))
    view_weight = weights['views_linears.0.weight']
    view_bias = weights['views_linears.0.bias']
    rgb_weight = weights['rgb_linear.weight']
    rgb_bias = weights['rgb_linear.bias']
    for c in range(3):
        start = c * len(knots)
        for j, knot in enumerate(knots):
            view_weight[start + j, c] = 1.0
            view_bias[start + j] = -knot
            rgb_weight[c, start + j] = changes[j]
        rgb_bias[c] = logits[0]
    return weights
