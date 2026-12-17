import numpy as np
import scipy.ndimage as ndi


def _new_state():
    state = {}
    for k, width in enumerate((63, 128, 128, 128)):
        state['pts_linears.%d.weight' % k] = np.zeros((128, width), dtype=np.float64)
        state['pts_linears.%d.bias' % k] = np.zeros(128, dtype=np.float64)
    for name, shape in (
        ('alpha_linear', (1, 128)),
        ('feature_linear', (128, 128)),
        ('views_linears.0', (64, 155)),
        ('rgb_linear', (3, 64)),
    ):
        state[name + '.weight'] = np.zeros(shape, dtype=np.float64)
        state[name + '.bias'] = np.zeros(shape[0], dtype=np.float64)
    return state


def _finish(state):
    result = {key: value.astype(np.float32) for key, value in state.items()}
    if sum(value.size for value in result.values()) != 84548:
        raise ValueError('Incorrect parameter count')
    if not all(np.isfinite(value).all() for value in result.values()):
        raise ValueError('Nonfinite construction')
    return result


def _grid_points(xs, ys, zs):
    zz, yy, xx = np.meshgrid(zs, ys, xs, indexing='ij')
    return np.column_stack((xx.ravel(), yy.ravel(), zz.ravel()))


def _carve(points, signed_masks, cameras, intrinsics):
    active = np.arange(len(points), dtype=np.int64)
    for v in range(len(cameras)):
        if active.size == 0:
            break
        rotation = cameras[v, :3, :3]
        translation = cameras[v, :3, 3]
        local = (points[active] - translation) @ rotation
        depth = -local[:, 2]
        denominator = np.maximum(depth, 1.0e-12)
        u = intrinsics[v, 0, 0] * local[:, 0] / denominator + intrinsics[v, 0, 2]
        y = intrinsics[v, 1, 2] - intrinsics[v, 1, 1] * local[:, 1] / denominator
        signed = ndi.map_coordinates(
            signed_masks[v], np.vstack((y, u)), order=1,
            mode='constant', cval=-10000.0, prefilter=False
        )
        keep = (depth >= 2.0) & (depth <= 6.0) & (signed >= 0.0)
        active = active[keep]
    occupied = np.zeros(len(points), dtype=bool)
    occupied[active] = True
    return occupied


def _bilinear(array, u, v):
    height, width = array.shape[:2]
    u = float(np.clip(u, 0.0, width - 1.0))
    v = float(np.clip(v, 0.0, height - 1.0))
    x0, y0 = int(np.floor(u)), int(np.floor(v))
    x1, y1 = min(x0 + 1, width - 1), min(y0 + 1, height - 1)
    ax, ay = u - x0, v - y0
    return ((1.0 - ay) * ((1.0 - ax) * array[y0, x0] + ax * array[y0, x1])
            + ay * ((1.0 - ax) * array[y1, x0] + ax * array[y1, x1]))


def _logit(rgb):
    rgb = np.clip(rgb, 0.012, 0.988)
    return np.log(rgb) - np.log1p(-rgb)


def build(images, cameras, intrinsics):
    images = np.asarray(images)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    if images.ndim != 4 or images.shape[-1] != 3:
        raise ValueError('Expected images with shape (V,H,W,3)')
    count, height, width, _ = images.shape
    if cameras.shape != (count, 4, 4) or intrinsics.shape != (count, 3, 3):
        raise ValueError('Camera shapes do not match images')
    state = _new_state()
    if count == 0:
        return _finish(state)

    # Foreground extraction and conservative frustum bounds, in world coordinates.
    signed_masks = []
    foreground_statistics = []
    lower = np.full(3, -np.inf)
    upper = np.full(3, np.inf)
    for v in range(count):
        mask = np.min(images[v], axis=2) < 245
        labels, number = ndi.label(mask)
        if number == 0:
            return _finish(state)
        component_sizes = np.bincount(labels.ravel())
        component_sizes[0] = 0
        mask = labels == int(np.argmax(component_sizes))
        mask = ndi.binary_fill_holes(mask)
        inside_distance = ndi.distance_transform_edt(mask)
        outside_distance = ndi.distance_transform_edt(~mask)
        signed_masks.append((inside_distance - outside_distance).astype(np.float32))
        interior = inside_distance >= 2.0
        if not np.any(interior):
            interior = mask
        foreground_statistics.append(np.median(images[v][interior], axis=0) / 255.0)
        yy, xx = np.nonzero(mask)
        u0, u1 = float(xx.min()) - 1.0, float(xx.max()) + 1.0
        v0, v1 = float(yy.min()) - 1.0, float(yy.max()) + 1.0
        pixels = np.array(((u0, v0), (u0, v1), (u1, v0), (u1, v1)))
        k = intrinsics[v]
        rays_local = np.column_stack((
            (pixels[:, 0] - k[0, 2]) / k[0, 0],
            -(pixels[:, 1] - k[1, 2]) / k[1, 1],
            -np.ones(4)
        ))
        rays_world = rays_local @ cameras[v, :3, :3].T
        corners = cameras[v, :3, 3] + np.concatenate((2.0 * rays_world, 6.0 * rays_world), axis=0)
        lower = np.maximum(lower, corners.min(axis=0))
        upper = np.minimum(upper, corners.max(axis=0))
    if np.any(upper <= lower):
        raise ValueError('Empty intersection of camera bounds')
    fallback_rgb = np.median(np.asarray(foreground_statistics), axis=0)

    # A coarse geometric intersection bounds the subsequent fixed-resolution grid.
    coarse_shape = np.array((49, 49, 97))
    coarse_axes = [np.linspace(lower[j], upper[j], int(coarse_shape[j])) for j in range(3)]
    coarse_points = _grid_points(*coarse_axes)
    coarse_occupied = _carve(coarse_points, signed_masks, cameras, intrinsics)
    if not np.any(coarse_occupied):
        raise ValueError('No foreground volume in calibrated bounds')
    coarse_step = (upper - lower) / (coarse_shape - 1)
    surviving = coarse_points[coarse_occupied]
    tight_lower = np.maximum(lower, surviving.min(axis=0) - 2.0 * coarse_step)
    tight_upper = np.minimum(upper, surviving.max(axis=0) + 2.0 * coarse_step)
    del coarse_points, coarse_occupied, surviving

    xs = np.linspace(tight_lower[0], tight_upper[0], 129)
    ys = np.linspace(tight_lower[1], tight_upper[1], 129)
    zs = np.linspace(tight_lower[2], tight_upper[2], 241)
    dx, dy, dz = xs[1] - xs[0], ys[1] - ys[0], zs[1] - zs[0]
    occupancy = np.zeros((len(zs), len(ys), len(xs)), dtype=bool)
    for start in range(0, len(zs), 16):
        stop = min(start + 16, len(zs))
        points = _grid_points(xs, ys, zs[start:stop])
        occupancy[start:stop] = _carve(points, signed_masks, cameras, intrinsics).reshape(
            stop - start, len(ys), len(xs)
        )
    del points
    slice_counts = occupancy.sum(axis=(1, 2))
    valid_slices = np.flatnonzero(slice_counts > 0)
    if valid_slices.size < 2:
        raise ValueError('Insufficient occupied height samples')

    # Twenty directional support bounds per horizontal slice.
    angles = 2.0 * np.pi * np.arange(20) / 20.0
    normals = np.column_stack((np.cos(angles), np.sin(angles)))
    yy, xx = np.meshgrid(ys, xs, indexing='ij')
    xy = np.column_stack((xx.ravel(), yy.ravel()))
    support_samples = np.zeros((len(zs), 20))
    center_samples = np.zeros((len(zs), 2))
    cell_padding = 0.4 * (np.abs(normals[:, 0]) * dx + np.abs(normals[:, 1]) * dy)
    for k in valid_slices:
        section = xy[occupancy[k].ravel()]
        support_samples[k] = np.max(section @ normals.T, axis=0) + cell_padding
        center_samples[k] = np.mean(section, axis=0)
    supports = np.column_stack([
        np.interp(zs, zs[valid_slices], support_samples[valid_slices, j]) for j in range(20)
    ])
    supports = ndi.gaussian_filter1d(supports, 0.65, axis=0, mode='nearest')
    centers = np.column_stack([
        np.interp(zs, zs[valid_slices], center_samples[valid_slices, j]) for j in range(2)
    ])
    z_bottom = float(zs[valid_slices[0]] - 0.5 * dz)
    z_top = float(zs[valid_slices[-1]] + 0.5 * dz)
    length = z_top - z_bottom
    areas = slice_counts.astype(np.float64) * dx * dy
    broad_slices = np.flatnonzero(areas >= 0.18 * areas.max())
    neck = float(np.clip(zs[broad_slices[-1]], z_bottom + 0.72 * length, z_bottom + 0.95 * length))
    color_z = np.r_[
        z_bottom + np.array((0.0, 0.18, 0.38, 0.58, 0.78, 1.0)) * (neck - z_bottom),
        neck + 0.55 * (z_top - neck), z_top
    ]
    geometry_z = np.unique(np.r_[
        np.linspace(z_bottom, z_top, 89), neck, color_z[6],
        zs[valid_slices[0]], zs[valid_slices[-1]]
    ])
    geometry_h = np.column_stack([
        np.interp(geometry_z, zs, supports[:, j]) for j in range(20)
    ])
    geometry_slopes = np.diff(geometry_h, axis=0) / np.diff(geometry_z)[:, None]

    occupied_x = np.flatnonzero(occupancy.any(axis=(0, 1)))
    occupied_y = np.flatnonzero(occupancy.any(axis=(0, 2)))
    color_x = np.linspace(xs[occupied_x[0]] - 1.2 * dx, xs[occupied_x[-1]] + 1.2 * dx, 3)
    color_y = np.linspace(ys[occupied_y[0]] - 1.2 * dy, ys[occupied_y[-1]] + 1.2 * dy, 3)
    hx, hy = color_x[1] - color_x[0], color_y[1] - color_y[0]
    del occupancy, xy, xx, yy, support_samples, center_samples

    origins = cameras[:, :3, 3]
    rotations = cameras[:, :3, :3]
    visibility_tolerance = 0.6 * min(dx, dy)
    visibility_steps = np.linspace(3.0 * max(dx, dy), 0.75 * length, 36)

    def center_at(z):
        return np.array([np.interp(z, zs, centers[:, j]) for j in range(2)])

    def geometrically_inside(points):
        heights = points[:, 2]
        result = (heights > z_bottom + visibility_tolerance) & (heights < z_top - visibility_tolerance)
        projections = points[:, :2] @ normals.T
        for j in range(20):
            bound = np.interp(heights, geometry_z, geometry_h[:, j])
            result &= projections[:, j] < bound - visibility_tolerance
        return result

    def sample_surface_color(point, normal):
        normal = np.asarray(normal, dtype=np.float64)
        normal /= max(float(np.sqrt(np.sum(normal * normal))), 1.0e-12)
        toward_camera = origins - point
        distances = np.sqrt(np.sum(toward_camera * toward_camera, axis=1))
        toward_camera /= np.maximum(distances[:, None], 1.0e-12)
        facing = toward_camera @ normal
        visibility = np.ones(count, dtype=bool)
        facing_views = np.flatnonzero(facing > 0.02)
        if facing_views.size:
            checks = point[None, None, :] + toward_camera[facing_views, None, :] * visibility_steps[None, :, None]
            blocked = geometrically_inside(checks.reshape(-1, 3)).reshape(len(facing_views), -1).any(axis=1)
            visibility[facing_views] = ~blocked
        local = np.einsum('vi,vij->vj', point[None, :] - origins, rotations)
        depth = -local[:, 2]
        denominator = np.maximum(depth, 1.0e-12)
        u = intrinsics[:, 0, 0] * local[:, 0] / denominator + intrinsics[:, 0, 2]
        v = intrinsics[:, 1, 2] - intrinsics[:, 1, 1] * local[:, 1] / denominator
        in_frame = (depth > 0.0) & (u >= 0.0) & (u < width - 1.0) & (v >= 0.0) & (v < height - 1.0)
        rgb = np.zeros((count, 3))
        edge_weight = np.zeros(count)
        for view in np.flatnonzero(in_frame):
            distance_to_edge = float(_bilinear(signed_masks[view], u[view], v[view]))
            if distance_to_edge > 0.6:
                rgb[view] = _bilinear(images[view], u[view], v[view]) / 255.0
                edge_weight[view] = min(distance_to_edge / 3.0, 1.0) ** 2
        weights = edge_weight * np.maximum(facing, 0.0) ** 4 * visibility
        total = float(weights.sum())
        if total <= 1.0e-10:
            # Unobserved patches receive a direct projected-color average.
            weights = edge_weight * (0.05 + np.maximum(facing, 0.0)) ** 2
            total = float(weights.sum())
        if total <= 1.0e-10:
            return fallback_rgb.copy()
        return np.sum(rgb * weights[:, None], axis=0) / total

    def section_surface_point(z, i, j):
        center = center_at(z)
        direction = np.array((color_x[i], color_y[j])) - center
        magnitude = float(np.sqrt(np.sum(direction * direction)))
        if magnitude < 1.0e-12:
            direction = np.array((1.0, 0.0))
        else:
            direction /= magnitude
        h = np.array([np.interp(z, geometry_z, geometry_h[:, a]) for a in range(20)])
        denominators = normals @ direction
        distances = np.full(20, np.inf)
        front = denominators > 1.0e-8
        distances[front] = (h[front] - normals[front] @ center) / denominators[front]
        face = int(np.argmin(distances))
        radius = max(float(distances[face]), 0.0)
        point = np.r_[center + radius * direction, z]
        interval = int(np.clip(np.searchsorted(geometry_z, z, side='right') - 1, 0, len(geometry_z) - 2))
        normal = np.r_[normals[face], -geometry_slopes[interval, face]]
        return point, normal

    # Nodal color values are direct image samples, never fitted coefficients.
    outer_nodes = [(i, j) for i in range(3) for j in range(3) if (i, j) != (1, 1)]
    body_colors = np.zeros((6, 3, 3, 3))
    base_colors = np.zeros((8, 3))
    for k in range(7):
        sample_z = float(np.clip(color_z[k], z_bottom + 0.009 * length, z_top - 0.006 * length))
        samples = []
        for i, j in outer_nodes:
            point, normal = section_surface_point(sample_z, i, j)
            color = sample_surface_color(point, normal)
            samples.append(color)
            if k < 6:
                body_colors[k, i, j] = color
        base_colors[k] = np.mean(samples, axis=0)
    top_point = np.r_[center_at(z_top), z_top]
    base_colors[7] = sample_surface_color(top_point, np.array((0.0, 0.0, 1.0)))
    base_logits = _logit(base_colors)
    node_definitions = []
    node_deltas = []
    for k in range(6):
        for i, j in outer_nodes:
            node_definitions.append((i, j, k))
            node_deltas.append(_logit(body_colors[k, i, j]) - base_logits[k])
    node_deltas = np.asarray(node_deltas)

    # Compile the explicit geometry and interpolation arithmetic into the MLP.
    w0 = state['pts_linears.0.weight']
    b0 = state['pts_linears.0.bias']
    w1 = state['pts_linears.1.weight']
    b1 = state['pts_linears.1.bias']
    w2 = state['pts_linears.2.weight']
    b2 = state['pts_linears.2.bias']
    w3 = state['pts_linears.3.weight']
    next_first = 0

    def first_hinge(vector, offset):
        nonlocal next_first
        if next_first >= 128:
            raise ValueError('First-layer capacity exceeded')
        index = next_first
        next_first += 1
        # The first three encoded inputs are XYZ/10.
        w0[index, :3] = 10.0 * np.asarray(vector, dtype=np.float64)
        b0[index] = offset
        return index

    raw_positive = []
    raw_negative = []
    for axis in range(3):
        vector = np.zeros(3)
        vector[axis] = 1.0
        raw_positive.append(first_hinge(vector, 0.0))
        raw_negative.append(first_hinge(-vector, 0.0))
    geometry_hinges = [first_hinge((0.0, 0.0, 1.0), -z) for z in geometry_z[1:-1]]
    lower_cap = first_hinge((0.0, 0.0, -1.0), z_bottom)
    upper_cap = first_hinge((0.0, 0.0, 1.0), -z_top)
    diagonal_positive = {}
    diagonal_negative = {}
    diagonal_vector = np.array((1.0 / hx, -1.0 / hy, 0.0))
    diagonal_offset = -color_x[0] / hx + color_y[0] / hy
    for difference in range(-2, 3):
        diagonal_positive[difference] = first_hinge(diagonal_vector, diagonal_offset - difference)
        diagonal_negative[difference] = first_hinge(-diagonal_vector, -diagonal_offset + difference)
    color_positive = [first_hinge((0.0, 0.0, 1.0), -z) for z in color_z]
    color_negative = [first_hinge((0.0, 0.0, -1.0), z) for z in color_z]

    # Layer two: horizontal constraint violations and vertical cap violations.
    for j in range(20):
        nx, ny = normals[j]
        initial_slope = geometry_slopes[0, j]
        intercept = geometry_h[0, j] - initial_slope * geometry_z[0]
        w1[j, raw_positive[0]] = nx
        w1[j, raw_negative[0]] = -nx
        w1[j, raw_positive[1]] = ny
        w1[j, raw_negative[1]] = -ny
        w1[j, raw_positive[2]] = -initial_slope
        w1[j, raw_negative[2]] = initial_slope
        w1[j, geometry_hinges] = -np.diff(geometry_slopes[:, j])
        b1[j] = -intercept
    w1[20, lower_cap] = 1.0
    w1[20, upper_cap] = 1.0
    second_cursor = 21

    z_above = np.r_[np.diff(color_z), color_z[-1] - color_z[-2]]
    z_below = np.r_[color_z[1] - color_z[0], np.diff(color_z)]
    color_carriers = []
    for k in range(8):
        row = second_cursor
        second_cursor += 1
        color_carriers.append(row)
        w1[row, color_positive[k]] = 1.0 / z_above[k]
        w1[row, color_negative[k]] = 1.0 / z_below[k]

    # Constant-tail linear interpolation of each central color profile.
    base_shift = 2.0 - np.min(base_logits, axis=0)
    color_slopes = np.diff(base_logits, axis=0) / np.diff(color_z)[:, None]
    profile_coefficients = np.vstack((color_slopes[0], np.diff(color_slopes, axis=0), -color_slopes[-1]))
    profile_rows = []
    for channel in range(3):
        row = second_cursor
        second_cursor += 1
        profile_rows.append(row)
        w1[row, color_positive] = profile_coefficients[:, channel]
        b1[row] = base_logits[0, channel] + base_shift[channel]

    # A tetrahedral cardinal hat is ReLU(1-max(0,a,b,c)+min(0,a,b,c)).
    # Two max comparisons plus a shared absolute-z carrier implement each hat.
    comparison_rows = []
    for i, j, k in node_definitions:
        positive_row = second_cursor
        negative_row = second_cursor + 1
        second_cursor += 2
        comparison_rows.append((positive_row, negative_row))
        w1[positive_row, diagonal_positive[i - j]] = 1.0
        w1[positive_row, raw_positive[1]] = 1.0 / hy
        w1[positive_row, raw_negative[1]] = -1.0 / hy
        w1[positive_row, color_positive[k]] = -1.0 / z_above[k]
        b1[positive_row] = -color_y[0] / hy - j
        w1[negative_row, diagonal_negative[i - j]] = 1.0
        w1[negative_row, raw_positive[1]] = -1.0 / hy
        w1[negative_row, raw_negative[1]] = 1.0 / hy
        w1[negative_row, color_negative[k]] = -1.0 / z_below[k]
        b1[negative_row] = color_y[0] / hy + j
    if second_cursor != 128:
        raise ValueError('Unexpected second-layer allocation')

    boundary_width = max(0.0015, 0.45 * min(dx, dy))
    w2[0, :21] = -1.0 / boundary_width
    b2[0] = 1.0
    for node, ((i, j, k), (positive_row, negative_row)) in enumerate(zip(node_definitions, comparison_rows)):
        row = node + 1
        w2[row, positive_row] = -1.0
        w2[row, negative_row] = -1.0
        w2[row, color_carriers[k]] = -1.0
        b2[row] = 1.0
    profile_output_start = 1 + len(node_definitions)
    for channel in range(3):
        w2[profile_output_start + channel, profile_rows[channel]] = 1.0
    used_third = profile_output_start + 3
    for row in range(used_third):
        w3[row, row] = 1.0
    state['alpha_linear.weight'][0, 0] = 220.0

    feature_weight = state['feature_linear.weight']
    feature_bias = state['feature_linear.bias']
    for channel in range(3):
        feature_weight[channel, 1:profile_output_start] = node_deltas[:, channel]
        feature_weight[channel, profile_output_start + channel] = 1.0
        feature_bias[channel] = -base_shift[channel]
    view_weight = state['views_linears.0.weight']
    rgb_weight = state['rgb_linear.weight']
    for channel in range(3):
        view_weight[2 * channel, channel] = 1.0
        view_weight[2 * channel + 1, channel] = -1.0
        rgb_weight[channel, 2 * channel] = 1.0
        rgb_weight[channel, 2 * channel + 1] = -1.0
    return _finish(state)
