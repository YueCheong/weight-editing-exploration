import numpy as np
import scipy.ndimage as ndi
from scipy.spatial import cKDTree


def _empty_weights():
    result = {}
    for i, size in enumerate((63, 128, 128, 128)):
        result['pts_linears.%d.weight' % i] = np.zeros((128, size), dtype=np.float32)
        result['pts_linears.%d.bias' % i] = np.zeros(128, dtype=np.float32)
    for name, rows, cols in (
        ('alpha_linear', 1, 128),
        ('feature_linear', 128, 128),
        ('views_linears.0', 64, 155),
        ('rgb_linear', 3, 64),
    ):
        result[name + '.weight'] = np.zeros((rows, cols), dtype=np.float32)
        result[name + '.bias'] = np.zeros(rows, dtype=np.float32)
    return result


def _project(points, camera, intrinsic):
    # Row-vector equivalent of R.T @ (world_point - camera_origin).
    local = (points - camera[:3, 3]) @ camera[:3, :3]
    depth = -local[:, 2]
    denominator = np.maximum(depth, 1.0e-12)
    u = intrinsic[0, 0] * local[:, 0] / denominator + intrinsic[0, 2]
    v = intrinsic[1, 2] - intrinsic[1, 1] * local[:, 1] / denominator
    return u, v, depth


def _carve(xs, ys, zs, cameras, intrinsics, fields, view_ids, height, width):
    zz, yy, xx = np.meshgrid(
        zs.astype(np.float32), ys.astype(np.float32), xs.astype(np.float32),
        indexing='ij'
    )
    points = np.column_stack((xx.ravel(), yy.ravel(), zz.ravel()))
    del xx, yy, zz
    alive = np.arange(len(points), dtype=np.int64)
    for view in view_ids:
        surviving = []
        for start in range(0, len(alive), 131072):
            ids = alive[start:start + 131072]
            u, v, depth = _project(points[ids], cameras[view], intrinsics[view])
            keep = ((depth >= 2.0) & (depth <= 6.0) &
                    (u >= 0.0) & (u <= width - 1.0) &
                    (v >= 0.0) & (v <= height - 1.0))
            local_ids = np.flatnonzero(keep)
            if len(local_ids):
                distances = ndi.map_coordinates(
                    fields[view], np.vstack((v[local_ids], u[local_ids])),
                    order=1, mode='constant', cval=-1000.0, prefilter=False
                )
                keep[local_ids] = distances >= -0.35
            surviving.append(ids[keep])
        if not surviving:
            alive = np.empty(0, dtype=np.int64)
            break
        alive = np.concatenate(surviving)
        if len(alive) == 0:
            break
    occupied = np.zeros(len(points), dtype=bool)
    occupied[alive] = True
    return occupied.reshape((len(zs), len(ys), len(xs)))


def _surface_samples(occupied, xs, ys, zs, images, cameras, intrinsics, fields, view_ids):
    dx, dy, dz = float(xs[1] - xs[0]), float(ys[1] - ys[0]), float(zs[1] - zs[0])
    boundary = occupied & ~ndi.binary_erosion(
        occupied, structure=np.ones((3, 3, 3), dtype=bool), border_value=0
    )
    indices = np.argwhere(boundary)
    if len(indices) == 0:
        return np.empty((0, 3)), np.empty((0, 3))
    points = np.column_stack((xs[indices[:, 2]], ys[indices[:, 1]], zs[indices[:, 0]]))
    smooth = ndi.gaussian_filter(occupied.astype(np.float32), 1.0, mode='constant')
    gz, gy, gx = np.gradient(smooth, dz, dy, dx)
    normals = -np.column_stack((gx[boundary], gy[boundary], gz[boundary])).astype(np.float64)
    normals /= np.maximum(np.sqrt(np.sum(normals * normals, axis=1, keepdims=True)), 1.0e-12)
    del smooth, gz, gy, gx
    accum = np.zeros((len(points), 3), dtype=np.float64)
    total = np.zeros(len(points), dtype=np.float64)
    height, width = images.shape[1:3]
    depth_tolerance = 2.0 * np.sqrt(dx * dx + dy * dy + dz * dz)
    for view in view_ids:
        u, v, depth = _project(points, cameras[view], intrinsics[view])
        inside = ((depth >= 2.0) & (depth <= 6.0) &
                  (u >= 0.0) & (u <= width - 1.0) &
                  (v >= 0.0) & (v <= height - 1.0))
        px = np.floor(np.clip(u, 0.0, width - 1.0) + 0.5).astype(np.int64)
        py = np.floor(np.clip(v, 0.0, height - 1.0) + 0.5).astype(np.int64)
        front_depth = np.full((height, width), np.inf, dtype=np.float64)
        np.minimum.at(front_depth, (py[inside], px[inside]), depth[inside])
        front_depth = ndi.minimum_filter(front_depth, size=3, mode='constant', cval=np.inf)
        to_camera = cameras[view, :3, 3] - points
        to_camera /= np.maximum(np.sqrt(np.sum(to_camera * to_camera, axis=1, keepdims=True)), 1.0e-12)
        facing = np.sum(normals * to_camera, axis=1)
        visible = inside & (facing > 0.08) & (depth <= front_depth[py, px] + depth_tolerance)
        ids = np.flatnonzero(visible)
        if len(ids) == 0:
            continue
        margin = ndi.map_coordinates(
            fields[view], np.vstack((v[ids], u[ids])),
            order=1, mode='constant', cval=-1000.0, prefilter=False
        )
        ids = ids[margin > 1.25]
        if len(ids) == 0:
            continue
        coordinates = np.vstack((v[ids], u[ids]))
        picture = images[view].astype(np.float32) / 255.0
        rgb = np.column_stack([
            ndi.map_coordinates(picture[:, :, channel], coordinates, order=1,
                                mode='nearest', prefilter=False)
            for channel in range(3)
        ])
        weight = facing[ids] ** 4
        accum[ids] += weight[:, None] * rgb
        total[ids] += weight
    good = total > 1.0e-8
    return points[good], np.clip(accum[good] / total[good, None], 0.015, 0.985)


def build(images, cameras, intrinsics):
    images = np.asarray(images)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    if images.ndim != 4 or images.shape[-1] != 3:
        raise ValueError('Expected images with shape (V,H,W,3).')
    count, height, width, _ = images.shape
    if cameras.shape != (count, 4, 4) or intrinsics.shape != (count, 3, 3):
        raise ValueError('Camera and intrinsic shapes do not match images.')

    fields = [None] * count
    view_ids = []
    image_medians = []
    lower = np.full(3, -np.inf, dtype=np.float64)
    upper = np.full(3, np.inf, dtype=np.float64)
    structure = np.ones((3, 3), dtype=bool)
    for view in range(count):
        foreground = np.min(images[view], axis=2) < 250
        foreground = ndi.binary_closing(foreground, structure=structure)
        foreground = ndi.binary_fill_holes(foreground)
        labels, number = ndi.label(foreground)
        if number == 0:
            continue
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        foreground = labels == int(np.argmax(sizes))
        fields[view] = (ndi.distance_transform_edt(foreground) -
                        ndi.distance_transform_edt(~foreground)).astype(np.float32)
        view_ids.append(view)
        image_medians.append(np.median(images[view][foreground], axis=0) / 255.0)
        rows, columns = np.nonzero(foreground)
        left, right = float(columns.min()) - 0.75, float(columns.max()) + 0.75
        top, bottom = float(rows.min()) - 0.75, float(rows.max()) + 0.75
        intrinsic = intrinsics[view]
        local_rays = np.array([
            [(u - intrinsic[0, 2]) / intrinsic[0, 0],
             -(v - intrinsic[1, 2]) / intrinsic[1, 1], -1.0]
            for v in (top, bottom) for u in (left, right)
        ], dtype=np.float64)
        world_rays = local_rays @ cameras[view, :3, :3].T
        origin = cameras[view, :3, 3]
        corners = np.concatenate([origin + depth * world_rays for depth in (2.0, 6.0)], axis=0)
        lower = np.maximum(lower, corners.min(axis=0))
        upper = np.minimum(upper, corners.max(axis=0))

    result = _empty_weights()
    if not view_ids:
        return result
    if not np.all(np.isfinite(lower)) or np.any(upper <= lower):
        raise ValueError('Invalid intersection of foreground frustum bounds.')
    fallback_rgb = np.clip(np.median(np.stack(image_medians), axis=0), 0.015, 0.985)
    fallback_logit = np.log(fallback_rgb / (1.0 - fallback_rgb))

    # Two predetermined sampling resolutions; this is geometric carving, not a parameter search.
    coarse_axes = [np.linspace(lower[a], upper[a], 64) for a in range(3)]
    coarse = _carve(*coarse_axes, cameras, intrinsics, fields, view_ids, height, width)
    iz, iy, ix = np.nonzero(coarse)
    if len(ix) == 0:
        raise ValueError('The coarse silhouette intersection is empty.')
    coarse_min = np.array([coarse_axes[0][ix.min()], coarse_axes[1][iy.min()], coarse_axes[2][iz.min()]])
    coarse_max = np.array([coarse_axes[0][ix.max()], coarse_axes[1][iy.max()], coarse_axes[2][iz.max()]])
    coarse_spacing = np.array([axis[1] - axis[0] for axis in coarse_axes])
    fine_lower = np.maximum(lower, coarse_min - 2.0 * coarse_spacing)
    fine_upper = np.minimum(upper, coarse_max + 2.0 * coarse_spacing)
    xs = np.linspace(fine_lower[0], fine_upper[0], 128)
    ys = np.linspace(fine_lower[1], fine_upper[1], 128)
    zs = np.linspace(fine_lower[2], fine_upper[2], 224)
    occupied = _carve(xs, ys, zs, cameras, intrinsics, fields, view_ids, height, width)
    if not occupied.any():
        raise ValueError('The fine silhouette intersection is empty.')
    dx, dy, dz = float(xs[1] - xs[0]), float(ys[1] - ys[0]), float(zs[1] - zs[0])
    spacing = min(dx, dy, dz)
    epsilon = max(0.6 * spacing, 1.0e-7)
    density = 1.5 / spacing

    facet_count = 24
    angles = np.arange(facet_count, dtype=np.float64) * (2.0 * np.pi / facet_count)
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    occupied_z = np.flatnonzero(occupied.any(axis=(1, 2)))
    source_z = zs[occupied_z]
    source_support = np.empty((len(occupied_z), facet_count), dtype=np.float64)
    source_center = np.empty((len(occupied_z), 2), dtype=np.float64)
    voxel_extension = 0.45 * (np.abs(directions[:, 0]) * dx + np.abs(directions[:, 1]) * dy)
    for row, z_index in enumerate(occupied_z):
        y_index, x_index = np.nonzero(occupied[z_index])
        xy = np.column_stack((xs[x_index], ys[y_index]))
        source_support[row] = np.max(xy @ directions.T, axis=0) + voxel_extension
        source_center[row] = xy.mean(axis=0)
    z_lower = float(source_z[0] - 0.5 * dz)
    z_upper = float(source_z[-1] + 0.5 * dz)
    knot_count = 100
    z_knots = np.linspace(z_lower, z_upper, knot_count)
    support = np.column_stack([
        np.interp(z_knots, source_z, source_support[:, facet])
        for facet in range(facet_count)
    ])

    cloud, observed_rgb = _surface_samples(
        occupied, xs, ys, zs, images, cameras, intrinsics, fields, view_ids
    )
    if len(cloud):
        tree = cKDTree(cloud)
        observed_logits = np.log(observed_rgb / (1.0 - observed_rgb))
        neighbor_count = min(12, len(cloud))
        def sample_logits(query):
            query = np.asarray(query, dtype=np.float64).reshape((-1, 3))
            _, indices = tree.query(query, k=neighbor_count)
            if neighbor_count == 1:
                return observed_logits[indices]
            return np.median(observed_logits[indices], axis=1)
    else:
        def sample_logits(query):
            query = np.asarray(query).reshape((-1, 3))
            return np.tile(fallback_logit, (len(query), 1))

    occupied_x = np.flatnonzero(occupied.any(axis=(0, 1)))
    occupied_y = np.flatnonzero(occupied.any(axis=(0, 2)))
    color_x = np.linspace(xs[occupied_x[0]] - 0.5 * dx - 2.0 * epsilon,
                          xs[occupied_x[-1]] + 0.5 * dx + 2.0 * epsilon, 3)
    color_y = np.linspace(ys[occupied_y[0]] - 0.5 * dy - 2.0 * epsilon,
                          ys[occupied_y[-1]] + 0.5 * dy + 2.0 * epsilon, 3)
    fractions = np.array([0.0, 0.28, 0.56, 0.86, 1.0])
    color_z = (z_lower - epsilon) + fractions * (z_upper - z_lower + 2.0 * epsilon)
    node_logits = np.empty((5, 3, 3, 3), dtype=np.float64)
    direction_products = directions @ directions.T
    for k, z_value in enumerate(color_z):
        h = np.array([np.interp(z_value, z_knots, support[:, j]) for j in range(facet_count)])
        center = np.array([np.interp(z_value, source_z, source_center[:, a]) for a in range(2)])
        gaps = np.maximum(h - directions @ center, 1.0e-9)
        distances = np.where(direction_products > 1.0e-9,
                             gaps[:, None] / np.maximum(direction_products, 1.0e-9), np.inf)
        ring_radii = distances.min(axis=0)
        ring = np.column_stack((center[None, :] + ring_radii[:, None] * directions,
                                np.full(facet_count, z_value)))
        base = sample_logits(ring).mean(axis=0)
        for j, y_value in enumerate(color_y):
            for i, x_value in enumerate(color_x):
                offset = np.array([x_value, y_value]) - center
                denominators = directions @ offset
                positive = denominators > 1.0e-10
                if not np.any(positive):
                    value = base
                else:
                    ray_parameter = np.min(gaps[positive] / denominators[positive])
                    surface_xy = center + ray_parameter * offset
                    surface_logit = sample_logits([[surface_xy[0], surface_xy[1], z_value]])[0]
                    # Explicit radial interpolation/extrapolation from observed boundary values.
                    radial_fraction = min(2.5, 1.0 / max(float(ray_parameter), 1.0e-9))
                    value = base + radial_fraction * (surface_logit - base)
                node_logits[k, j, i] = np.clip(value, -4.5, 5.5)

    a0 = result['pts_linears.0.weight']
    b0 = result['pts_linears.0.bias']
    a1 = result['pts_linears.1.weight']
    b1 = result['pts_linears.1.bias']
    a2 = result['pts_linears.2.weight']
    b2 = result['pts_linears.2.bias']
    a3 = result['pts_linears.3.weight']

    # Only the first three positional channels are needed. They contain XYZ/10.
    for axis in range(3):
        a0[2 * axis, axis] = 10.0
        a0[2 * axis + 1, axis] = -10.0
    hinge_start = 6
    for k in range(1, knot_count - 1):
        row = hinge_start + k - 1
        a0[row, 2] = 10.0
        b0[row] = -z_knots[k]
    next_row = hinge_start + knot_count - 2
    color_dx = float(color_x[1] - color_x[0])
    color_dy = float(color_y[1] - color_y[0])
    difference_indices = {}
    for difference in range(-2, 3):
        positive_row, negative_row = next_row, next_row + 1
        next_row += 2
        coefficients = np.array([10.0 / color_dx, -10.0 / color_dy, 0.0])
        bias = -color_x[0] / color_dx + color_y[0] / color_dy - difference
        a0[positive_row, :3] = coefficients
        b0[positive_row] = bias
        a0[negative_row, :3] = -coefficients
        b0[negative_row] = -bias
        difference_indices[difference] = (positive_row, negative_row)
    z_color_indices = []
    for k in range(5):
        positive_row, negative_row = next_row, next_row + 1
        next_row += 2
        gap_above = color_z[k + 1] - color_z[k] if k < 4 else color_z[4] - color_z[3]
        gap_below = color_z[k] - color_z[k - 1] if k > 0 else color_z[1] - color_z[0]
        a0[positive_row, 2] = 10.0 / gap_above
        b0[positive_row] = -color_z[k] / gap_above
        a0[negative_row, 2] = -10.0 / gap_below
        b0[negative_row] = color_z[k] / gap_below
        z_color_indices.append((positive_row, negative_row))
    if next_row > 128:
        raise ValueError('First-layer capacity exceeded.')

    def add_world_linear(row, coefficients):
        for axis in range(3):
            a1[row, 2 * axis] += coefficients[axis]
            a1[row, 2 * axis + 1] -= coefficients[axis]

    slopes = np.diff(support, axis=0) / np.diff(z_knots)[:, None]
    for facet in range(facet_count):
        add_world_linear(facet, (directions[facet, 0], directions[facet, 1], -slopes[0, facet]))
        b1[facet] = -support[0, facet] + slopes[0, facet] * z_knots[0]
        a1[facet, hinge_start:hinge_start + knot_count - 2] = -np.diff(slopes[:, facet])
    add_world_linear(facet_count, (0.0, 0.0, -1.0))
    b1[facet_count] = z_lower
    add_world_linear(facet_count + 1, (0.0, 0.0, 1.0))
    b1[facet_count + 1] = -z_upper
    geometry_units = facet_count + 2
    a2[0, :geometry_units] = -1.0 / epsilon
    b2[0] = 1.0

    absolute_start = geometry_units
    for k, (positive_row, negative_row) in enumerate(z_color_indices):
        a1[absolute_start + k, positive_row] = 1.0
        a1[absolute_start + k, negative_row] = 1.0
    pair_start = absolute_start + 5
    node = 0
    for k in range(5):
        for j in range(3):
            for i in range(3):
                p_row, q_row = pair_start + 2 * node, pair_start + 2 * node + 1
                positive_difference, negative_difference = difference_indices[i - j]
                positive_z, negative_z = z_color_indices[k]
                add_world_linear(p_row, (0.0, 1.0 / color_dy, 0.0))
                b1[p_row] = -color_y[0] / color_dy - j
                a1[p_row, positive_difference] = 1.0
                a1[p_row, positive_z] = -1.0
                add_world_linear(q_row, (0.0, -1.0 / color_dy, 0.0))
                b1[q_row] = color_y[0] / color_dy + j
                a1[q_row, negative_difference] = 1.0
                a1[q_row, negative_z] = -1.0
                # Nodal simplex hat: ReLU(1 - (max(u,v,w,0)-min(u,v,w,0))).
                a2[1 + node, p_row] = -1.0
                a2[1 + node, q_row] = -1.0
                a2[1 + node, absolute_start + k] = -1.0
                b2[1 + node] = 1.0
                node += 1
    if pair_start + 2 * node > 128:
        raise ValueError('Second-layer capacity exceeded.')
    diagonal = np.arange(node + 1)
    a3[diagonal, diagonal] = 1.0
    result['alpha_linear.weight'][0, 0] = density

    flattened_logits = node_logits.reshape((-1, 3))
    for channel in range(3):
        result['feature_linear.weight'][channel, 1:node + 1] = flattened_logits[:, channel]
        # Signed pass-through preserves arbitrary logits across the required view ReLU.
        result['views_linears.0.weight'][channel, channel] = 1.0
        result['views_linears.0.weight'][channel + 3, channel] = -1.0
        result['rgb_linear.weight'][channel, channel] = 1.0
        result['rgb_linear.weight'][channel, channel + 3] = -1.0
    if sum(value.size for value in result.values()) != 84548:
        raise ValueError('Incorrect parameter count.')
    if not all(np.isfinite(value).all() for value in result.values()):
        raise ValueError('Nonfinite constructed weights.')
    return result
