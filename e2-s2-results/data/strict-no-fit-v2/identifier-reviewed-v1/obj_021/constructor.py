import numpy as np
from scipy.spatial import ConvexHull
from scipy.ndimage import binary_fill_holes, binary_erosion, label, gaussian_filter, distance_transform_edt, map_coordinates


def _logit(c):
    c = np.clip(c, 0.02, 0.98)
    return np.log(c) - np.log1p(-c)


def _surface_normal(p, normals, offsets, width):
    slack = offsets - normals @ p
    w = np.maximum(0.0, 1.0 - np.maximum(slack, 0.0) / width)
    n = np.sum(w[:, None] * normals, axis=0)
    length = np.sqrt(np.sum(n * n))
    if length < 1e-10:
        return normals[int(np.argmin(slack))].copy()
    return n / length


def _sample_colors(images, cameras, intrinsics, masks, points, normals, fallback):
    total = np.zeros((len(points), 3), dtype=np.float64)
    mass = np.zeros(len(points), dtype=np.float64)
    height, width = images.shape[1:3]
    for v in range(len(images)):
        R = cameras[v, :3, :3]
        t = cameras[v, :3, 3]
        pc = (points - t) @ R
        depth = -pc[:, 2]
        safe_depth = np.maximum(depth, 1e-9)
        K = intrinsics[v]
        u = K[0, 0] * pc[:, 0] / safe_depth + K[0, 2]
        y = -K[1, 1] * pc[:, 1] / safe_depth + K[1, 2]
        valid = (depth > 0.0) & (u >= 0.0) & (u <= width - 1) & (y >= 0.0) & (y <= height - 1)
        toward_camera = t - points
        toward_camera /= np.maximum(np.sqrt(np.sum(toward_camera ** 2, axis=1)), 1e-12)[:, None]
        facing = np.maximum(0.0, np.sum(normals * toward_camera, axis=1))
        if not np.any(valid & (facing > 0.0)):
            continue
        coordinates = np.vstack((y, u))
        distance = distance_transform_edt(masks[v])
        clearance = map_coordinates(distance, coordinates, order=1, mode='constant', cval=0.0, prefilter=False)
        weights = facing ** 4 * np.clip((clearance - 1.0) / 4.0, 0.0, 1.0) * valid
        if not np.any(weights > 0.0):
            continue
        mask = masks[v].astype(np.float32)
        denominator = gaussian_filter(mask, 1.6, mode='constant')
        numerator = gaussian_filter(images[v].astype(np.float32) / 255.0 * mask[:, :, None], (1.6, 1.6, 0.0), mode='constant')
        smooth = numerator / np.maximum(denominator[:, :, None], 1e-8)
        sampled = np.column_stack([
            map_coordinates(smooth[:, :, c], coordinates, order=1, mode='nearest', prefilter=False)
            for c in range(3)
        ])
        total += sampled * weights[:, None]
        mass += weights
    result = np.tile(fallback, (len(points), 1))
    observed = mass > 1e-12
    result[observed] = total[observed] / mass[observed, None]
    return np.clip(result, 0.02, 0.98)


def build(images, cameras, intrinsics):
    images = np.asarray(images)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    if images.ndim != 4 or images.shape[1:] != (400, 400, 3) or len(images) == 0:
        raise ValueError('Expected nonempty images with shape (V,400,400,3).')
    if cameras.shape != (len(images), 4, 4) or intrinsics.shape != (len(images), 3, 3):
        raise ValueError('Camera and intrinsic shapes do not match images.')

    # Silhouette extraction and geometric normal bins. No appearance fitting.
    masks = []
    lower = np.full(3, -np.inf)
    upper = np.full(3, np.inf)
    normal_sum = np.zeros((80, 3), dtype=np.float64)
    normal_mass = np.zeros(80, dtype=np.float64)
    elevation_edges = np.array([-1.000001, -0.62, -0.18, 0.32, 0.88, 1.000001])
    for v in range(len(images)):
        foreground = np.min(images[v], axis=2) < 248
        components, count = label(foreground)
        if count == 0:
            raise ValueError('A supplied image contains no detectable foreground.')
        sizes = np.bincount(components.ravel())
        sizes[0] = 0
        mask = binary_fill_holes(components == int(np.argmax(sizes)))
        masks.append(mask)
        yy, xx = np.nonzero(mask)
        R = cameras[v, :3, :3]
        t = cameras[v, :3, 3]
        K = intrinsics[v]
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        rectangle = np.array([
            [xx.min() - 1.0, yy.min() - 1.0],
            [xx.max() + 1.0, yy.min() - 1.0],
            [xx.max() + 1.0, yy.max() + 1.0],
            [xx.min() - 1.0, yy.max() + 1.0]
        ])
        local_rays = np.column_stack(((rectangle[:, 0] - cx) / fx, -(rectangle[:, 1] - cy) / fy, -np.ones(4)))
        world_rays = local_rays @ R.T
        endpoints = t + np.concatenate((2.0 * world_rays, 6.0 * world_rays), axis=0)
        lower = np.maximum(lower, endpoints.min(axis=0))
        upper = np.minimum(upper, endpoints.max(axis=0))

        boundary = mask & ~binary_erosion(mask)
        by, bx = np.nonzero(boundary)
        boundary_points = np.column_stack((bx, by)).astype(np.float64)
        hull = ConvexHull(boundary_points)
        polygon = boundary_points[hull.vertices]
        edges = np.roll(polygon, -1, axis=0) - polygon
        lengths = np.sqrt(np.sum(edges * edges, axis=1))
        # CCW polygon outward edge equations, converted to world ray planes.
        a = edges[:, 1]
        b = -edges[:, 0]
        c = -a * polygon[:, 0] - b * polygon[:, 1] - 0.5 * lengths
        camera_normals = np.column_stack((a * fx, -b * fy, -(a * cx + b * cy + c)))
        world_normals = camera_normals @ R.T
        world_normals /= np.maximum(np.sqrt(np.sum(world_normals ** 2, axis=1)), 1e-12)[:, None]
        azimuth_bin = np.floor((np.arctan2(world_normals[:, 1], world_normals[:, 0]) + np.pi) * 16.0 / (2.0 * np.pi)).astype(np.int64) % 16
        elevation_bin = np.clip(np.searchsorted(elevation_edges, world_normals[:, 2], side='right') - 1, 0, 4)
        bin_index = elevation_bin * 16 + azimuth_bin
        np.add.at(normal_sum, bin_index, world_normals * lengths[:, None])
        np.add.at(normal_mass, bin_index, lengths)

    masks = np.asarray(masks, dtype=bool)
    if np.any(upper <= lower):
        raise ValueError('The supplied silhouette frusta have inconsistent bounds.')
    normals = np.empty((80, 3), dtype=np.float64)
    for j in range(5):
        for k in range(16):
            index = 16 * j + k
            if normal_mass[index] > 0.0:
                n = normal_sum[index] / normal_mass[index]
            else:
                nz = 0.5 * (elevation_edges[j] + elevation_edges[j + 1])
                nz = np.clip(nz, -0.999, 0.999)
                angle = -np.pi + (k + 0.5) * 2.0 * np.pi / 16.0
                radial = np.sqrt(1.0 - nz * nz)
                n = np.array([radial * np.cos(angle), radial * np.sin(angle), nz])
            normals[index] = n / np.maximum(np.sqrt(np.sum(n * n)), 1e-12)
    # Explicit axis bounds ensure the compiled field has bounded support.
    normals[0] = [0.0, 0.0, -1.0]
    normals[1] = [1.0, 0.0, 0.0]
    normals[2] = [-1.0, 0.0, 0.0]
    normals[77] = [0.0, 1.0, 0.0]
    normals[78] = [0.0, -1.0, 0.0]
    normals[79] = [0.0, 0.0, 1.0]

    # A single fixed-resolution visual-hull carving pass in world coordinates.
    nominal_step = np.max(upper - lower) / 176.0
    grid_counts = np.maximum(3, np.ceil((upper - lower) / nominal_step).astype(np.int64) + 1)
    axes = [np.linspace(lower[a], upper[a], int(grid_counts[a])) for a in range(3)]
    spacing = np.array([axis[1] - axis[0] for axis in axes])
    nx, ny, nz = [len(axis) for axis in axes]
    points = np.empty((nx * ny * nz, 3), dtype=np.float64)
    points[:, 0] = np.repeat(axes[0], ny * nz)
    points[:, 1] = np.tile(np.repeat(axes[1], nz), nx)
    points[:, 2] = np.tile(axes[2], nx * ny)
    chunk = 131072
    for v in range(len(images)):
        R = cameras[v, :3, :3]
        t = cameras[v, :3, 3]
        K = intrinsics[v]
        keep = np.empty(len(points), dtype=bool)
        for start in range(0, len(points), chunk):
            stop = min(start + chunk, len(points))
            pc = (points[start:stop] - t) @ R
            depth = -pc[:, 2]
            denominator = np.maximum(depth, 1e-9)
            u = np.rint(K[0, 0] * pc[:, 0] / denominator + K[0, 2]).astype(np.int64)
            y = np.rint(-K[1, 1] * pc[:, 1] / denominator + K[1, 2]).astype(np.int64)
            valid = (depth >= 2.0) & (depth <= 6.0) & (u >= 0) & (u < 400) & (y >= 0) & (y < 400)
            indices = np.flatnonzero(valid)
            valid[indices] = masks[v, y[indices], u[indices]]
            keep[start:stop] = valid
        points = points[keep]
        if len(points) == 0:
            raise ValueError('No visual-hull voxels remain.')

    offsets = np.full(80, -np.inf)
    for start in range(0, len(points), 32768):
        support = points[start:start + 32768] @ normals.T
        offsets = np.maximum(offsets, support.max(axis=0))
    offsets += 0.5 * (np.abs(normals) @ spacing)
    xmin, xmax = -offsets[2], offsets[1]
    ymin, ymax = -offsets[78], offsets[77]
    zmin, zmax = -offsets[0], offsets[79]
    extent = max(xmax - xmin, ymax - ymin, zmax - zmin)
    normal_width = max(0.012 * extent, np.max(spacing))

    slice_index = np.clip(np.rint((points[:, 2] - axes[2][0]) / spacing[2]).astype(np.int64), 0, nz - 1)
    slice_counts = np.bincount(slice_index, minlength=nz)
    widest_z = axes[2][int(np.argmax(slice_counts))]
    widest = points[np.abs(points[:, 2] - widest_z) < 0.51 * spacing[2]]
    center_xy = 0.5 * (widest[:, :2].min(axis=0) + widest[:, :2].max(axis=0))
    del points, widest, slice_index

    # Shoulder heights are radial support extrema, not fitted parameters.
    angles = np.arange(16, dtype=np.float64) * (2.0 * np.pi / 16.0)
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    z_samples = np.linspace(zmin + 0.025 * (zmax - zmin), zmax - 0.025 * (zmax - zmin), 161)
    center_offsets = offsets - normals[:, :2] @ center_xy
    shoulder = np.empty(16)
    for k, direction in enumerate(directions):
        denominator = normals[:, :2] @ direction
        positive = denominator > 1e-8
        radii = np.min((center_offsets[positive][None, :] - z_samples[:, None] * normals[positive, 2][None, :]) / denominator[positive][None, :], axis=1)
        shoulder[k] = z_samples[int(np.argmax(radii))]
    shoulder_mean = float(np.median(shoulder))
    body_height = max(shoulder_mean - zmin, 0.15 * extent)
    reference_z = zmin + 0.58 * body_height
    z_knots = np.linspace(zmin + 0.035 * body_height, zmin + 0.96 * body_height, 8)

    def radial_point(direction, z):
        denominator = normals[:, :2] @ direction
        positive = denominator > 1e-8
        radius = np.min((center_offsets[positive] - normals[positive, 2] * z) / denominator[positive])
        radius = max(float(radius), 0.0)
        p = np.array([center_xy[0] + radius * direction[0], center_xy[1] + radius * direction[1], z])
        return p, _surface_normal(p, normals, offsets, normal_width), radius

    # A fixed 5x5 triangular interpolation lattice for each material region.
    padding = 1e-5 * extent
    map_lower = np.array([xmin - padding, ymin - padding])
    map_upper = np.array([xmax + padding, ymax + padding])
    map_step = (map_upper - map_lower) / 4.0
    top_points, top_normals = [], []
    side_points, side_normals = [], []
    shoulder_nodes, central_nodes = [], []
    positive_z = normals[:, 2] > 1e-8
    periodic_angles = np.r_[angles, 2.0 * np.pi]
    periodic_shoulder = np.r_[shoulder, shoulder[0]]
    for ix in range(5):
        for iy in range(5):
            xy = map_lower + map_step * np.array([ix, iy])
            delta = xy - center_xy
            radius = float(np.sqrt(np.sum(delta * delta)))
            direction = delta / radius if radius > 1e-10 else np.array([1.0, 0.0])
            angle = float(np.arctan2(direction[1], direction[0]) % (2.0 * np.pi))
            shoulder_z = float(np.interp(angle, periodic_angles, periodic_shoulder))
            shoulder_nodes.append(shoulder_z)
            central_nodes.append(radius < 0.18 * np.min(map_step))
            _, _, rim_radius = radial_point(direction, shoulder_z)
            top_xy = center_xy + direction * min(radius, 0.965 * rim_radius)
            top_z = np.min((offsets[positive_z] - normals[positive_z, :2] @ top_xy) / normals[positive_z, 2])
            p = np.array([top_xy[0], top_xy[1], top_z])
            top_points.append(p)
            top_normals.append(_surface_normal(p, normals, offsets, normal_width))
            p, n, _ = radial_point(direction, reference_z)
            side_points.append(p)
            side_normals.append(n)

    curve_points, curve_normals = [], []
    for z in z_knots:
        for direction in directions:
            p, n, _ = radial_point(direction, float(z))
            curve_points.append(p)
            curve_normals.append(n)
    reference_points, reference_normals = [], []
    for direction in directions:
        p, n, _ = radial_point(direction, reference_z)
        reference_points.append(p)
        reference_normals.append(n)
    sample_points = np.asarray(top_points + side_points + curve_points + reference_points)
    sample_normals = np.asarray(top_normals + side_normals + curve_normals + reference_normals)
    coarse_pixels = images[:, ::5, ::5, :].reshape(-1, 3)
    coarse_mask = masks[:, ::5, ::5].ravel()
    fallback = np.median(coarse_pixels[coarse_mask], axis=0) / 255.0
    colors = _sample_colors(images, cameras, intrinsics, masks, sample_points, sample_normals, fallback)
    top_colors = colors[:25]
    side_colors = colors[25:50].copy()
    side_colors[np.asarray(central_nodes)] = np.mean(colors[178:194], axis=0)
    top_logits = _logit(top_colors)
    side_logits = _logit(side_colors)
    # Direct band means and clamped linear interpolation, without regression.
    height_values = np.mean(_logit(colors[50:178]).reshape(8, 16, 3), axis=1)
    reference_value = np.array([np.interp(reference_z, z_knots, height_values[:, c]) for c in range(3)])
    slopes = np.diff(height_values, axis=0) / np.diff(z_knots)[:, None]
    slope_changes = np.empty((8, 3))
    slope_changes[0] = slopes[0]
    slope_changes[1:7] = slopes[1:] - slopes[:-1]
    slope_changes[7] = -slopes[-1]
    shoulder_nodes = np.asarray(shoulder_nodes)

    # Allocate every parameter of the exact requested architecture.
    result = {}
    for layer in range(4):
        input_width = 63 if layer == 0 else 128
        result['pts_linears.%d.weight' % layer] = np.zeros((128, input_width), dtype=np.float32)
        result['pts_linears.%d.bias' % layer] = np.zeros(128, dtype=np.float32)
    for name, shape in [
        ('alpha_linear.weight', (1, 128)),
        ('alpha_linear.bias', (1,)),
        ('feature_linear.weight', (128, 128)),
        ('feature_linear.bias', (128,)),
        ('views_linears.0.weight', (64, 155)),
        ('views_linears.0.bias', (64,)),
        ('rgb_linear.weight', (3, 64)),
        ('rgb_linear.bias', (3,))
    ]:
        result[name] = np.zeros(shape, dtype=np.float32)
    W = [result['pts_linears.%d.weight' % layer] for layer in range(4)]
    B = [result['pts_linears.%d.bias' % layer] for layer in range(4)]

    # Layer 0: 80 geometric hinges, 38 shared interpolation hinges,
    # two signed z channels, and eight height-interpolation hinges.
    transition = max(0.75 * np.max(spacing), 0.003 * extent)
    W[0][:80, :3] = 10.0 * normals
    B[0][:80] = -offsets + transition
    for i in range(5):
        index = 80 + 2 * i
        W[0][index, 0] = 10.0 / map_step[0]
        B[0][index] = -map_lower[0] / map_step[0] - i
        W[0][index + 1] = -W[0][index]
        B[0][index + 1] = -B[0][index]
        index = 90 + 2 * i
        W[0][index, 1] = 10.0 / map_step[1]
        B[0][index] = -map_lower[1] / map_step[1] - i
        W[0][index + 1] = -W[0][index]
        B[0][index + 1] = -B[0][index]
    for k in range(-4, 5):
        index = 100 + 2 * (k + 4)
        W[0][index, 0] = 10.0 / map_step[0]
        W[0][index, 1] = -10.0 / map_step[1]
        B[0][index] = -map_lower[0] / map_step[0] + map_lower[1] / map_step[1] - k
        W[0][index + 1] = -W[0][index]
        B[0][index + 1] = -B[0][index]
    W[0][118, 2] = 10.0
    W[0][119, 2] = -10.0
    for k in range(8):
        W[0][120 + k, 2] = 10.0
        B[0][120 + k] = -z_knots[k]

    # Layer 1: bounded solid gate and exact nodal hats on a triangular grid.
    W[1][0, :80] = -1.0 / transition
    B[1][0] = 1.0
    for ix in range(5):
        for iy in range(5):
            row = 1 + 5 * ix + iy
            indices = [80 + 2 * ix, 81 + 2 * ix,
                       90 + 2 * iy, 91 + 2 * iy,
                       100 + 2 * (ix - iy + 4), 101 + 2 * (ix - iy + 4)]
            W[1][row, indices] = -0.5
            B[1][row] = 1.0
    W[1][26, 118] = 1.0
    W[1][27, 119] = 1.0
    for k in range(8):
        W[1][28 + k, 120 + k] = 1.0

    # Layer 2: directly interpolated logits and a spatial shoulder separator.
    logit_offset = 12.0
    separator_scale = 320.0 / extent
    W[2][0, 0] = 1.0
    for c in range(3):
        W[2][1 + c, 1:26] = top_logits[:, c]
        B[2][1 + c] = logit_offset
        W[2][4 + c, 1:26] = side_logits[:, c]
        W[2][4 + c, 28:36] = slope_changes[:, c]
        B[2][4 + c] = logit_offset + height_values[0, c] - reference_value[c]
    W[2][7, 26] = separator_scale
    W[2][7, 27] = -separator_scale
    W[2][7, 1:26] = -separator_scale * shoulder_nodes
    W[2][8] = -W[2][7]

    # Layer 3: analytic piecewise material selection with a narrow transition.
    W[3][0, 0] = 1.0
    for c in range(3):
        W[3][1 + c, 4 + c] = 1.0
        W[3][4 + c, 1 + c] = 1.0
        W[3][4 + c, 4 + c] = -1.0
        W[3][4 + c, 7] = 1.0
        W[3][4 + c, 8] = -1.0
    W[3][7, 7] = 1.0
    result['alpha_linear.weight'][0, 0] = 360.0 / extent

    # Pass signed color logits through the mandated linear feature head and
    # ReLU view head. Direction coefficients are zero: radiance is diffuse.
    feature = result['feature_linear.weight']
    feature_bias = result['feature_linear.bias']
    view = result['views_linears.0.weight']
    rgb = result['rgb_linear.weight']
    for c in range(3):
        feature[c, 1 + c] = 1.0
        feature[c, 4 + c] = 1.0
        feature[c, 7] = -1.0
        feature_bias[c] = -logit_offset
        view[c, c] = 1.0
        view[3 + c, c] = -1.0
        rgb[c, c] = 1.0
        rgb[c, 3 + c] = -1.0
    return result
