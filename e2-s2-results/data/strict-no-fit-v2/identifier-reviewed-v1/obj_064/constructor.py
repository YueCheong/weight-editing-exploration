import numpy as np
import scipy.ndimage as ndi


def _empty_weights():
    out = {}
    for i, nin in enumerate((63, 128, 128, 128)):
        out['pts_linears.%d.weight' % i] = np.zeros((128, nin), np.float32)
        out['pts_linears.%d.bias' % i] = np.zeros(128, np.float32)
    for name, shape in (
        ('alpha_linear', (1, 128)),
        ('feature_linear', (128, 128)),
        ('views_linears.0', (64, 155)),
        ('rgb_linear', (3, 64)),
    ):
        out[name + '.weight'] = np.zeros(shape, np.float32)
        out[name + '.bias'] = np.zeros(shape[0], np.float32)
    return out


def _project(points, camera, intrinsic):
    # Row-vector equivalent of R.T @ (point - translation).
    pc = (points - camera[:3, 3]) @ camera[:3, :3]
    depth = -pc[:, 2]
    divisor = np.maximum(depth, 1.0e-12)
    u = intrinsic[0, 0] * pc[:, 0] / divisor + intrinsic[0, 2]
    v = intrinsic[1, 2] - intrinsic[1, 1] * pc[:, 1] / divisor
    return u, v, depth


def _carve(points, view_ids, cameras, intrinsics, distances):
    for view in view_ids:
        if len(points) == 0:
            break
        u, v, depth = _project(points, cameras[view], intrinsics[view])
        distance = ndi.map_coordinates(
            distances[view], [v, u], order=1,
            mode='constant', cval=-1.0e6, prefilter=False
        )
        keep = (depth >= 2.0) & (depth <= 6.0) & (distance >= -0.4)
        points = points[keep]
    return points


def _surface_nodes(center, normals, bounds):
    lower = -bounds[3:6]
    upper = bounds[:3]
    extent = upper - lower
    targets = []
    # Six fixed rectangular face grids, followed by six axial anchors.
    for axis in range(3):
        tangent = [j for j in range(3) if j != axis]
        if extent[tangent[1]] > extent[tangent[0]]:
            tangent = tangent[::-1]
        a, b = tangent
        for side in (0, 1):
            for j in range(5):
                for k in range(4):
                    target = center.copy()
                    target[axis] = lower[axis] if side == 0 else upper[axis]
                    target[a] = lower[a] + (j + 0.5) * extent[a] / 5.0
                    target[b] = lower[b] + (k + 0.5) * extent[b] / 4.0
                    targets.append(target)
    for axis in range(3):
        for side in (0, 1):
            target = center.copy()
            target[axis] = lower[axis] if side == 0 else upper[axis]
            targets.append(target)
    slack = np.maximum(bounds - normals @ center, 1.0e-12)
    positions = []
    outward = []
    for target in targets:
        direction = target - center
        denominator = normals @ direction
        eligible = denominator > 1.0e-12
        crossing = np.full(len(normals), np.inf, np.float64)
        crossing[eligible] = slack[eligible] / denominator[eligible]
        face = int(np.argmin(crossing))
        positions.append(center + crossing[face] * direction)
        outward.append(normals[face])
    return np.asarray(positions), np.asarray(outward)


def build(images, cameras, intrinsics):
    images = np.asarray(images)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    if images.ndim != 4 or images.shape[-1] != 3:
        raise ValueError('Expected images with shape (V,H,W,3).')
    count, height, width, _ = images.shape
    if cameras.shape != (count, 4, 4) or intrinsics.shape != (count, 3, 3):
        raise ValueError('Camera array shapes do not match images.')
    out = _empty_weights()
    masks = [None] * count
    distances = [None] * count
    usable = []
    lower_bounds = []
    upper_bounds = []

    for view in range(count):
        difference = 255 - images[view].astype(np.int16)
        mask = np.max(difference, axis=2) > 18
        if not np.any(mask):
            continue
        mask = ndi.binary_fill_holes(mask)
        masks[view] = mask
        distances[view] = (
            ndi.distance_transform_edt(mask)
            - ndi.distance_transform_edt(~mask)
        ).astype(np.float32)
        usable.append(view)
        yy, xx = np.nonzero(mask)
        us = np.array([xx.min() - 1.0, xx.max() + 1.0])
        vs = np.array([yy.min() - 1.0, yy.max() + 1.0])
        uu, vv = np.meshgrid(us, vs, indexing='xy')
        intrinsic = intrinsics[view]
        local_rays = np.column_stack((
            (uu.ravel() - intrinsic[0, 2]) / intrinsic[0, 0],
            -(vv.ravel() - intrinsic[1, 2]) / intrinsic[1, 1],
            -np.ones(4),
        ))
        world_rays = local_rays @ cameras[view, :3, :3].T
        corners = cameras[view, :3, 3] + np.concatenate((
            2.0 * world_rays, 6.0 * world_rays
        ), axis=0)
        lower_bounds.append(corners.min(axis=0))
        upper_bounds.append(corners.max(axis=0))

    if not usable:
        return out
    lower = np.max(np.asarray(lower_bounds), axis=0)
    upper = np.min(np.asarray(upper_bounds), axis=0)
    extent = upper - lower
    if np.any(extent <= 0.0):
        raise ValueError('Foreground frustum bounds have an empty intersection.')
    pitch = float(np.max(extent) / 192.0)
    dimensions = np.maximum(8, np.ceil(extent / pitch).astype(np.int64))
    steps = extent / dimensions
    axes = [lower[a] + (np.arange(dimensions[a]) + 0.5) * steps[a]
            for a in range(3)]
    total = int(np.prod(dimensions))
    yz = int(dimensions[1] * dimensions[2])
    nz = int(dimensions[2])
    first_count = min(6, len(usable))
    chunks = []
    # Chunking only limits memory; every voxel receives the same tests.
    for start in range(0, total, 65536):
        indices = np.arange(start, min(start + 65536, total), dtype=np.int64)
        points = np.empty((len(indices), 3), np.float64)
        points[:, 0] = axes[0][indices // yz]
        points[:, 1] = axes[1][(indices // nz) % dimensions[1]]
        points[:, 2] = axes[2][indices % nz]
        points = _carve(points, usable[:first_count], cameras, intrinsics, distances)
        if len(points):
            chunks.append(points)
    if chunks:
        occupied = np.concatenate(chunks, axis=0)
        del chunks
        occupied = _carve(occupied, usable[first_count:], cameras, intrinsics, distances)
    else:
        occupied = np.empty((0, 3), np.float64)
    if len(occupied) == 0:
        # Deterministic degenerate-grid fallback, without a second carving pass.
        occupied = np.array([
            [x, y, z]
            for x in (lower[0], upper[0])
            for y in (lower[1], upper[1])
            for z in (lower[2], upper[2])
        ], dtype=np.float64)
    center = occupied.mean(axis=0)

    # Predetermined normals; support values are geometric maxima, not fitted planes.
    index = np.arange(116, dtype=np.float64)
    zz = 1.0 - 2.0 * (index + 0.5) / 116.0
    azimuth = index * np.pi * (3.0 - np.sqrt(5.0))
    rr = np.sqrt(np.maximum(0.0, 1.0 - zz * zz))
    sphere = np.column_stack((rr * np.cos(azimuth), rr * np.sin(azimuth), zz))
    normals = np.concatenate((np.eye(3), -np.eye(3), sphere), axis=0)
    plane_count = len(normals)
    bounds = np.empty(plane_count, np.float64)
    for start in range(0, plane_count, 12):
        stop = min(start + 12, plane_count)
        block = normals[start:stop]
        bounds[start:stop] = np.max(occupied @ block.T, axis=0)
        bounds[start:stop] += 0.35 * (np.abs(block) @ steps)
    del occupied
    nodes, node_normals = _surface_nodes(center, normals, bounds)
    node_count = len(nodes)
    assert plane_count == 122 and node_count == 126

    inward = center - nodes
    inward /= np.maximum(np.sqrt(np.sum(inward * inward, axis=1))[:, None], 1.0e-12)
    queries = nodes + (0.35 * pitch) * inward
    camera_vectors = cameras[usable, :3, 3] - center
    camera_vectors /= np.maximum(
        np.sqrt(np.sum(camera_vectors * camera_vectors, axis=1))[:, None], 1.0e-12
    )
    angular_dot = np.clip(camera_vectors @ camera_vectors.T, -1.0, 1.0)
    view_weights = 1.0 / np.sum(np.exp(32.0 * (angular_dot - 1.0)), axis=1)
    color_sum = np.zeros((node_count, 3), np.float64)
    color_weight = np.zeros(node_count, np.float64)
    prior_sum = np.zeros(3, np.float64)
    prior_weight = 0.0

    for order, view in enumerate(usable):
        mask = masks[view]
        core = ndi.binary_erosion(mask, iterations=2)
        if not np.any(core):
            core = mask
        source = images[view].astype(np.float64) / 255.0
        angular_weight = float(view_weights[order])
        prior_sum += angular_weight * source[core].mean(axis=0)
        prior_weight += angular_weight
        core_float = core.astype(np.float64)
        coverage_image = ndi.gaussian_filter(core_float, 3.0, mode='constant', cval=0.0)
        u, v, depth = _project(queries, cameras[view], intrinsics[view])
        coverage = ndi.map_coordinates(
            coverage_image, [v, u], order=1, mode='constant',
            cval=0.0, prefilter=False
        )
        silhouette_distance = ndi.map_coordinates(
            distances[view], [v, u], order=1, mode='constant',
            cval=-1.0e6, prefilter=False
        )
        to_camera = cameras[view, :3, 3] - nodes
        length = np.maximum(np.sqrt(np.sum(to_camera * to_camera, axis=1)), 1.0e-12)
        facing = np.sum(node_normals * to_camera, axis=1) / length
        valid = (
            (depth >= 2.0) & (depth <= 6.0)
            & (u >= 0.0) & (u <= width - 1.0)
            & (v >= 0.0) & (v <= height - 1.0)
            & (coverage > 0.02) & (silhouette_distance >= -2.0)
        )
        weights = angular_weight * np.maximum(facing, 0.0) ** 4
        weights *= np.minimum(1.0, 2.0 * coverage) * valid
        color_weight += weights
        for channel in range(3):
            numerator_image = ndi.gaussian_filter(
                source[:, :, channel] * core_float, 3.0,
                mode='constant', cval=0.0
            )
            numerator = ndi.map_coordinates(
                numerator_image, [v, u], order=1, mode='constant',
                cval=0.0, prefilter=False
            )
            sampled = numerator / np.maximum(coverage, 1.0e-12)
            color_sum[:, channel] += weights * np.clip(sampled, 0.0, 1.0)
    prior = np.clip(prior_sum / max(prior_weight, 1.0e-12), 0.003, 0.997)
    colors = np.tile(prior, (node_count, 1))
    observed = color_weight > 1.0e-12
    colors[observed] = color_sum[observed] / color_weight[observed, None]
    colors = np.clip(colors, 0.003, 0.997)

    # Kernel widths use only distances between the prescribed surface samples.
    anisotropy = 1.0 + 2.0 * node_normals * node_normals
    delta = nodes[:, None, :] - nodes[None, :, :]
    metric_squared = np.sum(delta * delta * anisotropy[:, None, :], axis=2)
    np.fill_diagonal(metric_squared, np.inf)
    neighbor_distance = np.sqrt(np.partition(metric_squared, 5, axis=1)[:, 5])
    radius = np.maximum(1.12 * neighbor_distance, 3.0 * pitch)
    radii = radius[:, None] / np.sqrt(anisotropy)
    world_extent = float(np.max(bounds[:3] + bounds[3:6]))
    level = int(np.clip(np.floor(np.log2(20.0 / max(world_extent, 1.0e-9))), 0, 9))
    frequency = float(2 ** level)
    world_frequency = frequency / 10.0
    sin_start = 3 + 6 * level
    cos_start = sin_start + 3

    w0 = out['pts_linears.0.weight']
    b0 = out['pts_linears.0.bias']
    w0[:plane_count, :3] = 10.0 * normals
    b0[:plane_count] = -bounds
    # Shift sin/cos by one so their transport through ReLU is exact.
    for axis in range(3):
        w0[plane_count + axis, sin_start + axis] = 1.0
        b0[plane_count + axis] = 1.0
        w0[plane_count + 3 + axis, cos_start + axis] = 1.0
        b0[plane_count + 3 + axis] = 1.0

    w1 = out['pts_linears.1.weight']
    b1 = out['pts_linears.1.bias']
    for i in range(node_count):
        coefficient = 2.0 / ((world_frequency * radii[i]) ** 2)
        phase = world_frequency * nodes[i]
        sine_coefficient = coefficient * np.sin(phase)
        cosine_coefficient = coefficient * np.cos(phase)
        w1[i, plane_count:plane_count + 3] = sine_coefficient
        w1[i, plane_count + 3:plane_count + 6] = cosine_coefficient
        b1[i] = (1.0 - coefficient.sum()
                 - sine_coefficient.sum() - cosine_coefficient.sum())
    shell = max(0.6 * pitch, 1.0e-6)
    w1[126, :plane_count] = -1.0 / shell
    b1[126] = 1.0

    # A_c and B_c are positive weighted sums of c and 1-c.
    # The desired RGB is A_c/(A_c+B_c), or sigmoid(log(A_c)-log(B_c)).
    w2 = out['pts_linears.2.weight']
    b2 = out['pts_linears.2.bias']
    mixing_prior = 0.03
    coefficients = []
    baselines = []
    for channel in range(3):
        coefficients.extend((colors[:, channel], 1.0 - colors[:, channel]))
        baselines.extend((mixing_prior * prior[channel], mixing_prior * (1.0 - prior[channel])))
    for j in range(6):
        w2[j, :node_count] = coefficients[j]
        b2[j] = baselines[j]
    w2[6, 126] = 1.0

    # Fixed interpolation of the known logarithm function: no data-dependent solve.
    w3 = out['pts_linears.3.weight']
    b3 = out['pts_linears.3.bias']
    feature_w = out['feature_linear.weight']
    feature_b = out['feature_linear.bias']
    for j in range(6):
        lower_log = 0.99 * baselines[j]
        upper_log = 1.01 * (baselines[j] + coefficients[j].sum()) + 1.0e-6
        knots = np.exp(np.linspace(np.log(lower_log), np.log(upper_log), 22))
        slopes = np.diff(np.log(knots)) / np.diff(knots)
        first = 21 * j
        slots = slice(first, first + 21)
        w3[slots, j] = 1.0
        b3[first + 1:first + 21] = -knots[1:-1]
        log_coefficients = np.concatenate(([slopes[0]], np.diff(slopes)))
        log_constant = np.log(knots[0]) - slopes[0] * knots[0]
        channel = j // 2
        sign = 1.0 if j % 2 == 0 else -1.0
        feature_w[channel, slots] = sign * log_coefficients
        feature_b[channel] += sign * log_constant
    w3[126, 6] = 1.0
    out['alpha_linear.weight'][0, 126] = 2.0 / max(pitch, 1.0e-6)

    # Transport signed RGB logits through the prescribed direction-layer ReLU.
    # Direction-encoding weights remain zero: this construction is view independent.
    view_w = out['views_linears.0.weight']
    rgb_w = out['rgb_linear.weight']
    for channel in range(3):
        view_w[channel, channel] = 1.0
        view_w[channel + 3, channel] = -1.0
        rgb_w[channel, channel] = 1.0
        rgb_w[channel, channel + 3] = -1.0
    assert sum(value.size for value in out.values()) == 84548
    if not all(np.all(np.isfinite(value)) for value in out.values()):
        raise ValueError('Construction produced a nonfinite parameter.')
    return out
