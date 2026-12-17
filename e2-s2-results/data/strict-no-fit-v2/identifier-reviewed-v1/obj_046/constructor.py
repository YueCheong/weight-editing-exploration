import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree


def _largest_component(mask):
    labels, count = ndi.label(mask)
    if count == 0:
        return mask
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return labels == int(np.argmax(sizes))


def _project(points, camera, intrinsic):
    # Row-vector form of R.T @ (X - t); no matrix inversion.
    local = (points - camera[:3, 3]) @ camera[:3, :3]
    depth = -local[:, 2]
    divisor = np.where(depth > 1.0e-10, depth, 1.0)
    u = intrinsic[0, 0] * local[:, 0] / divisor + intrinsic[0, 2]
    v = intrinsic[1, 2] - intrinsic[1, 1] * local[:, 1] / divisor
    return u, v, depth


def _prepare_silhouettes(images, cameras, intrinsics):
    masks = []
    distances = []
    lower = []
    upper = []
    for image, camera, intrinsic in zip(images, cameras, intrinsics):
        height, width = image.shape[:2]
        border = np.concatenate((image[0], image[-1], image[:, 0], image[:, -1]), axis=0)
        background = np.median(border.astype(np.float32), axis=0)
        border_deviation = np.max(np.abs(border.astype(np.float32) - background), axis=1)
        threshold = max(10.0, float(np.percentile(border_deviation, 98.0)) + 6.0)
        difference = np.max(np.abs(image.astype(np.float32) - background), axis=2)
        mask = difference > threshold
        mask = ndi.binary_closing(mask, structure=np.ones((3, 3), dtype=bool))
        mask = ndi.binary_fill_holes(_largest_component(mask))
        yy, xx = np.nonzero(mask)
        if len(xx) == 0:
            raise ValueError('A supplied image has no detectable foreground.')
        masks.append(mask)
        signed = ndi.distance_transform_edt(mask) - ndi.distance_transform_edt(~mask)
        distances.append(signed.astype(np.float32))

        u0 = max(0.0, float(xx.min()) - 2.0)
        u1 = min(float(width - 1), float(xx.max()) + 2.0)
        v0 = max(0.0, float(yy.min()) - 2.0)
        v1 = min(float(height - 1), float(yy.max()) + 2.0)
        fx, fy = intrinsic[0, 0], intrinsic[1, 1]
        cx, cy = intrinsic[0, 2], intrinsic[1, 2]
        rays = np.array([[(u - cx) / fx, -(v - cy) / fy, -1.0]
                         for v in (v0, v1) for u in (u0, u1)], dtype=np.float64)
        corners = (rays[:, None, :] * np.array([2.0, 6.0])[None, :, None]).reshape(-1, 3)
        world = corners @ camera[:3, :3].T + camera[:3, 3]
        lower.append(world.min(axis=0))
        upper.append(world.max(axis=0))
    low = np.max(np.asarray(lower), axis=0)
    high = np.min(np.asarray(upper), axis=0)
    if np.any(high <= low):
        raise ValueError('Foreground frustum bounds have an empty intersection.')
    return masks, distances, low, high


def _grid(low, high, longest_count):
    target_step = float(np.max(high - low)) / float(longest_count)
    counts = np.maximum(3, np.ceil((high - low) / target_step).astype(np.int64))
    step = (high - low) / counts
    axes = [low[a] + (np.arange(int(counts[a])) + 0.5) * step[a] for a in range(3)]
    points = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1, 3)
    return points, tuple(int(n) for n in counts), step


def _carve(points, cameras, intrinsics, distances):
    active = np.arange(len(points), dtype=np.int64)
    for camera, intrinsic, distance in zip(cameras, intrinsics, distances):
        if len(active) == 0:
            break
        u, v, depth = _project(points[active], camera, intrinsic)
        height, width = distance.shape
        valid = ((depth >= 2.0) & (depth <= 6.0) &
                 (u >= 0.0) & (u <= width - 1) &
                 (v >= 0.0) & (v <= height - 1))
        indices = np.flatnonzero(valid)
        if len(indices) == 0:
            return np.empty(0, dtype=np.int64)
        signed = ndi.map_coordinates(distance, np.vstack((v[indices], u[indices])),
                                     order=1, mode='constant', cval=-1.0e6, prefilter=False)
        # A fixed subpixel allowance accommodates rasterized silhouettes.
        active = active[indices[signed >= -0.5]]
    return active


def _surface_observations(points, occupancy, step, images, cameras, intrinsics, distances, masks):
    boundary = occupancy & ~ndi.binary_erosion(occupancy)
    boundary_indices = np.flatnonzero(boundary.ravel())
    surface = points[boundary_indices]
    smooth = ndi.gaussian_filter(occupancy.astype(np.float32), 1.0)
    gradients = np.gradient(smooth, float(step[0]), float(step[1]), float(step[2]))
    normals = -np.stack([g.ravel()[boundary_indices] for g in gradients], axis=1).astype(np.float64)
    normals /= np.maximum(np.sqrt(np.sum(normals * normals, axis=1, keepdims=True)), 1.0e-12)
    sums = np.zeros((len(surface), 3), dtype=np.float64)
    totals = np.zeros(len(surface), dtype=np.float64)
    depth_allowance = 2.2 * float(np.max(step))

    for image, camera, intrinsic, distance in zip(images, cameras, intrinsics, distances):
        height, width = image.shape[:2]
        u, v, depth = _project(surface, camera, intrinsic)
        valid = ((depth > 0.0) & (u >= 0.0) & (u <= width - 1) &
                 (v >= 0.0) & (v <= height - 1))
        indices = np.flatnonzero(valid)
        if len(indices) == 0:
            continue
        ui = np.clip(np.floor(u[indices] + 0.5).astype(np.int64), 0, width - 1)
        vi = np.clip(np.floor(v[indices] + 0.5).astype(np.int64), 0, height - 1)
        # A geometric depth buffer is used only to reject occluded samples.
        front = np.full((height, width), np.inf, dtype=np.float64)
        np.minimum.at(front, (vi, ui), depth[indices])
        front = ndi.minimum_filter(front, size=3, mode='constant', cval=np.inf)
        visible = depth[indices] <= front[vi, ui] + depth_allowance
        indices = indices[visible]
        if len(indices) == 0:
            continue
        to_camera = camera[:3, 3] - surface[indices]
        to_camera /= np.maximum(np.sqrt(np.sum(to_camera * to_camera, axis=1, keepdims=True)), 1.0e-12)
        facing = np.maximum(np.sum(normals[indices] * to_camera, axis=1), 0.0)
        coordinates = np.vstack((v[indices], u[indices]))
        edge_distance = ndi.map_coordinates(distance, coordinates, order=1,
                                            mode='constant', cval=-100.0, prefilter=False)
        weights = facing ** 4 * np.clip((edge_distance - 1.0) / 3.0, 0.0, 1.0)
        useful = weights > 1.0e-8
        indices = indices[useful]
        weights = weights[useful]
        coordinates = coordinates[:, useful]
        if len(indices) == 0:
            continue
        rgb_image = image.astype(np.float32) / 255.0
        colors = np.stack([ndi.map_coordinates(rgb_image[:, :, c], coordinates, order=1,
                                               mode='nearest', prefilter=False)
                           for c in range(3)], axis=1)
        sums[indices] += weights[:, None] * colors
        totals[indices] += weights

    reliable = totals > 0.025
    if np.any(reliable):
        return surface[reliable], sums[reliable] / totals[reliable, None]
    # Deterministic fallback for an entirely unobserved reconstructed boundary.
    color_sum = np.zeros(3, dtype=np.float64)
    count = 0
    for image, mask in zip(images, masks):
        pixels = image[mask]
        color_sum += pixels.sum(axis=0, dtype=np.float64)
        count += len(pixels)
    mean = color_sum / (255.0 * max(count, 1))
    return surface, np.broadcast_to(mean, (len(surface), 3)).copy()


def _support_directions():
    count = 17
    index = np.arange(count, dtype=np.float64)
    z = 1.0 - 2.0 * (index + 0.5) / count
    angle = (index + 0.5) * (np.pi * (3.0 - np.sqrt(5.0)))
    radius = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    spherical = np.stack((radius * np.cos(angle), radius * np.sin(angle), z), axis=1)
    return np.concatenate((np.eye(3), -np.eye(3), spherical), axis=0)


def _empty_parameters():
    result = {}
    for layer in range(4):
        inputs = 63 if layer == 0 else 128
        result['pts_linears.%d.weight' % layer] = np.zeros((128, inputs), dtype=np.float32)
        result['pts_linears.%d.bias' % layer] = np.zeros(128, dtype=np.float32)
    result['alpha_linear.weight'] = np.zeros((1, 128), dtype=np.float32)
    result['alpha_linear.bias'] = np.zeros(1, dtype=np.float32)
    result['feature_linear.weight'] = np.zeros((128, 128), dtype=np.float32)
    result['feature_linear.bias'] = np.zeros(128, dtype=np.float32)
    result['views_linears.0.weight'] = np.zeros((64, 155), dtype=np.float32)
    result['views_linears.0.bias'] = np.zeros(64, dtype=np.float32)
    result['rgb_linear.weight'] = np.zeros((3, 64), dtype=np.float32)
    result['rgb_linear.bias'] = np.zeros(3, dtype=np.float32)
    return result


def build(images, cameras, intrinsics):
    images = np.asarray(images)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    if images.ndim != 4 or images.shape[-1] != 3 or len(images) != len(cameras):
        raise ValueError('Expected matching RGB images and calibrated cameras.')

    masks, distances, initial_low, initial_high = _prepare_silhouettes(images, cameras, intrinsics)
    coarse_points, coarse_shape, coarse_step = _grid(initial_low, initial_high, 80)
    coarse_indices = _carve(coarse_points, cameras, intrinsics, distances)
    if len(coarse_indices) == 0:
        raise ValueError('No occupied cells in the coarse silhouette intersection.')
    coarse_occupied = coarse_points[coarse_indices]
    fine_low = np.maximum(initial_low, coarse_occupied.min(axis=0) - 1.75 * coarse_step)
    fine_high = np.minimum(initial_high, coarse_occupied.max(axis=0) + 1.75 * coarse_step)
    points, shape, step = _grid(fine_low, fine_high, 176)
    indices = _carve(points, cameras, intrinsics, distances)
    occupancy = np.zeros(len(points), dtype=bool)
    occupancy[indices] = True
    occupancy = _largest_component(occupancy.reshape(shape))
    occupied = points[occupancy.ravel()]
    if len(occupied) == 0:
        raise ValueError('No occupied cells in the refined silhouette intersection.')

    observed_points, observed_colors = _surface_observations(
        points, occupancy, step, images, cameras, intrinsics, distances, masks)
    cell_size = float(np.max(step))
    object_low = occupied.min(axis=0) - 0.5 * step
    object_high = occupied.max(axis=0) + 0.5 * step
    extent = object_high - object_low
    axis_ranking = np.argsort(extent, kind='stable')
    # Internal interpolation coordinates only; world geometry is unchanged.
    axes = [int(axis_ranking[1]), int(axis_ranking[2]), int(axis_ranking[0])]
    dimensions = (4, 5, 3)
    color_low = object_low - 2.0 * cell_size
    color_high = object_high + 2.0 * cell_size
    color_steps = np.array([(color_high[a] - color_low[a]) / (n - 1)
                            for a, n in zip(axes, dimensions)])
    node_indices = list(np.ndindex(*dimensions))
    nodes = np.empty((len(node_indices), 3), dtype=np.float64)
    for row, ijk in enumerate(node_indices):
        for coordinate, axis in enumerate(axes):
            nodes[row, axis] = color_low[axis] + ijk[coordinate] * color_steps[coordinate]
    tree = cKDTree(observed_points)
    neighbor_count = min(64, len(observed_points))
    neighbor_distances, neighbor_indices = tree.query(nodes, k=neighbor_count)
    if neighbor_count == 1:
        neighbor_distances = neighbor_distances[:, None]
        neighbor_indices = neighbor_indices[:, None]
    averaging_weights = 1.0 / (neighbor_distances ** 2 + (2.0 * cell_size) ** 2)
    nodal_colors = np.sum(averaging_weights[:, :, None] * observed_colors[neighbor_indices], axis=1)
    nodal_colors /= np.sum(averaging_weights, axis=1, keepdims=True)
    nodal_colors = np.clip(nodal_colors, 0.005, 0.995)
    nodal_logits = np.log(nodal_colors / (1.0 - nodal_colors))

    parameters = _empty_parameters()
    weights = [parameters['pts_linears.%d.weight' % layer] for layer in range(4)]
    biases = [parameters['pts_linears.%d.bias' % layer] for layer in range(4)]
    directions = _support_directions()
    plane_count = len(directions)
    piece_count = 5
    position_start = piece_count * plane_count
    fade = max(0.65 * cell_size, 1.0e-6)
    longitudinal_axis = axes[1]
    cuts = np.linspace(object_low[longitudinal_axis], object_high[longitudinal_axis], piece_count + 1)
    voxel_support = 0.30 * (np.abs(directions) @ step)

    for piece in range(piece_count):
        overlap = 0.6 * step[longitudinal_axis]
        selected = ((occupied[:, longitudinal_axis] >= cuts[piece] - overlap) &
                    (occupied[:, longitudinal_axis] <= cuts[piece + 1] + overlap))
        local_points = occupied[selected]
        if len(local_points) == 0:
            continue
        supports = np.max(local_points @ directions.T, axis=0) + voxel_support
        start = piece * plane_count
        stop = start + plane_count
        # q = XYZ / 10, hence the factor ten in raw-position weights.
        weights[0][start:stop, :3] = 10.0 * directions / fade
        biases[0][start:stop] = -supports / fade
        # A constant interior and a narrow linear density transition.
        weights[1][14 + piece, start:stop] = -1.0
        biases[1][14 + piece] = 1.0

    for coordinate, axis in enumerate(axes):
        channel = position_start + coordinate
        weights[0][channel, axis] = 10.0 / color_steps[coordinate]
        biases[0][channel] = -color_low[axis] / color_steps[coordinate]

    # Layer two: shared one-dimensional hinges for the lattice hats.
    a_channel = position_start
    b_channel = position_start + 1
    c_channel = position_start + 2
    offset = 4.0
    weights[1][0, a_channel] = 1.0
    weights[1][1, c_channel] = 1.0
    weights[1][2, b_channel] = 1.0
    weights[1][2, c_channel] = -1.0
    biases[1][2] = offset
    for i in range(4):
        weights[1][3 + i, a_channel] = 1.0
        biases[1][3 + i] = -float(i)
    differences = list(range(-2, 5))
    for index, difference in enumerate(differences):
        weights[1][7 + index, b_channel] = 1.0
        weights[1][7 + index, c_channel] = -1.0
        biases[1][7 + index] = -float(difference)

    # For a = tA-i, b = tB-j, c = tC-k, a nodal hat is
    # ReLU(1 - (max(0,a,b,c) - min(0,a,b,c))).
    # These hats form a partition of unity on the finite grid box.
    for node, (i, j, k) in enumerate(node_indices):
        difference_index = j - k + 2
        h_a = 3 + i
        h_difference = 7 + difference_index
        plus = 2 * node
        minus = plus + 1
        weights[2][plus, h_a] += 1.0
        weights[2][plus, 1] -= 1.0
        weights[2][plus, h_difference] -= 1.0
        biases[2][plus] = float(k)
        weights[2][minus, 1] += 1.0
        weights[2][minus, h_difference] -= 1.0
        weights[2][minus, 2] += 1.0
        weights[2][minus, h_a] += 1.0
        weights[2][minus, 0] -= 1.0
        biases[2][minus] = float(i - j) - offset
        weights[3][node, plus] = -1.0
        weights[3][node, minus] = -1.0
        weights[3][node, 120 + difference_index] = -1.0
        biases[3][node] = 1.0

    for index, difference in enumerate(differences):
        weights[2][120 + index, 7 + index] = 2.0
        weights[2][120 + index, 2] = -1.0
        biases[2][120 + index] = offset + float(difference)

    weights[2][127, 14:14 + piece_count] = 180.0
    weights[3][60, 127] = 1.0
    parameters['alpha_linear.weight'][0, 60] = 1.0

    # The feature head forms interpolated logits. Signed splitting through
    # the mandatory view ReLU preserves them exactly, with no direction term.
    parameters['feature_linear.weight'][:3, :60] = nodal_logits.T
    for channel in range(3):
        parameters['views_linears.0.weight'][channel, channel] = 1.0
        parameters['views_linears.0.weight'][channel + 3, channel] = -1.0
        parameters['rgb_linear.weight'][channel, channel] = 1.0
        parameters['rgb_linear.weight'][channel, channel + 3] = -1.0
    return parameters
