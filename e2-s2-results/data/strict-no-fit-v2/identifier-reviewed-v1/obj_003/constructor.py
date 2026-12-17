import numpy as np
from scipy import ndimage as ndi


def _new_state():
    state = {}
    for i in range(4):
        state['pts_linears.%d.weight' % i] = np.zeros((128, 63 if i == 0 else 128), dtype=np.float64)
        state['pts_linears.%d.bias' % i] = np.zeros(128, dtype=np.float64)
    state['alpha_linear.weight'] = np.zeros((1, 128), dtype=np.float64)
    state['alpha_linear.bias'] = np.zeros(1, dtype=np.float64)
    state['feature_linear.weight'] = np.zeros((128, 128), dtype=np.float64)
    state['feature_linear.bias'] = np.zeros(128, dtype=np.float64)
    state['views_linears.0.weight'] = np.zeros((64, 155), dtype=np.float64)
    state['views_linears.0.bias'] = np.zeros(64, dtype=np.float64)
    state['rgb_linear.weight'] = np.zeros((3, 64), dtype=np.float64)
    state['rgb_linear.bias'] = np.zeros(3, dtype=np.float64)
    return state


def _finish(state):
    result = {key: np.ascontiguousarray(value, dtype=np.float32) for key, value in state.items()}
    assert sum(value.size for value in result.values()) == 84548
    return result


def _project(points, camera, intrinsic):
    # Row-vector equivalent of R.T @ (X - t), without inversion.
    local = (points - camera[:3, 3]) @ camera[:3, :3]
    depth = -local[:, 2]
    denominator = np.maximum(depth, 1.0e-10)
    u = intrinsic[0, 0] * local[:, 0] / denominator + intrinsic[0, 2]
    v = intrinsic[1, 2] - intrinsic[1, 1] * local[:, 1] / denominator
    return u, v, depth


def _grid(lower, upper, longest_count, minimum_count):
    extent = upper - lower
    nominal_step = float(np.max(extent)) / float(longest_count)
    shape = np.maximum(minimum_count, np.ceil(extent / nominal_step).astype(np.int64))
    step = extent / shape
    axes = [lower[j] + (np.arange(int(shape[j]), dtype=np.float64) + 0.5) * step[j] for j in range(3)]
    points = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1, 3)
    return points, tuple(int(x) for x in shape), step


def _carve(points, cameras, intrinsics, signed_masks, height, width):
    alive = np.ones(len(points), dtype=bool)
    for camera, intrinsic, field in zip(cameras, intrinsics, signed_masks):
        indices = np.flatnonzero(alive)
        if indices.size == 0:
            break
        u, v, depth = _project(points[indices], camera, intrinsic)
        in_frame = (u >= 0.0) & (u <= width - 1.0) & (v >= 0.0) & (v <= height - 1.0)
        keep = (depth >= 2.0) & (depth <= 6.0)
        visible_indices = np.flatnonzero(in_frame)
        if visible_indices.size:
            values = ndi.map_coordinates(field, [v[visible_indices], u[visible_indices]], order=1, mode='nearest', prefilter=False)
            keep[visible_indices] &= values >= -0.9
        # Off-image projections supply no silhouette evidence.
        alive[indices[~keep]] = False
    return alive


def _surface_samples(occupancy, lower, step, images, cameras, intrinsics, signed_masks):
    surface = occupancy & ~ndi.binary_erosion(occupancy, structure=np.ones((3, 3, 3), dtype=bool), border_value=0)
    indices = np.argwhere(surface)
    points = lower + (indices.astype(np.float64) + 0.5) * step
    count = len(points)
    if count == 0:
        return points, np.zeros((0, 3)), np.zeros(0)

    smooth = ndi.gaussian_filter(occupancy.astype(np.float32), sigma=1.0, mode='constant', cval=0.0)
    gradients = np.gradient(smooth, float(step[0]), float(step[1]), float(step[2]))
    address = tuple(indices.T)
    normals = -np.stack([gradient[address] for gradient in gradients], axis=1).astype(np.float64)
    normal_length = np.sqrt(np.sum(normals * normals, axis=1))
    normals /= np.maximum(normal_length[:, None], 1.0e-12)

    accumulated = np.zeros((count, 3), dtype=np.float64)
    accumulated_weight = np.zeros(count, dtype=np.float64)
    height, width = images.shape[1:3]
    depth_tolerance = 2.2 * float(np.sqrt(np.sum(step * step)))

    for view in range(len(images)):
        u, v, depth = _project(points, cameras[view], intrinsics[view])
        valid = (depth >= 2.0) & (depth <= 6.0) & (u >= 0.0) & (u <= width - 1.0) & (v >= 0.0) & (v <= height - 1.0)
        ids = np.flatnonzero(valid)
        if ids.size == 0:
            continue
        ui = np.rint(u[ids]).astype(np.int64)
        vi = np.rint(v[ids]).astype(np.int64)
        pixel_indices = vi * width + ui
        depth_buffer = np.full(height * width, np.inf, dtype=np.float64)
        np.minimum.at(depth_buffer, pixel_indices, depth[ids])
        depth_buffer = ndi.minimum_filter(depth_buffer.reshape(height, width), size=3, mode='constant', cval=np.inf)
        frontmost = depth[ids] <= depth_buffer[vi, ui] + depth_tolerance

        toward_camera = cameras[view, :3, 3] - points[ids]
        toward_camera /= np.maximum(np.sqrt(np.sum(toward_camera * toward_camera, axis=1))[:, None], 1.0e-12)
        facing = np.maximum(np.sum(normals[ids] * toward_camera, axis=1), 0.0)
        interior_distance = ndi.map_coordinates(signed_masks[view], [v[ids], u[ids]], order=1, mode='nearest', prefilter=False)
        weight = frontmost.astype(np.float64) * facing * facing * np.clip(interior_distance / 3.0, 0.0, 1.0)
        useful = weight > 1.0e-8
        if not np.any(useful):
            continue
        selected = ids[useful]
        weight = weight[useful]
        photograph = images[view].astype(np.float32) / 255.0
        values = np.stack([ndi.map_coordinates(photograph[:, :, channel], [v[selected], u[selected]], order=1, mode='nearest', prefilter=False) for channel in range(3)], axis=1)
        accumulated[selected] += weight[:, None] * values
        accumulated_weight[selected] += weight

    colors = accumulated / np.maximum(accumulated_weight[:, None], 1.0e-12)
    confidence = np.minimum(accumulated_weight, 1.0)
    return points, colors, confidence


def _ellipsoid_neuron(state, row, center, radii):
    # Frequency 4 is already in the specified encoding: q = X / 10.
    # This computes ReLU(1 - sum_j 2*(1-cos(.4*(X_j-c_j)))/(.4*r_j)^2).
    omega = 0.4
    coefficients = 2.0 / ((omega * radii) ** 2)
    weight = state['pts_linears.0.weight']
    weight[row, 15:18] = coefficients * np.sin(omega * center)
    weight[row, 18:21] = coefficients * np.cos(omega * center)
    state['pts_linears.0.bias'][row] = 1.0 - np.sum(coefficients)


def build(images, cameras, intrinsics):
    images = np.asarray(images)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    if images.ndim != 4 or images.shape[-1] != 3:
        raise ValueError('images must have shape (V,H,W,3)')
    views, height, width, _ = images.shape
    if cameras.shape != (views, 4, 4) or intrinsics.shape != (views, 3, 3):
        raise ValueError('camera or intrinsic shape mismatch')
    state = _new_state()
    if views == 0:
        return _finish(state)

    signed_masks = []
    bounding_boxes = []
    uncropped_boxes = []
    total_color = np.zeros(3, dtype=np.float64)
    total_pixels = 0
    for view in range(views):
        raw = np.min(images[view], axis=2) < 247
        mask = ndi.binary_closing(raw, structure=np.ones((3, 3), dtype=bool), iterations=1)
        # Retain actual edge pixels when an observation is cropped.
        mask[0, :] = raw[0, :]
        mask[-1, :] = raw[-1, :]
        mask[:, 0] = raw[:, 0]
        mask[:, -1] = raw[:, -1]
        signed = (ndi.distance_transform_edt(mask) - ndi.distance_transform_edt(~mask)).astype(np.float32)
        signed_masks.append(signed)
        yy, xx = np.nonzero(mask)
        if len(xx) == 0:
            continue
        total_color += images[view][mask].sum(axis=0, dtype=np.float64) / 255.0
        total_pixels += len(xx)
        x0, x1 = float(xx.min()) - 2.0, float(xx.max()) + 2.0
        y0, y1 = float(yy.min()) - 2.0, float(yy.max()) + 2.0
        uv = np.array([[x0, y0], [x0, y1], [x1, y0], [x1, y1]], dtype=np.float64)
        intrinsic = intrinsics[view]
        local_rays = np.stack([(uv[:, 0] - intrinsic[0, 2]) / intrinsic[0, 0], -(uv[:, 1] - intrinsic[1, 2]) / intrinsic[1, 1], -np.ones(4)], axis=1)
        world_rays = local_rays @ cameras[view, :3, :3].T
        endpoints = np.concatenate([cameras[view, :3, 3] + 2.0 * world_rays, cameras[view, :3, 3] + 6.0 * world_rays], axis=0)
        box = (endpoints.min(axis=0), endpoints.max(axis=0))
        bounding_boxes.append(box)
        if xx.min() > 1 and xx.max() < width - 2 and yy.min() > 1 and yy.max() < height - 2:
            uncropped_boxes.append(box)

    if total_pixels == 0 or not bounding_boxes:
        return _finish(state)
    global_color = np.clip(total_color / total_pixels, 0.015, 0.985)
    boxes = uncropped_boxes if uncropped_boxes else bounding_boxes
    lower = np.max(np.stack([box[0] for box in boxes]), axis=0)
    upper = np.min(np.stack([box[1] for box in boxes]), axis=0)
    if np.any(upper <= lower):
        lower = np.min(np.stack([box[0] for box in boxes]), axis=0)
        upper = np.max(np.stack([box[1] for box in boxes]), axis=0)

    # Two fixed-resolution geometric carving passes; no network is evaluated.
    coarse_points, coarse_shape, coarse_step = _grid(lower, upper, 88, 16)
    coarse_alive = _carve(coarse_points, cameras, intrinsics, signed_masks, height, width)
    if not np.any(coarse_alive):
        return _finish(state)
    occupied_coarse = coarse_points[coarse_alive]
    fine_lower = np.maximum(lower, occupied_coarse.min(axis=0) - 2.0 * coarse_step)
    fine_upper = np.minimum(upper, occupied_coarse.max(axis=0) + 2.0 * coarse_step)
    del coarse_points, occupied_coarse, coarse_alive

    points, shape, step = _grid(fine_lower, fine_upper, 192, 24)
    occupancy = _carve(points, cameras, intrinsics, signed_masks, height, width).reshape(shape)
    occupancy = ndi.binary_closing(occupancy, structure=ndi.generate_binary_structure(3, 1), iterations=1)
    labels, component_count = ndi.label(occupancy)
    if component_count == 0:
        return _finish(state)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    retained = sizes >= max(8, int(0.002 * sizes.max()))
    retained[0] = False
    occupancy = retained[labels]
    if not np.any(occupancy):
        return _finish(state)
    del labels, points

    voxel_indices = np.argwhere(occupancy)
    occupied_points = fine_lower + (voxel_indices.astype(np.float64) + 0.5) * step
    object_lower = occupied_points.min(axis=0) - 0.5 * step
    object_upper = occupied_points.max(axis=0) + 0.5 * step
    extent = object_upper - object_lower
    long_axis = int(np.argmax(extent))
    remaining = [axis for axis in range(3) if axis != long_axis]
    thin_axis = remaining[int(np.argmin(extent[remaining]))]
    wide_axis = next(axis for axis in remaining if axis != thin_axis)

    # Fixed 17-by-4 partition. Each density center is a distance-transform maximum.
    scales = np.ones(3, dtype=np.float64)
    scales[long_axis] = 1.30
    scales[thin_axis] = 0.85
    metric_step = step / scales
    distance = ndi.distance_transform_edt(occupancy, sampling=metric_step)
    distances = distance[tuple(voxel_indices.T)]
    longitudinal_bins = np.clip(((occupied_points[:, long_axis] - object_lower[long_axis]) / extent[long_axis] * 17).astype(np.int64), 0, 16)
    transverse_bins = np.clip(((occupied_points[:, wide_axis] - object_lower[wide_axis]) / extent[wide_axis] * 4).astype(np.int64), 0, 3)
    groups = longitudinal_bins * 4 + transverse_bins
    density_count = 0
    for group in range(68):
        members = np.flatnonzero(groups == group)
        if members.size == 0:
            continue
        selected = members[int(np.argmax(distances[members]))]
        radius = float(distances[selected])
        if radius < 1.1 * float(np.min(metric_step)):
            continue
        radius = 1.055 * radius + 0.25 * float(np.min(metric_step))
        radii = radius * scales
        _ellipsoid_neuron(state, density_count, occupied_points[selected], radii)
        state['pts_linears.1.weight'][0, density_count] = 180.0 / float(np.min(radii))
        density_count += 1
    if density_count == 0:
        return _finish(state)

    surface_points, surface_colors, confidence = _surface_samples(occupancy, fine_lower, step, images, cameras, intrinsics, signed_masks)

    # Sixty fixed interpolation nodes: 10 longitudinal, 3 transverse, 2 vertical.
    counts = np.ones(3, dtype=np.int64)
    counts[long_axis] = 10
    counts[wide_axis] = 3
    counts[thin_axis] = 2
    spacing = extent / counts
    coordinates = np.indices(tuple(int(x) for x in counts)).reshape(3, -1).T
    centers = object_lower + (coordinates.astype(np.float64) + 0.5) * spacing
    colors = np.tile(global_color, (60, 1))
    cell_weights = np.zeros(60, dtype=np.float64)
    reliable = confidence > 1.0e-8
    if np.any(reliable):
        sample_points = surface_points[reliable]
        sample_colors = surface_colors[reliable]
        sample_weights = confidence[reliable]
        cell = np.floor((sample_points - object_lower) / spacing).astype(np.int64)
        cell = np.minimum(np.maximum(cell, 0), counts - 1)
        cell_id = (cell[:, 0] * counts[1] + cell[:, 1]) * counts[2] + cell[:, 2]
        cell_weights = np.bincount(cell_id, weights=sample_weights, minlength=60)
        known = cell_weights > 1.0e-8
        for channel in range(3):
            sums = np.bincount(cell_id, weights=sample_weights * sample_colors[:, channel], minlength=60)
            colors[known, channel] = sums[known] / cell_weights[known]
        known_indices = np.flatnonzero(known)
        # Direct nearest-cell extension for unobserved cells, using original known cells only.
        for missing in np.flatnonzero(~known):
            separation = (centers[known_indices] - centers[missing]) / spacing
            nearest = known_indices[int(np.argmin(np.sum(separation * separation, axis=1)))]
            colors[missing] = colors[nearest]
        global_color = np.clip(np.sum(sample_colors * sample_weights[:, None], axis=0) / np.sum(sample_weights), 0.015, 0.985)
    colors = np.clip(colors, 0.015, 0.985)

    appearance_radii = 1.05 * spacing
    appearance_radii[thin_axis] = 1.15 * spacing[thin_axis]
    for node in range(60):
        row = 68 + node
        _ellipsoid_neuron(state, row, centers[node], appearance_radii)
        for channel in range(3):
            state['pts_linears.1.weight'][1 + 2 * channel, row] = colors[node, channel]
            state['pts_linears.1.weight'][2 + 2 * channel, row] = 1.0 - colors[node, channel]

    # Positive numerator/complement sums, with a small constant color prior.
    for channel in range(3):
        state['pts_linears.1.bias'][1 + 2 * channel] = 0.001 * global_color[channel]
        state['pts_linears.1.bias'][2 + 2 * channel] = 0.001 * (1.0 - global_color[channel])

    # Fixed log interpolation. The coefficients are divided differences of log,
    # independent of the observations; no system of equations is solved.
    knots = np.geomspace(0.0005, 4.0, 21)
    slopes = np.diff(np.log(knots)) / np.diff(knots)
    coefficients = np.concatenate([slopes[:1], np.diff(slopes)])
    hinge_count = len(coefficients)
    for statistic in range(6):
        for knot in range(hinge_count):
            row = statistic * hinge_count + knot
            state['pts_linears.2.weight'][row, 1 + statistic] = 1.0
            state['pts_linears.2.bias'][row] = -knots[knot]
    density_channel = 6 * hinge_count
    state['pts_linears.2.weight'][density_channel, 0] = 1.0
    state['pts_linears.3.weight'][6, density_channel] = 1.0

    for channel in range(3):
        positive = 2 * channel
        negative = positive + 1
        a_start = (2 * channel) * hinge_count
        b_start = (2 * channel + 1) * hinge_count
        state['pts_linears.3.weight'][positive, a_start:a_start + hinge_count] = coefficients
        state['pts_linears.3.weight'][positive, b_start:b_start + hinge_count] = -coefficients
        state['pts_linears.3.weight'][negative, a_start:a_start + hinge_count] = -coefficients
        state['pts_linears.3.weight'][negative, b_start:b_start + hinge_count] = coefficients
        state['rgb_linear.weight'][channel, positive] = 1.0
        state['rgb_linear.weight'][channel, negative] = -1.0

    state['alpha_linear.weight'][0, 6] = 1.0
    for channel in range(6):
        state['feature_linear.weight'][channel, channel] = 1.0
        state['views_linears.0.weight'][channel, channel] = 1.0
    # Direction-encoding weights remain zero: appearance is a spatial color field.
    return _finish(state)
