import numpy as np
from scipy.ndimage import distance_transform_edt, binary_fill_holes, binary_erosion, label, gaussian_filter, minimum_filter, map_coordinates


def _empty_weights():
    result = {}
    for i in range(4):
        result['pts_linears.%d.weight' % i] = np.zeros((128, 63 if i == 0 else 128), dtype=np.float32)
        result['pts_linears.%d.bias' % i] = np.zeros(128, dtype=np.float32)
    for name, out_dim, in_dim in [('alpha_linear', 1, 128), ('feature_linear', 128, 128), ('views_linears.0', 64, 155), ('rgb_linear', 3, 64)]:
        result[name + '.weight'] = np.zeros((out_dim, in_dim), dtype=np.float32)
        result[name + '.bias'] = np.zeros(out_dim, dtype=np.float32)
    return result


def _project(points, camera, intrinsic):
    local = (points - camera[:3, 3]) @ camera[:3, :3]
    depth = -local[:, 2]
    denominator = np.maximum(depth, 1e-10)
    u = intrinsic[0, 2] + intrinsic[0, 0] * local[:, 0] / denominator
    v = intrinsic[1, 2] - intrinsic[1, 1] * local[:, 1] / denominator
    return u, v, depth


def _sample_image(array, u, v, outside):
    return map_coordinates(array, np.vstack((v, u)), order=1, mode='constant', cval=outside, prefilter=False)


def _carve(points, cameras, intrinsics, distances):
    active = np.arange(len(points), dtype=np.int64)
    for i in range(len(cameras)):
        if len(active) == 0:
            break
        local = (points[active] - cameras[i, :3, 3]) @ cameras[i, :3, :3]
        depth = -local[:, 2]
        valid = (depth >= 2.0) & (depth <= 6.0)
        active = active[valid]
        local = local[valid]
        depth = depth[valid]
        if len(active) == 0:
            break
        u = intrinsics[i, 0, 2] + intrinsics[i, 0, 0] * local[:, 0] / depth
        v = intrinsics[i, 1, 2] - intrinsics[i, 1, 1] * local[:, 1] / depth
        signed_distance = _sample_image(distances[i], u, v, -10000.0)
        active = active[signed_distance >= 0.0]
    occupied = np.zeros(len(points), dtype=bool)
    occupied[active] = True
    return occupied


def _grid_points(axes):
    grids = np.meshgrid(*axes, indexing='ij')
    return np.stack(grids, axis=-1).reshape(-1, 3)


def _surface_samples(points, count):
    # A fixed spatial median subdivision, with one representative per leaf.
    selected = []

    def visit(indices, budget):
        if budget == 1:
            subset = points[indices]
            center = np.mean(subset, axis=0)
            distance2 = np.sum((subset - center) ** 2, axis=1)
            selected.append(int(indices[np.argmin(distance2)]))
            return
        subset = points[indices]
        axis = int(np.argmax(np.max(subset, axis=0) - np.min(subset, axis=0)))
        left_budget = budget // 2
        cut = len(indices) * left_budget // budget
        cut = max(left_budget, min(cut, len(indices) - (budget - left_budget)))
        order = np.argpartition(subset[:, axis], cut)
        visit(indices[order[:cut]], left_budget)
        visit(indices[order[cut:]], budget - left_budget)

    visit(np.arange(len(points), dtype=np.int64), count)
    return np.asarray(selected, dtype=np.int64)


def _slab_planes(points, spacing):
    # Twenty-six fixed directions and four geometric secant directions per slab.
    fixed = []
    for x in (-1.0, 0.0, 1.0):
        for y in (-1.0, 0.0, 1.0):
            for z in (-1.0, 0.0, 1.0):
                vector = np.array([x, y, z], dtype=np.float64)
                length = np.sqrt(np.sum(vector * vector))
                if length > 0.0:
                    fixed.append(vector / length)
    fixed = np.asarray(fixed)
    cuts = np.linspace(np.min(points[:, 2]), np.max(points[:, 2]), 5)
    groups = []
    for slab in range(4):
        subset = points[(points[:, 2] >= cuts[slab] - 0.8 * spacing) & (points[:, 2] <= cuts[slab + 1] + 0.8 * spacing)]
        if len(subset) == 0:
            groups.append(None)
            continue
        zmin = np.min(subset[:, 2])
        zmax = np.max(subset[:, 2])
        thickness = zmax - zmin
        bottom = subset[subset[:, 2] <= zmin + 0.2 * thickness + 1e-12]
        top = subset[subset[:, 2] >= zmax - 0.2 * thickness - 1e-12]
        z0 = np.mean(bottom[:, 2])
        z1 = np.mean(top[:, 2])
        dz = max(z1 - z0, spacing)
        extra = []
        for axis in (0, 1):
            for sign in (-1.0, 1.0):
                if sign > 0:
                    a0 = np.max(bottom[:, axis])
                    a1 = np.max(top[:, axis])
                else:
                    a0 = np.min(bottom[:, axis])
                    a1 = np.min(top[:, axis])
                normal = np.zeros(3, dtype=np.float64)
                normal[axis] = sign * dz
                normal[2] = -sign * (a1 - a0)
                normal /= np.sqrt(np.sum(normal * normal))
                extra.append(normal)
        normals = np.concatenate((fixed, np.asarray(extra)), axis=0)
        support = np.max(subset @ normals.T, axis=0)
        support += 0.30 * spacing * np.sum(np.abs(normals), axis=1)
        groups.append((normals, support))
    return groups


def _observe_colors(images, cameras, intrinsics, distances, surface, selected, normals, spacing, fallback):
    height, width = images.shape[1:3]
    anchors = surface[selected]
    total = np.zeros((len(selected), 3), dtype=np.float64)
    weight_sum = np.zeros(len(selected), dtype=np.float64)
    for i in range(len(images)):
        u_all, v_all, depth_all = _project(surface, cameras[i], intrinsics[i])
        ix_all = np.rint(u_all).astype(np.int64)
        iy_all = np.rint(v_all).astype(np.int64)
        valid = (depth_all > 0.0) & (ix_all >= 0) & (ix_all < width) & (iy_all >= 0) & (iy_all < height)
        # This depth buffer is solely a geometric visibility test for pixel sampling.
        depth_buffer = np.full((height, width), np.inf, dtype=np.float64)
        np.minimum.at(depth_buffer.ravel(), iy_all[valid] * width + ix_all[valid], depth_all[valid])
        depth_buffer = minimum_filter(depth_buffer, size=3, mode='constant', cval=np.inf)
        u = u_all[selected]
        v = v_all[selected]
        depth = depth_all[selected]
        ix = np.clip(ix_all[selected], 0, width - 1)
        iy = np.clip(iy_all[selected], 0, height - 1)
        visible = valid[selected] & (depth <= depth_buffer[iy, ix] + 2.5 * spacing)
        to_camera = cameras[i, :3, 3] - anchors
        to_camera /= np.maximum(np.sqrt(np.sum(to_camera * to_camera, axis=1, keepdims=True)), 1e-12)
        facing = np.maximum(np.sum(normals * to_camera, axis=1), 0.0)
        interior = _sample_image(distances[i], u, v, -1000.0)
        weights = visible.astype(np.float64) * facing ** 4 * np.clip((interior - 0.5) / 2.0, 0.0, 1.0)
        smooth = gaussian_filter(images[i].astype(np.float32) / 255.0, sigma=(0.8, 0.8, 0.0), mode='nearest')
        sampled = np.column_stack([_sample_image(smooth[:, :, c], u, v, float(fallback[c])) for c in range(3)])
        total += weights[:, None] * sampled
        weight_sum += weights
    colors = np.tile(fallback, (len(selected), 1))
    known = weight_sum > 1e-10
    colors[known] = total[known] / weight_sum[known, None]
    unknown_indices = np.flatnonzero(~known)
    known_indices = np.flatnonzero(known)
    if len(known_indices) and len(unknown_indices):
        difference = anchors[unknown_indices, None, :] - anchors[None, known_indices, :]
        nearest = np.argmin(np.sum(difference * difference, axis=2), axis=1)
        colors[unknown_indices] = colors[known_indices[nearest]]
    return np.clip(colors, 0.015, 0.985)


def build(images, cameras, intrinsics):
    images = np.asarray(images)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    if images.ndim != 4 or images.shape[1:] != (400, 400, 3):
        raise ValueError('Expected images with shape (V, 400, 400, 3).')
    if cameras.shape != (len(images), 4, 4) or intrinsics.shape != (len(images), 3, 3):
        raise ValueError('Camera or intrinsic shape mismatch.')
    weights = _empty_weights()
    lower = np.full(3, -np.inf, dtype=np.float64)
    upper = np.full(3, np.inf, dtype=np.float64)
    distances = []
    fallback = np.zeros(3, dtype=np.float64)
    for i in range(len(images)):
        mask = np.min(images[i], axis=2) < 245
        components, number = label(mask)
        if number == 0:
            raise ValueError('A supplied image has no detectable foreground.')
        counts = np.bincount(components.ravel())
        counts[0] = 0
        mask = binary_fill_holes(components == int(np.argmax(counts)))
        fallback += np.mean(images[i][mask], axis=0) / 255.0
        signed = distance_transform_edt(mask) - distance_transform_edt(~mask)
        distances.append(signed.astype(np.float32))
        yy, xx = np.nonzero(mask)
        pixel_corners = [(u, v) for u in (float(xx.min()) - 1.0, float(xx.max()) + 1.0) for v in (float(yy.min()) - 1.0, float(yy.max()) + 1.0)]
        rays = np.asarray([[(u - intrinsics[i, 0, 2]) / intrinsics[i, 0, 0], -(v - intrinsics[i, 1, 2]) / intrinsics[i, 1, 1], -1.0] for u, v in pixel_corners])
        directions = rays @ cameras[i, :3, :3].T
        endpoints = np.concatenate((cameras[i, :3, 3] + 2.0 * directions, cameras[i, :3, 3] + 6.0 * directions), axis=0)
        lower = np.maximum(lower, np.min(endpoints, axis=0))
        upper = np.minimum(upper, np.max(endpoints, axis=0))
    fallback = np.clip(fallback / len(images), 0.015, 0.985)
    if np.any(upper <= lower):
        raise ValueError('The supplied foreground frusta have inconsistent bounds.')

    # Two predetermined resolutions of silhouette intersection, without scoring alternatives.
    coarse_axes = [np.linspace(lower[a], upper[a], 57) for a in range(3)]
    coarse = _grid_points(coarse_axes)
    coarse_inside = coarse[_carve(coarse, cameras, intrinsics, distances)]
    if len(coarse_inside) == 0:
        raise ValueError('No common foreground volume was found.')
    coarse_step = (upper - lower) / 56.0
    lower_fine = np.maximum(lower, np.min(coarse_inside, axis=0) - 2.0 * coarse_step)
    upper_fine = np.minimum(upper, np.max(coarse_inside, axis=0) + 2.0 * coarse_step)
    del coarse, coarse_inside
    spacing = float(np.max(upper_fine - lower_fine) / 159.0)
    shape = tuple((np.ceil((upper_fine - lower_fine) / spacing).astype(np.int64) + 1).tolist())
    axes = [lower_fine[a] + spacing * np.arange(shape[a], dtype=np.float64) for a in range(3)]
    grid = _grid_points(axes)
    occupied_flat = _carve(grid, cameras, intrinsics, distances)
    points = grid[occupied_flat]
    occupied = occupied_flat.reshape(shape)
    del grid
    if len(points) == 0:
        raise ValueError('The fine silhouette intersection is empty.')
    groups = _slab_planes(points, spacing)
    extent = np.max(points, axis=0) - np.min(points, axis=0)
    scene_length = max(float(np.max(extent)), spacing)

    shell = occupied & ~binary_erosion(occupied, border_value=0)
    shell_indices = np.argwhere(shell)
    surface = lower_fine + spacing * shell_indices.astype(np.float64)
    count = min(120, len(surface))
    selected = _surface_samples(surface, count)
    anchor_indices = shell_indices[selected]
    smoothed_occupancy = gaussian_filter(occupied.astype(np.float32), sigma=1.1, mode='constant', cval=0.0)
    gradients = np.gradient(smoothed_occupancy, spacing)
    indexing = tuple(anchor_indices[:, a] for a in range(3))
    normals = -np.column_stack([gradients[a][indexing] for a in range(3)]).astype(np.float64)
    normals /= np.maximum(np.sqrt(np.sum(normals * normals, axis=1, keepdims=True)), 1e-12)
    del gradients, smoothed_occupancy
    colors = _observe_colors(images, cameras, intrinsics, distances, surface, selected, normals, spacing, fallback)
    centers = surface[selected].copy()
    if count > 1:
        difference = centers[:, None, :] - centers[None, :, :]
        separation = np.sqrt(np.sum(difference * difference, axis=2))
        np.fill_diagonal(separation, np.inf)
        neighbor_index = min(2, count - 2)
        neighbor_distance = np.partition(separation, neighbor_index, axis=1)[:, neighbor_index]
        radii = np.clip(1.4 * neighbor_distance, 0.045 * scene_length, 0.25 * scene_length)
    else:
        radii = np.full(count, 0.25 * scene_length)
    centers += 0.12 * radii[:, None] * normals

    w0 = weights['pts_linears.0.weight']
    b0 = weights['pts_linears.0.bias']
    w1 = weights['pts_linears.1.weight']
    b1 = weights['pts_linears.1.bias']
    w2 = weights['pts_linears.2.weight']
    b2 = weights['pts_linears.2.bias']
    w3 = weights['pts_linears.3.weight']

    # First layer: 120 plane violations and six shifted trigonometric coordinates.
    boundary_band = max(0.55 * spacing, 1e-5)
    for g, group in enumerate(groups):
        if group is None:
            continue
        plane_normals, support = group
        start = 30 * g
        w0[start:start + 30, :3] = 10.0 * plane_normals
        b0[start:start + 30] = -support
        w1[120 + g, start:start + 30] = -160.0 / boundary_band
        b1[120 + g] = 160.0
    omega = np.empty(3, dtype=np.float64)
    for axis in range(3):
        maximum_frequency = np.pi / max(extent[axis] + 0.4 * float(np.max(radii)), spacing)
        level = int(np.clip(np.floor(np.log2(10.0 * maximum_frequency)), 0, 9))
        omega[axis] = (2.0 ** level) / 10.0
        sin_channel = 120 + 2 * axis
        cos_channel = sin_channel + 1
        w0[sin_channel, 3 + 6 * level + axis] = 1.0
        w0[cos_channel, 6 + 6 * level + axis] = 1.0
        b0[sin_channel] = 1.0
        b0[cos_channel] = 1.0

    # Compact, approximately quadratic kernels; their phases are world coordinates.
    for j in range(count):
        coefficients = 2.0 / (omega * omega * radii[j] * radii[j])
        phase = omega * centers[j]
        sine_weights = coefficients * np.sin(phase)
        cosine_weights = coefficients * np.cos(phase)
        for axis in range(3):
            w1[j, 120 + 2 * axis] = sine_weights[axis]
            w1[j, 121 + 2 * axis] = cosine_weights[axis]
        b1[j] = 1.0 - np.sum(coefficients) - np.sum(sine_weights + cosine_weights)

    # For each RGB channel, form S=sum(k*c) and T=sum(k*(1-c)).
    # sigmoid(log(S)-log(T)) equals their normalized color average.
    # The logarithm is a fixed interpolant, with slopes given by divided differences.
    epsilon = 0.04
    baseline = np.mean(colors, axis=0)
    smallest_sum = epsilon * float(np.min(np.concatenate((baseline, 1.0 - baseline))))
    knots = np.geomspace(max(0.8 * smallest_sum, 1e-7), count + epsilon, 20)
    slopes = np.diff(np.log(knots)) / np.diff(knots)
    log_coefficients = np.concatenate(([slopes[0]], np.diff(slopes), [-slopes[-1]]))
    for channel in range(3):
        for complement in range(2):
            component = 2 * channel + complement
            values = colors[:, channel] if complement == 0 else 1.0 - colors[:, channel]
            constant = epsilon * (baseline[channel] if complement == 0 else 1.0 - baseline[channel])
            start = 20 * component
            w2[start:start + 20, :count] = values[None, :]
            b2[start:start + 20] = constant - knots
            w3[component, start:start + 20] = log_coefficients
    for g in range(4):
        w2[120 + g, 120 + g] = 1.0
        w3[6 + g, 120 + g] = 1.0
        weights['alpha_linear.weight'][0, 6 + g] = 1.0

    # Each stored log is shifted by the same constant, which cancels in ratios.
    for component in range(6):
        weights['feature_linear.weight'][component, component] = 1.0
    view_weights = weights['views_linears.0.weight']
    rgb_weights = weights['rgb_linear.weight']
    for channel in range(3):
        positive = 2 * channel
        negative = positive + 1
        view_weights[positive, positive] = 1.0
        view_weights[positive, negative] = -1.0
        view_weights[negative, positive] = -1.0
        view_weights[negative, negative] = 1.0
        rgb_weights[channel, positive] = 1.0
        rgb_weights[channel, negative] = -1.0
    return weights
