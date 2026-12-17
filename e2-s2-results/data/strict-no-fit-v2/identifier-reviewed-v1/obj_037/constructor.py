import numpy as np
import scipy.ndimage as ndi
from scipy.spatial import cKDTree


def _empty_weights():
    w = {}
    for i in range(4):
        w['pts_linears.%d.weight' % i] = np.zeros((128, 63 if i == 0 else 128), np.float32)
        w['pts_linears.%d.bias' % i] = np.zeros(128, np.float32)
    for name, out_dim, in_dim in [('alpha_linear', 1, 128), ('feature_linear', 128, 128), ('views_linears.0', 64, 155), ('rgb_linear', 3, 64)]:
        w[name + '.weight'] = np.zeros((out_dim, in_dim), np.float32)
        w[name + '.bias'] = np.zeros(out_dim, np.float32)
    return w


def _project(p, camera, intrinsic):
    pc = (p - camera[:3, 3]) @ camera[:3, :3]
    z = -pc[:, 2]
    safe = np.maximum(z, 1e-10)
    u = intrinsic[0, 0] * pc[:, 0] / safe + intrinsic[0, 2]
    v = intrinsic[1, 2] - intrinsic[1, 1] * pc[:, 1] / safe
    return u, v, z


def _partition(ids, points, count):
    count = min(int(count), len(ids))
    if count <= 1:
        return [ids]
    axis = int(np.argmax(np.ptp(points[ids], axis=0)))
    ordered = ids[np.argsort(points[ids, axis], kind='mergesort')]
    left_count = count // 2
    cut = len(ids) * left_count // count
    cut = max(left_count, min(cut, len(ids) - (count - left_count)))
    return (_partition(ordered[:cut], points, left_count) +
            _partition(ordered[cut:], points, count - left_count))


def _carve(lo, hi, resolution, signed_masks, cameras, intrinsics):
    step = float(np.max(hi - lo)) / float(resolution)
    shape = tuple(np.maximum(3, np.ceil((hi - lo) / step).astype(np.int64)))
    ijk = np.indices(shape, dtype=np.int32).reshape(3, -1).T
    points = lo + (ijk.astype(np.float64) + 0.5) * step
    alive = np.arange(len(points), dtype=np.int64)
    for i in range(len(cameras)):
        if not len(alive):
            break
        u, v, z = _project(points[alive], cameras[i], intrinsics[i])
        s = ndi.map_coordinates(signed_masks[i], [v, u], order=1,
                                mode='constant', cval=-10000.0, prefilter=False)
        alive = alive[(z >= 2.0) & (z <= 6.0) & (s >= -0.1)]
    occupied = np.zeros(len(points), dtype=bool)
    occupied[alive] = True
    return occupied.reshape(shape), step


def _surface_colors(images, cameras, intrinsics, signed_masks, points, normals, step):
    count = len(points)
    sums = np.zeros((count, 3), np.float64)
    weights = np.zeros(count, np.float64)
    center = np.mean(points, axis=0)
    directions = cameras[:, :3, 3] - center
    directions /= np.maximum(np.sqrt(np.sum(directions * directions, axis=1, keepdims=True)), 1e-12)
    angular_weights = 1.0 / np.sum(np.exp((directions @ directions.T - 1.0) / 0.025), axis=1)
    height, width = images.shape[1:3]
    for i in range(len(images)):
        u, v, z = _project(points, cameras[i], intrinsics[i])
        ui = np.rint(u).astype(np.int64)
        vi = np.rint(v).astype(np.int64)
        valid = (ui >= 0) & (ui < width) & (vi >= 0) & (vi < height) & (z > 0)
        ids = np.flatnonzero(valid)
        if not len(ids):
            continue
        depth = np.full((height, width), np.inf, np.float64)
        np.minimum.at(depth, (vi[ids], ui[ids]), z[ids])
        depth = ndi.minimum_filter(depth, size=3, mode='constant', cval=np.inf)
        ids = ids[z[ids] <= depth[vi[ids], ui[ids]] + 2.3 * step]
        if not len(ids):
            continue
        margin = ndi.map_coordinates(signed_masks[i], [v[ids], u[ids]], order=1,
                                     mode='constant', cval=-1000.0, prefilter=False)
        to_camera = cameras[i, :3, 3] - points[ids]
        to_camera /= np.maximum(np.sqrt(np.sum(to_camera * to_camera, axis=1, keepdims=True)), 1e-12)
        facing = np.maximum(np.sum(normals[ids] * to_camera, axis=1), 0.0)
        ww = angular_weights[i] * facing ** 2 * np.clip(margin / 2.0, 0.0, 1.0)
        rgb = np.empty((len(ids), 3), np.float64)
        for channel in range(3):
            rgb[:, channel] = ndi.map_coordinates(images[i, :, :, channel].astype(np.float32) / 255.0,
                                                  [v[ids], u[ids]], order=1, mode='nearest', prefilter=False)
        sums[ids] += ww[:, None] * rgb
        weights[ids] += ww
    good = weights > 1e-10
    colors = np.zeros((count, 3), np.float64)
    if np.any(good):
        colors[good] = sums[good] / weights[good, None]
        if np.any(~good):
            _, nearest = cKDTree(points[good]).query(points[~good], k=1)
            colors[~good] = colors[good][nearest]
    else:
        colors[:] = 0.5
    return np.clip(colors, 0.003, 0.997)


def _geometry(occupied, lo, step, limit):
    distance = ndi.distance_transform_edt(occupied) * step
    votes = np.zeros(occupied.shape, np.uint8)
    for axis in range(3):
        local = ndi.maximum_filter1d(distance, size=3, axis=axis, mode='constant', cval=0.0)
        votes += (distance >= local - 0.06 * step).astype(np.uint8)
    candidates = np.argwhere(occupied & (distance > step) & (votes >= 2))
    if not len(candidates):
        candidates = np.asarray([np.unravel_index(np.argmax(distance), occupied.shape)], np.int64)
    radii = np.maximum(distance[tuple(candidates.T)] - 0.35 * step, 0.6 * step)
    order = np.argsort(-radii, kind='mergesort')
    kept_indices, kept_points, kept_radii = [], [], []
    for j in order:
        point = lo + (candidates[j] + 0.5) * step
        radius = float(radii[j])
        if kept_points:
            delta = np.asarray(kept_points) - point
            separation = np.sqrt(np.sum(delta * delta, axis=1))
            previous = np.asarray(kept_radii)
            if np.any(separation + radius <= previous + 0.5 * step):
                continue
            if np.any(separation < 0.56 * (radius + previous)):
                continue
        kept_indices.append(candidates[j])
        kept_points.append(point)
        kept_radii.append(radius)
        if len(kept_points) >= 256:
            break
    points = np.asarray(kept_points, np.float64)
    cells = np.asarray(kept_indices, np.int64)
    radii = np.asarray(kept_radii, np.float64)
    if len(points) > limit:
        core = min(14, limit)
        groups = _partition(np.arange(core, len(points)), points, limit - core)
        chosen = list(range(core)) + [int(g[np.argmax(radii[g])]) for g in groups]
        points, cells, radii = points[chosen], cells[chosen], radii[chosen]
    j = np.arange(90, dtype=np.float64)
    z = 1.0 - 2.0 * (j + 0.5) / 90.0
    angle = np.pi * (3.0 - np.sqrt(5.0)) * j
    radial = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    directions = np.column_stack((radial * np.cos(angle), radial * np.sin(angle), z))
    directions = np.concatenate((directions, np.eye(3), -np.eye(3)), axis=0)
    times = np.linspace(0.0, 1.08, 80)
    volume = occupied.astype(np.float32)
    result = []
    for point, cell, radius in zip(points, cells, radii):
        axes = np.empty(3, np.float64)
        for axis in range(3):
            selection = [int(v) for v in cell]
            selection[axis] = slice(None)
            line = occupied[tuple(selection)]
            outside = np.flatnonzero(~line)
            left = outside[outside < cell[axis]]
            right = outside[outside > cell[axis]]
            low = (cell[axis] - left[-1] - 0.5) * step if len(left) else (cell[axis] + 0.5) * step
            high = (right[0] - cell[axis] - 0.5) * step if len(right) else (len(line) - cell[axis] - 0.5) * step
            axes[axis] = min(low, high)
        axes = np.clip(axes, 0.85 * radius, 1.8 * radius)
        samples = point + directions[:, None, :] * axes * times[None, :, None]
        grid = (samples - lo) / step - 0.5
        values = ndi.map_coordinates(volume, [grid[..., 0].ravel(), grid[..., 1].ravel(), grid[..., 2].ravel()],
                                     order=1, mode='constant', cval=0.0, prefilter=False).reshape(len(directions), len(times))
        outside = values < 0.5
        has_exit = np.any(outside, axis=1)
        first = np.maximum(np.argmax(outside, axis=1), 1)
        row = np.arange(len(directions))
        before = values[row, first - 1]
        after = values[row, first]
        fraction = np.clip((before - 0.5) / np.maximum(before - after, 1e-10), 0.0, 1.0)
        exits = times[first - 1] + fraction * (times[first] - times[first - 1])
        exits = np.where(has_exit, exits, times[-1])
        axes = axes * float(np.min(exits)) * 1.015 + 0.12 * step
        result.append((point, axes))
    return result


def _color_kernels(occupied, surface, lo, step, surface_points, surface_colors, limit):
    cells = np.argwhere(occupied)
    index = tuple(cells.T)
    points = lo + (cells + 0.5) * step
    _, nearest = cKDTree(surface_points).query(points, k=1)
    colors = surface_colors[nearest].astype(np.float32)
    denominator = ndi.gaussian_filter(occupied.astype(np.float32), 0.6)
    temporary = np.zeros(occupied.shape, np.float32)
    for channel in range(3):
        temporary.fill(0)
        temporary[index] = colors[:, channel]
        smoothed = ndi.gaussian_filter(temporary, 0.6)
        colors[:, channel] = smoothed[index] / np.maximum(denominator[index], 1e-8)
    maximum = np.max(colors, axis=1)
    minimum = np.min(colors, axis=1)
    saturation = (maximum - minimum) / np.maximum(maximum, 1e-6)
    hue = np.mod(np.arctan2(np.sqrt(3.0) * (colors[:, 1] - colors[:, 2]),
                            2.0 * colors[:, 0] - colors[:, 1] - colors[:, 2]), 2.0 * np.pi)
    hue_bin = (np.floor((hue + np.pi / 12.0) / (np.pi / 6.0)).astype(np.int32)) % 12
    value_bin = np.minimum((maximum * 3.0).astype(np.int32), 2)
    codes = 4 + 3 * hue_bin + value_bin
    neutral = saturation < 0.22
    codes[neutral] = np.minimum((maximum[neutral] * 4.0).astype(np.int32), 3)
    codes[maximum < 0.12] = 0
    code_volume = np.full(occupied.shape, -1, np.int16)
    code_volume[index] = codes
    components = []
    for code in np.unique(codes):
        labels, number = ndi.label(code_volume == code)
        labels_inside = labels[index]
        sizes = np.bincount(labels_inside, minlength=number + 1)
        areas = np.bincount(labels[surface], minlength=number + 1)
        valid = np.flatnonzero((sizes >= 12) & (areas >= 3))
        for label in valid:
            if label != 0:
                components.append((float(areas[label]), np.flatnonzero(labels_inside == label)))
    components.sort(key=lambda item: -item[0])
    components = components[:min(40, limit - 1)]
    if not components:
        components = [(float(len(surface_points)), np.arange(len(points)))]
    remaining = limit - 1 - len(components)
    mass = np.sqrt(np.asarray([item[0] for item in components], np.float64))
    shares = remaining * mass / np.sum(mass)
    allocation = 1 + np.floor(shares).astype(np.int64)
    extra = limit - 1 - int(np.sum(allocation))
    if extra:
        order = np.argsort(-(shares - np.floor(shares)), kind='mergesort')
        allocation[order[:extra]] += 1
    kernels = []
    raw_weights = []
    for component, number in zip(components, allocation):
        for ids in _partition(component[1], points, int(number)):
            low = np.min(points[ids], axis=0)
            high = np.max(points[ids], axis=0)
            center = (low + high) * 0.5
            axes = 0.72 * (high - low + step) + step
            color = np.clip(np.mean(colors[ids], axis=0), 0.003, 0.997)
            small = np.sort(axes)[:2]
            weight = 1.0 / (small[0] * small[1] + 0.5 * step * step)
            kernels.append((center, axes, color))
            raw_weights.append(weight)
    raw_weights = np.asarray(raw_weights, np.float64)
    raw_weights = np.clip(raw_weights / max(float(np.median(raw_weights)), 1e-12), 0.08, 40.0)
    low = np.min(points, axis=0)
    high = np.max(points, axis=0)
    background = ((low + high) * 0.5, 1.2 * (high - low) + 2.0 * step,
                  np.mean(surface_colors, axis=0), 0.015)
    result = [background]
    result.extend((center, axes, color, float(weight))
                  for (center, axes, color), weight in zip(kernels, raw_weights))
    return result[:limit]


def _write_kernel(weight, bias, row, center, axes):
    # Encoding level 4 is sin(16 * XYZ/10), followed by cosine.
    frequency = 1.6
    coefficient = 1.0 / np.maximum(1.0 - np.cos(frequency * axes), 1e-8)
    weight[row, 27:30] = coefficient * np.sin(frequency * center)
    weight[row, 30:33] = coefficient * np.cos(frequency * center)
    bias[row] = 1.0 - np.sum(coefficient)


def build(images, cameras, intrinsics):
    images = np.asarray(images, dtype=np.uint8)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    result = _empty_weights()
    signed_masks = []
    lower_bounds, upper_bounds = [], []
    for i in range(len(images)):
        mask = np.min(images[i], axis=2) < 250
        mask = ndi.binary_closing(mask, structure=np.ones((3, 3), bool))
        mask = ndi.binary_fill_holes(mask)
        pixels = np.argwhere(mask)
        if not len(pixels):
            return result
        signed_masks.append((ndi.distance_transform_edt(mask) - ndi.distance_transform_edt(~mask)).astype(np.float32))
        v0, u0 = np.min(pixels, axis=0) - 2.0
        v1, u1 = np.max(pixels, axis=0) + 2.0
        corners = []
        for depth in (2.0, 6.0):
            for u in (u0, u1):
                for v in (v0, v1):
                    ray = np.array([(u - intrinsics[i, 0, 2]) / intrinsics[i, 0, 0],
                                    -(v - intrinsics[i, 1, 2]) / intrinsics[i, 1, 1], -1.0])
                    corners.append(cameras[i, :3, 3] + depth * (cameras[i, :3, :3] @ ray))
        corners = np.asarray(corners)
        lower_bounds.append(np.min(corners, axis=0))
        upper_bounds.append(np.max(corners, axis=0))
    lo = np.max(lower_bounds, axis=0)
    hi = np.min(upper_bounds, axis=0)
    if np.any(hi <= lo):
        return result
    coarse, coarse_step = _carve(lo, hi, 64, signed_masks, cameras, intrinsics)
    occupied_cells = np.argwhere(coarse)
    if not len(occupied_cells):
        return result
    fine_lo = lo + (np.min(occupied_cells, axis=0) - 1.0) * coarse_step
    fine_hi = lo + (np.max(occupied_cells, axis=0) + 2.0) * coarse_step
    occupied, step = _carve(fine_lo, fine_hi, 176, signed_masks, cameras, intrinsics)
    occupied = ndi.gaussian_filter(occupied.astype(np.float32), 0.7) >= 0.5
    if not np.any(occupied):
        return result
    surface = occupied & ~ndi.binary_erosion(occupied)
    surface_cells = np.argwhere(surface)
    surface_points = fine_lo + (surface_cells + 0.5) * step
    smooth = ndi.gaussian_filter(occupied.astype(np.float32), 1.1)
    gradients = np.gradient(smooth, step)
    surface_index = tuple(surface_cells.T)
    normals = np.stack([-gradient[surface_index] for gradient in gradients], axis=1).astype(np.float64)
    normals /= np.maximum(np.sqrt(np.sum(normals * normals, axis=1, keepdims=True)), 1e-12)
    colors = _surface_colors(images, cameras, intrinsics, signed_masks, surface_points, normals, step)
    geometry = _geometry(occupied, fine_lo, step, 58)
    color_kernels = _color_kernels(occupied, surface, fine_lo, step, surface_points, colors, 64)
    first_w = result['pts_linears.0.weight']
    first_b = result['pts_linears.0.bias']
    second_w = result['pts_linears.1.weight']
    second_b = result['pts_linears.1.bias']
    density_bound = 0.0
    for j, (center, axes) in enumerate(geometry):
        _write_kernel(first_w, first_b, j, center, axes)
        coefficient = 1000.0 / max(float(np.max(axes)), step)
        second_w[6, j] = coefficient
        density_bound += coefficient
    color_weight_sum = 0.0
    for j, (center, axes, color, weight) in enumerate(color_kernels):
        row = 58 + j
        _write_kernel(first_w, first_b, row, center, axes)
        for channel in range(3):
            second_w[2 * channel, row] = weight * color[channel]
            second_w[2 * channel + 1, row] = weight * (1.0 - color[channel])
        color_weight_sum += weight
    # Six world-coordinate halfspaces suppress periodic copies of the kernels.
    guard_hi = fine_lo + np.asarray(occupied.shape) * step
    guard_scale = (density_bound + 1.0) * 100.0 / step
    for axis in range(3):
        low_row, high_row = 122 + 2 * axis, 123 + 2 * axis
        first_w[low_row, axis] = -10.0
        first_b[low_row] = fine_lo[axis]
        first_w[high_row, axis] = 10.0
        first_b[high_row] = -guard_hi[axis]
        second_w[6, low_row] = -guard_scale
        second_w[6, high_row] = -guard_scale
    epsilon = 1e-5
    second_b[:6] = epsilon
    # Reverse, normalized hinges keep the analytic logarithm spline numerically stable.
    knots = np.geomspace(epsilon, color_weight_sum + 1.0, 22)
    slopes = np.diff(np.log(knots)) / np.diff(knots)
    increments = np.empty(21, np.float64)
    increments[:-1] = knots[1:-1] * (slopes[:-1] - slopes[1:])
    increments[-1] = knots[-1] * slopes[-1]
    third_w = result['pts_linears.2.weight']
    third_b = result['pts_linears.2.bias']
    for group in range(6):
        rows = np.arange(21) + group * 21
        third_w[rows, group] = -1.0 / knots[1:]
        third_b[rows] = 1.0
    third_w[126, 6] = 1.0
    fourth_w = result['pts_linears.3.weight']
    for channel in range(3):
        numerator = slice((2 * channel) * 21, (2 * channel + 1) * 21)
        complement = slice((2 * channel + 1) * 21, (2 * channel + 2) * 21)
        fourth_w[2 * channel, numerator] = -increments
        fourth_w[2 * channel, complement] = increments
        fourth_w[2 * channel + 1, numerator] = increments
        fourth_w[2 * channel + 1, complement] = -increments
    fourth_w[6, 126] = 1.0
    result['alpha_linear.weight'][0, 6] = 1.0
    for j in range(6):
        result['feature_linear.weight'][j, j] = 1.0
        result['views_linears.0.weight'][j, j] = 1.0
    for channel in range(3):
        result['rgb_linear.weight'][channel, 2 * channel] = 1.0
        result['rgb_linear.weight'][channel, 2 * channel + 1] = -1.0
    return result
