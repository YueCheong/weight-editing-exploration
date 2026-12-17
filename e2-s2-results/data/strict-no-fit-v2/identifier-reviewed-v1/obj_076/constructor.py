import numpy as np
import scipy.ndimage as ndi
import math


def _empty_network():
    out = {}
    for i in range(4):
        out['pts_linears.%d.weight' % i] = np.zeros((128, 63 if i == 0 else 128), dtype=np.float32)
        out['pts_linears.%d.bias' % i] = np.zeros(128, dtype=np.float32)
    for name, shape in [('alpha_linear', (1, 128)), ('feature_linear', (128, 128)), ('views_linears.0', (64, 155)), ('rgb_linear', (3, 64))]:
        out[name + '.weight'] = np.zeros(shape, dtype=np.float32)
        out[name + '.bias'] = np.zeros(shape[0], dtype=np.float32)
    return out


def _foreground(im):
    border = np.concatenate((im[0], im[-1], im[:, 0], im[:, -1]), axis=0)
    bg = np.median(border.astype(np.float32), axis=0)
    mask = np.max(np.abs(im.astype(np.float32) - bg), axis=2) > 10.0
    mask = ndi.binary_closing(mask, structure=np.ones((3, 3), dtype=bool))
    lab, number = ndi.label(mask)
    if number:
        count = np.bincount(lab.ravel())
        keep = count >= max(4, int(np.max(count[1:]) // 4000))
        keep[0] = False
        mask = keep[lab]
    signed = (ndi.distance_transform_edt(mask) - ndi.distance_transform_edt(~mask)).astype(np.float32)
    return mask, signed


def _grid(lo, hi, resolution):
    step = float(np.max(hi - lo)) / float(resolution)
    shape = np.maximum(2, np.ceil((hi - lo) / step).astype(np.int64))
    axes = [lo[j] + (np.arange(int(shape[j]), dtype=np.float64) + 0.5) * step for j in range(3)]
    mesh = np.meshgrid(*axes, indexing='ij')
    points = np.stack([a.ravel() for a in mesh], axis=1)
    return points, tuple(int(x) for x in shape), step


def _project(points, camera, intrinsic):
    # Row-vector form of R.T @ (point - translation).
    pc = (points - camera[:3, 3]) @ camera[:3, :3]
    depth = -pc[:, 2]
    safe = np.maximum(depth, 1.0e-9)
    u = intrinsic[0, 2] + intrinsic[0, 0] * pc[:, 0] / safe
    v = intrinsic[1, 2] - intrinsic[1, 1] * pc[:, 1] / safe
    return u, v, depth


def _carve(points, step, coarse, cameras, intrinsics, distances):
    alive = np.arange(len(points), dtype=np.int64)
    for camera, intrinsic, distance in zip(cameras, intrinsics, distances):
        if not len(alive):
            break
        u, v, depth = _project(points[alive], camera, intrinsic)
        h, w = distance.shape
        inside = (u >= 0) & (u <= w - 1) & (v >= 0) & (v <= h - 1)
        pad = 0.9 * step if coarse else 0.0
        inside &= (depth >= 2.0 - pad) & (depth <= 6.0 + pad)
        sd = ndi.map_coordinates(distance, [v, u], order=1, mode='constant', cval=-1.0e6, prefilter=False)
        tolerance = 0.65
        if coarse:
            tolerance = tolerance + 0.9 * step * max(intrinsic[0, 0], intrinsic[1, 1]) / np.maximum(depth, 2.0)
        alive = alive[inside & (sd >= -tolerance)]
    return alive


def _partition(points, surface, step, budget):
    labels = np.empty(len(points), dtype=np.int32)
    leaves = []
    mass = 0.12 + surface.astype(np.float64)

    def split(indices, count):
        count = min(int(count), len(indices))
        block = points[indices]
        lo = block.min(axis=0)
        hi = block.max(axis=0)
        if count <= 1 or len(indices) <= 1:
            labels[indices] = len(leaves)
            leaves.append((0.5 * (lo + hi), 0.5 * (hi - lo + step)))
            return
        axis = int(np.argmax(hi - lo))
        middle = 0.5 * (lo[axis] + hi[axis])
        side = block[:, axis] <= middle
        left = indices[side]
        right = indices[~side]
        if not len(left) or not len(right):
            labels[indices] = len(leaves)
            leaves.append((0.5 * (lo + hi), 0.5 * (hi - lo + step)))
            return
        ml = float(np.sum(mass[left]))
        mr = float(np.sum(mass[right]))
        proposed = int(math.floor(count * ml / (ml + mr) + 0.5))
        nl = max(1, count - len(right), min(count - 1, len(left), proposed))
        split(left, nl)
        split(right, count - nl)

    split(np.arange(len(points), dtype=np.int64), budget)
    centers = np.stack([x[0] for x in leaves])
    halves = np.stack([x[1] for x in leaves])
    return centers, halves, labels


def _sample_rgb(im, u, v):
    h, w = im.shape[:2]
    u = np.clip(u, 0.0, w - 1.000001)
    v = np.clip(v, 0.0, h - 1.000001)
    x = np.floor(u).astype(np.int64)
    y = np.floor(v).astype(np.int64)
    a = (u - x)[:, None]
    b = (v - y)[:, None]
    return ((1 - a) * (1 - b) * im[y, x].astype(np.float64)
            + a * (1 - b) * im[y, x + 1].astype(np.float64)
            + (1 - a) * b * im[y + 1, x].astype(np.float64)
            + a * b * im[y + 1, x + 1].astype(np.float64)) / 255.0


def _colors(points, normals, leaf_ids, leaf_count, step, images, cameras, intrinsics, distances, base):
    accum = np.zeros((len(points), 3), dtype=np.float64)
    total = np.zeros(len(points), dtype=np.float64)
    for im, camera, intrinsic, distance in zip(images, cameras, intrinsics, distances):
        h, w = im.shape[:2]
        u, v, depth = _project(points, camera, intrinsic)
        valid = (u >= 0) & (u <= w - 1) & (v >= 0) & (v <= h - 1) & (depth >= 2.0) & (depth <= 6.0)
        ix = np.clip(np.rint(u), 0, w - 1).astype(np.int64)
        iy = np.clip(np.rint(v), 0, h - 1).astype(np.int64)
        pixel = iy * w + ix
        front_depth = np.full(h * w, np.inf, dtype=np.float64)
        np.minimum.at(front_depth, pixel[valid], depth[valid])
        front_depth = ndi.minimum_filter(front_depth.reshape(h, w), size=3, mode='constant', cval=np.inf).ravel()
        visible = valid & (depth <= front_depth[pixel] + 2.1 * step)
        sd = ndi.map_coordinates(distance, [v, u], order=1, mode='constant', cval=-1000.0, prefilter=False)
        toward = camera[:3, 3] - points
        length = np.sqrt(np.sum(toward * toward, axis=1))
        facing = np.sum(normals * toward, axis=1) / np.maximum(length, 1.0e-12)
        weight = (0.03 + np.maximum(facing, 0.0) ** 2) * np.clip((sd - 0.5) / 2.0, 0.0, 1.0)
        weight *= visible
        accum += weight[:, None] * _sample_rgb(im, u, v)
        total += weight
    observed = total > 1.0e-8
    colors = np.tile(base, (leaf_count, 1))
    if np.any(observed):
        point_colors = accum[observed] / total[observed, None]
        ids = leaf_ids[observed]
        count = np.bincount(ids, minlength=leaf_count).astype(np.float64)
        good = count > 0
        for channel in range(3):
            values = np.bincount(ids, weights=point_colors[:, channel], minlength=leaf_count)
            colors[good, channel] = values[good] / count[good]
    return np.clip(colors, 0.015, 0.985)


def _add_cos(row, axis, level, amplitude, phase):
    row[3 + 6 * level + axis] += amplitude * math.sin(phase)
    row[6 + 6 * level + axis] += amplitude * math.cos(phase)


def build(images, cameras, intrinsics):
    images = np.asarray(images, dtype=np.uint8)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    network = _empty_network()
    masks, distances, color_samples = [], [], []
    for im in images:
        mask, signed = _foreground(im)
        masks.append(mask)
        distances.append(signed)
        pixels = im[mask]
        if len(pixels):
            color_samples.append(pixels[::max(1, len(pixels) // 2000)])
    if not color_samples or any(not np.any(m) for m in masks):
        return network
    base = np.median(np.concatenate(color_samples, axis=0), axis=0) / 255.0

    # Conservative intersections of world-space frustum bounding boxes.
    lo = np.full(3, -np.inf, dtype=np.float64)
    hi = np.full(3, np.inf, dtype=np.float64)
    for mask, camera, intrinsic in zip(masks, cameras, intrinsics):
        yy, xx = np.nonzero(mask)
        h, w = mask.shape
        x0, x1 = max(0, int(xx.min()) - 2), min(w - 1, int(xx.max()) + 2)
        y0, y1 = max(0, int(yy.min()) - 2), min(h - 1, int(yy.max()) + 2)
        corners = np.array([[x0, y0], [x0, y1], [x1, y0], [x1, y1]], dtype=np.float64)
        local = np.stack(((corners[:, 0] - intrinsic[0, 2]) / intrinsic[0, 0],
                          -(corners[:, 1] - intrinsic[1, 2]) / intrinsic[1, 1],
                          -np.ones(4)), axis=1)
        directions = local @ camera[:3, :3].T
        vertices = np.concatenate((camera[:3, 3] + 2.0 * directions,
                                   camera[:3, 3] + 6.0 * directions), axis=0)
        lo = np.maximum(lo, vertices.min(axis=0))
        hi = np.minimum(hi, vertices.max(axis=0))
    if not np.all(np.isfinite(lo)) or np.any(hi <= lo):
        return network

    coarse_points, coarse_shape, coarse_step = _grid(lo, hi, 72)
    coarse_ids = _carve(coarse_points, coarse_step, True, cameras, intrinsics, distances)
    if not len(coarse_ids):
        return network
    survivors = coarse_points[coarse_ids]
    fine_lo = np.maximum(lo, survivors.min(axis=0) - 1.5 * coarse_step)
    fine_hi = np.minimum(hi, survivors.max(axis=0) + 1.5 * coarse_step)
    del coarse_points, survivors
    if np.any(fine_hi <= fine_lo):
        return network
    grid, shape, step = _grid(fine_lo, fine_hi, 176)
    occupied_ids = _carve(grid, step, False, cameras, intrinsics, distances)
    if not len(occupied_ids):
        return network
    occupancy = np.zeros(shape, dtype=bool)
    occupancy.ravel()[occupied_ids] = True
    components, number = ndi.label(occupancy)
    if number:
        counts = np.bincount(components.ravel())
        keep = counts >= 8
        keep[0] = False
        occupancy = keep[components]
    occupied_ids = np.flatnonzero(occupancy.ravel())
    if not len(occupied_ids):
        return network
    points = grid[occupied_ids]
    del grid, components
    surface_grid = occupancy & ~ndi.binary_erosion(occupancy, structure=ndi.generate_binary_structure(3, 1))
    surface = surface_grid.ravel()[occupied_ids]
    surface_indices = np.flatnonzero(surface)
    smooth = ndi.gaussian_filter(occupancy.astype(np.float32), sigma=1.0)
    gradients = np.gradient(smooth, step)
    normals = -np.stack([g.ravel()[occupied_ids[surface_indices]] for g in gradients], axis=1).astype(np.float64)
    normals /= np.maximum(np.sqrt(np.sum(normals * normals, axis=1, keepdims=True)), 1.0e-12)
    del smooth, gradients, surface_grid, occupancy

    centers, halves, labels = _partition(points, surface, step, 112)
    count = len(centers)
    colors = _colors(points[surface_indices], normals, labels[surface_indices], count,
                     step, images, cameras, intrinsics, distances, base)
    world_lo = points.min(axis=0) - 0.5 * step
    world_hi = points.max(axis=0) + 0.5 * step

    # Six axis bounds and 36 fixed sphere directions define supporting planes.
    plane_normals = [v for v in np.eye(3)] + [v for v in -np.eye(3)]
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    for j in range(36):
        z = 1.0 - 2.0 * (j + 0.5) / 36.0
        radial = math.sqrt(max(0.0, 1.0 - z * z))
        angle = j * golden_angle
        plane_normals.append(np.array([radial * math.cos(angle), radial * math.sin(angle), z]))
    plane_normals = np.asarray(plane_normals, dtype=np.float64)
    supports = np.array([np.max(points @ n) + 0.5 * step * np.sum(np.abs(n)) for n in plane_normals])
    del points

    w0 = np.zeros((128, 63), dtype=np.float64)
    b0 = np.zeros(128, dtype=np.float64)
    radii = np.empty((count, 3), dtype=np.float64)
    for i in range(count):
        b0[i] = 1.0
        for axis in range(3):
            half = max(float(halves[i, axis]), 0.5 * step)
            center = float(centers[i, axis])
            reach = max(abs(world_lo[axis] - center), abs(world_hi[axis] - center)) + step
            limit = min(1.0 / half, 1.9 * math.pi / (reach + 2.0 * half))
            level = int(np.clip(math.floor(math.log2(max(10.0 * limit, 1.0e-12))), 0, 8))
            omega = (2.0 ** level) / 10.0
            phase = omega * center
            fourth = omega * half * (3.0 ** 0.25) >= 0.12
            factor = math.sqrt(3.0) if fourth else 3.0
            denominator = min(1.99, 1.015 * factor * (1.0 - math.cos(omega * half)))
            denominator = max(denominator, 1.0e-12)
            radii[i, axis] = math.acos(np.clip(1.0 - denominator, -1.0, 1.0)) / omega
            if fourth:
                scale = 1.0 / (denominator * denominator)
                b0[i] -= 1.5 * scale
                _add_cos(w0[i], axis, level, 2.0 * scale, phase)
                _add_cos(w0[i], axis, level + 1, -0.5 * scale, 2.0 * phase)
            else:
                scale = 1.0 / denominator
                b0[i] -= scale
                _add_cos(w0[i], axis, level, scale, phase)

    coordinate_offset = 1.0 - world_lo
    for axis in range(3):
        w0[112 + axis, axis] = 10.0
        b0[112 + axis] = coordinate_offset[axis]
    for j in range(13):
        w0[115 + j, :3] = 10.0 * plane_normals[j]
        b0[115 + j] = -supports[j]
    network['pts_linears.0.weight'][:] = w0
    network['pts_linears.0.bias'][:] = b0

    gain = 10.0 / step
    for layer in (1, 2, 3):
        weight = network['pts_linears.%d.weight' % layer]
        bias = network['pts_linears.%d.bias' % layer]
        for i in range(count):
            weight[i, i] = 1.0
        if layer == 1:
            weight[:count, 115:128] = -gain
            for axis in range(3):
                weight[112 + axis, 112 + axis] = 1.0
            for j in range(13):
                n = plane_normals[13 + j]
                weight[115 + j, 112:115] = n
                bias[115 + j] = -supports[13 + j] - np.dot(n, coordinate_offset)
        elif layer == 2:
            weight[:count, 115:128] = -gain
            for j in range(16):
                n = plane_normals[26 + j]
                weight[112 + j, 112:115] = n
                bias[112 + j] = -supports[26 + j] - np.dot(n, coordinate_offset)
        else:
            weight[:count, 112:128] = -gain

    network['alpha_linear.weight'][0, :count] = 24.0 / np.maximum(np.min(radii, axis=1), 0.75 * step)
    feature = network['feature_linear.weight']
    for channel in range(3):
        feature[2 * channel, :count] = colors[:, channel]
        feature[2 * channel + 1, :count] = 1.0 - colors[:, channel]

    # sigmoid(log(sum(h*c)) - log(sum(h*(1-c)))) gives normalized RGB.
    # The logarithm is a fixed analytic interpolant, independent of the data.
    knots = np.geomspace(0.015, 12.0, 11)
    slopes = np.diff(np.log(knots)) / np.diff(knots)
    hinge_coefficients = np.concatenate(([slopes[0]], np.diff(slopes)))
    hinge_locations = np.concatenate(([0.0], knots[1:-1]))
    view_weight = network['views_linears.0.weight']
    view_bias = network['views_linears.0.bias']
    rgb_weight = network['rgb_linear.weight']
    for feature_index in range(6):
        channel = feature_index // 2
        sign = 1.0 if feature_index % 2 == 0 else -1.0
        for j in range(10):
            neuron = 10 * feature_index + j
            view_weight[neuron, feature_index] = 1.0
            view_bias[neuron] = -hinge_locations[j]
            rgb_weight[channel, neuron] = sign * hinge_coefficients[j]
    return network
