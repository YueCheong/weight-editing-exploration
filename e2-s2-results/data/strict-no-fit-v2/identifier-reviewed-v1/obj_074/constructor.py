import numpy as np
import scipy.ndimage as ndi
from scipy.spatial import cKDTree


def _empty_weights():
    w = {}
    for i in range(4):
        w['pts_linears.%d.weight' % i] = np.zeros((128, 63 if i == 0 else 128), np.float32)
        w['pts_linears.%d.bias' % i] = np.zeros(128, np.float32)
    w['alpha_linear.weight'] = np.zeros((1, 128), np.float32)
    w['alpha_linear.bias'] = np.zeros(1, np.float32)
    w['feature_linear.weight'] = np.zeros((128, 128), np.float32)
    w['feature_linear.bias'] = np.zeros(128, np.float32)
    w['views_linears.0.weight'] = np.zeros((64, 155), np.float32)
    w['views_linears.0.bias'] = np.zeros(64, np.float32)
    w['rgb_linear.weight'] = np.zeros((3, 64), np.float32)
    w['rgb_linear.bias'] = np.zeros(3, np.float32)
    return w


def _unit_rows(a):
    return a / np.maximum(np.sqrt(np.sum(a * a, axis=1, keepdims=True)), 1e-12)


def _project(p, camera, intrinsic):
    pc = (p - camera[:3, 3]) @ camera[:3, :3]
    depth = -pc[:, 2]
    den = np.maximum(depth, 1e-10)
    u = intrinsic[0, 0] * pc[:, 0] / den + intrinsic[0, 2]
    v = intrinsic[1, 2] - intrinsic[1, 1] * pc[:, 1] / den
    return u, v, depth


def _silhouettes_and_bounds(images, cameras, intrinsics):
    fields = []
    lower = np.full(3, -np.inf)
    upper = np.full(3, np.inf)
    for i in range(len(images)):
        mask = np.min(images[i], axis=2) < 247
        mask = ndi.binary_closing(mask, structure=np.ones((3, 3), dtype=bool))
        labels, count = ndi.label(mask)
        if count == 0:
            return None
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        mask = labels == np.argmax(sizes)
        mask = ndi.binary_fill_holes(mask)
        field = ndi.distance_transform_edt(mask) - ndi.distance_transform_edt(~mask)
        fields.append(field.astype(np.float32))
        yy, xx = np.nonzero(mask)
        us = np.array([xx.min() - 1.0, xx.max() + 1.0, xx.max() + 1.0, xx.min() - 1.0])
        vs = np.array([yy.min() - 1.0, yy.min() - 1.0, yy.max() + 1.0, yy.max() + 1.0])
        k = intrinsics[i]
        rays = np.column_stack(((us - k[0, 2]) / k[0, 0], -(vs - k[1, 2]) / k[1, 1], -np.ones(4)))
        rays = rays @ cameras[i, :3, :3].T
        vertices = cameras[i, None, None, :3, 3] + np.array([2.0, 6.0])[:, None, None] * rays[None, :, :]
        vertices = vertices.reshape(-1, 3)
        lower = np.maximum(lower, vertices.min(axis=0))
        upper = np.minimum(upper, vertices.max(axis=0))
    if np.any(upper <= lower) or not np.all(np.isfinite(lower + upper)):
        return None
    return fields, lower, upper


def _support_hull(fields, cameras, intrinsics, lower, upper):
    span = upper - lower
    spacing = span.max() / 176.0
    counts = np.maximum(24, np.ceil(span / spacing).astype(np.int64))
    steps = span / counts
    axes = [lower[a] + (np.arange(counts[a]) + 0.5) * steps[a] for a in range(3)]
    p = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1, 3)
    for i, field in enumerate(fields):
        u, v, depth = _project(p, cameras[i], intrinsics[i])
        signed = ndi.map_coordinates(field, np.vstack((v, u)), order=1, mode='constant', cval=-1000.0, prefilter=False)
        keep = (signed >= -0.35) & (depth >= 2.0) & (depth <= 6.0)
        p = p[keep]
        if len(p) == 0:
            return None
    j = np.arange(76, dtype=np.float64)
    z = 1.0 - 2.0 * (j + 0.5) / 76.0
    angle = j * (np.pi * (3.0 - np.sqrt(5.0)))
    radius = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    sphere = np.column_stack((radius * np.cos(angle), radius * np.sin(angle), z))
    normals = np.vstack((np.eye(3), -np.eye(3), sphere))
    support = np.full(82, -np.inf)
    for start in range(0, len(p), 32768):
        support = np.maximum(support, np.max(p[start:start + 32768] @ normals.T, axis=0))
    support += 0.5 * (np.abs(normals) @ steps)
    return normals, support, steps


def _x_sections(yz, normals, support):
    remainder = support[None, :] - yz[:, 0, None] * normals[None, :, 1] - yz[:, 1, None] * normals[None, :, 2]
    positive = normals[:, 0] > 1e-10
    negative = normals[:, 0] < -1e-10
    parallel = ~(positive | negative)
    right = np.min(remainder[:, positive] / normals[None, positive, 0], axis=1)
    left = np.max(remainder[:, negative] / normals[None, negative, 0], axis=1)
    valid = right >= left
    if np.any(parallel):
        valid &= np.all(remainder[:, parallel] >= -1e-8, axis=1)
    return left, right, valid


def _chart_geometry(normals, support, steps):
    lower = -support[3:6]
    upper = support[:3]
    sy = (upper[1] - lower[1]) / 12.0
    sz = (upper[2] - lower[2]) / 8.0
    j, k = np.meshgrid(np.arange(13), np.arange(9), indexing='ij')
    coarse = np.column_stack((lower[1] + sy * j.ravel(), lower[2] + sz * k.ravel()))
    j, k = np.meshgrid(np.arange(12) + 0.5, np.arange(8) + 0.5, indexing='ij')
    centers = np.column_stack((lower[1] + sy * j.ravel(), lower[2] + sz * k.ravel()))
    queries = np.vstack((coarse, centers))
    left, right, valid = _x_sections(queries, normals, support)
    width_floor = 0.5 * steps.max()
    valid &= (right - left) >= width_floor
    if not np.all(valid):
        yy, zz = np.meshgrid(np.linspace(lower[1], upper[1], 193), np.linspace(lower[2], upper[2], 129), indexing='ij')
        dense = np.column_stack((yy.ravel(), zz.ravel()))
        dl, dr, good = _x_sections(dense, normals, support)
        good &= (dr - dl) >= width_floor
        if not np.any(good):
            return None
        available = dense[good]
        nearest = cKDTree(available).query(queries[~valid], k=1)[1]
        queries[~valid] = available[nearest]
        left, right, valid = _x_sections(queries, normals, support)
    plus = np.column_stack((right, queries))
    minus = np.column_stack((left, queries))
    points = np.vstack((plus, minus))
    slack = np.maximum(support[None, :] - points @ normals.T, 0.0)
    normal_scale = max(1.2 * steps.max(), 1e-5)
    face_weights = np.exp(-np.minimum(slack / normal_scale, 80.0))
    surface_normals = _unit_rows(face_weights @ normals)
    middle = 0.5 * (left + right)
    return lower, upper, sy, sz, points, surface_normals, middle


def _surface_colors(points, surface_normals, normals, support, steps, images, cameras, intrinsics, fields):
    number = len(points)
    samples = np.zeros((len(images), number, 3), dtype=np.float64)
    weights = np.zeros((len(images), number), dtype=np.float64)
    visibility_tolerance = max(1.5 * steps.max(), 0.008)
    for i in range(len(images)):
        origin = cameras[i, :3, 3]
        outward = origin - points
        distance = np.maximum(np.sqrt(np.sum(outward * outward, axis=1)), 1e-10)
        facing = np.maximum(np.sum(outward * surface_normals, axis=1) / distance, 0.0)
        denominator = (points - origin) @ normals.T
        numerator = support - origin @ normals.T
        entering = denominator < -1e-10
        safe_denominator = np.where(entering, denominator, -1.0)
        times = np.where(entering, numerator[None, :] / safe_denominator, -1e10)
        entry = np.max(times, axis=1)
        gap = (1.0 - entry) * distance
        visible = (gap <= visibility_tolerance) & (gap >= -visibility_tolerance)
        u, v, depth = _project(points, cameras[i], intrinsics[i])
        coordinates = np.vstack((v, u))
        edge = ndi.map_coordinates(fields[i], coordinates, order=1, mode='constant', cval=-1000.0, prefilter=False)
        quality = np.clip((edge - 1.0) / 4.0, 0.0, 1.0)
        weights[i] = facing ** 8 * quality ** 2 * visible * (depth >= 2.0) * (depth <= 6.0)
        if np.any(weights[i] > 0.0):
            rgb = ndi.gaussian_filter(images[i].astype(np.float64) / 255.0, sigma=(0.7, 0.7, 0.0), mode='nearest')
            for c in range(3):
                samples[i, :, c] = ndi.map_coordinates(rgb[:, :, c], coordinates, order=1, mode='constant', cval=1.0, prefilter=False)
    totals = weights.sum(axis=0)
    reliable = (totals > 1e-8) & (weights.max(axis=0) > 1e-5)
    colors = np.zeros((number, 3), dtype=np.float64)
    columns = np.arange(number)
    for c in range(3):
        order = np.argsort(samples[:, :, c], axis=0, kind='mergesort')
        sorted_values = np.take_along_axis(samples[:, :, c], order, axis=0)
        sorted_weights = np.take_along_axis(weights, order, axis=0)
        cumulative = np.cumsum(sorted_weights, axis=0)
        median_index = np.argmax(cumulative >= 0.5 * totals[None, :], axis=0)
        colors[:, c] = sorted_values[median_index, columns]
    if np.any(reliable):
        missing = ~reliable
        if np.any(missing):
            known_points = points[reliable]
            known_colors = colors[reliable]
            count = min(4, len(known_points))
            distance, index = cKDTree(known_points).query(points[missing], k=count)
            if count == 1:
                colors[missing] = known_colors[index]
            else:
                interpolation = 1.0 / np.maximum(distance, 1e-6) ** 2
                interpolation /= interpolation.sum(axis=1, keepdims=True)
                colors[missing] = np.sum(known_colors[index] * interpolation[:, :, None], axis=1)
    else:
        observed = []
        for i, field in enumerate(fields):
            foreground = field > 2.0
            if np.any(foreground):
                observed.append(np.median(images[i][foreground], axis=0) / 255.0)
        fallback = np.median(np.asarray(observed), axis=0) if observed else np.full(3, 0.5)
        colors[:] = fallback
    return np.clip(colors, 0.008, 0.992)


def build(images, cameras, intrinsics):
    images = np.asarray(images, dtype=np.uint8)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    weights = _empty_weights()
    silhouette_data = _silhouettes_and_bounds(images, cameras, intrinsics)
    if silhouette_data is None:
        return weights
    fields, lower, upper = silhouette_data
    hull = _support_hull(fields, cameras, intrinsics, lower, upper)
    if hull is None:
        return weights
    normals, support, steps = hull
    chart = _chart_geometry(normals, support, steps)
    if chart is None:
        return weights
    lower, upper, sy, sz, points, surface_normals, middle = chart
    colors = _surface_colors(points, surface_normals, normals, support, steps, images, cameras, intrinsics, fields)
    log_colors = np.log(colors / (1.0 - colors))
    nodal = np.concatenate((log_colors[:213], log_colors[213:]), axis=1)
    coarse = nodal[:117]
    coarse_grid = coarse.reshape(13, 9, 6)
    # These are the exact coefficients of a fixed, center-refined triangulation.
    center_coefficients = nodal[117:] - 0.5 * (coarse_grid[:-1, :-1] + coarse_grid[1:, 1:]).reshape(96, 6)
    middle_grid = middle[:117].reshape(13, 9)
    middle_coefficients = middle[117:] - 0.5 * (middle_grid[:-1, :-1] + middle_grid[1:, 1:]).ravel()
    matrices = [weights['pts_linears.%d.weight' % i] for i in range(4)]
    biases = [weights['pts_linears.%d.bias' % i] for i in range(4)]
    a0, a1, a2, a3 = matrices
    b0, b1, b2, b3 = biases

    # Only the raw q = XYZ/10 channels are needed; all Fourier weights remain zero.
    shell = max(0.012, 1.5 * steps.max())
    density = 160.0
    a0[:82, :3] = 10.0 * normals
    b0[:82] = shell - support
    for j in range(13):
        a0[82 + j, 1] = 10.0 / sy
        b0[82 + j] = -lower[1] / sy - j
    for k in range(9):
        a0[95 + k, 2] = 10.0 / sz
        b0[95 + k] = -lower[2] / sz - k
    for index, difference in enumerate(range(-8, 13)):
        row = 104 + index
        a0[row, 1] = 10.0 / sy
        a0[row, 2] = -10.0 / sz
        b0[row] = -lower[1] / sy + lower[2] / sz - difference
    a0[125, 1] = 10.0 / sy
    b0[125] = 1.0 - lower[1] / sy
    a0[126, 2] = 10.0 / sz
    b0[126] = 1.0 - lower[2] / sz
    a0[127, 0] = 10.0
    b0[127] = 1.0 - lower[0]

    # Triangular nodal hats: ReLU(1+A-ReLU(A)-ReLU(B)-ReLU(A-B)).
    for j in range(13):
        for k in range(9):
            row = 9 * j + k
            a1[row, 125] = 1.0
            a1[row, 82 + j] = -1.0
            a1[row, 95 + k] = -1.0
            a1[row, 104 + j - k + 8] = -1.0
            b1[row] = -j
    a1[117, :82] = -density / shell
    b1[117] = density
    a1[118, 125] = 1.0
    a1[119, 126] = 1.0
    a1[120, 127] = 1.0

    color_shift = 8.0
    middle_shift = 1.0 + max(abs(lower[0]), abs(upper[0]))
    a2[:6, :117] = coarse.T
    b2[:6] = color_shift
    a2[6, :117] = middle[:117]
    b2[6] = middle_shift
    a2[7, 120] = 1.0
    a2[8, 118] = 1.0
    a2[9, 117] = 1.0
    for index, total in enumerate(range(1, 20)):
        row = 10 + index
        a2[row, 118] = 1.0
        a2[row, 119] = 1.0
        b2[row] = -total - 2.0
    for index, difference in enumerate(range(-7, 12)):
        row = 29 + index
        a2[row, 118] = 1.0
        a2[row, 119] = -1.0
        b2[row] = -difference

    # Square pyramids refine each coarse diagonal at its midpoint.
    for j in range(12):
        for k in range(8):
            row = 8 * j + k
            total = j + k + 1
            difference = j - k
            a3[row, 8] = 2.0
            a3[row, 10 + total - 1] = -2.0
            a3[row, 29 + difference + 7] = -2.0
            b3[row] = -2.0 * j - 2.0
    for c in range(6):
        a3[96 + c, c] = 1.0
    a3[102, 6] = 1.0
    a3[103, 7] = 1.0
    a3[104, 9] = 1.0
    weights['alpha_linear.weight'][0, 104] = 1.0

    feature = weights['feature_linear.weight']
    feature_bias = weights['feature_linear.bias']
    for c in range(6):
        feature[c, :96] = center_coefficients[:, c]
        feature[c, 96 + c] = 1.0
        feature_bias[c] = -color_shift
    feature[6, :96] = middle_coefficients
    feature[6, 102] = 1.0
    feature_bias[6] = -middle_shift
    feature[7, 103] = 1.0
    feature_bias[7] = lower[0] - 1.0

    # Select the corresponding x-facing chart, blending narrowly at their seam.
    view = weights['views_linears.0.weight']
    view_bias = weights['views_linears.0.bias']
    rgb = weights['rgb_linear.weight']
    rgb_bias = weights['rgb_linear.bias']
    gate = 64.0 / max(upper[0] - lower[0], 1e-6)
    for c in range(3):
        base, positive, negative = 3 * c, 3 * c + 1, 3 * c + 2
        view[base, 3 + c] = 1.0
        view_bias[base] = color_shift
        view[positive, c] = 1.0
        view[positive, 3 + c] = -1.0
        view[negative, c] = -1.0
        view[negative, 3 + c] = 1.0
        for row in (positive, negative):
            view[row, 7] = gate
            view[row, 6] = -gate
        rgb[c, base] = 1.0
        rgb[c, positive] = 0.5
        rgb[c, negative] = -0.5
        rgb_bias[c] = -color_shift
    return weights
