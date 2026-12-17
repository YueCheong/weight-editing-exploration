import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree


def _project(p, camera, intrinsic):
    a = (p - camera[:3, 3]) @ camera[:3, :3]
    depth = -a[:, 2]
    safe = np.maximum(depth, 1e-12)
    u = intrinsic[0, 0] * a[:, 0] / safe + intrinsic[0, 2]
    v = intrinsic[1, 2] - intrinsic[1, 1] * a[:, 1] / safe
    return u, v, depth


def _sample(a, u, v):
    h, w = a.shape[:2]
    u = np.clip(u, 0.0, w - 1.000001)
    v = np.clip(v, 0.0, h - 1.000001)
    x = np.floor(u).astype(np.int64)
    y = np.floor(v).astype(np.int64)
    dx, dy = u - x, v - y
    if a.ndim == 3:
        dx, dy = dx[:, None], dy[:, None]
    return ((1.0 - dx) * (1.0 - dy) * a[y, x]
            + dx * (1.0 - dy) * a[y, x + 1]
            + (1.0 - dx) * dy * a[y + 1, x]
            + dx * dy * a[y + 1, x + 1])


def _foreground(im):
    a = im.astype(np.float32)
    border = np.concatenate((a[:3].reshape(-1, 3), a[-3:].reshape(-1, 3),
                             a[:, :3].reshape(-1, 3), a[:, -3:].reshape(-1, 3)))
    bg = np.median(border, axis=0)
    noise = np.percentile(np.max(np.abs(border - bg), axis=1), 99)
    threshold = max(8.0, float(noise) + 4.0)
    mask = np.max(np.abs(a - bg), axis=2) > threshold
    mask = ndimage.binary_closing(mask, structure=np.ones((3, 3), dtype=bool))
    labels, count = ndimage.label(mask)
    if count == 0:
        raise ValueError('No foreground could be separated from the image border.')
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    mask = labels == int(np.argmax(sizes))
    return ndimage.binary_fill_holes(mask)


def _carve(lo, hi, n, cameras, intrinsics, distances):
    axes = [np.linspace(lo[k], hi[k], n) for k in range(3)]
    points = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1, 3)
    live = np.arange(len(points), dtype=np.int64)
    for camera, intrinsic, sdf in zip(cameras, intrinsics, distances):
        survivors = []
        for start in range(0, len(live), 65536):
            ids = live[start:start + 65536]
            u, v, depth = _project(points[ids], camera, intrinsic)
            good = ((depth >= 2.0) & (depth <= 6.0)
                    & (u >= 0) & (u < sdf.shape[1] - 1)
                    & (v >= 0) & (v < sdf.shape[0] - 1))
            good &= _sample(sdf, u, v) >= -0.6
            survivors.append(ids[good])
        if not survivors:
            raise ValueError('Empty visual hull.')
        live = np.concatenate(survivors)
        if len(live) == 0:
            raise ValueError('Empty visual hull.')
    occupancy = np.zeros(n * n * n, dtype=bool)
    occupancy[live] = True
    return points, occupancy.reshape(n, n, n), axes


def _surface_colors(points, normals, cameras, intrinsics, images, distances, step):
    accum = np.zeros((len(points), 3), dtype=np.float64)
    mass = np.zeros(len(points), dtype=np.float64)
    for camera, intrinsic, im, sdf in zip(cameras, intrinsics, images, distances):
        u, v, depth = _project(points, camera, intrinsic)
        h, w = im.shape[:2]
        valid = ((depth > 0) & (u >= 0) & (u <= w - 1)
                 & (v >= 0) & (v <= h - 1))
        ix = np.clip(np.rint(u).astype(np.int64), 0, w - 1)
        iy = np.clip(np.rint(v).astype(np.int64), 0, h - 1)
        front = np.full((h, w), np.inf, dtype=np.float64)
        np.minimum.at(front, (iy[valid], ix[valid]), depth[valid])
        front = ndimage.minimum_filter(front, size=3, mode='constant', cval=np.inf)
        valid &= depth <= front[iy, ix] + 3.0 * step
        valid &= _sample(sdf, u, v) > 1.0
        to_camera = camera[:3, 3] - points
        to_camera /= np.maximum(np.sqrt(np.sum(to_camera ** 2, axis=1))[:, None], 1e-12)
        facing = np.maximum(np.sum(normals * to_camera, axis=1), 0.0)
        weight = facing ** 4 * valid
        rgb = ndimage.gaussian_filter(im.astype(np.float32) / 255.0,
                                      sigma=(0.55, 0.55, 0.0))
        values = _sample(rgb, u, v)
        accum += weight[:, None] * values
        mass += weight
    observed = mass > 1e-8
    if not np.any(observed):
        raise ValueError('No visible surface color samples.')
    colors = accum / np.maximum(mass[:, None], 1e-12)
    if np.any(~observed):
        tree = cKDTree(points[observed])
        _, ids = tree.query(points[~observed], k=1)
        colors[~observed] = colors[observed][ids]
    return np.clip(colors, 0.0, 1.0), observed


def _directions(rings):
    result = []
    for ring, (z, count) in enumerate(rings):
        radius = np.sqrt(1.0 - z * z)
        for j in range(count):
            angle = 2.0 * np.pi * (j + 0.5 * (ring % 2)) / count
            result.append((radius * np.cos(angle), radius * np.sin(angle), z))
    result.extend(((0.0, 0.0, -1.0), (0.0, 0.0, 1.0)))
    return np.asarray(result, dtype=np.float64)


def _supports(points, normals, spacing):
    support = np.full(len(normals), -np.inf)
    for start in range(0, len(points), 8192):
        support = np.maximum(support, np.max(points[start:start + 8192] @ normals.T, axis=0))
    return support + 0.25 * (np.abs(normals) @ spacing)


def _logit(rgb):
    rgb = np.clip(rgb, 0.006, 0.994)
    return np.log(rgb / (1.0 - rgb))


def _profile(z, knots, values):
    z = np.asarray(z)
    return np.stack([np.interp(z, knots, values[:, c]) for c in range(3)], axis=-1)


def _pool(tree, values, queries, k, epsilon):
    k = min(k, len(values))
    distance, index = tree.query(queries, k=k)
    if k == 1:
        distance, index = distance[:, None], index[:, None]
    weights = 1.0 / (distance + epsilon) ** 2
    return np.sum(values[index] * weights[:, :, None], axis=1) / np.sum(weights, axis=1)[:, None]


def build(images, cameras, intrinsics):
    images = np.asarray(images)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    if images.ndim != 4 or images.shape[1:] != (400, 400, 3):
        raise ValueError('Expected images with shape (V,400,400,3).')
    views = len(images)
    if views == 0 or cameras.shape != (views, 4, 4) or intrinsics.shape != (views, 3, 3):
        raise ValueError('Inconsistent camera metadata.')

    # Foreground cones supply world-coordinate bounds, without a camera solve.
    distances = []
    lo = np.full(3, -np.inf)
    hi = np.full(3, np.inf)
    for im, camera, intrinsic in zip(images, cameras, intrinsics):
        mask = _foreground(im)
        sdf = (ndimage.distance_transform_edt(mask)
               - ndimage.distance_transform_edt(~mask)).astype(np.float32)
        distances.append(sdf)
        yy, xx = np.nonzero(mask)
        x0, x1 = float(xx.min()) - 1.0, float(xx.max()) + 1.0
        y0, y1 = float(yy.min()) - 1.0, float(yy.max()) + 1.0
        pixels = np.array(((x0, y0), (x0, y1), (x1, y0), (x1, y1)))
        rays = np.column_stack(((pixels[:, 0] - intrinsic[0, 2]) / intrinsic[0, 0],
                                -(pixels[:, 1] - intrinsic[1, 2]) / intrinsic[1, 1],
                                -np.ones(4)))
        rays = rays @ camera[:3, :3].T
        corners = camera[:3, 3] + np.concatenate((2.0 * rays, 6.0 * rays), axis=0)
        lo = np.maximum(lo, corners.min(axis=0))
        hi = np.minimum(hi, corners.max(axis=0))
    if np.any(hi <= lo):
        raise ValueError('Foreground frusta have inconsistent bounds.')

    # Two fixed-resolution geometric carving passes; no image-loss evaluation.
    coarse, occupancy, axes = _carve(lo, hi, 48, cameras, intrinsics, distances)
    coarse_step = (hi - lo) / 47.0
    occupied = coarse[occupancy.ravel()]
    refined_lo = np.maximum(lo, occupied.min(axis=0) - 2.0 * coarse_step)
    refined_hi = np.minimum(hi, occupied.max(axis=0) + 2.0 * coarse_step)
    del coarse, occupancy, occupied
    grid, occupancy, axes = _carve(refined_lo, refined_hi, 112, cameras, intrinsics, distances)
    spacing = (refined_hi - refined_lo) / 111.0
    step = float(np.max(spacing))
    boundary = occupancy & ~ndimage.binary_erosion(occupancy)
    surface = grid[boundary.ravel()]
    del grid
    smooth = ndimage.gaussian_filter(occupancy.astype(np.float32), 1.1)
    gradients = np.gradient(smooth, *spacing)
    normals = -np.stack([g[boundary] for g in gradients], axis=1)
    normals /= np.maximum(np.sqrt(np.sum(normals ** 2, axis=1))[:, None], 1e-12)
    del smooth, gradients
    colors, observed = _surface_colors(surface, normals, cameras, intrinsics,
                                       images, distances, step)
    del distances, normals

    # Separate the broad volume from its narrow upper extension using section area.
    area = occupancy.sum(axis=(0, 1))
    peak = int(np.argmax(area))
    levels = np.flatnonzero((np.arange(len(area)) >= peak) & (area >= 0.14 * area[peak]))
    cut = float(axes[2][levels[-1]] + 0.5 * spacing[2])
    body = surface[surface[:, 2] <= cut + spacing[2]]
    upper = surface[surface[:, 2] >= cut - spacing[2]]
    if len(body) == 0 or len(upper) == 0:
        raise ValueError('Degenerate visual-hull partition.')
    body_normals = _directions(((-0.85, 12), (-0.50, 16), (0.0, 24), (0.50, 16), (0.85, 12)))
    upper_normals = _directions(((-0.65, 8), (0.0, 8), (0.65, 8)))
    body_support = _supports(body, body_normals, spacing)
    upper_support = _supports(upper, upper_normals, spacing)
    extent = np.maximum(surface.max(axis=0) - surface.min(axis=0), spacing)
    scale = float(np.max(extent))

    # Dominant chromaticity identifies samples for the broad body color field.
    chroma = colors / np.maximum(colors.sum(axis=1, keepdims=True), 1e-8)
    candidates = observed & (surface[:, 2] < cut - 2.0 * spacing[2])
    if candidates.sum() < 32:
        candidates = observed.copy()
    center_chroma = np.median(chroma[candidates], axis=0)
    chroma_distance = np.sqrt(np.sum((chroma - center_chroma) ** 2, axis=1))
    threshold = max(0.06, 3.0 * float(np.median(chroma_distance[candidates])))
    body_samples = candidates & (chroma_distance <= threshold)
    if body_samples.sum() < 32:
        body_samples = candidates
    bp = surface[body_samples]
    bl = _logit(colors[body_samples])
    z0 = float(surface[:, 2].min() - step)
    z1 = max(cut, z0 + 4.0 * step)
    zknots = np.linspace(z0, z1, 4)
    zvalues = np.zeros((4, 3), dtype=np.float64)
    count = min(len(bp), max(32, len(bp) // 12))
    for i, z in enumerate(zknots):
        ids = np.argsort(np.abs(bp[:, 2] - z), kind='stable')[:count]
        zvalues[i] = np.median(bl[ids], axis=0)

    # Fixed nonuniform XY nodes, dense around the upper central region.
    fraction = np.array((-1.0, -0.70, -0.46, -0.23, 0.0, 0.23, 0.46, 0.70, 1.0))
    lowxy = surface[:, :2].min(axis=0) - 0.02 * extent[:2]
    highxy = surface[:, :2].max(axis=0) + 0.02 * extent[:2]
    centerxy = np.median(upper[:, :2], axis=0)
    centerxy = np.clip(centerxy, lowxy + 0.25 * (highxy - lowxy),
                        highxy - 0.25 * (highxy - lowxy))
    knots = []
    for axis in range(2):
        k = centerxy[axis] + np.where(fraction < 0,
                                      fraction * (centerxy[axis] - lowxy[axis]),
                                      fraction * (highxy[axis] - centerxy[axis]))
        knots.append(k)
    xy = np.stack(np.meshgrid(knots[0], knots[1], indexing='ij'), axis=-1).reshape(-1, 2)
    # Subtracting the fixed height statistic supplies node values, not a solved basis.
    body_offsets = bl - _profile(bp[:, 2], zknots, zvalues)
    node_offsets = _pool(cKDTree(bp[:, :2]), body_offsets, xy, 64, 0.04 * scale)
    node_offsets = np.clip(node_offsets, -0.9, 0.9)

    top_nodes = [(i, j) for i in range(1, 8) for j in range(1, 8)
                 if fraction[i] ** 2 + fraction[j] ** 2 <= 0.76 ** 2]
    if len(top_nodes) != 37:
        raise ValueError('Unexpected interpolation layout.')
    top_ids = np.array([i * 9 + j for i, j in top_nodes], dtype=np.int64)
    top_xy = xy[top_ids]
    height_index = np.where(occupancy, np.arange(112)[None, None, :], -1).max(axis=2)
    valid_columns = height_index >= 0
    gx, gy = np.meshgrid(axes[0], axes[1], indexing='ij')
    column_xy = np.column_stack((gx[valid_columns], gy[valid_columns]))
    column_z = axes[2][height_index[valid_columns]]
    _, nearest_column = cKDTree(column_xy).query(top_xy, k=1)
    top_heights = column_z[nearest_column]
    top_positions = np.column_stack((top_xy, top_heights))
    top_rgb = _pool(cKDTree(surface[observed]), colors[observed],
                    top_positions, 24, 1.5 * step)
    top_delta = (_logit(top_rgb) - _profile(top_heights, zknots, zvalues)
                 - node_offsets[top_ids])

    # Allocate every tensor in the exact required architecture.
    result = {}
    for layer in range(4):
        result['pts_linears.%d.weight' % layer] = np.zeros((128, 63 if layer == 0 else 128), dtype=np.float32)
        result['pts_linears.%d.bias' % layer] = np.zeros(128, dtype=np.float32)
    result['alpha_linear.weight'] = np.zeros((1, 128), dtype=np.float32)
    result['alpha_linear.bias'] = np.zeros(1, dtype=np.float32)
    result['feature_linear.weight'] = np.zeros((128, 128), dtype=np.float32)
    result['feature_linear.bias'] = np.zeros(128, dtype=np.float32)
    result['views_linears.0.weight'] = np.zeros((64, 155), dtype=np.float32)
    result['views_linears.0.bias'] = np.zeros(64, dtype=np.float32)
    result['rgb_linear.weight'] = np.zeros((3, 64), dtype=np.float32)
    result['rgb_linear.bias'] = np.zeros(3, dtype=np.float32)
    w0, b0 = result['pts_linears.0.weight'], result['pts_linears.0.bias']
    w1, b1 = result['pts_linears.1.weight'], result['pts_linears.1.bias']
    w2, b2 = result['pts_linears.2.weight'], result['pts_linears.2.bias']
    w3, b3 = result['pts_linears.3.weight'], result['pts_linears.3.bias']

    # Layer 1: 108 geometric hinges, 16 XY warp hinges, 4 height hinges.
    plane_normals = np.concatenate((body_normals, upper_normals), axis=0)
    plane_support = np.concatenate((body_support, upper_support))
    width = 1.25 * step
    w0[:108, :3] = 10.0 * plane_normals / width
    b0[:108] = 1.0 - plane_support / width
    for axis, start in ((0, 108), (1, 116)):
        for i in range(8):
            w0[start + i, axis] = 10.0
            b0[start + i] = -knots[axis][i]
    for i in range(4):
        w0[124 + i, 2] = 10.0
        b0[124 + i] = -zknots[i]

    # Layer 2: convex intersection densities and interpolating coordinates.
    w1[0, :82], b1[0] = -1.0, 1.0
    w1[1, 82:108], b1[1] = -1.0, 1.0
    for axis, start in ((0, 108), (1, 116)):
        slopes = 1.0 / np.diff(knots[axis])
        coefficients = np.concatenate((slopes[:1], np.diff(slopes)))
        w1[2 + axis, start:start + 8] = coefficients
    w1[4, 124] = 1.0
    zslopes = np.diff(zvalues, axis=0) / np.diff(zknots)[:, None]
    zcoefficients = np.concatenate((zslopes[:1], np.diff(zslopes, axis=0), -zslopes[-1:]), axis=0)
    w1[5:8, 124:128] = zcoefficients.T
    b1[5:8] = zvalues[0] + 12.0

    # Layer 3: shared absolute values for exact triangular lattice hat functions.
    xabs, yabs, dabs = {}, {}, {}
    row = 0
    for i in range(9):
        xabs[i] = (row, row + 1)
        w2[row, 2], b2[row] = 1.0, -float(i)
        w2[row + 1, 2], b2[row + 1] = -1.0, float(i)
        row += 2
    for j in range(9):
        yabs[j] = (row, row + 1)
        w2[row, 3], b2[row] = 1.0, -float(j)
        w2[row + 1, 3], b2[row + 1] = -1.0, float(j)
        row += 2
    for k in range(-8, 9):
        dabs[k] = (row, row + 1)
        w2[row, 2], w2[row, 3], b2[row] = 1.0, -1.0, -float(k)
        w2[row + 1, 2], w2[row + 1, 3], b2[row + 1] = -1.0, 1.0, float(k)
        row += 2
    w2[70, 0], w2[71, 1] = 1.0, 1.0
    for c in range(3):
        w2[72 + c, 5 + c] = 1.0
    gate_width = max(0.10 * extent[2], 4.0 * step)
    gate_allowance = max(0.05 * extent[2], 2.5 * step)
    for k, height in enumerate(top_heights):
        w2[75 + k, 4] = -1.0 / gate_width
        b2[75 + k] = (height - gate_allowance - zknots[0]) / gate_width

    # Layer 4: 81 body hats and 37 height-gated upper-surface hats.
    # phi = ReLU(1 - (|s-i| + |t-j| + |s-t-i+j|)/2).
    for i in range(9):
        for j in range(9):
            index = i * 9 + j
            inputs = xabs[i] + yabs[j] + dabs[i - j]
            w3[index, list(inputs)] = -0.5
            b3[index] = 1.0
    w3[81, 70], w3[82, 71] = 1.0, 1.0
    for c in range(3):
        w3[83 + c, 72 + c] = 1.0
    for k, (i, j) in enumerate(top_nodes):
        inputs = xabs[i] + yabs[j] + dabs[i - j]
        w3[86 + k, list(inputs)] = -0.5
        w3[86 + k, 75 + k] = -1.0
        b3[86 + k] = 1.0

    result['alpha_linear.weight'][0, 81:83] = 300.0 / scale
    feature = result['feature_linear.weight']
    view = result['views_linears.0.weight']
    rgb = result['rgb_linear.weight']
    for c in range(3):
        feature[c, :81] = node_offsets[:, c]
        feature[c, 83 + c] = 1.0
        view[c, c] = 1.0
        rgb[c, c] = 1.0
    for k in range(len(top_nodes)):
        feature[3 + k, 86 + k] = 1.0
        view[3 + k, 3 + k] = 1.0
        rgb[:, 3 + k] = top_delta[k]
    result['rgb_linear.bias'][:] = -12.0
    # Direction and unused positional-frequency weights stay zero: this is a
    # static radiance field within the unchanged prescribed forward computation.
    if sum(a.size for a in result.values()) != 84548:
        raise ValueError('Incorrect parameter count.')
    if not all(np.all(np.isfinite(a)) for a in result.values()):
        raise ValueError('Nonfinite constructed weights.')
    return result
