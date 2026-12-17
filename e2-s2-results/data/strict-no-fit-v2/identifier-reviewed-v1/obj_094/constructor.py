import numpy as np
import scipy.ndimage as ndi


def _empty_weights():
    out = {}
    for i in range(4):
        out['pts_linears.%d.weight' % i] = np.zeros((128, 63 if i == 0 else 128), dtype=np.float32)
        out['pts_linears.%d.bias' % i] = np.zeros(128, dtype=np.float32)
    for name, shape in (
        ('alpha_linear.weight', (1, 128)),
        ('alpha_linear.bias', (1,)),
        ('feature_linear.weight', (128, 128)),
        ('feature_linear.bias', (128,)),
        ('views_linears.0.weight', (64, 155)),
        ('views_linears.0.bias', (64,)),
        ('rgb_linear.weight', (3, 64)),
        ('rgb_linear.bias', (3,))
    ):
        out[name] = np.zeros(shape, dtype=np.float32)
    return out


def _masks(images):
    base, conservative = [], []
    structure = np.ones((3, 3), dtype=bool)
    for im in images:
        m = np.min(im, axis=2) < 250
        labels, number = ndi.label(m)
        if number:
            sizes = np.bincount(labels.ravel())
            threshold = max(8, int(np.max(sizes[1:]) * 0.0005))
            retain = sizes >= threshold
            retain[0] = False
            m = retain[labels]
        m = ndi.binary_closing(m, structure=structure)
        m = ndi.binary_fill_holes(m)
        if not np.any(m):
            raise ValueError('An input view has no detectable foreground.')
        base.append(m)
        conservative.append(ndi.binary_dilation(m, structure=structure, iterations=1))
    return base, conservative


def _project(points, camera, intrinsic):
    # Row-vector equivalent of R.T @ (point - translation).
    p = (points - camera[:3, 3]) @ camera[:3, :3]
    depth = -p[:, 2]
    denominator = np.maximum(depth, 1e-9)
    u = intrinsic[0, 2] + intrinsic[0, 0] * p[:, 0] / denominator
    v = intrinsic[1, 2] - intrinsic[1, 1] * p[:, 1] / denominator
    return depth, u, v


def _frustum_bounds(masks, cameras, intrinsics):
    lower = np.full(3, -np.inf, dtype=np.float64)
    upper = np.full(3, np.inf, dtype=np.float64)
    for m, camera, intrinsic in zip(masks, cameras, intrinsics):
        yy, xx = np.nonzero(m)
        us = (float(xx.min()) - 0.5, float(xx.max()) + 0.5)
        vs = (float(yy.min()) - 0.5, float(yy.max()) + 0.5)
        rays = np.array([
            [(u - intrinsic[0, 2]) / intrinsic[0, 0],
             -(v - intrinsic[1, 2]) / intrinsic[1, 1], -1.0]
            for u in us for v in vs
        ], dtype=np.float64)
        rays = rays @ camera[:3, :3].T
        corners = np.concatenate((camera[:3, 3] + 2.0 * rays,
                                  camera[:3, 3] + 6.0 * rays), axis=0)
        lower = np.maximum(lower, corners.min(axis=0))
        upper = np.minimum(upper, corners.max(axis=0))
    if np.any(upper <= lower):
        raise ValueError('Foreground camera frusta have inconsistent bounds.')
    return lower, upper


def _lattice(vectors, axes):
    local = np.stack(np.meshgrid(*vectors, indexing='ij'), axis=-1).reshape(-1, 3)
    points = np.empty_like(local)
    points[:, np.asarray(axes, dtype=np.int64)] = local
    return points


def _carve(points, masks, cameras, intrinsics):
    active = np.arange(len(points), dtype=np.int64)
    for mask, camera, intrinsic in zip(masks, cameras, intrinsics):
        if not len(active):
            break
        keep = np.zeros(len(active), dtype=bool)
        height, width = mask.shape
        for start in range(0, len(active), 131072):
            stop = min(start + 131072, len(active))
            depth, u, v = _project(points[active[start:stop]], camera, intrinsic)
            iu = np.rint(u).astype(np.int64)
            iv = np.rint(v).astype(np.int64)
            valid = ((depth >= 2.0) & (depth <= 6.0) &
                     (iu >= 0) & (iu < width) & (iv >= 0) & (iv < height))
            inside = np.zeros(stop - start, dtype=bool)
            inside[valid] = mask[iv[valid], iu[valid]]
            keep[start:stop] = inside
        active = active[keep]
    result = np.zeros(len(points), dtype=bool)
    result[active] = True
    return result


def _hinge_coefficients(knots, values):
    # Exact difference identity for linear interpolation, constant outside endpoints.
    slopes = np.diff(values) / np.diff(knots)
    coefficients = np.empty(len(knots), dtype=np.float64)
    coefficients[0] = slopes[0]
    coefficients[1:-1] = np.diff(slopes)
    coefficients[-1] = -slopes[-1]
    return float(values[0]), coefficients


def _interval_violation(low_hinge, high_hinge, positive, negative, lower):
    # relu(lower-y) + relu(y-upper), using shared positive hinges.
    weights = np.zeros(128, dtype=np.float64)
    weights[low_hinge] += 1.0
    weights[high_hinge] += 1.0
    weights[positive] -= 1.0
    weights[negative] += 1.0
    return weights, float(lower)


def _surface_colors(images, masks, cameras, intrinsics, points, normals, spacing):
    total = np.zeros((len(points), 3), dtype=np.float64)
    mass = np.zeros(len(points), dtype=np.float64)
    camera_axes = cameras[:, :3, 2].copy()
    camera_axes /= np.maximum(np.sqrt(np.sum(camera_axes * camera_axes, axis=1, keepdims=True)), 1e-12)
    # Reduce the influence of nearly duplicate supplied camera directions.
    multiplicity = np.sum(camera_axes @ camera_axes.T > 0.985, axis=1)
    camera_weights = 1.0 / np.maximum(multiplicity, 1)
    tolerance = 2.0 * float(np.sqrt(np.sum(np.asarray(spacing) ** 2)))
    for view in range(len(images)):
        depth, u, v = _project(points, cameras[view], intrinsics[view])
        height, width = masks[view].shape
        valid = ((depth >= 2.0) & (depth <= 6.0) &
                 (u >= 0.0) & (u <= width - 1.0) &
                 (v >= 0.0) & (v <= height - 1.0))
        ids = np.flatnonzero(valid)
        if not len(ids):
            continue
        iu = np.rint(u[ids]).astype(np.int64)
        iv = np.rint(v[ids]).astype(np.int64)
        depth_buffer = np.full((height, width), np.inf, dtype=np.float64)
        np.minimum.at(depth_buffer.ravel(), iv * width + iu, depth[ids])
        depth_buffer = ndi.minimum_filter(depth_buffer, size=5, mode='constant', cval=np.inf)
        visible = depth[ids] <= depth_buffer[iv, iu] + tolerance
        toward_camera = cameras[view, :3, 3] - points[ids]
        toward_camera /= np.maximum(np.sqrt(np.sum(toward_camera ** 2, axis=1, keepdims=True)), 1e-12)
        facing = np.maximum(np.sum(normals[ids] * toward_camera, axis=1), 0.0)
        coordinates = np.stack((v[ids], u[ids]), axis=0)
        edge_distance = ndi.distance_transform_edt(masks[view])
        edge = ndi.map_coordinates(edge_distance, coordinates, order=1,
                                   mode='constant', cval=0.0, prefilter=False)
        weight = (camera_weights[view] * facing ** 4 * visible *
                  np.clip((edge - 0.25) / 2.0, 0.0, 1.0))
        usable = weight > 1e-12
        if not np.any(usable):
            continue
        ids = ids[usable]
        coordinates = coordinates[:, usable]
        weight = weight[usable]
        photograph = ndi.gaussian_filter(images[view].astype(np.float32) / 255.0,
                                         sigma=(0.55, 0.55, 0.0), mode='nearest')
        rgb = np.stack([
            ndi.map_coordinates(photograph[:, :, c], coordinates, order=1,
                                mode='nearest', prefilter=False)
            for c in range(3)
        ], axis=1)
        total[ids] += weight[:, None] * rgb
        mass[ids] += weight
    return total / np.maximum(mass[:, None], 1e-15), mass


def build(images, cameras, intrinsics):
    images = np.asarray(images)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    if images.ndim != 4 or images.shape[1:] != (400, 400, 3):
        raise ValueError('Expected images with shape (V,400,400,3).')
    if cameras.shape != (len(images), 4, 4) or intrinsics.shape != (len(images), 3, 3):
        raise ValueError('Camera array shapes do not match the images.')
    base_masks, hull_masks = _masks(images)
    initial_lower, initial_upper = _frustum_bounds(hull_masks, cameras, intrinsics)

    # A coarse Boolean intersection supplies tighter geometric bounds.
    coarse_size = 72
    coarse_step = (initial_upper - initial_lower) / coarse_size
    coarse_vectors = [initial_lower[a] + (np.arange(coarse_size) + 0.5) * coarse_step[a]
                      for a in range(3)]
    coarse_points = _lattice(coarse_vectors, (0, 1, 2))
    coarse_inside = _carve(coarse_points, hull_masks, cameras, intrinsics)
    if not np.any(coarse_inside):
        raise ValueError('The silhouette intersection is empty at the construction resolution.')
    occupied_points = coarse_points[coarse_inside]
    lower = np.maximum(initial_lower, occupied_points.min(axis=0) - 2.0 * coarse_step)
    upper = np.minimum(initial_upper, occupied_points.max(axis=0) + 2.0 * coarse_step)
    # Axis selection changes only indexing; every network hinge remains in world coordinates.
    axes = np.argsort(upper - lower, kind='stable')[::-1]
    a, b, c = (int(v) for v in axes)
    del coarse_points, coarse_inside, occupied_points

    nx, ny, nz = 102, 96, 64
    xs = np.linspace(lower[a], upper[a], nx)
    ys = lower[b] + (np.arange(ny) + 0.5) * (upper[b] - lower[b]) / ny
    zs = lower[c] + (np.arange(nz) + 0.5) * (upper[c] - lower[c]) / nz
    dx, dy, dz = float(xs[1] - xs[0]), float(ys[1] - ys[0]), float(zs[1] - zs[0])
    points = _lattice((xs, ys, zs), axes)
    occupied = _carve(points, hull_masks, cameras, intrinsics).reshape(nx, ny, nz)
    # Empty end planes make the compiled interval functions compact along the long axis.
    occupied[0] = False
    occupied[-1] = False
    indices = np.nonzero(occupied)
    if not len(indices[0]):
        raise ValueError('The fine silhouette intersection is empty.')
    y_edges = np.linspace(ys[indices[1].min()] - 0.5 * dy,
                          ys[indices[1].max()] + 0.5 * dy, 17)
    z_edges = np.linspace(zs[indices[2].min()] - 0.5 * dz,
                          zs[indices[2].max()] + 0.5 * dz, 5)
    length = float(xs[-1] - xs[0])
    feather = max(0.3 * min(dy, dz), 0.001 * length)

    bottom = np.empty((16, nx), dtype=np.float64)
    top = np.empty((16, nx), dtype=np.float64)
    for strip in range(16):
        selected_y = np.flatnonzero((ys >= y_edges[strip]) & (ys < y_edges[strip + 1]))
        valid_x = np.zeros(nx, dtype=bool)
        lows = np.zeros(nx, dtype=np.float64)
        highs = np.zeros(nx, dtype=np.float64)
        if len(selected_y):
            slab = occupied[:, selected_y, :]
            valid_columns = np.any(slab, axis=2)
            low_indices = np.argmax(slab, axis=2)
            high_indices = nz - 1 - np.argmax(slab[:, :, ::-1], axis=2)
            for i in range(nx):
                used = valid_columns[i]
                if np.any(used):
                    valid_x[i] = True
                    lows[i] = np.min(zs[low_indices[i, used]]) - 0.5 * dz
                    highs[i] = np.max(zs[high_indices[i, used]]) + 0.5 * dz
        if np.any(valid_x):
            nearest = ndi.distance_transform_edt(~valid_x, return_distances=False,
                                                 return_indices=True)[0]
            middle = 0.5 * (lows[nearest] + highs[nearest])
            radius = 0.5 * (highs[nearest] - lows[nearest])
            radius = np.where(valid_x, radius, -np.maximum(radius, 2.0 * feather))
            bottom[strip] = middle - radius
            top[strip] = middle + radius
        else:
            middle = 0.5 * (z_edges[0] + z_edges[-1])
            gap = max(z_edges[-1] - z_edges[0], 4.0 * feather)
            bottom[strip].fill(middle + gap)
            top[strip].fill(middle - gap)

    surface = occupied & ~ndi.binary_erosion(
        occupied, structure=ndi.generate_binary_structure(3, 1), border_value=0)
    surface_indices = np.nonzero(surface)
    surface_points = points.reshape(nx, ny, nz, 3)[surface]
    smooth_occupancy = ndi.gaussian_filter(occupied.astype(np.float32), 1.0,
                                         mode='constant', cval=0.0)
    gradients = np.gradient(smooth_occupancy, dx, dy, dz)
    local_normals = -np.stack([gradient[surface] for gradient in gradients], axis=1)
    normals = np.empty_like(local_normals, dtype=np.float64)
    normals[:, axes] = local_normals
    normals /= np.maximum(np.sqrt(np.sum(normals ** 2, axis=1, keepdims=True)), 1e-12)
    observed, confidence = _surface_colors(images, base_masks, cameras, intrinsics,
                                            surface_points, normals, (dx, dy, dz))

    # Direct observed-color pooling, followed only by fixed nearest-neighbor completion.
    color_y = np.clip(np.searchsorted(y_edges[::2], surface_points[:, b], side='right') - 1, 0, 7)
    color_z = np.clip(np.searchsorted(z_edges, surface_points[:, c], side='right') - 1, 0, 3)
    bins = (surface_indices[0] * 8 + color_y) * 4 + color_z
    confidence = np.minimum(confidence, 1.0)
    masses = np.bincount(bins, weights=confidence, minlength=nx * 32).reshape(nx, 8, 4)
    sums = np.stack([
        np.bincount(bins, weights=confidence * observed[:, channel], minlength=nx * 32)
        for channel in range(3)
    ], axis=1).reshape(nx, 8, 4, 3)
    texture = np.zeros((nx, 8, 4, 3), dtype=np.float64)
    known = masses > 1e-10
    if np.any(known):
        texture[known] = sums[known] / masses[known][:, None]
        nearest = ndi.distance_transform_edt(
            ~known, sampling=(dx, (y_edges[-1] - y_edges[0]) / 8.0,
                              (z_edges[-1] - z_edges[0]) / 4.0),
            return_distances=False, return_indices=True)
        texture = texture[tuple(nearest)]
    else:
        means = [np.mean(im[m].astype(np.float64), axis=0) / 255.0
                 for im, m in zip(images, base_masks)]
        texture[:] = np.mean(means, axis=0)
    texture = ndi.gaussian_filter1d(texture, sigma=0.45, axis=0, mode='nearest')
    texture = np.clip(texture, 0.004, 0.996)

    out = _empty_weights()
    w0, b0 = out['pts_linears.0.weight'], out['pts_linears.0.bias']
    w1, b1 = out['pts_linears.1.weight'], out['pts_linears.1.bias']
    w2, b2 = out['pts_linears.2.weight'], out['pts_linears.2.bias']
    w3, b3 = out['pts_linears.3.weight'], out['pts_linears.3.bias']

    # Layer 1: 102 long-axis hinges, 17 width hinges, five height hinges,
    # and signed width/height coordinates. Input q is XYZ/10.
    w0[:102, a] = 10.0
    b0[:102] = -xs
    w0[102:119, b] = 10.0
    b0[102:119] = -y_edges
    w0[119:124, c] = 10.0
    b0[119:124] = -z_edges
    yp, yn, zp, zn = 124, 125, 126, 127
    w0[yp, b], w0[yn, b] = 10.0, -10.0
    w0[zp, c], w0[zn, c] = 10.0, -10.0

    # Layer 2: 32 geometric violations and 96 gated color interpolants.
    geometric_gate = 128.0
    for strip in range(16):
        outside_y, outside_bias = _interval_violation(
            102 + strip, 103 + strip, yp, yn, y_edges[strip])
        top_constant, top_coefficients = _hinge_coefficients(xs, top[strip])
        bottom_constant, bottom_coefficients = _hinge_coefficients(xs, bottom[strip])
        upper_weights = geometric_gate * outside_y
        upper_weights[:102] -= top_coefficients
        upper_weights[zp] += 1.0
        upper_weights[zn] -= 1.0
        lower_weights = geometric_gate * outside_y
        lower_weights[:102] += bottom_coefficients
        lower_weights[zp] -= 1.0
        lower_weights[zn] += 1.0
        w1[2 * strip] = upper_weights
        b1[2 * strip] = geometric_gate * outside_bias - top_constant
        w1[2 * strip + 1] = lower_weights
        b1[2 * strip + 1] = geometric_gate * outside_bias + bottom_constant

    color_gate = 4096.0 / length
    for j in range(8):
        outside_y, y_bias = _interval_violation(102 + 2 * j, 104 + 2 * j,
                                                yp, yn, y_edges[2 * j])
        for k in range(4):
            outside_z, z_bias = _interval_violation(119 + k, 120 + k,
                                                    zp, zn, z_edges[k])
            for channel in range(3):
                row = 32 + 3 * (4 * j + k) + channel
                constant, coefficients = _hinge_coefficients(xs, texture[:, j, k, channel])
                weights = -color_gate * (outside_y + outside_z)
                weights[:102] += coefficients
                w1[row] = weights
                b1[row] = constant - color_gate * (y_bias + z_bias)

    # Layer 3 forms compact density strips and fixed logit interpolation hinges.
    for strip in range(16):
        w2[strip, 2 * strip:2 * strip + 2] = -1.0 / feather
        b2[strip] = 1.0
    logit_knots = np.array([
        0.004, 0.008, 0.015, 0.025, 0.04, 0.06, 0.085,
        0.115, 0.15, 0.20, 0.26, 0.33, 0.41, 0.50,
        0.59, 0.67, 0.74, 0.80, 0.85, 0.885, 0.915,
        0.94, 0.96, 0.975, 0.985, 0.992, 0.996
    ], dtype=np.float64)
    logit_values = np.log(logit_knots / (1.0 - logit_knots))
    logit_constant, logit_coefficients = _hinge_coefficients(logit_knots, logit_values)
    count = len(logit_knots)
    for channel in range(3):
        for k in range(count):
            row = 16 + channel * count + k
            w2[row, 32 + channel:128:3] = 1.0
            b2[row] = -logit_knots[k]

    # Layer 4 and the prescribed heads route the analytically constructed field.
    for strip in range(16):
        w3[strip, strip] = 1.0
    for channel in range(3):
        start = 16 + channel * count
        w3[16 + channel, start:start + count] = logit_coefficients
        b3[16 + channel] = 7.0 + logit_constant
        out['feature_linear.weight'][channel, 16 + channel] = 1.0
        out['views_linears.0.weight'][channel, channel] = 1.0
        out['rgb_linear.weight'][channel, channel] = 1.0
        out['rgb_linear.bias'][channel] = -7.0
    out['alpha_linear.weight'][0, :16] = 256.0 / length
    return out
