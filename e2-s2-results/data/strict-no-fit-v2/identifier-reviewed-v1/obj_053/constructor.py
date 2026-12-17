import numpy as np
from scipy import ndimage


def build(images, cameras, intrinsics):
    images = np.asarray(images)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    V, H, W, C = images.shape
    if C != 3 or V == 0:
        raise ValueError('Expected nonempty RGB images')

    rotations = cameras[:, :3, :3]
    translations = cameras[:, :3, 3]
    fx = intrinsics[:, 0, 0]
    fy = intrinsics[:, 1, 1]
    cx = intrinsics[:, 0, 2]
    cy = intrinsics[:, 1, 2]
    focal = np.sqrt(fx * fy)

    # Foreground segmentation and conservative frustum bounds.
    signed_masks = []
    lower = np.full(3, -np.inf)
    upper = np.full(3, np.inf)
    for v in range(V):
        mask = np.min(images[v], axis=2) < 250
        labels, count = ndimage.label(mask)
        if count == 0:
            raise ValueError('An image has no foreground')
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        mask = labels == int(np.argmax(sizes))
        mask = ndimage.binary_fill_holes(mask)
        signed = (ndimage.distance_transform_edt(mask)
                  - ndimage.distance_transform_edt(~mask))
        signed_masks.append(signed.astype(np.float32))
        yy, xx = np.nonzero(mask)
        u0, u1 = float(xx.min()) - 1.0, float(xx.max()) + 1.0
        v0, v1 = float(yy.min()) - 1.0, float(yy.max()) + 1.0
        corners = np.array([[u0, v0], [u0, v1],
                            [u1, v0], [u1, v1]], dtype=np.float64)
        rays = np.column_stack(((corners[:, 0] - cx[v]) / fx[v],
                                -(corners[:, 1] - cy[v]) / fy[v],
                                -np.ones(4)))
        world_rays = rays @ rotations[v].T
        endpoints = (translations[v][None, None, :]
                     + np.array([2.0, 6.0])[:, None, None]
                     * world_rays[None, :, :])
        lower = np.maximum(lower, endpoints.min(axis=(0, 1)))
        upper = np.minimum(upper, endpoints.max(axis=(0, 1)))
    if np.any(upper <= lower):
        raise ValueError('Foreground frustum bounds do not intersect')

    def project(points, view):
        # Row-vector equivalent of R.T @ (X - t), without inversion.
        pc = (points - translations[view]) @ rotations[view]
        depth = -pc[:, 2]
        safe_depth = np.where(np.abs(depth) > 1e-12, depth, 1e-12)
        u = fx[view] * pc[:, 0] / safe_depth + cx[view]
        vv = -fy[view] * pc[:, 1] / safe_depth + cy[view]
        return u, vv, depth

    def sample(array, u, vv):
        return ndimage.map_coordinates(array, [vv, u], order=1,
                                       mode='constant', cval=0.0,
                                       prefilter=False)

    def silhouette_sample(points, view):
        u, vv, depth = project(points, view)
        sd = ndimage.map_coordinates(signed_masks[view], [vv, u],
                                    order=1, mode='constant',
                                    cval=-1000.0, prefilter=False)
        return sd, depth

    # Fixed-resolution geometric carving, with bounded temporary storage.
    resolution = 161
    margin = 0.005 * (upper - lower)
    grid_lo, grid_hi = lower - margin, upper + margin
    axes = [np.linspace(grid_lo[a], grid_hi[a], resolution)
            for a in range(3)]
    grid_step = (grid_hi - grid_lo) / (resolution - 1)
    stride = resolution * resolution

    def coordinates(ids):
        return np.column_stack((axes[0][ids // stride],
                                axes[1][(ids // resolution) % resolution],
                                axes[2][ids % resolution]))

    surviving = np.arange(resolution ** 3, dtype=np.int32)
    chunk_size = 65536
    for v in range(V):
        pieces = []
        for start in range(0, len(surviving), chunk_size):
            ids = surviving[start:start + chunk_size]
            sd, depth = silhouette_sample(coordinates(ids), v)
            keep = (sd >= 0.0) & (depth >= 2.0) & (depth <= 6.0)
            if np.any(keep):
                pieces.append(ids[keep])
        if not pieces:
            raise ValueError('The silhouette intersection is empty')
        surviving = np.concatenate(pieces)

    center = np.array([
        axes[0][surviving // stride].mean(),
        axes[1][(surviving // resolution) % resolution].mean(),
        axes[2][surviving % resolution].mean()
    ])
    occupied = np.zeros(resolution ** 3, dtype=bool)
    occupied[surviving] = True
    occupied = occupied.reshape((resolution,) * 3)

    def intersection_field(points):
        result = np.full(len(points), np.inf)
        for view in range(V):
            sd, depth = silhouette_sample(points, view)
            value = sd * np.maximum(depth, 1e-8) / focal[view]
            value = np.minimum(value, depth - 2.0)
            value = np.minimum(value, 6.0 - depth)
            result = np.minimum(result, value)
        return result

    # Fixed linear interpolation of sign changes, not a root search.
    boundary_parts = []
    for axis in range(3):
        left = [slice(None)] * 3
        right = [slice(None)] * 3
        left[axis] = slice(0, resolution - 1)
        right[axis] = slice(1, resolution)
        indices = np.argwhere(occupied[tuple(left)] != occupied[tuple(right)])
        if len(indices) == 0:
            continue
        p0 = np.column_stack([axes[a][indices[:, a]] for a in range(3)])
        p1 = p0.copy()
        p1[:, axis] += grid_step[axis]
        values = intersection_field(np.concatenate((p0, p1), axis=0))
        f0, f1 = values[:len(p0)], values[len(p0):]
        denominator = f0 - f1
        fraction = np.divide(f0, denominator,
                             out=np.full_like(f0, 0.5),
                             where=np.abs(denominator) > 1e-12)
        fraction = np.clip(fraction, 0.0, 1.0)
        boundary_parts.append(p0 + fraction[:, None] * (p1 - p0))
    if not boundary_parts:
        raise ValueError('No bounded silhouette surface was found')
    boundary = np.concatenate(boundary_parts, axis=0)

    # Fixed directions; support values are geometric maxima.
    extra = 104
    j = np.arange(extra, dtype=np.float64)
    nz = 1.0 - 2.0 * (j + 0.5) / extra
    angle = np.pi * (3.0 - np.sqrt(5.0)) * j
    radius = np.sqrt(np.maximum(0.0, 1.0 - nz * nz))
    fibonacci = np.column_stack((radius * np.cos(angle),
                                 radius * np.sin(angle), nz))
    normals = np.concatenate((np.eye(3), -np.eye(3), fibonacci), axis=0)
    support = np.array([np.max(boundary @ normal) for normal in normals])
    plane_count = len(normals)
    box_lo = -support[3:6]
    box_hi = support[:3]
    if np.any(box_hi - box_lo <= 1e-8):
        raise ValueError('Degenerate reconstructed bounds')

    # Cartesian interpolation nodes remain in the supplied world frame.
    node_axes = [np.linspace(box_lo[a], box_hi[a], 4) for a in range(3)]
    node_indices = [(i, j, k) for i in range(4)
                    for j in range(4) for k in range(4)]
    nodes = np.array([[node_axes[0][i], node_axes[1][j], node_axes[2][k]]
                      for i, j, k in node_indices])
    rays = nodes - center
    ray_lengths = np.sqrt(np.sum(rays * rays, axis=1))
    rays = rays / np.maximum(ray_lengths[:, None], 1e-12)
    denominators = rays @ normals.T
    gaps = support - normals @ center
    distances = np.full_like(denominators, np.inf)
    np.divide(gaps[None, :], denominators, out=distances,
              where=denominators > 1e-10)
    surface = center + distances.min(axis=1)[:, None] * rays

    # Smooth geometric normals from nearby supporting planes.
    slack = support[None, :] - surface @ normals.T
    normal_scale = 0.025 * np.min(box_hi - box_lo)
    nearby = np.exp(-np.maximum(slack, 0.0) / normal_scale)
    surface_normals = nearby @ normals
    normal_lengths = np.sqrt(np.sum(surface_normals ** 2, axis=1))
    surface_normals /= np.maximum(normal_lengths[:, None], 1e-12)

    color_sum = np.zeros((64, 3), dtype=np.float64)
    color_mass = np.zeros(64, dtype=np.float64)
    global_sum = np.zeros(3, dtype=np.float64)
    global_count = 0
    for view in range(V):
        mask = signed_masks[view] > 0.0
        foreground = images[view][mask]
        global_sum += foreground.sum(axis=0, dtype=np.float64) / 255.0
        global_count += len(foreground)
        u, vv, depth = project(surface, view)
        toward_camera = translations[view] - surface
        toward_camera /= np.maximum(
            np.sqrt(np.sum(toward_camera ** 2, axis=1))[:, None], 1e-12)
        facing = np.sum(surface_normals * toward_camera, axis=1)
        sd = ndimage.map_coordinates(signed_masks[view], [vv, u],
                                    order=1, mode='constant',
                                    cval=-1000.0, prefilter=False)
        weights = np.maximum(facing, 0.0) ** 6
        weights *= np.clip(sd / 4.0, 0.0, 1.0)
        weights[(facing < 0.12) | (depth <= 0.0)] = 0.0
        if not np.any(weights > 0.0):
            continue
        mask_float = mask.astype(np.float64)
        blurred_mask = ndimage.gaussian_filter(mask_float, 1.5,
                                               mode='constant', cval=0.0)
        weighted_image = images[view].astype(np.float64) / 255.0
        weighted_image *= mask_float[:, :, None]
        blurred_rgb = ndimage.gaussian_filter(weighted_image,
                                              sigma=(1.5, 1.5, 0.0),
                                              mode='constant', cval=0.0)
        coverage = sample(blurred_mask, u, vv)
        rgb = np.column_stack([sample(blurred_rgb[:, :, c], u, vv)
                               for c in range(3)])
        rgb /= np.maximum(coverage[:, None], 1e-12)
        weights[coverage < 0.5] = 0.0
        color_sum += weights[:, None] * rgb
        color_mass += weights

    colors = np.zeros((64, 3), dtype=np.float64)
    valid = np.flatnonzero(color_mass > 1e-9)
    if len(valid):
        colors[valid] = color_sum[valid] / color_mass[valid, None]
        missing = np.flatnonzero(color_mass <= 1e-9)
        for index in missing:
            squared_distance = np.sum((surface[valid] - surface[index]) ** 2,
                                      axis=1)
            order = np.argsort(squared_distance, kind='stable')[:4]
            neighbors = valid[order]
            weights = 1.0 / np.maximum(squared_distance[order], 1e-10)
            colors[index] = (weights[:, None] * colors[neighbors]).sum(axis=0)
            colors[index] /= weights.sum()
    else:
        colors[:] = global_sum / max(global_count, 1)
    colors = np.clip(colors, 0.001, 0.999)

    # Allocate exactly the specified architecture.
    parameters = {}
    for layer, input_width in enumerate((63, 128, 128, 128)):
        parameters['pts_linears.%d.weight' % layer] = np.zeros(
            (128, input_width), dtype=np.float32)
        parameters['pts_linears.%d.bias' % layer] = np.zeros(128, dtype=np.float32)
    for name, output_width, input_width in (
        ('alpha_linear', 1, 128),
        ('feature_linear', 128, 128),
        ('views_linears.0', 64, 155),
        ('rgb_linear', 3, 64)
    ):
        parameters[name + '.weight'] = np.zeros((output_width, input_width),
                                               dtype=np.float32)
        parameters[name + '.bias'] = np.zeros(output_width, dtype=np.float32)

    w0 = parameters['pts_linears.0.weight']
    b0 = parameters['pts_linears.0.bias']
    w1 = parameters['pts_linears.1.weight']
    b1 = parameters['pts_linears.1.bias']
    w2 = parameters['pts_linears.2.weight']
    b2 = parameters['pts_linears.2.bias']
    w3 = parameters['pts_linears.3.weight']
    b3 = parameters['pts_linears.3.bias']

    pixel_size = np.median(np.sqrt(np.sum((translations - center) ** 2, axis=1))
                           / focal)
    pixel_size = max(float(pixel_size), 1e-6)
    band = 0.5 * pixel_size
    density = 2.0 / pixel_size
    w0[:plane_count, :3] = 10.0 * normals
    b0[:plane_count] = -(support - 0.5 * band)
    w1[0, :plane_count] = -density / band
    b1[0] = density
    w2[0, 0] = 1.0
    w3[0, 0] = 1.0
    parameters['alpha_linear.weight'][0, 0] = 1.0

    # Shared coordinate primitives for exact Freudenthal lattice hats.
    # phi_ijk = ReLU(1 - range(0, tx-i, ty-j, tz-k)).
    spacing = (box_hi - box_lo) / 3.0
    shift = 32.0
    coord_start = plane_count
    for axis in range(3):
        w0[coord_start + axis, axis] = 10.0 / spacing[axis]
        b0[coord_start + axis] = shift - box_lo[axis] / spacing[axis]
    diagonal_start = coord_start + 3
    diagonal_rows = {}
    for difference in range(-3, 4):
        row = diagonal_start + 2 * (difference + 3)
        coefficient = np.array([10.0 / spacing[0],
                                -10.0 / spacing[1], 0.0])
        intercept = (-box_lo[0] / spacing[0]
                     + box_lo[1] / spacing[1] - difference)
        w0[row, :3] = coefficient
        b0[row] = intercept
        w0[row + 1, :3] = -coefficient
        b0[row + 1] = -intercept
        diagonal_rows[difference] = (row, row + 1)

    for i in range(4):
        for j in range(4):
            pair = 4 * i + j
            maximum_row = 1 + pair
            negative_minimum_row = 17 + pair
            plus, minus = diagonal_rows[i - j]
            w1[maximum_row, coord_start:coord_start + 2] = 0.5
            w1[maximum_row, plus] = 0.5
            w1[maximum_row, minus] = 0.5
            b1[maximum_row] = -shift - 0.5 * (i + j)
            w1[negative_minimum_row, coord_start:coord_start + 2] = -0.5
            w1[negative_minimum_row, plus] = 0.5
            w1[negative_minimum_row, minus] = 0.5
            b1[negative_minimum_row] = shift + 0.5 * (i + j)
    w1[33, coord_start + 2] = 1.0

    # One nodal coefficient is the baseline, leaving 63 explicit hats.
    for index, (i, j, k) in enumerate(node_indices[:-1]):
        first, second = 1 + 2 * index, 2 + 2 * index
        pair = 4 * i + j
        w2[first, 1 + pair] = 1.0
        w2[first, 33] = -1.0
        b2[first] = shift + k
        w2[second, 17 + pair] = 1.0
        w2[second, 33] = 1.0
        b2[second] = -shift - k
        w3[1 + index, first] = -1.0
        w3[1 + index, second] = -1.0
        b3[1 + index] = 1.0
        parameters['feature_linear.weight'][index, 1 + index] = 1.0

    # Fixed interpolation of logit converts the interpolated RGB to logits.
    # These knots and slopes are independent of the images.
    knots = np.array([0.001, 0.004, 0.01, 0.02, 0.04, 0.07, 0.11,
                      0.17, 0.25, 0.35, 0.50, 0.65, 0.75, 0.83,
                      0.89, 0.93, 0.96, 0.98, 0.99, 0.996, 0.999])
    logits = np.log(knots / (1.0 - knots))
    slopes = np.diff(logits) / np.diff(knots)
    baseline = colors[-1]
    differences = colors[:-1] - baseline
    view_weight = parameters['views_linears.0.weight']
    view_bias = parameters['views_linears.0.bias']
    rgb_weight = parameters['rgb_linear.weight']
    rgb_bias = parameters['rgb_linear.bias']
    for channel in range(3):
        start = 20 * channel
        view_weight[start, :63] = differences[:, channel]
        view_bias[start] = baseline[channel]
        rgb_weight[channel, start] = slopes[0]
        rgb_bias[channel] = logits[0] - slopes[0] * knots[0]
        for knot in range(1, 20):
            row = start + knot
            view_weight[row, :63] = differences[:, channel]
            view_bias[row] = baseline[channel] - knots[knot]
            rgb_weight[channel, row] = slopes[knot] - slopes[knot - 1]

    # Positional Fourier and directional channels not used by the construction
    # retain zero weights. No runtime auxiliary representation is returned.
    assert sum(value.size for value in parameters.values()) == 84548
    return parameters
