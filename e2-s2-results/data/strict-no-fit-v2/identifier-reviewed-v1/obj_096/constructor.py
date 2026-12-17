import numpy as np
from scipy.ndimage import binary_fill_holes, distance_transform_edt, map_coordinates


def _directions(count):
    axes = np.concatenate((np.eye(3), -np.eye(3)), axis=0)
    n = count - 6
    j = np.arange(n, dtype=np.float64)
    z = 1.0 - 2.0 * (j + 0.5) / n
    angle = j * (np.pi * (3.0 - np.sqrt(5.0)))
    r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    return np.concatenate((axes, np.stack((r * np.cos(angle), r * np.sin(angle), z), axis=1)), axis=0)


def _project(points, camera, intrinsic):
    p = (points - camera[:3, 3]) @ camera[:3, :3]
    depth = -p[:, 2]
    den = np.maximum(depth, 1.0e-9)
    u = intrinsic[0, 0] * p[:, 0] / den + intrinsic[0, 2]
    v = intrinsic[1, 2] - intrinsic[1, 1] * p[:, 1] / den
    return u, v, depth


def _sample(array, u, v, outside):
    return map_coordinates(array, np.stack((v, u), axis=0), order=1,
                           mode='constant', cval=outside, prefilter=False)


def build(images, cameras, intrinsics):
    images = np.asarray(images)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    if images.ndim != 4 or images.shape[1:] != (400, 400, 3):
        raise ValueError('Expected images with shape (V,400,400,3).')
    views = images.shape[0]
    if views == 0 or cameras.shape != (views, 4, 4) or intrinsics.shape != (views, 3, 3):
        raise ValueError('Invalid camera or intrinsic array.')

    # White-background segmentation and conservative world-space bounds.
    fields = []
    lower = np.full(3, -np.inf)
    upper = np.full(3, np.inf)
    color_sum = np.zeros(3, dtype=np.float64)
    color_count = 0
    for i in range(views):
        mask = binary_fill_holes(np.min(images[i], axis=2) < 248)
        yy, xx = np.nonzero(mask)
        if xx.size == 0:
            raise ValueError('An input image has no foreground.')
        inside = distance_transform_edt(mask)
        outside = distance_transform_edt(~mask)
        fields.append((inside - outside).astype(np.float32))
        interior = inside > 2.0
        if not np.any(interior):
            interior = mask
        color_sum += np.sum(images[i][interior], axis=0, dtype=np.float64) / 255.0
        color_count += int(np.count_nonzero(interior))
        left, right = float(xx.min()) - 1.0, float(xx.max()) + 1.0
        top, bottom = float(yy.min()) - 1.0, float(yy.max()) + 1.0
        uv = np.array([[left, top], [left, bottom], [right, top], [right, bottom]])
        K = intrinsics[i]
        rays = np.stack(((uv[:, 0] - K[0, 2]) / K[0, 0],
                         -(uv[:, 1] - K[1, 2]) / K[1, 1],
                         -np.ones(4)), axis=1)
        rays = rays @ cameras[i, :3, :3].T
        t = cameras[i, :3, 3]
        corners = np.concatenate((t + 2.0 * rays, t + 6.0 * rays), axis=0)
        lower = np.maximum(lower, corners.min(axis=0))
        upper = np.minimum(upper, corners.max(axis=0))
    base = np.clip(color_sum / max(color_count, 1), 0.005, 0.995)
    span = upper - lower
    if not np.all(np.isfinite(span)) or np.any(span <= 0.0):
        raise ValueError('The camera frusta have no bounded common region.')
    lower = lower - 0.01 * span
    upper = upper + 0.01 * span

    # Fixed-resolution geometric silhouette intersection; no image loss is used.
    resolution = 112
    step = (upper - lower) / (resolution - 1)
    axes = [np.linspace(lower[a], upper[a], resolution) for a in range(3)]
    points = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1, 3)
    field = np.full(points.shape[0], np.inf, dtype=np.float32)
    chunk = 131072
    for i in range(views):
        focal = np.sqrt(intrinsics[i, 0, 0] * intrinsics[i, 1, 1])
        for start in range(0, points.shape[0], chunk):
            end = min(start + chunk, points.shape[0])
            u, v, depth = _project(points[start:end], cameras[i], intrinsics[i])
            sd = _sample(fields[i], u, v, -800.0)
            value = sd * np.maximum(depth, 1.0e-6) / focal
            value = np.minimum(value, depth - 2.0)
            value = np.minimum(value, 6.0 - depth)
            field[start:end] = np.minimum(field[start:end], value)
    volume = field.reshape((resolution, resolution, resolution))
    if not np.any(volume > 0.0):
        raise ValueError('The silhouette intersection is empty.')

    # Locate boundary crossings by fixed linear interpolation on grid edges.
    pieces = []
    for axis in range(3):
        sa = [slice(None)] * 3
        sb = [slice(None)] * 3
        sa[axis] = slice(0, -1)
        sb[axis] = slice(1, None)
        fa = volume[tuple(sa)]
        fb = volume[tuple(sb)]
        indices = np.argwhere((fa >= 0.0) != (fb >= 0.0))
        if indices.shape[0] == 0:
            continue
        at = tuple(indices.T)
        va = fa[at].astype(np.float64)
        vb = fb[at].astype(np.float64)
        fraction = va / (va - vb)
        crossing = lower + indices * step
        crossing[:, axis] += fraction * step[axis]
        pieces.append(crossing)
    if not pieces:
        raise ValueError('No bounded silhouette boundary was found.')
    surface = np.concatenate(pieces, axis=0)
    del points, field, volume, pieces

    plane_count = 122
    normals = _directions(plane_count)
    support = np.full(plane_count, -np.inf)
    for start in range(0, surface.shape[0], 8192):
        support = np.maximum(support, np.max(surface[start:start + 8192] @ normals.T, axis=0))
    support += 0.12 * float(np.min(step))
    extent = surface.max(axis=0) - surface.min(axis=0)
    if np.any(extent <= 1.0e-6):
        raise ValueError('Degenerate reconstructed extent.')
    core = np.mean(surface, axis=0)
    delta = max(0.40 * float(np.min(step)), 1.0e-5)

    # Fixed angular samples intersect the supporting polytope analytically.
    kernel_count = 126
    rays = _directions(kernel_count) * (0.5 * extent)[None, :]
    denominator = rays @ normals.T
    clearance = support - normals @ core
    distances = np.where(denominator > 1.0e-12,
                         clearance[None, :] / np.maximum(denominator, 1.0e-12), np.inf)
    radial_distance = np.min(distances, axis=1)
    centers = core[None, :] + rays * radial_distance[:, None]
    gaps = np.maximum(support[None, :] - centers @ normals.T, 0.0)
    normal_weights = np.exp(-gaps / (0.025 * float(np.min(extent))))
    outward = normal_weights @ normals
    outward /= np.maximum(np.sqrt(np.sum(outward * outward, axis=1, keepdims=True)), 1.0e-12)
    sample_points = centers - 0.15 * delta * outward

    # Kernel bandwidths come only from neighboring sample distances.
    difference = centers[:, None, :] - centers[None, :, :]
    separation = np.sqrt(np.sum(difference * difference, axis=2))
    sixth_neighbor = np.sort(separation, axis=1)[:, 6]
    radii = np.clip(1.15 * sixth_neighbor, 0.06 * np.min(extent), 0.48 * np.min(extent))

    # Direct, front-facing pixel averages; no color coefficients are solved for.
    accumulated = np.zeros((kernel_count, 3), dtype=np.float64)
    total = np.zeros(kernel_count, dtype=np.float64)
    for i in range(views):
        u, v, depth = _project(sample_points, cameras[i], intrinsics[i])
        toward_camera = cameras[i, :3, 3] - sample_points
        toward_camera /= np.maximum(np.sqrt(np.sum(toward_camera * toward_camera, axis=1, keepdims=True)), 1.0e-12)
        facing = np.maximum(np.sum(outward * toward_camera, axis=1), 0.0)
        margin = _sample(fields[i], u, v, -800.0)
        weight = facing ** 4 * np.clip(margin / 3.0, 0.0, 1.0)
        valid = (depth > 0.0) & (u >= 0.0) & (u <= 399.0) & (v >= 0.0) & (v <= 399.0)
        weight *= valid
        rgb = np.empty((kernel_count, 3), dtype=np.float64)
        for channel in range(3):
            plane = images[i, :, :, channel].astype(np.float64) / 255.0
            rgb[:, channel] = _sample(plane, u, v, 1.0)
        accumulated += weight[:, None] * rgb
        total += weight
    colors = np.tile(base, (kernel_count, 1))
    observed = total > 1.0e-9
    colors[observed] = accumulated[observed] / total[observed, None]
    colors = np.clip(colors, 0.005, 0.995)

    weights = {}
    for layer in range(4):
        inputs = 63 if layer == 0 else 128
        weights['pts_linears.%d.weight' % layer] = np.zeros((128, inputs), dtype=np.float64)
        weights['pts_linears.%d.bias' % layer] = np.zeros(128, dtype=np.float64)
    weights['alpha_linear.weight'] = np.zeros((1, 128), dtype=np.float64)
    weights['alpha_linear.bias'] = np.zeros(1, dtype=np.float64)
    weights['feature_linear.weight'] = np.zeros((128, 128), dtype=np.float64)
    weights['feature_linear.bias'] = np.zeros(128, dtype=np.float64)
    weights['views_linears.0.weight'] = np.zeros((64, 155), dtype=np.float64)
    weights['views_linears.0.bias'] = np.zeros(64, dtype=np.float64)
    weights['rgb_linear.weight'] = np.zeros((3, 64), dtype=np.float64)
    weights['rgb_linear.bias'] = np.zeros(3, dtype=np.float64)
    W0 = weights['pts_linears.0.weight']
    b0 = weights['pts_linears.0.bias']
    W1 = weights['pts_linears.1.weight']
    b1 = weights['pts_linears.1.bias']
    W2 = weights['pts_linears.2.weight']
    b2 = weights['pts_linears.2.bias']
    W3 = weights['pts_linears.3.weight']
    b3 = weights['pts_linears.3.bias']

    # Density uses original XYZ = 10*q, with no external coordinate change.
    W0[:plane_count, :3] = 10.0 * normals / delta
    b0[:plane_count] = -(support - 0.30 * delta) / delta
    W1[126, :plane_count] = -1.0
    b1[126] = 1.0
    W2[6, 126] = 1.0
    W3[126, 6] = 1.0
    weights['alpha_linear.weight'][0, 126] = 90.0 / float(np.min(extent))

    # Frequency 4 occupies sin channels 15:18 and cos channels 18:21.
    # Shared nonnegative features are 1+sin(0.4*XYZ) and 1-cos(0.4*XYZ).
    frequency = 0.4
    for axis in range(3):
        W0[122 + axis, 15 + axis] = 1.0
        b0[122 + axis] = 1.0
        W0[125 + axis, 18 + axis] = -1.0
        b0[125 + axis] = 1.0
    for j in range(kernel_count):
        amplitude = 2.0 / (frequency * radii[j]) ** 2
        phase = frequency * centers[j]
        sine = np.sin(phase)
        cosine = np.cos(phase)
        W1[j, 122:125] = amplitude * sine
        W1[j, 125:128] = -amplitude * cosine
        b1[j] = 1.0 + amplitude * np.sum(cosine - 1.0 - sine)

    # Positive RGB numerators and complementary numerators share a denominator.
    floor_weight = 0.02
    for channel in range(3):
        W2[channel, :kernel_count] = colors[:, channel]
        b2[channel] = floor_weight * base[channel]
        W2[3 + channel, :kernel_count] = 1.0 - colors[:, channel]
        b2[3 + channel] = floor_weight * (1.0 - base[channel])

    # sigmoid(log(N)-log(M)) = N/(N+M). The scalar logs use fixed interpolation.
    # The same additive log-interpolant constant cancels in each difference.
    low = max(1.0e-5, 0.5 * floor_weight * float(np.min(np.minimum(base, 1.0 - base))))
    high = float(kernel_count) + floor_weight
    knots = np.geomspace(low, high, 22)
    slopes = np.diff(np.log(knots)) / np.diff(knots)
    coefficients = np.concatenate((slopes[:1], np.diff(slopes)))
    thresholds = np.concatenate((np.zeros(1), knots[1:-1]))
    terms = 21
    for quantity in range(6):
        start = quantity * terms
        W3[start:start + terms, quantity] = 1.0
        b3[start:start + terms] = -thresholds
    feature = weights['feature_linear.weight']
    for channel in range(3):
        feature[channel, channel * terms:(channel + 1) * terms] = coefficients
        feature[channel, (channel + 3) * terms:(channel + 4) * terms] = -coefficients
        weights['views_linears.0.weight'][channel, channel] = 1.0
        weights['views_linears.0.weight'][channel + 3, channel] = -1.0
        weights['rgb_linear.weight'][channel, channel] = 1.0
        weights['rgb_linear.weight'][channel, channel + 3] = -1.0

    # Viewing-direction inputs remain zero-weighted: this is a diffuse field.
    result = {name: np.ascontiguousarray(value, dtype=np.float32) for name, value in weights.items()}
    if sum(value.size for value in result.values()) != 84548:
        raise ValueError('Unexpected parameter count.')
    if not all(np.all(np.isfinite(value)) for value in result.values()):
        raise ValueError('Nonfinite construction coefficient.')
    return result
