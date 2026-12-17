import numpy as np
import scipy.ndimage as ndi
from scipy.spatial import cKDTree


def _parameters():
    p = {}
    for i in range(4):
        p['pts_linears.%d.weight' % i] = np.zeros((128, 63 if i == 0 else 128), np.float32)
        p['pts_linears.%d.bias' % i] = np.zeros(128, np.float32)
    p['alpha_linear.weight'] = np.zeros((1, 128), np.float32)
    p['alpha_linear.bias'] = np.zeros(1, np.float32)
    p['feature_linear.weight'] = np.zeros((128, 128), np.float32)
    p['feature_linear.bias'] = np.zeros(128, np.float32)
    p['views_linears.0.weight'] = np.zeros((64, 155), np.float32)
    p['views_linears.0.bias'] = np.zeros(64, np.float32)
    p['rgb_linear.weight'] = np.zeros((3, 64), np.float32)
    p['rgb_linear.bias'] = np.zeros(3, np.float32)
    return p


def _directions(n):
    j = np.arange(n, dtype=np.float64)
    z = 1.0 - 2.0 * (j + 0.5) / n
    a = np.pi * (3.0 - np.sqrt(5.0)) * j
    r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    return np.column_stack((r * np.cos(a), r * np.sin(a), z))


def _project(points, camera, intrinsic):
    # Row-vector form of the supplied rigid world-to-camera transform.
    q = (points - camera[:3, 3]) @ camera[:3, :3]
    depth = -q[:, 2]
    safe = np.maximum(depth, 1.0e-12)
    u = intrinsic[0, 2] + intrinsic[0, 0] * q[:, 0] / safe
    v = intrinsic[1, 2] - intrinsic[1, 1] * q[:, 1] / safe
    return u, v, depth


def _cosine_bump(weight, bias, row, center, radius, level, distance_units):
    # cos(f*q - k*c) is compiled using the supplied sin/cos channels.
    k = float(2 ** level) / 10.0
    tau = 2.0 * np.sin(0.5 * k * radius) ** 2
    if distance_units:
        scale = 1.0 / (k * np.sin(k * radius))
    else:
        scale = 1.0 / tau
    s = 3 + 6 * level
    weight[row, s:s + 3] = scale * np.sin(k * center)
    weight[row, s + 3:s + 6] = scale * np.cos(k * center)
    bias[row] = (tau - 3.0) * scale


def _surface_colors(images, cameras, intrinsics, masks, distances,
                    usable, boundary, points, radial, spacing, base):
    m = len(points)
    observations = np.zeros((len(usable), m, 3), np.float64)
    weights = np.zeros((len(usable), m), np.float64)
    height, width = images.shape[1:3]
    for a, v in enumerate(usable):
        camera = cameras[v]
        intrinsic = intrinsics[v]
        u, y, depth = _project(boundary, camera, intrinsic)
        ix = np.floor(u + 0.5).astype(np.int64)
        iy = np.floor(y + 0.5).astype(np.int64)
        good = (depth > 0.0) & (ix >= 0) & (ix < width) & (iy >= 0) & (iy < height)
        # Geometric visibility buffer, without RGB rendering or scoring.
        front = np.full(height * width, np.inf, np.float64)
        np.minimum.at(front, iy[good] * width + ix[good], depth[good])
        front = ndi.minimum_filter(front.reshape(height, width), size=5,
                                   mode='constant', cval=np.inf)
        u, y, depth = _project(points, camera, intrinsic)
        ix = np.clip(np.floor(u + 0.5).astype(np.int64), 0, width - 1)
        iy = np.clip(np.floor(y + 0.5).astype(np.int64), 0, height - 1)
        zfront = front[iy, ix]
        margin = ndi.map_coordinates(distances[v], [y, u], order=1,
                                     mode='constant', cval=-1000.0, prefilter=False)
        toward = camera[:3, 3] - points
        toward /= np.maximum(np.sqrt(np.sum(toward * toward, axis=1))[:, None], 1.0e-12)
        facing = np.maximum(np.sum(radial * toward, axis=1), 0.0)
        excess = np.maximum(depth - zfront, 0.0)
        visible = ((depth > 0.0) & np.isfinite(zfront) & (margin > 1.5)
                   & (excess < 3.0 * spacing) & (facing > 0.05))
        weights[a] = np.where(visible, facing ** 2 * np.exp(-0.5 * (excess / (2.0 * spacing)) ** 2), 0.0)
        mask = masks[v].astype(np.float32)
        rgb = images[v].astype(np.float32) / 255.0
        denominator = ndi.uniform_filter(mask, size=5, mode='constant')
        numerator = ndi.uniform_filter(rgb * mask[:, :, None], size=(5, 5, 1), mode='constant')
        filtered = numerator / np.maximum(denominator[:, :, None], 1.0e-8)
        for c in range(3):
            observations[a, :, c] = ndi.map_coordinates(filtered[:, :, c], [y, u], order=1,
                                                        mode='nearest', prefilter=False)
    colors = np.tile(base, (m, 1))
    seen = np.zeros(m, bool)
    for j in range(m):
        selected = weights[:, j] > 1.0e-10
        if not np.any(selected):
            continue
        seen[j] = True
        w = weights[selected, j]
        values = observations[selected, j]
        for c in range(3):
            order = np.argsort(values[:, c], kind='stable')
            cumulative = np.cumsum(w[order])
            index = np.searchsorted(cumulative, 0.5 * cumulative[-1], side='left')
            colors[j, c] = values[order[index], c]
    if np.any(seen) and np.any(~seen):
        nearest = cKDTree(points[seen]).query(points[~seen], k=1)[1]
        colors[~seen] = colors[seen][nearest]
    return np.clip(colors, 0.005, 0.995)


def build(images, cameras, intrinsics):
    images = np.asarray(images)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    if images.ndim != 4 or images.shape[1:] != (400, 400, 3):
        raise ValueError('Expected images with shape (V,400,400,3).')
    count = len(images)
    if cameras.shape != (count, 4, 4) or intrinsics.shape != (count, 3, 3):
        raise ValueError('Camera array shapes do not match images.')
    params = _parameters()
    masks, distances, usable = [], [], []
    total = np.zeros(3, np.float64)
    pixel_count = 0
    for v in range(count):
        mask = np.min(images[v], axis=2) < 250
        mask = ndi.binary_closing(mask, structure=np.ones((3, 3), bool))
        labels, number = ndi.label(mask)
        if number:
            sizes = np.bincount(labels.ravel())
            sizes[0] = 0
            mask = labels == np.argmax(sizes)
            mask = ndi.binary_fill_holes(mask)
        masks.append(mask)
        if not np.any(mask):
            distances.append(np.full((400, 400), -1000.0, np.float32))
            continue
        usable.append(v)
        distances.append((ndi.distance_transform_edt(mask) - ndi.distance_transform_edt(~mask)).astype(np.float32))
        core = ndi.binary_erosion(mask, iterations=2)
        if not np.any(core):
            core = mask
        total += images[v][core].sum(axis=0, dtype=np.float64) / 255.0
        pixel_count += int(np.sum(core))
    if not usable:
        return params
    base = np.clip(total / pixel_count, 0.005, 0.995)

    # Intersect world-space bounding boxes of foreground frusta, using the
    # prescribed unnormalized-ray depths 2 and 6.
    lower = np.full(3, -np.inf)
    upper = np.full(3, np.inf)
    for v in usable:
        yy, xx = np.nonzero(masks[v])
        x0, x1 = float(xx.min()) - 1.0, float(xx.max()) + 1.0
        y0, y1 = float(yy.min()) - 1.0, float(yy.max()) + 1.0
        uv = np.array([[x0, y0], [x1, y0], [x0, y1], [x1, y1]])
        k = intrinsics[v]
        rays = np.column_stack(((uv[:, 0] - k[0, 2]) / k[0, 0],
                                -(uv[:, 1] - k[1, 2]) / k[1, 1], -np.ones(4)))
        rays = rays @ cameras[v, :3, :3].T
        vertices = (cameras[v, :3, 3][None, None, :]
                    + np.array([2.0, 6.0])[:, None, None] * rays[None, :, :]).reshape(-1, 3)
        lower = np.maximum(lower, vertices.min(axis=0))
        upper = np.minimum(upper, vertices.max(axis=0))
    if np.any(upper <= lower):
        return params
    padding = 0.01 * np.max(upper - lower)
    lower = lower - padding
    upper = upper + padding
    h = float(np.max(upper - lower) / 104.0)
    shape = tuple(np.maximum(3, np.ceil((upper - lower) / h).astype(np.int64)))
    indices = np.indices(shape, dtype=np.float64).reshape(3, -1).T
    grid = lower + (indices + 0.5) * h
    del indices
    alive = np.ones(len(grid), bool)
    for v in usable:
        ids = np.flatnonzero(alive)
        if not len(ids):
            return params
        u, y, depth = _project(grid[ids], cameras[v], intrinsics[v])
        silhouette = ndi.map_coordinates(distances[v], [y, u], order=1,
                                         mode='constant', cval=-1000.0, prefilter=False)
        alive[ids] = (depth >= 2.0) & (depth <= 6.0) & (silhouette >= -0.5)
    if not np.any(alive):
        return params
    occupied = alive.reshape(shape)
    boundary_mask = occupied & ~ndi.binary_erosion(occupied, structure=np.ones((3, 3, 3), bool), border_value=0)
    boundary = grid[boundary_mask.ravel()]
    inside = grid[alive]
    centroid = inside.mean(axis=0)
    center = inside[np.argmin(np.sum((inside - centroid) ** 2, axis=1))]
    radius = float(np.max(np.sqrt(np.sum((boundary - center) ** 2, axis=1))) + h)
    surface_tree = cKDTree(boundary)
    half_diagonal = 0.5 * np.sqrt(3.0) * h

    # These halfspaces enclose all retained voxel cells.
    normals = np.concatenate((np.eye(3), -np.eye(3), _directions(43)), axis=0)
    offsets = np.array([np.max(boundary @ n) + 0.5 * h * np.sum(np.abs(n)) for n in normals])

    # Fixed angular partitions summarize empty volume inside the convex
    # envelope. Their moments determine exterior-ball directions directly.
    void = grid[~alive]
    for n, b in zip(normals, offsets):
        if not len(void):
            break
        void = void[(void @ n) <= b]
    cavity_directions = _directions(16)
    if len(void):
        delta = void - center
        length = np.sqrt(np.sum(delta * delta, axis=1))
        valid = length > h
        void = void[valid]
        unit = delta[valid] / length[valid, None]
        if len(void):
            partition = np.argmax(unit @ cavity_directions.T, axis=1)
            clearance = np.maximum(surface_tree.query(void, k=1)[0] - half_diagonal, 0.0)
            for j in range(16):
                region = partition == j
                mass = clearance[region] ** 2
                if np.sum(mass) > 1.0e-15:
                    direction = np.sum(unit[region] * mass[:, None], axis=0)
                    norm = np.sqrt(np.sum(direction * direction))
                    if norm > 1.0e-15:
                        cavity_directions[j] = direction / norm
    balls = []
    for direction in cavity_directions:
        denominator = normals @ direction
        forward = denominator > 1.0e-10
        extent = np.min((offsets[forward] - normals[forward] @ center) / denominator[forward])
        ball_center = center + (extent + 0.18 * radius) * direction
        clearance = float(surface_tree.query(ball_center, k=1)[0]) - half_diagonal
        balls.append((ball_center, max(0.0, min(clearance, 0.60 * radius))))

    # Fixed radial intersections with the sampled visual hull. Linear
    # interpolation locates each signed-distance zero crossing.
    signed = (ndi.distance_transform_edt(occupied) - ndi.distance_transform_edt(~occupied)).astype(np.float32) * h
    directions = _directions(63)
    grid_upper = lower + h * np.asarray(shape)
    reach = float(np.sqrt(np.sum(np.maximum(np.abs(lower - center), np.abs(grid_upper - center)) ** 2)) + 2.0 * h)
    radial_steps = np.linspace(0.0, reach, 512)
    probes = center[None, None, :] + directions[:, None, :] * radial_steps[None, :, None]
    coordinates = ((probes - lower) / h - 0.5).reshape(-1, 3).T
    values = ndi.map_coordinates(signed, coordinates, order=1, mode='constant', cval=-h, prefilter=False).reshape(63, 512)
    last = np.max(np.where(values >= 0.0, np.arange(512)[None, :], -1), axis=1)
    last = np.clip(last, 0, 510)
    rows = np.arange(63)
    a = values[rows, last]
    b = values[rows, last + 1]
    fraction = np.clip(a / np.maximum(a - b, 1.0e-12), 0.0, 1.0)
    surface_radius = radial_steps[last] + fraction * (radial_steps[1] - radial_steps[0])
    points = center + directions * surface_radius[:, None]
    colors = _surface_colors(images, cameras, intrinsics, masks, distances,
                             usable, boundary, points, directions, h, base)
    neighbors = cKDTree(points).query(points, k=4)[0]
    widths = np.clip(1.25 * neighbors[:, -1], 0.16 * radius, 0.80 * radius)

    # Compile the fixed architecture. All coordinates remain world-space;
    # factors of ten compensate only for the stipulated q=XYZ/10 encoding.
    w0 = params['pts_linears.0.weight']
    b0 = params['pts_linears.0.bias']
    w1 = params['pts_linears.1.weight']
    b1 = params['pts_linears.1.bias']
    w2 = params['pts_linears.2.weight']
    b2 = params['pts_linears.2.bias']
    w3 = params['pts_linears.3.weight']
    b3 = params['pts_linears.3.bias']
    w0[:49, :3] = 10.0 * normals
    b0[:49] = -offsets
    level = int(np.clip(np.floor(np.log2(8.0 / max(radius, 1.0e-8))), 0, 9))
    for j, (ball_center, ball_radius) in enumerate(balls):
        if ball_radius > h:
            _cosine_bump(w0, b0, 49 + j, ball_center, ball_radius, level, True)
    for j in range(63):
        _cosine_bump(w0, b0, 65 + j, points[j], widths[j], level, False)
    transition = max(0.45 * h, 0.002 * radius)
    w1[0, :65] = -1.0 / transition
    b1[0] = 1.0
    w2[0, 0] = 1.0
    w3[120, 0] = 1.0
    params['alpha_linear.weight'][0, 120] = 90.0 / radius

    # Fixed two-segment taper through (0,0), (0.5,0.0625), (1,1).
    # Its nonnegative weights feed normalized RGB and complementary RGB.
    for j in range(63):
        first = 1 + 2 * j
        second = first + 1
        w1[first, 65 + j] = 1.0
        w1[second, 65 + j] = 1.0
        b1[second] = -0.5
        for c in range(3):
            w2[1 + c, first] = 0.125 * colors[j, c]
            w2[1 + c, second] = 1.75 * colors[j, c]
            w2[4 + c, first] = 0.125 * (1.0 - colors[j, c])
            w2[4 + c, second] = 1.75 * (1.0 - colors[j, c])
    b2[1:4] = 0.02 * base
    b2[4:7] = 0.02 * (1.0 - base)

    # sigmoid(log(A)-log(B)) = A/(A+B). The logarithm is represented
    # by explicit interpolation slopes at fixed geometric breakpoints.
    knots = np.geomspace(0.0005, 64.0, 20)
    slopes = np.diff(np.log(knots)) / np.diff(knots)
    coefficients = np.empty(20, np.float64)
    coefficients[0] = slopes[0]
    coefficients[1:-1] = np.diff(slopes)
    coefficients[-1] = -slopes[-1]
    for j in range(6):
        section = slice(20 * j, 20 * (j + 1))
        w3[section, 1 + j] = 1.0
        b3[section] = -knots
    feature = params['feature_linear.weight']
    view = params['views_linears.0.weight']
    output = params['rgb_linear.weight']
    for c in range(3):
        feature[c, 20 * c:20 * (c + 1)] = coefficients
        feature[c, 20 * (c + 3):20 * (c + 4)] = -coefficients
        view[2 * c, c] = 1.0
        view[2 * c + 1, c] = -1.0
        output[c, 2 * c] = 1.0
        output[c, 2 * c + 1] = -1.0
    if not all(np.isfinite(value).all() for value in params.values()):
        raise ValueError('Nonfinite analytic construction.')
    return params
