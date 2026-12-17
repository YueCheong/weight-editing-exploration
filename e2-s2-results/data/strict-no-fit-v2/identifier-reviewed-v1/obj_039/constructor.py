import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree


def _prepare_images(images):
    masks = []
    distances = []
    samples = []
    for im in images:
        mask = np.min(im, axis=2) < 247
        labels, count = ndi.label(mask)
        if count == 0:
            raise ValueError('An input image has no detectable foreground.')
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        mask = labels == int(np.argmax(sizes))
        mask = ndi.binary_fill_holes(mask)
        sd = (ndi.distance_transform_edt(mask) -
              ndi.distance_transform_edt(~mask)).astype(np.float32)
        pixels = im[sd > 3.0]
        if len(pixels) == 0:
            pixels = im[mask]
        stride = max(1, len(pixels) // 512)
        samples.append(pixels[::stride].astype(np.float64) / 255.0)
        masks.append(mask)
        distances.append(sd)
    base = np.median(np.concatenate(samples, axis=0), axis=0)
    return masks, distances, base


def _project(points, camera, intrinsics):
    # Row-vector equivalent of R.T @ (X - t); no matrix inverse.
    pc = (points - camera[:3, 3]) @ camera[:3, :3]
    depth = -pc[:, 2]
    den = np.maximum(depth, 1.0e-9)
    u = intrinsics[0, 0] * pc[:, 0] / den + intrinsics[0, 2]
    v = intrinsics[1, 2] - intrinsics[1, 1] * pc[:, 1] / den
    return u, v, depth


def _sample_scalar(array, u, v, outside):
    return ndi.map_coordinates(array, np.vstack((v, u)), order=1,
                               mode='constant', cval=outside,
                               prefilter=False)


def _frustum_bounds(masks, cameras, intrinsics):
    lower = np.full(3, -np.inf, dtype=np.float64)
    upper = np.full(3, np.inf, dtype=np.float64)
    for mask, cam, k in zip(masks, cameras, intrinsics):
        yy, xx = np.nonzero(mask)
        us = [float(xx.min()) - 1.0, float(xx.max()) + 1.0]
        vs = [float(yy.min()) - 1.0, float(yy.max()) + 1.0]
        corners = []
        for depth in (2.0, 6.0):
            for u in us:
                for v in vs:
                    local = np.array([(u - k[0, 2]) * depth / k[0, 0],
                                      -(v - k[1, 2]) * depth / k[1, 1],
                                      -depth], dtype=np.float64)
                    corners.append(cam[:3, 3] + cam[:3, :3] @ local)
        corners = np.asarray(corners)
        lower = np.maximum(lower, corners.min(axis=0))
        upper = np.minimum(upper, corners.max(axis=0))
    if np.any(upper <= lower):
        raise ValueError('Foreground camera frusta have inconsistent bounds.')
    return lower, upper


def _grid(lower, upper, n):
    axes = [np.linspace(lower[j], upper[j], n) for j in range(3)]
    points = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1)
    return points.reshape(-1, 3).astype(np.float32), (upper - lower) / (n - 1)


def _inside(points, cameras, intrinsics, distances):
    active = np.arange(len(points), dtype=np.int64)
    for cam, k, sd in zip(cameras, intrinsics, distances):
        if len(active) == 0:
            break
        u, v, depth = _project(points[active], cam, k)
        s = _sample_scalar(sd, u, v, -10000.0)
        keep = (depth >= 2.0) & (depth <= 6.0) & (s >= 0.0)
        active = active[keep]
    result = np.zeros(len(points), dtype=bool)
    result[active] = True
    return result


def _margin(points, cameras, intrinsics, distances):
    result = np.full(len(points), np.inf, dtype=np.float64)
    for cam, k, sd in zip(cameras, intrinsics, distances):
        u, v, depth = _project(points, cam, k)
        s = _sample_scalar(sd, u, v, -10000.0)
        focal = 0.5 * (k[0, 0] + k[1, 1])
        value = s * np.maximum(depth, 1.0e-6) / focal
        value = np.minimum(value, depth - 2.0)
        value = np.minimum(value, 6.0 - depth)
        result = np.minimum(result, value)
    return result.astype(np.float32)


def _surface(occupied, lower, step, cameras, intrinsics, distances):
    structure = ndi.generate_binary_structure(3, 1)
    boundary = (ndi.binary_dilation(occupied, structure=structure) ^
                ndi.binary_erosion(occupied, structure=structure))
    ijk = np.argwhere(boundary)
    p = lower + ijk * step
    field = np.zeros(occupied.shape, dtype=np.float32)
    field[tuple(ijk.T)] = _margin(p, cameras, intrinsics, distances)
    pieces = []
    for axis in range(3):
        s0 = [slice(None)] * 3
        s1 = [slice(None)] * 3
        s0[axis] = slice(None, -1)
        s1[axis] = slice(1, None)
        cross = occupied[tuple(s0)] != occupied[tuple(s1)]
        i0 = np.argwhere(cross)
        if len(i0) == 0:
            continue
        i1 = i0.copy()
        i1[:, axis] += 1
        f0 = field[tuple(i0.T)].astype(np.float64)
        f1 = field[tuple(i1.T)].astype(np.float64)
        den = f0 - f1
        fraction = np.full(len(i0), 0.5, dtype=np.float64)
        np.divide(f0, den, out=fraction, where=np.abs(den) > 1.0e-12)
        fraction = np.clip(fraction, 0.0, 1.0)
        p = lower + i0 * step
        p[:, axis] += fraction * step[axis]
        pieces.append(p)
    if not pieces:
        raise ValueError('No visual-hull boundary was recovered.')
    surface = np.concatenate(pieces, axis=0)
    din = ndi.distance_transform_edt(occupied, sampling=step).astype(np.float32)
    dout = ndi.distance_transform_edt(~occupied, sampling=step).astype(np.float32)
    smooth = ndi.gaussian_filter(din - dout, 1.0)
    gradients = np.gradient(smooth, *step)
    coordinates = ((surface - lower) / step).T
    normals = np.column_stack([
        -ndi.map_coordinates(g, coordinates, order=1, mode='nearest',
                             prefilter=False) for g in gradients
    ])
    length = np.sqrt(np.sum(normals * normals, axis=1))
    normals /= np.maximum(length[:, None], 1.0e-12)
    return surface, normals, dout


def _support_planes(surface, step):
    j = np.arange(75, dtype=np.float64)
    z = 1.0 - 2.0 * (j + 0.5) / 75.0
    phi = j * np.pi * (3.0 - np.sqrt(5.0))
    radial = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    fibonacci = np.column_stack((radial * np.cos(phi),
                                 radial * np.sin(phi), z))
    axes = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0],
                     [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=np.float64)
    normals = np.concatenate((axes, fibonacci), axis=0)
    bounds = np.full(81, -np.inf, dtype=np.float64)
    for start in range(0, len(surface), 8192):
        bounds = np.maximum(bounds,
                            (surface[start:start + 8192] @ normals.T).max(axis=0))
    bounds += 0.1 * float(np.min(step))
    return normals, bounds


def _empty_balls(occupied, dout, lower, step, plane_normals,
                 plane_bounds, center, unit):
    # One maximum-clearance exterior point per fixed angular/height bin.
    # Clearance is a geometric distance bound, not a model error score.
    a = np.arange(0, occupied.shape[0], 2, dtype=np.int64)
    ijk = np.stack(np.meshgrid(a, a, a, indexing='ij'), axis=-1).reshape(-1, 3)
    ijk = ijk[~occupied[tuple(ijk.T)]]
    balls = [None] * 24
    if len(ijk) == 0:
        return balls
    points = lower + ijk * step
    inside_polytope = np.zeros(len(points), dtype=bool)
    for start in range(0, len(points), 8192):
        p = points[start:start + 8192]
        inside_polytope[start:start + len(p)] = np.all(
            p @ plane_normals.T <= plane_bounds[None, :], axis=1)
    points = points[inside_polytope]
    ijk = ijk[inside_polytope]
    if len(points) == 0:
        return balls
    diagonal = float(np.sqrt(np.sum(step * step)))
    radius = 0.98 * (dout[tuple(ijk.T)].astype(np.float64) - 0.85 * diagonal)
    valid = radius > max(0.004 * unit, 0.35 * float(np.min(step)))
    points = points[valid]
    radius = radius[valid]
    if len(points) == 0:
        return balls
    angle = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
    angular_bin = np.floor((angle + np.pi) * (12.0 / (2.0 * np.pi))).astype(int)
    angular_bin = np.clip(angular_bin, 0, 11)
    groups = angular_bin + 12 * (points[:, 2] >= center[2]).astype(int)
    for group in range(24):
        ids = np.flatnonzero(groups == group)
        if len(ids):
            index = ids[int(np.argmax(radius[ids]))]
            balls[group] = (points[index].copy(), float(radius[index]))
    return balls


def _neighbors(tree, points, k):
    distance, index = tree.query(points, k=k)
    if k == 1:
        distance = distance[:, None]
        index = index[:, None]
    return distance, index


def _surface_colors(surface, normals, images, cameras, intrinsics,
                    distances, step, unit, base):
    count = len(surface)
    weighted = np.zeros((count, 3), dtype=np.float64)
    total = np.zeros(count, dtype=np.float64)
    height, width = images.shape[1:3]
    tolerance = 2.5 * float(np.max(step))
    for im, cam, k, sd in zip(images, cameras, intrinsics, distances):
        u, v, depth = _project(surface, cam, k)
        valid = ((depth > 0.0) & (u >= 0.0) & (u <= width - 1.0) &
                 (v >= 0.0) & (v <= height - 1.0))
        ids = np.flatnonzero(valid)
        if len(ids) == 0:
            continue
        ix = np.clip(np.floor(u[ids] + 0.5).astype(int), 0, width - 1)
        iy = np.clip(np.floor(v[ids] + 0.5).astype(int), 0, height - 1)
        zbuffer = np.full(height * width, np.inf, dtype=np.float64)
        np.minimum.at(zbuffer, iy * width + ix, depth[ids])
        zbuffer = ndi.minimum_filter(zbuffer.reshape(height, width), size=3,
                                     mode='constant', cval=np.inf)
        visible = depth[ids] <= zbuffer[iy, ix] + tolerance
        to_camera = cam[:3, 3] - surface[ids]
        to_camera /= np.maximum(np.sqrt(np.sum(to_camera * to_camera, axis=1))[:, None],
                                1.0e-12)
        facing = np.maximum(0.0, np.sum(normals[ids] * to_camera, axis=1))
        interior = _sample_scalar(sd, u[ids], v[ids], -10000.0)
        feather = np.clip((interior - 0.5) / 3.0, 0.0, 1.0)
        weight = facing ** 4 * feather * visible
        use = weight > 1.0e-10
        ids = ids[use]
        weight = weight[use]
        if len(ids) == 0:
            continue
        image_float = im.astype(np.float32) / 255.0
        rgb = np.column_stack([
            _sample_scalar(image_float[:, :, channel], u[ids], v[ids], 1.0)
            for channel in range(3)
        ])
        weighted[ids] += weight[:, None] * rgb
        total[ids] += weight
    colors = np.tile(base, (count, 1))
    good = total > 1.0e-5
    colors[good] = weighted[good] / total[good, None]
    bad = ~good
    if np.any(good) and np.any(bad):
        tree = cKDTree(surface[good])
        distance, index = _neighbors(tree, surface[bad], min(8, int(good.sum())))
        weights = 1.0 / (distance * distance + (0.025 * unit) ** 2)
        colors[bad] = np.sum(weights[:, :, None] * colors[good][index], axis=1) / weights.sum(axis=1)[:, None]
    return np.clip(colors, 0.015, 0.985)


def _color_nodes(surface, colors, unit):
    lower = surface.min(axis=0) - 0.005 * unit
    upper = surface.max(axis=0) + 0.005 * unit
    xs = np.linspace(lower[0], upper[0], 5)
    ys = np.linspace(lower[1], upper[1], 5)
    zs = np.array([lower[2], lower[2] + 0.34 * (upper[2] - lower[2]), upper[2]])
    indices = []
    positions = []
    for k in range(3):
        for i in range(5):
            for j in range(5):
                # A fixed 61-node subset of a 5 x 5 x 3 interpolation grid.
                # Omitted nodes take the global reference color.
                if k == 0 and (i, j) in ((0, 4), (4, 0)):
                    continue
                if k == 2 and abs(i - 2) + abs(j - 2) > 2:
                    continue
                indices.append((i, j, k))
                positions.append([xs[i], ys[j], zs[k]])
    positions = np.asarray(positions, dtype=np.float64)
    # A fixed anisotropic nearest-surface extension preserves height bands.
    metric = np.array([1.0, 1.0, 2.5])
    tree = cKDTree(surface * metric)
    distance, index = _neighbors(tree, positions * metric, min(96, len(surface)))
    weights = 1.0 / (distance * distance + (0.04 * unit) ** 2)
    node_colors = np.sum(weights[:, :, None] * colors[index], axis=1) / weights.sum(axis=1)[:, None]
    return xs, ys, zs, indices, np.clip(node_colors, 0.015, 0.985)


def _weights():
    state = {}
    for layer in range(4):
        state['pts_linears.%d.weight' % layer] = np.zeros((128, 63 if layer == 0 else 128), dtype=np.float32)
        state['pts_linears.%d.bias' % layer] = np.zeros(128, dtype=np.float32)
    for name, shape in [('alpha_linear', (1, 128)),
                        ('feature_linear', (128, 128)),
                        ('views_linears.0', (64, 155)),
                        ('rgb_linear', (3, 64))]:
        state[name + '.weight'] = np.zeros(shape, dtype=np.float32)
        state[name + '.bias'] = np.zeros(shape[0], dtype=np.float32)
    return state


def _compile(plane_normals, plane_bounds, balls, xs, ys, zs,
             node_indices, node_colors, base, unit):
    state = _weights()
    w0 = state['pts_linears.0.weight']
    b0 = state['pts_linears.0.bias']
    w1 = state['pts_linears.1.weight']
    b1 = state['pts_linears.1.bias']
    w2 = state['pts_linears.2.weight']
    w3 = state['pts_linears.3.weight']
    b3 = state['pts_linears.3.bias']

    # 81 support-plane violations, expressed in unchanged world coordinates.
    w0[:81, :3] = 10.0 * plane_normals
    b0[:81] = -plane_bounds
    # 24 compact cavity penalties. The supplied frequency-8 encoding yields
    # sum 2/a^2 * (1-cos(a*(X-c))) as a local squared-distance surrogate.
    a = 0.8
    for number, ball in enumerate(balls):
        if ball is None:
            continue
        center, radius = ball
        row = 81 + number
        coefficient = 1.0 / (a * a * radius)
        w0[row, 21:24] = coefficient * np.sin(a * center)
        w0[row, 24:27] = coefficient * np.cos(a * center)
        b0[row] = radius * 0.5 - 3.0 * coefficient

    # Twenty signed x/y hinges and three hinges for a nonuniform z coordinate.
    hx = float(xs[1] - xs[0])
    hy = float(ys[1] - ys[0])
    for i in range(5):
        xp, xm = 105 + 2 * i, 106 + 2 * i
        yp, ym = 115 + 2 * i, 116 + 2 * i
        w0[xp, 0], b0[xp] = 10.0 / hx, -xs[i] / hx
        w0[xm, 0], b0[xm] = -10.0 / hx, xs[i] / hx
        w0[yp, 1], b0[yp] = 10.0 / hy, -ys[i] / hy
        w0[ym, 1], b0[ym] = -10.0 / hy, ys[i] / hy
    w0[125, 2], b0[125] = 10.0, -zs[0]
    w0[126, 2], b0[126] = -10.0, zs[0]
    w0[127, 2], b0[127] = 10.0, -zs[1]

    transition = 0.002 * unit
    w1[0, :105] = -1.0 / transition
    b1[0] = 1.0
    # Shared pairwise maxima for the tetrahedral nodal hat functions.
    for i in range(5):
        for j in range(5):
            pair = i * 5 + j
            plus, minus = 1 + 2 * pair, 2 + 2 * pair
            w1[plus, 105 + 2 * i] = 1.0
            w1[plus, 115 + 2 * j] = -1.0
            w1[minus, 106 + 2 * i] = 1.0
            w1[minus, 116 + 2 * j] = -1.0
    for j in range(5):
        w1[51 + 2 * j, 115 + 2 * j] = 1.0
        w1[52 + 2 * j, 116 + 2 * j] = 1.0
    s0 = 1.0 / float(zs[1] - zs[0])
    s1 = 1.0 / float(zs[2] - zs[1])
    zcoeff = np.array([s0, -s0, s1 - s0])
    for k in range(3):
        w1[61 + 2 * k, 125:128] = zcoeff
        b1[61 + 2 * k] = -float(k)
        w1[62 + 2 * k, 125:128] = -zcoeff
        b1[62 + 2 * k] = float(k)

    w2[0, 0] = 1.0
    for k in range(3):
        w2[1 + k, 61 + 2 * k] = 1.0
        w2[1 + k, 62 + 2 * k] = 1.0
    for number, (i, j, k) in enumerate(node_indices):
        pair = i * 5 + j
        plus, minus = 4 + 2 * number, 5 + 2 * number
        w2[plus, 1 + 2 * pair] = 1.0
        w2[plus, 51 + 2 * j] = 1.0
        w2[plus, 61 + 2 * k] = -1.0
        w2[minus, 2 + 2 * pair] = 1.0
        w2[minus, 52 + 2 * j] = 1.0
        w2[minus, 62 + 2 * k] = -1.0

    w3[0, 0] = 1.0
    for number, (i, j, k) in enumerate(node_indices):
        row = 1 + number
        w3[row, 4 + 2 * number] = -1.0
        w3[row, 5 + 2 * number] = -1.0
        w3[row, 1 + k] = -1.0
        b3[row] = 1.0
    # Each color feature is exactly
    # ReLU(1-max(0,dx,dy,dz)-max(0,-dx,-dy,-dz)).
    state['alpha_linear.weight'][0, 0] = 180.0 / unit
    state['feature_linear.weight'][:] = np.eye(128, dtype=np.float32)
    base = np.clip(base, 0.015, 0.985)
    reference_logit = np.log(base / (1.0 - base))
    node_logits = np.log(node_colors / (1.0 - node_colors))
    for number in range(len(node_indices)):
        state['views_linears.0.weight'][number, 1 + number] = 1.0
        state['rgb_linear.weight'][:, number] = node_logits[number] - reference_logit
    state['rgb_linear.bias'][:] = reference_logit
    return state


def build(images, cameras, intrinsics):
    images = np.asarray(images, dtype=np.uint8)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    if images.ndim != 4 or images.shape[1:] != (400, 400, 3):
        raise ValueError('Expected images with shape (V,400,400,3).')
    views = images.shape[0]
    if cameras.shape != (views, 4, 4) or intrinsics.shape != (views, 3, 3):
        raise ValueError('Camera and intrinsic arrays do not match the images.')
    masks, distances, base = _prepare_images(images)
    initial_lower, initial_upper = _frustum_bounds(masks, cameras, intrinsics)
    coarse, coarse_step = _grid(initial_lower, initial_upper, 45)
    coarse_inside = _inside(coarse, cameras, intrinsics, distances)
    if not np.any(coarse_inside):
        raise ValueError('The silhouette intersection is empty.')
    selected = coarse[coarse_inside].astype(np.float64)
    lower = np.maximum(initial_lower, selected.min(axis=0) - 2.0 * coarse_step)
    upper = np.minimum(initial_upper, selected.max(axis=0) + 2.0 * coarse_step)
    del coarse, coarse_inside, selected
    n = 129
    points, step = _grid(lower, upper, n)
    occupied = _inside(points, cameras, intrinsics, distances).reshape(n, n, n)
    del points
    if not np.any(occupied):
        raise ValueError('The refined silhouette intersection is empty.')
    surface, normals, dout = _surface(occupied, lower, step, cameras,
                                      intrinsics, distances)
    extent = surface.max(axis=0) - surface.min(axis=0)
    unit = max(float(np.mean(extent)), 1.0e-4)
    center = 0.5 * (surface.max(axis=0) + surface.min(axis=0))
    plane_normals, plane_bounds = _support_planes(surface, step)
    balls = _empty_balls(occupied, dout, lower, step, plane_normals,
                         plane_bounds, center, unit)
    del occupied, dout
    colors = _surface_colors(surface, normals, images, cameras, intrinsics,
                              distances, step, unit, base)
    xs, ys, zs, indices, node_colors = _color_nodes(surface, colors, unit)
    state = _compile(plane_normals, plane_bounds, balls, xs, ys, zs,
                      indices, node_colors, base, unit)
    if sum(value.size for value in state.values()) != 84548:
        raise ValueError('Unexpected parameter count.')
    if not all(np.all(np.isfinite(value)) for value in state.values()):
        raise ValueError('Construction produced a nonfinite parameter.')
    return state
