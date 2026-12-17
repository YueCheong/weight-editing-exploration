import numpy as np
from scipy import ndimage as ndi


def _bilinear(a, u, v):
    u = np.asarray(u, dtype=np.float64).reshape(-1)
    v = np.asarray(v, dtype=np.float64).reshape(-1)
    h, w = a.shape[:2]
    valid = np.isfinite(u) & np.isfinite(v) & (u >= 0) & (u <= w - 1) & (v >= 0) & (v <= h - 1)
    u = np.clip(np.nan_to_num(u, nan=0.0, posinf=float(w - 1), neginf=0.0), 0, w - 1)
    v = np.clip(np.nan_to_num(v, nan=0.0, posinf=float(h - 1), neginf=0.0), 0, h - 1)
    x0 = np.floor(u).astype(np.int64)
    y0 = np.floor(v).astype(np.int64)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    tx = u - x0
    ty = v - y0
    if a.ndim == 3:
        tx = tx[:, None]
        ty = ty[:, None]
    result = ((1 - tx) * (1 - ty) * a[y0, x0] + tx * (1 - ty) * a[y0, x1]
              + (1 - tx) * ty * a[y1, x0] + tx * ty * a[y1, x1])
    return result, valid


def _project(points, camera, intrinsic):
    local = (points - camera[:3, 3]) @ camera[:3, :3]
    depth = -local[:, 2]
    safe = np.maximum(depth, 1.0e-9)
    u = intrinsic[0, 0] * local[:, 0] / safe + intrinsic[0, 2]
    v = intrinsic[1, 2] - intrinsic[1, 1] * local[:, 1] / safe
    return u, v, depth


def _foreground(images):
    masks = np.min(images, axis=3) < 247
    for k in range(len(masks)):
        labels, count = ndi.label(masks[k])
        if count:
            sizes = np.bincount(labels.ravel())
            sizes[0] = 0
            masks[k] = labels == int(np.argmax(sizes))
    return masks


def _frustum_bounds(masks, cameras, intrinsics):
    lower = np.full(3, -np.inf)
    upper = np.full(3, np.inf)
    for k in range(len(masks)):
        yy, xx = np.nonzero(masks[k])
        if not len(xx):
            continue
        us = [float(xx.min()) - 1.0, float(xx.max()) + 1.0]
        vs = [float(yy.min()) - 1.0, float(yy.max()) + 1.0]
        intrinsic = intrinsics[k]
        rays = np.array([[(u - intrinsic[0, 2]) / intrinsic[0, 0],
                          -(v - intrinsic[1, 2]) / intrinsic[1, 1], -1.0]
                         for u in us for v in vs])
        rays = rays @ cameras[k, :3, :3].T
        origin = cameras[k, :3, 3]
        endpoints = np.concatenate((origin + 2.0 * rays, origin + 6.0 * rays), axis=0)
        lower = np.maximum(lower, endpoints.min(axis=0))
        upper = np.minimum(upper, endpoints.max(axis=0))
    if not np.all(np.isfinite(lower)) or np.any(upper <= lower):
        raise ValueError('Foreground frusta have no finite common bounds.')
    return lower - 0.01, upper + 0.01


def _grid(axes):
    return np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1, 3)


def _carve(points, masks, cameras, intrinsics):
    alive = np.ones(len(points), dtype=bool)
    overhead = int(np.argmax(cameras[:, 2, 2]))
    order = [overhead] + [int(k) for k in np.argsort(cameras[:, 2, 2], kind='stable') if int(k) != overhead]
    for k in order:
        ids = np.flatnonzero(alive)
        if not len(ids):
            break
        for start in range(0, len(ids), 160000):
            take = ids[start:start + 160000]
            u, v, depth = _project(points[take], cameras[k], intrinsics[k])
            foreground, valid = _bilinear(masks[k], u, v)
            alive[take] = valid & (depth >= 2.0) & (depth <= 6.0) & (foreground >= 0.20)
    return alive


def _visual_hull(masks, cameras, intrinsics):
    lower, upper = _frustum_bounds(masks, cameras, intrinsics)
    coarse_axes = [np.linspace(lower[j], upper[j], 48) for j in range(3)]
    points = _grid(coarse_axes)
    alive = _carve(points, masks, cameras, intrinsics)
    occupied = points[alive]
    if not len(occupied):
        raise ValueError('The supplied silhouettes have an empty sampled intersection.')
    spacing = np.array([a[1] - a[0] for a in coarse_axes])
    lower = np.maximum(lower, occupied.min(axis=0) - 2.0 * spacing)
    upper = np.minimum(upper, occupied.max(axis=0) + 2.0 * spacing)
    dimensions = (144, 144, 112)
    axes = [np.linspace(lower[j], upper[j], dimensions[j]) for j in range(3)]
    points = _grid(axes)
    alive = _carve(points, masks, cameras, intrinsics)
    hull = alive.reshape(dimensions).astype(np.float32)
    if not np.any(hull):
        raise ValueError('The refined visual hull is empty.')
    return axes, hull


def _height_bounds(axes, hull):
    area = hull.sum(axis=(0, 1), dtype=np.float64)
    area = ndi.gaussian_filter1d(area, 1.0)
    peak = int(np.argmax(area))
    low_candidates = np.flatnonzero(area[:peak + 1] >= 0.62 * area[peak])
    low = int(low_candidates[0])
    dz = axes[2][1] - axes[2][0]
    bottom = float(axes[2][low] - 0.5 * dz)
    top = float(axes[2][peak] + 0.5 * dz)
    if top - bottom < 4.0 * dz:
        occupied = np.flatnonzero(area > 0.10 * area.max())
        bottom = float(axes[2][occupied[0]])
        top = float(axes[2][occupied[-1]])
    return bottom, top


def _hole_center(masks, cameras, intrinsics, height):
    k = int(np.argmax(cameras[:, 2, 2]))
    holes = ndi.binary_fill_holes(masks[k]) & ~masks[k]
    labels, count = ndi.label(holes)
    if count:
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        yy, xx = np.nonzero(labels == int(np.argmax(sizes)))
    else:
        yy, xx = np.nonzero(masks[k])
    u = float(np.mean(xx))
    v = float(np.mean(yy))
    intrinsic = intrinsics[k]
    direction = cameras[k, :3, :3] @ np.array([(u - intrinsic[0, 2]) / intrinsic[0, 0],
                                               -(v - intrinsic[1, 2]) / intrinsic[1, 1], -1.0])
    origin = cameras[k, :3, 3]
    distance = (height - origin[2]) / direction[2]
    return (origin + distance * direction)[:2]


def _hull_values(points, axes, hull):
    spacing = np.array([a[1] - a[0] for a in axes])
    lower = np.array([a[0] for a in axes])
    coordinates = ((points - lower) / spacing).T
    return ndi.map_coordinates(hull, coordinates, order=1, mode='constant', cval=0.0, prefilter=False)


def _radial_profile(axes, hull, center, height, angles, maximum_radius):
    radii = np.linspace(0.0, maximum_radius, 384)
    directions = np.stack((np.cos(angles), np.sin(angles)), axis=1)
    xy = center[None, None, :] + directions[:, None, :] * radii[None, :, None]
    values = np.zeros(xy.shape[:2], dtype=np.float32)
    dz = axes[2][1] - axes[2][0]
    for offset in (-0.5 * dz, 0.0, 0.5 * dz):
        p = np.empty(xy.shape[:2] + (3,), dtype=np.float64)
        p[..., :2] = xy
        p[..., 2] = height + offset
        value = _hull_values(p.reshape(-1, 3), axes, hull).reshape(values.shape)
        values = np.maximum(values, value)
    inside = ndi.binary_closing(values >= 0.45, structure=np.ones((1, 3), dtype=bool))
    inner = np.full(len(angles), np.nan)
    outer = np.full(len(angles), np.nan)
    dr = radii[1] - radii[0]
    for i in range(len(angles)):
        changes = np.diff(np.concatenate(([False], inside[i], [False])).astype(np.int8))
        starts = np.flatnonzero(changes == 1)
        ends = np.flatnonzero(changes == -1)
        if len(starts):
            longest = int(np.argmax(ends - starts))
            inner[i] = max(0.0, float(radii[starts[longest]] - 0.5 * dr))
            outer[i] = float(radii[ends[longest] - 1] + 0.5 * dr)
    return inner, outer


def _boundary_planes(center, angles, upper_inner, upper_outer, lower_inner, lower_outer, z_upper, z_lower, sectors):
    outer_planes = []
    inner_planes = []
    for radii_upper, radii_lower, destination, reverse in (
            (upper_outer, lower_outer, outer_planes, False),
            (upper_inner, lower_inner, inner_planes, True)):
        for i in range(sectors):
            j0 = 4 * i
            j1 = (4 * (i + 1)) % len(angles)
            jm = (4 * i + 2) % len(angles)
            e0 = np.array([np.cos(angles[j0]), np.sin(angles[j0])])
            e1 = np.array([np.cos(angles[j1]), np.sin(angles[j1])])
            em = np.array([np.cos(angles[jm]), np.sin(angles[jm])])
            p0 = np.array([center[0] + radii_upper[j0] * e0[0], center[1] + radii_upper[j0] * e0[1], z_upper])
            p1 = np.array([center[0] + radii_upper[j1] * e1[0], center[1] + radii_upper[j1] * e1[1], z_upper])
            pm = np.array([center[0] + radii_lower[jm] * em[0], center[1] + radii_lower[jm] * em[1], z_lower])
            normal = np.cross(p1 - p0, pm - p0)
            normal /= max(float(np.sqrt(np.sum(normal * normal))), 1.0e-12)
            if np.dot(normal[:2], em) < 0:
                normal = -normal
            if reverse:
                normal = -normal
            destination.append((normal, -float(np.dot(normal, p0))))
    return outer_planes, inner_planes


def _filtered_image(image, mask, sigma):
    core = ndi.binary_erosion(mask, iterations=1)
    if not np.any(core):
        core = mask
    weight = core.astype(np.float32)
    denominator = ndi.gaussian_filter(weight, sigma)
    numerator = ndi.gaussian_filter(image.astype(np.float32) * (1.0 / 255.0) * weight[..., None], (sigma, sigma, 0.0))
    result = numerator / np.maximum(denominator[..., None], 1.0e-8)
    indices = ndi.distance_transform_edt(~core, return_distances=False, return_indices=True)
    outside = ~core
    result[outside] = result[indices[0, outside], indices[1, outside]]
    return result.astype(np.float32)


def _sample_surface(point, normal, masks, cameras, intrinsics, sources, top_sources, top_ids, axes, hull, is_top):
    if is_top:
        ids = top_ids
    else:
        ids = np.arange(len(cameras))
    origins = cameras[ids, :3, 3]
    vectors = origins - point
    distances = np.sqrt(np.sum(vectors * vectors, axis=1))
    directions = vectors / np.maximum(distances[:, None], 1.0e-9)
    front = np.maximum(directions @ normal, 0.0)
    weights = front ** (8 if is_top else 4)
    visibility = np.ones(len(ids), dtype=bool)
    if not is_top:
        spacing = max(float(a[1] - a[0]) for a in axes)
        steps = np.linspace(max(0.035, 2.5 * spacing), 2.2, 52)
        checks = point[None, None, :] + directions[:, None, :] * steps[None, :, None]
        occupied = _hull_values(checks.reshape(-1, 3), axes, hull).reshape(len(ids), -1)
        visibility = np.max(occupied, axis=1) < 0.45
    colors = np.zeros((len(ids), 3), dtype=np.float64)
    foreground = np.zeros(len(ids), dtype=np.float64)
    for j, k in enumerate(ids):
        k = int(k)
        u, v, depth = _project(point[None, :], cameras[k], intrinsics[k])
        fg, valid = _bilinear(masks[k], u, v)
        foreground[j] = float(fg[0]) if valid[0] and depth[0] > 0 else 0.0
        source = top_sources[k] if is_top else sources[k]
        color, unused = _bilinear(source, u, v)
        colors[j] = color[0]
    primary = weights * foreground * visibility
    if primary.sum() <= 1.0e-12:
        primary = weights * foreground
    if primary.sum() <= 1.0e-12:
        primary = weights + 1.0e-6
    selected = np.argsort(primary, kind='stable')[-min(5, len(ids)):]
    weights_selected = primary[selected]
    return np.sum(colors[selected] * weights_selected[:, None], axis=0) / weights_selected.sum()


def _radius_on_plane(plane, center, direction, z):
    normal, bias = plane
    denominator = float(np.dot(normal[:2], direction))
    if abs(denominator) < 1.0e-10:
        denominator = 1.0e-10 if denominator >= 0 else -1.0e-10
    return -(float(np.dot(normal[:2], center)) + normal[2] * z + bias) / denominator


def _color_grids(images, masks, cameras, intrinsics, axes, hull, center, outer_planes, inner_planes, bottom, top, grid_size):
    sources = np.empty(images.shape, dtype=np.float32)
    for k in range(len(images)):
        sources[k] = _filtered_image(images[k], masks[k], 3.0)
    top_ids = np.argsort(cameras[:, 2, 2], kind='stable')[-min(6, len(cameras)):]
    top_sources = {int(k): _filtered_image(images[k], masks[k], 6.0) for k in top_ids}
    xs = np.linspace(axes[0][0], axes[0][-1], grid_size)
    ys = np.linspace(axes[1][0], axes[1][-1], grid_size)
    height = top - bottom
    levels = [bottom + 0.25 * height, bottom + 0.72 * height, top]
    colors = np.empty((3, grid_size * grid_size, 3), dtype=np.float64)
    sectors = len(outer_planes)
    spacing = max(float(axes[0][1] - axes[0][0]), float(axes[1][1] - axes[1][0]))
    inset = max(0.008, 0.6 * spacing)
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            delta = np.array([x, y]) - center
            radius = float(np.sqrt(np.sum(delta * delta)))
            theta = float(np.arctan2(delta[1], delta[0]) % (2 * np.pi)) if radius > 1.0e-12 else 0.0
            direction = np.array([np.cos(theta), np.sin(theta)])
            sector = min(sectors - 1, int(theta * sectors / (2 * np.pi)))
            for level, z in enumerate(levels):
                ro = _radius_on_plane(outer_planes[sector], center, direction, z)
                ri = _radius_on_plane(inner_planes[sector], center, direction, z)
                if level == 2:
                    pad = max(0.025, 1.5 * spacing)
                    if ro - ri > 2 * pad:
                        r = float(np.clip(radius, ri + pad, ro - pad))
                    else:
                        r = 0.5 * (ri + ro)
                    point = np.array([center[0] + r * direction[0], center[1] + r * direction[1], z])
                    normal = np.array([0.0, 0.0, 1.0])
                else:
                    use_inner = abs(radius - ri) < abs(radius - ro)
                    plane = inner_planes[sector] if use_inner else outer_planes[sector]
                    r = ri if use_inner else ro
                    normal = plane[0]
                    point = np.array([center[0] + r * direction[0], center[1] + r * direction[1], z]) - inset * normal
                colors[level, i * grid_size + j] = _sample_surface(
                    point, normal, masks, cameras, intrinsics, sources, top_sources, top_ids, axes, hull, level == 2)
    colors = np.clip(colors, 0.008, 0.992)
    logits = np.log(colors / (1.0 - colors))
    return xs, ys, logits, levels


def _empty_parameters():
    result = {}
    for i, width in enumerate((63, 128, 128, 128)):
        result['pts_linears.%d.weight' % i] = np.zeros((128, width), dtype=np.float32)
        result['pts_linears.%d.bias' % i] = np.zeros(128, dtype=np.float32)
    for name, shape in (('alpha_linear', (1, 128)), ('feature_linear', (128, 128)),
                        ('views_linears.0', (64, 155)), ('rgb_linear', (3, 64))):
        result[name + '.weight'] = np.zeros(shape, dtype=np.float32)
        result[name + '.bias'] = np.zeros(shape[0], dtype=np.float32)
    return result


def build(images, cameras, intrinsics):
    images = np.asarray(images, dtype=np.uint8)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    masks = _foreground(images)
    axes, hull = _visual_hull(masks, cameras, intrinsics)
    bottom, top = _height_bounds(axes, hull)
    height = top - bottom
    center = _hole_center(masks, cameras, intrinsics, top)
    sectors = 26
    grid_size = 10
    angles = np.arange(4 * sectors, dtype=np.float64) * (2 * np.pi / (4 * sectors))
    corners = np.array([[x, y] for x in (axes[0][0], axes[0][-1]) for y in (axes[1][0], axes[1][-1])])
    maximum_radius = float(np.max(np.sqrt(np.sum((corners - center) ** 2, axis=1))))
    z_upper = top - 0.025 * height
    z_lower = bottom + 0.15 * height
    upper_inner, upper_outer = _radial_profile(axes, hull, center, z_upper, angles, maximum_radius)
    lower_inner, lower_outer = _radial_profile(axes, hull, center, z_lower, angles, maximum_radius)
    valid_upper = np.isfinite(upper_inner)
    if not np.any(valid_upper):
        raise ValueError('No radial material intervals were found in the visual hull.')
    typical_inner = float(np.median(upper_inner[valid_upper]))
    upper_inner[~valid_upper] = typical_inner
    upper_outer[~valid_upper] = max(0.001, typical_inner - 0.015)
    invalid_lower = ~np.isfinite(lower_inner)
    lower_inner[invalid_lower] = upper_inner[invalid_lower]
    lower_outer[invalid_lower] = np.maximum(0.001, upper_inner[invalid_lower] - 0.015)
    for array in (upper_inner, upper_outer, lower_inner, lower_outer):
        array[:] = np.median(np.stack((np.roll(array, 1), array.copy(), np.roll(array, -1))), axis=0)
    outer_planes, inner_planes = _boundary_planes(
        center, angles, upper_inner, upper_outer, lower_inner, lower_outer, z_upper, z_lower, sectors)
    xs, ys, palette, levels = _color_grids(
        images, masks, cameras, intrinsics, axes, hull, center, outer_planes, inner_planes, bottom, top, grid_size)

    parameters = _empty_parameters()
    weights = [parameters['pts_linears.%d.weight' % i] for i in range(4)]
    biases = [parameters['pts_linears.%d.bias' % i] for i in range(4)]
    w0, w1, w2, w3 = weights
    b0, b1, b2, b3 = biases

    # All plane coefficients act on original world XYZ through q = XYZ / 10.
    for i in range(sectors):
        theta = 2 * np.pi * i / sectors
        normal = np.array([np.sin(theta), -np.cos(theta), 0.0])
        w0[i, :3] = 10 * normal
        b0[i] = -np.dot(normal[:2], center)
        for row, plane in ((sectors + i, outer_planes[i]), (2 * sectors + i, inner_planes[i])):
            w0[row, :3] = 10 * plane[0]
            b0[row] = plane[1]
    top_row = 3 * sectors
    bottom_row = top_row + 1
    w0[top_row, 2] = 10.0
    b0[top_row] = -top
    w0[bottom_row, 2] = -10.0
    b0[bottom_row] = bottom
    epsilon = max(0.006, 0.65 * max(axes[0][1] - axes[0][0], axes[1][1] - axes[1][0]))
    for i in range(sectors):
        rows = [i, (i + 1 + sectors // 2) % sectors, sectors + i, 2 * sectors + i, top_row, bottom_row]
        w1[i, rows] = -1.0 / epsilon
        b1[i] = 1.0

    # Shared hinges form the exact nodal hats of a fixed triangular grid.
    cursor = bottom_row + 1
    x_rows = np.arange(cursor, cursor + grid_size)
    cursor += grid_size
    y_rows = np.arange(cursor, cursor + grid_size)
    cursor += grid_size
    diagonal_rows = np.arange(cursor, cursor + 2 * grid_size - 1)
    cursor += 2 * grid_size - 1
    linear_u = cursor
    cursor += 1
    hx = float(xs[1] - xs[0])
    hy = float(ys[1] - ys[0])
    for i in range(grid_size):
        w0[x_rows[i], 0] = 10.0 / hx
        b0[x_rows[i]] = -xs[0] / hx - i
        w0[y_rows[i], 1] = 10.0 / hy
        b0[y_rows[i]] = -ys[0] / hy - i
    for k, diagonal in enumerate(range(-(grid_size - 1), grid_size)):
        row = diagonal_rows[k]
        w0[row, 0] = 10.0 / hx
        w0[row, 1] = -10.0 / hy
        b0[row] = -xs[0] / hx + ys[0] / hy - diagonal
    w0[linear_u, 0] = 10.0 / hx
    b0[linear_u] = -xs[0] / hx + 2.0
    hat_start = sectors
    hat_count = grid_size * grid_size
    for i in range(grid_size):
        for j in range(grid_size):
            row = hat_start + i * grid_size + j
            w1[row, linear_u] = 1.0
            w1[row, x_rows[i]] = -1.0
            w1[row, y_rows[j]] = -1.0
            w1[row, diagonal_rows[i - j + grid_size - 1]] = -1.0
            b1[row] = 1.0 - i - 2.0

    # Two height ramps interpolate lower wall, upper wall, and upper surface colors.
    ramp_bounds = [(levels[0], levels[1]),
                   (top - max(0.025, 0.05 * height), top - max(0.003, 0.008 * height))]
    ramp_rows = []
    for k, (start, end) in enumerate(ramp_bounds):
        first, second = cursor, cursor + 1
        cursor += 2
        scale = 1.0 / (end - start)
        w0[first, 2] = 10 * scale
        b0[first] = -start * scale
        w0[second, 2] = 10 * scale
        b0[second] = -end * scale
        row = sectors + hat_count + k
        w1[row, first] = 1.0
        w1[row, second] = -1.0
        ramp_rows.append(row)

    w2[0, :sectors] = 1.0
    color_offset = 10.0
    differences = [palette[1] - palette[0], palette[2] - palette[1]]
    magnitudes = [max(1.0, float(np.max(np.abs(difference)))) for difference in differences]
    hats = slice(hat_start, hat_start + hat_count)
    for channel in range(3):
        w2[1 + channel, hats] = palette[0, :, channel]
        b2[1 + channel] = color_offset
        for k in range(2):
            row = 4 + 3 * k + channel
            w2[row, hats] = differences[k][:, channel] / magnitudes[k]
            b2[row] = 1.0
    for k in range(2):
        w2[10 + k, ramp_rows[k]] = 1.0

    w3[0, 0] = 1.0
    for channel in range(3):
        w3[1 + channel, 1 + channel] = 1.0
    for k in range(2):
        w3[4 + k, 10 + k] = 1.0

    # Fixed interpolation of x^2 on [-2, 2] implements
    # d*t = ((d+t)^2 - (d-t)^2)/4, with no estimated coefficients.
    feature = parameters['feature_linear.weight']
    for channel in range(3):
        feature[channel, 1 + channel] = 1.0
    row = 6
    step = 0.4
    initial_slope = -4.0 + step
    for k in range(2):
        magnitude = magnitudes[k]
        for channel in range(3):
            feature[channel, 4 + k] += magnitude * initial_slope / 2.0
            for knot_index in range(1, 10):
                knot = -2.0 + step * knot_index
                for sign in (1.0, -1.0):
                    w3[row, 4 + 3 * k + channel] = 1.0
                    w3[row, 10 + k] = sign
                    b3[row] = -1.0 - knot
                    feature[channel, row] = sign * magnitude * step / 2.0
                    row += 1

    parameters['alpha_linear.weight'][0, 0] = 120.0
    for channel in range(3):
        parameters['views_linears.0.weight'][channel, channel] = 1.0
        parameters['rgb_linear.weight'][channel, channel] = 1.0
        parameters['rgb_linear.bias'][channel] = -color_offset
    return parameters
