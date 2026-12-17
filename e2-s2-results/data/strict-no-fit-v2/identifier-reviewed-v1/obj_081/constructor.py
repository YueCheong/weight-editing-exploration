import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
import math


def _logit(a):
    a = np.clip(np.asarray(a, dtype=np.float64), 0.025, 0.975)
    return np.log(a / (1.0 - a))


def _foreground(images):
    masks, distances, palette = [], [], []
    for im in images:
        border = np.concatenate((im[0], im[-1], im[:, 0], im[:, -1]), axis=0)
        background = np.median(border.astype(np.float32), axis=0)
        difference = np.max(np.abs(im.astype(np.float32) - background), axis=2)
        mask = difference > 12.0
        mask = ndi.binary_closing(mask, structure=np.ones((3, 3), dtype=bool))
        mask = ndi.binary_fill_holes(mask)
        labels, count = ndi.label(mask)
        if count == 0:
            raise ValueError('No foreground component detected')
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        mask = labels == int(np.argmax(sizes))
        mask = ndi.binary_fill_holes(mask)
        sdf = ndi.distance_transform_edt(mask) - ndi.distance_transform_edt(~mask)
        interior = ndi.binary_erosion(mask, iterations=2)
        pixels = im[interior if np.any(interior) else mask]
        stride = max(1, len(pixels) // 4000)
        palette.append(pixels[::stride].astype(np.float32) / 255.0)
        masks.append(mask)
        distances.append(sdf.astype(np.float32))
    base = np.median(np.concatenate(palette, axis=0), axis=0)
    return np.stack(masks), np.stack(distances), base


def _frustum_bounds(masks, cameras, intrinsics):
    lower = np.full(3, -np.inf, dtype=np.float64)
    upper = np.full(3, np.inf, dtype=np.float64)
    for mask, camera, intrinsic in zip(masks, cameras, intrinsics):
        yy, xx = np.nonzero(mask)
        u0, u1 = float(xx.min()) - 2.0, float(xx.max()) + 2.0
        v0, v1 = float(yy.min()) - 2.0, float(yy.max()) + 2.0
        pixels = np.array([[u0, v0], [u0, v1], [u1, v0], [u1, v1]])
        rays = np.column_stack(((pixels[:, 0] - intrinsic[0, 2]) / intrinsic[0, 0],
                                -(pixels[:, 1] - intrinsic[1, 2]) / intrinsic[1, 1],
                                -np.ones(4)))
        local = (np.array([2.0, 6.0])[:, None, None] * rays[None]).reshape(-1, 3)
        world = local @ camera[:3, :3].T + camera[:3, 3]
        lower = np.maximum(lower, world.min(axis=0))
        upper = np.minimum(upper, world.max(axis=0))
    if np.any(upper <= lower):
        raise ValueError('Foreground frustum bounds do not intersect')
    return lower, upper


def _carve(lower, upper, resolution, distances, cameras, intrinsics):
    axes = tuple(np.linspace(lower[k], upper[k], resolution, dtype=np.float32)
                 for k in range(3))
    points = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1, 3)
    keep = np.ones(len(points), dtype=bool)
    for sdf, camera, intrinsic in zip(distances, cameras, intrinsics):
        active = np.flatnonzero(keep)
        for start in range(0, len(active), 180000):
            ids = active[start:start + 180000]
            local = (points[ids].astype(np.float64) - camera[:3, 3]) @ camera[:3, :3]
            depth = -local[:, 2]
            denominator = np.maximum(depth, 1.0e-8)
            u = intrinsic[0, 0] * local[:, 0] / denominator + intrinsic[0, 2]
            v = -intrinsic[1, 1] * local[:, 1] / denominator + intrinsic[1, 2]
            value = ndi.map_coordinates(sdf, np.vstack((v, u)), order=1,
                                        mode='constant', cval=-1000000.0,
                                        prefilter=False)
            keep[ids] = (depth >= 2.0) & (depth <= 6.0) & (value >= -0.8)
    return axes, keep.reshape((resolution, resolution, resolution))


def _geometry(occupancy, axes, cells):
    x, y, z = [a.astype(np.float64) for a in axes]
    step = np.array([a[1] - a[0] for a in (x, y, z)])
    occupied = np.argwhere(occupancy)
    low = np.array([axes[k][occupied[:, k].min()] for k in range(3)]) - step / 2.0
    high = np.array([axes[k][occupied[:, k].max()] for k in range(3)]) + step / 2.0
    scale = float(np.max(high - low))
    yc = float((low[1] + high[1]) / 2.0)
    halfwidth = float((high[1] - low[1]) / 2.0)
    central = np.abs(y - yc) <= 0.30 * halfwidth
    edge = (np.abs(y - yc) >= 0.72 * halfwidth) & (np.abs(y - yc) <= 0.88 * halfwidth)
    present_xy = np.any(occupancy, axis=2)
    low_xy = z[np.argmax(occupancy, axis=2)] - step[2] / 2.0
    high_xy = z[len(z) - 1 - np.argmax(occupancy[:, :, ::-1], axis=2)] + step[2] / 2.0
    top = np.full(len(x), np.nan)
    bottom = np.full(len(x), np.nan)
    edge_top = np.full(len(x), np.nan)
    edge_bottom = np.full(len(x), np.nan)
    for i in range(len(x)):
        use = central & present_xy[i]
        if np.any(use):
            top[i] = np.median(high_xy[i, use])
            bottom[i] = np.median(low_xy[i, use])
        use = edge & present_xy[i]
        if np.any(use):
            edge_top[i] = np.median(high_xy[i, use])
            edge_bottom[i] = np.median(low_xy[i, use])
    valid = np.isfinite(top) & np.isfinite(bottom)
    if np.count_nonzero(valid) < 3:
        raise ValueError('Insufficient central profile support')
    xv = x[valid]
    upper_profile = ndi.gaussian_filter1d(top[valid], 0.7, mode='nearest')
    lower_profile = ndi.gaussian_filter1d(bottom[valid], 0.7, mode='nearest')
    xp = np.concatenate(([xv[0] - step[0] / 2.0], xv, [xv[-1] + step[0] / 2.0]))
    up = np.concatenate(([upper_profile[0]], upper_profile, [upper_profile[-1]]))
    down = np.concatenate(([lower_profile[0]], lower_profile, [lower_profile[-1]]))
    arc_steps = np.sqrt(np.diff(xp) ** 2 + 0.25 * np.diff(up) ** 2
                        + 0.25 * np.diff(down) ** 2)
    arc = np.concatenate(([0.0], np.cumsum(arc_steps)))
    knots = np.interp(np.linspace(0.0, arc[-1], cells + 1), arc, xp)
    upper_knots = np.interp(knots, xp, up)
    lower_knots = np.interp(knots, xp, down)
    width = np.diff(knots)
    slope_top = np.diff(upper_knots) / width
    slope_bottom = np.diff(lower_knots) / width
    normal_top = np.sqrt(1.0 + slope_top ** 2)
    normal_bottom = np.sqrt(1.0 + slope_bottom ** 2)
    mid = (knots[:-1] + knots[1:]) / 2.0
    mid_top = (upper_knots[:-1] + upper_knots[1:]) / 2.0
    mid_bottom = (lower_knots[:-1] + lower_knots[1:]) / 2.0
    thickness = np.maximum(mid_top - mid_bottom, step[2])
    level = int(np.clip(math.floor(math.log2(9.0 / halfwidth) + 0.5), 0, 8))
    frequency = (2.0 ** level) / 10.0
    denominator = (1.0 - math.cos(frequency * halfwidth)) ** 2
    edge_factor = ((1.0 - math.cos(frequency * 0.8 * halfwidth)) ** 2) / denominator
    edge_valid = np.isfinite(edge_top) & np.isfinite(edge_bottom)
    if np.count_nonzero(edge_valid) >= 2:
        et = np.interp(mid, x[edge_valid], edge_top[edge_valid])
        eb = np.interp(mid, x[edge_valid], edge_bottom[edge_valid])
        radius_top = (mid_top - et) / (normal_top * edge_factor)
        radius_bottom = (eb - mid_bottom) / (normal_bottom * edge_factor)
        radius_left = (x[edge_valid][0] - step[0] / 2.0 - knots[0]) / edge_factor
        radius_right = (knots[-1] - x[edge_valid][-1] - step[0] / 2.0) / edge_factor
    else:
        radius_top = np.zeros(cells)
        radius_bottom = np.zeros(cells)
        radius_left = radius_right = 0.0
    radius_top = np.clip(radius_top, 0.0, np.minimum(0.09 * scale, 0.30 * thickness / normal_top))
    radius_bottom = np.clip(radius_bottom, 0.0, np.minimum(0.09 * scale, 0.30 * thickness / normal_bottom))
    radius_left = float(np.clip(radius_left, 0.0, 0.08 * scale))
    radius_right = float(np.clip(radius_right, 0.0, 0.08 * scale))
    yz = np.any(occupancy, axis=0)
    z_present = np.any(yz, axis=0)
    left_y = y[np.argmax(yz, axis=0)] - step[1] / 2.0
    right_y = y[len(y) - 1 - np.argmax(yz[::-1], axis=0)] + step[1] / 2.0
    z0, z1 = float(low[2]), float(high[2])
    anchors = np.array([z0 + 0.22 * (z1 - z0), z0 + 0.78 * (z1 - z0)])
    left_values, right_values = [], []
    for anchor in anchors:
        selection = z_present & (np.abs(z - anchor) <= 0.07 * (z1 - z0))
        if not np.any(selection):
            available = np.flatnonzero(z_present)
            selection = np.zeros(len(z), dtype=bool)
            selection[available[np.argmin(np.abs(z[available] - anchor))]] = True
        left_values.append(float(np.median(left_y[selection])))
        right_values.append(float(np.median(right_y[selection])))
    left_slope = (left_values[1] - left_values[0]) / (anchors[1] - anchors[0])
    right_slope = (right_values[1] - right_values[0]) / (anchors[1] - anchors[0])
    return dict(x=knots, upper=upper_knots, lower=lower_knots,
                top_radius=radius_top, bottom_radius=radius_bottom,
                left_radius=radius_left, right_radius=radius_right,
                left_slope=left_slope, left_bias=left_values[0] - left_slope * anchors[0],
                right_slope=right_slope, right_bias=right_values[0] - right_slope * anchors[0],
                yc=yc, halfwidth=halfwidth, level=level, denominator=denominator,
                z0=z0, z1=z1, scale=scale, step=step,
                epsilon=float(0.65 * np.max(step) + 0.002 * scale))


def _surface_observations(images, cameras, intrinsics, distances, occupancy, axes, base):
    boundary = occupancy & ~ndi.binary_erosion(occupancy, structure=np.ones((3, 3, 3), dtype=bool))
    indices = np.argwhere(boundary)
    points = np.column_stack([axes[k][indices[:, k]] for k in range(3)]).astype(np.float64)
    step = np.array([float(a[1] - a[0]) for a in axes])
    smooth = ndi.gaussian_filter(occupancy.astype(np.float32), 1.0)
    normals = np.empty_like(points)
    # These finite differences describe voxel-boundary orientation only.
    for k in range(3):
        before, after = indices.copy(), indices.copy()
        before[:, k] = np.maximum(before[:, k] - 1, 0)
        after[:, k] = np.minimum(after[:, k] + 1, occupancy.shape[k] - 1)
        normals[:, k] = (smooth[tuple(before.T)] - smooth[tuple(after.T)]) / (2.0 * step[k])
    normals /= np.maximum(np.sqrt(np.sum(normals * normals, axis=1, keepdims=True)), 1.0e-12)
    del smooth
    total = np.zeros((len(points), 3), dtype=np.float64)
    weights = np.zeros(len(points), dtype=np.float64)
    directions = cameras[:, :3, 2]
    view_weights = 1.0 / np.maximum(np.sum(directions @ directions.T > 0.985, axis=1), 1)
    tolerance = 2.2 * float(np.sqrt(np.sum(step * step)))
    height, width = images.shape[1:3]
    for view, (camera, intrinsic) in enumerate(zip(cameras, intrinsics)):
        local = (points - camera[:3, 3]) @ camera[:3, :3]
        depth = -local[:, 2]
        u = intrinsic[0, 0] * local[:, 0] / np.maximum(depth, 1.0e-8) + intrinsic[0, 2]
        v = -intrinsic[1, 1] * local[:, 1] / np.maximum(depth, 1.0e-8) + intrinsic[1, 2]
        ui, vi = np.rint(u).astype(np.int64), np.rint(v).astype(np.int64)
        on_screen = (depth > 0.0) & (ui >= 0) & (ui < width) & (vi >= 0) & (vi < height)
        ids = np.flatnonzero(on_screen)
        if len(ids) == 0:
            continue
        # A geometric depth buffer establishes sample visibility; no network is rendered.
        buffer = np.full(height * width, np.inf, dtype=np.float32)
        np.minimum.at(buffer, vi[ids] * width + ui[ids], depth[ids].astype(np.float32))
        buffer = ndi.minimum_filter(buffer.reshape(height, width), size=3,
                                    mode='constant', cval=np.inf)
        ids = ids[depth[ids] <= buffer[vi[ids], ui[ids]] + tolerance]
        if len(ids) == 0:
            continue
        interior = ndi.map_coordinates(distances[view], np.vstack((v[ids], u[ids])),
                                       order=1, mode='constant', cval=-1000.0, prefilter=False)
        ids = ids[interior > 1.5]
        if len(ids) == 0:
            continue
        to_camera = camera[:3, 3] - points[ids]
        to_camera /= np.maximum(np.sqrt(np.sum(to_camera * to_camera, axis=1, keepdims=True)), 1.0e-12)
        facing = np.sum(normals[ids] * to_camera, axis=1)
        use = facing > 0.15
        ids, facing = ids[use], facing[use]
        if len(ids) == 0:
            continue
        image = ndi.gaussian_filter(images[view].astype(np.float32) / 255.0, sigma=(0.55, 0.55, 0.0))
        rgb = np.column_stack([ndi.map_coordinates(image[:, :, c], np.vstack((v[ids], u[ids])),
                                                   order=1, mode='nearest', prefilter=False)
                               for c in range(3)])
        weight = view_weights[view] * facing ** 2
        total[ids] += weight[:, None] * rgb
        weights[ids] += weight
    colors = np.broadcast_to(base, total.shape).astype(np.float64).copy()
    observed = weights > 1.0e-10
    colors[observed] = total[observed] / weights[observed, None]
    return indices, points, normals, colors, observed, weights


def _color_nodes(indices, points, normals, colors, observed, confidence, axes, geometry, nx, nz, base):
    central = observed & (np.abs(points[:, 1] - geometry['yc']) <= 0.50 * geometry['halfwidth'])
    if not np.any(central):
        central = observed.copy()
    nodes = np.stack(np.meshgrid(np.arange(nx), np.arange(nz), indexing='ij'), axis=-1).reshape(-1, 2)
    node_colors = np.broadcast_to(base, (nx * nz, 3)).astype(np.float64).copy()
    if np.any(central):
        iz_count = len(axes[2])
        keys = indices[central, 0] * iz_count + indices[central, 2]
        sample_weights = 0.1 + np.minimum(confidence[central], 1.0)
        length = len(axes[0]) * iz_count
        counts = np.bincount(keys, weights=sample_weights, minlength=length)
        sums = np.column_stack([np.bincount(keys, weights=sample_weights * colors[central, c], minlength=length)
                                for c in range(3)])
        valid = np.flatnonzero(counts > 0.0)
        cloud_colors = sums[valid] / counts[valid, None]
        world_x = axes[0][valid // iz_count]
        world_z = axes[2][valid % iz_count]
        xi = np.interp(world_x, geometry['x'], np.linspace(0.0, nx - 1.0, len(geometry['x'])))
        eta = (world_z - geometry['z0']) * (nz - 1.0) / (geometry['z1'] - geometry['z0'])
        tree = cKDTree(np.column_stack((xi, eta)))
        count = min(16, len(valid))
        distance, nearest = tree.query(nodes.astype(np.float64), k=count)
        if count == 1:
            distance, nearest = distance[:, None], nearest[:, None]
        # Fixed normalized neighbor interpolation of observed pixel averages.
        weight = 1.0 / (0.05 + distance * distance) ** 2
        node_colors = np.sum(weight[:, :, None] * cloud_colors[nearest], axis=1) / np.sum(weight, axis=1)[:, None]
    y_nodes = np.linspace(geometry['yc'] - geometry['halfwidth'],
                          geometry['yc'] + geometry['halfwidth'], 7)
    y_colors = np.broadcast_to(base, (7, 3)).astype(np.float64).copy()
    exposed = observed & ((normals[:, 0] > 0.18) | (normals[:, 2] > 0.18))
    bandwidth = 0.65 * (y_nodes[1] - y_nodes[0])
    for j, location in enumerate(y_nodes):
        use = exposed & (np.abs(points[:, 1] - location) <= bandwidth)
        if np.any(use):
            y_colors[j] = np.median(colors[use], axis=0)
    y_offsets = np.clip(_logit(y_colors) - _logit(y_colors[3]), -0.5, 0.5)
    return _logit(node_colors), y_nodes, y_offsets


def build(images, cameras, intrinsics):
    images = np.asarray(images, dtype=np.uint8)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    masks, distances, base = _foreground(images)
    lower, upper = _frustum_bounds(masks, cameras, intrinsics)
    coarse_axes, coarse = _carve(lower, upper, 64, distances, cameras, intrinsics)
    coarse_indices = np.argwhere(coarse)
    if len(coarse_indices) == 0:
        raise ValueError('Empty silhouette intersection')
    coarse_step = (upper - lower) / 63.0
    tight_lower = np.array([coarse_axes[k][coarse_indices[:, k].min()] for k in range(3)]) - 1.75 * coarse_step
    tight_upper = np.array([coarse_axes[k][coarse_indices[:, k].max()] for k in range(3)]) + 1.75 * coarse_step
    axes, occupancy = _carve(np.maximum(lower, tight_lower), np.minimum(upper, tight_upper),
                             176, distances, cameras, intrinsics)
    occupancy = ndi.binary_closing(occupancy, structure=ndi.generate_binary_structure(3, 1))
    labels, count = ndi.label(occupancy)
    if count == 0:
        raise ValueError('Empty detailed silhouette intersection')
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    occupancy = labels == int(np.argmax(sizes))
    del labels, coarse, coarse_indices
    cells, color_nx, color_nz = 29, 15, 8
    geometry = _geometry(occupancy, axes, cells)
    observations = _surface_observations(images, cameras, intrinsics, distances, occupancy, axes, base)
    node_logits, y_nodes, y_offsets = _color_nodes(*observations, axes, geometry, color_nx, color_nz, base)

    parameters = {}
    for layer in range(4):
        parameters['pts_linears.%d.weight' % layer] = np.zeros((128, 63 if layer == 0 else 128), dtype=np.float32)
        parameters['pts_linears.%d.bias' % layer] = np.zeros(128, dtype=np.float32)
    for name, shape in [('alpha_linear.weight', (1, 128)), ('alpha_linear.bias', (1,)),
                        ('feature_linear.weight', (128, 128)), ('feature_linear.bias', (128,)),
                        ('views_linears.0.weight', (64, 155)), ('views_linears.0.bias', (64,)),
                        ('rgb_linear.weight', (3, 64)), ('rgb_linear.bias', (3,))]:
        parameters[name] = np.zeros(shape, dtype=np.float32)
    w0, b0 = parameters['pts_linears.0.weight'], parameters['pts_linears.0.bias']
    w1, b1 = parameters['pts_linears.1.weight'], parameters['pts_linears.1.bias']
    w2, b2 = parameters['pts_linears.2.weight'], parameters['pts_linears.2.bias']
    w3, b3 = parameters['pts_linears.3.weight'], parameters['pts_linears.3.bias']

    def plane(row, normal, bias, radius=0.0):
        # Raw positional channels are world XYZ divided by ten.
        w0[row, :3] = 10.0 * np.asarray(normal, dtype=np.float64)
        b0[row] = bias
        if radius > 0.0:
            amplitude = radius / geometry['denominator']
            b0[row] += 1.5 * amplitude
            # (1-cos(t))^2 = 1.5 - 2*cos(t) + 0.5*cos(2*t).
            for level, coefficient in ((geometry['level'], -2.0 * amplitude),
                                       (geometry['level'] + 1, 0.5 * amplitude)):
                phase = (2.0 ** level) * geometry['yc'] / 10.0
                w0[row, 3 + 6 * level + 1] += coefficient * math.sin(phase)
                w0[row, 6 + 6 * level + 1] += coefficient * math.cos(phase)

    knots, top, bottom = geometry['x'], geometry['upper'], geometry['lower']
    for j in range(cells):
        dx = knots[j + 1] - knots[j]
        top_slope = (top[j + 1] - top[j]) / dx
        bottom_slope = (bottom[j + 1] - bottom[j]) / dx
        top_normalizer = math.sqrt(1.0 + top_slope * top_slope)
        bottom_normalizer = math.sqrt(1.0 + bottom_slope * bottom_slope)
        plane(4 * j, [-1.0, 0.0, 0.0], knots[j], geometry['left_radius'] if j == 0 else 0.0)
        plane(4 * j + 1, [1.0, 0.0, 0.0], -knots[j + 1],
              geometry['right_radius'] if j == cells - 1 else 0.0)
        plane(4 * j + 2, [-top_slope / top_normalizer, 0.0, 1.0 / top_normalizer],
              (top_slope * knots[j] - top[j]) / top_normalizer, geometry['top_radius'][j])
        plane(4 * j + 3, [bottom_slope / bottom_normalizer, 0.0, -1.0 / bottom_normalizer],
              (bottom[j] - bottom_slope * knots[j]) / bottom_normalizer, geometry['bottom_radius'][j])
    side_left, side_right = 4 * cells, 4 * cells + 1
    a = geometry['left_slope']
    norm = math.sqrt(1.0 + a * a)
    plane(side_left, [0.0, -1.0 / norm, a / norm], geometry['left_bias'] / norm)
    a = geometry['right_slope']
    norm = math.sqrt(1.0 + a * a)
    plane(side_right, [0.0, 1.0 / norm, -a / norm], -geometry['right_bias'] / norm)
    raw = [4 * cells + 2 + k for k in range(3)]
    offsets = np.array([float(a[0]) for a in axes]) - 2.0 * geometry['scale']
    for k in range(3):
        normal = np.zeros(3)
        normal[k] = 1.0
        plane(raw[k], normal, -offsets[k])

    epsilon = geometry['epsilon']
    for j in range(cells):
        w1[j, 4 * j:4 * j + 4] = -1.0 / epsilon
        w1[j, side_left] = -1.0 / epsilon
        w1[j, side_right] = -1.0 / epsilon
        b1[j] = 1.0

    # A monotone, explicitly interpolated coordinate concentrates color samples
    # where the observed profile changes rapidly. It does not move the geometry.
    xi_coefficients = np.zeros(128, dtype=np.float64)
    slopes = ((color_nx - 1.0) / cells) / np.diff(knots)
    xi_coefficients[raw[0]] = slopes[0]
    for j in range(1, cells):
        xi_coefficients[4 * (j - 1) + 1] += slopes[j] - slopes[j - 1]
    xi_bias = slopes[0] * (offsets[0] - knots[0])
    eta_coefficients = np.zeros(128, dtype=np.float64)
    z_spacing = (geometry['z1'] - geometry['z0']) / (color_nz - 1.0)
    eta_coefficients[raw[2]] = 1.0 / z_spacing
    eta_bias = (offsets[2] - geometry['z0']) / z_spacing
    cursor = cells
    x_hinges = []
    for i in range(color_nx):
        x_hinges.append(cursor)
        w1[cursor] = xi_coefficients
        b1[cursor] = xi_bias - i
        cursor += 1
    z_hinges = []
    for j in range(color_nz):
        z_hinges.append(cursor)
        w1[cursor] = eta_coefficients
        b1[cursor] = eta_bias - j
        cursor += 1
    diagonal_hinges = {}
    for diagonal in range(-(color_nz - 1), color_nx):
        diagonal_hinges[diagonal] = cursor
        w1[cursor] = xi_coefficients - eta_coefficients
        b1[cursor] = xi_bias - eta_bias - diagonal
        cursor += 1
    xi_channel = cursor
    xi_shift = 4.0 + float(np.max(slopes)) * epsilon
    w1[cursor] = xi_coefficients
    b1[cursor] = xi_bias + xi_shift
    cursor += 1
    y_hinges = []
    for location in y_nodes:
        y_hinges.append(cursor)
        w1[cursor, raw[1]] = 1.0
        b1[cursor] = offsets[1] - location
        cursor += 1

    w2[0, :cells] = 1.0
    # Exact nodal hats on a regular triangular lattice:
    # phi(u,v) = ReLU(1+u-ReLU(u)-ReLU(v)-ReLU(u-v)).
    for i in range(color_nx):
        for j in range(color_nz):
            row = 1 + i * color_nz + j
            w2[row, xi_channel] = 1.0
            w2[row, x_hinges[i]] = -1.0
            w2[row, z_hinges[j]] = -1.0
            w2[row, diagonal_hinges[i - j]] = -1.0
            b2[row] = 1.0 - xi_shift - i
    y_start = 1 + color_nx * color_nz
    for j, channel in enumerate(y_hinges):
        w2[y_start + j, channel] = 1.0

    w3[0, 0] = 1.0
    baseline = _logit(base)
    color_shift = 12.0
    y_slopes = np.diff(y_offsets, axis=0) / np.diff(y_nodes)[:, None]
    y_changes = np.concatenate((y_slopes[:1], np.diff(y_slopes, axis=0), -y_slopes[-1:]), axis=0)
    for c in range(3):
        w3[1 + c, 1:1 + color_nx * color_nz] = node_logits[:, c] - baseline[c]
        w3[1 + c, y_start:y_start + 7] = y_changes[:, c]
        b3[1 + c] = color_shift + baseline[c] + y_offsets[0, c]
    parameters['alpha_linear.weight'][0, 0] = 240.0 / geometry['scale']
    for c in range(3):
        parameters['feature_linear.weight'][c, 1 + c] = 1.0
        parameters['views_linears.0.weight'][c, c] = 1.0
        parameters['rgb_linear.weight'][c, c] = 1.0
        parameters['rgb_linear.bias'][c] = -color_shift
    return parameters
