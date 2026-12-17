import numpy as np
from scipy.ndimage import binary_fill_holes, label, distance_transform_edt, gaussian_filter1d


def _bilinear(a, u, v):
    h, w = a.shape[:2]
    u = np.clip(np.asarray(u, dtype=np.float64), 0.0, w - 1.0)
    v = np.clip(np.asarray(v, dtype=np.float64), 0.0, h - 1.0)
    x0 = np.floor(u).astype(np.int64)
    y0 = np.floor(v).astype(np.int64)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fu, fv = u - x0, v - y0
    if a.ndim == 3:
        fu, fv = fu[..., None], fv[..., None]
    return ((1.0 - fu) * (1.0 - fv) * a[y0, x0]
            + fu * (1.0 - fv) * a[y0, x1]
            + (1.0 - fu) * fv * a[y1, x0]
            + fu * fv * a[y1, x1])


def _project(points, camera, intrinsic):
    pc = (points - camera[:3, 3]) @ camera[:3, :3]
    depth = -pc[:, 2]
    denominator = np.where(depth > 1.e-10, depth, 1.0)
    u = intrinsic[0, 0] * pc[:, 0] / denominator + intrinsic[0, 2]
    v = intrinsic[1, 2] - intrinsic[1, 1] * pc[:, 1] / denominator
    return u, v, depth


def _grid(lo, hi, dimensions):
    nx, ny, nz = dimensions
    x = np.linspace(lo[0], hi[0], nx)
    y = np.linspace(lo[1], hi[1], ny)
    z = np.linspace(lo[2], hi[2], nz)
    zz, yy, xx = np.meshgrid(z, y, x, indexing='ij')
    points = np.stack((xx, yy, zz), axis=-1).reshape(-1, 3)
    return points, (x, y, z)


def _carve(points, cameras, intrinsics, distances, views, height, width):
    active = np.arange(points.shape[0], dtype=np.int64)
    for i in views:
        if active.size == 0:
            break
        u, v, depth = _project(points[active], cameras[i], intrinsics[i])
        valid = ((depth >= 2.0) & (depth <= 6.0)
                 & (u >= 0.0) & (u <= width - 1)
                 & (v >= 0.0) & (v <= height - 1))
        valid &= _bilinear(distances[i], u, v) >= -0.15
        active = active[valid]
    return active


def _pwl_coefficients(values, knots):
    # Constant extrapolation and exact linear interpolation between knots.
    slopes = np.diff(values) / np.diff(knots)
    coefficients = np.zeros(len(knots), dtype=np.float64)
    coefficients[0] = slopes[0]
    coefficients[1:-1] = np.diff(slopes)
    coefficients[-1] = -slopes[-1]
    return float(values[0]), coefficients


def _add_xyz(row, vector):
    # The first six hidden channels are positive/negative world coordinates.
    for a in range(3):
        row[2 * a] += vector[a]
        row[2 * a + 1] -= vector[a]


def build(images, cameras, intrinsics):
    images = np.asarray(images)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    nv, ih, iw, _ = images.shape
    masks, distances = [], []
    views, frustum_lo, frustum_hi, observed = [], [], [], []

    for i in range(nv):
        mask = np.min(images[i], axis=2) < 248
        components, count = label(mask)
        if count:
            sizes = np.bincount(components.ravel())
            sizes[0] = 0
            mask = components == np.argmax(sizes)
            mask = binary_fill_holes(mask)
        masks.append(mask)
        if not np.any(mask):
            distances.append(np.full((ih, iw), -1000.0, dtype=np.float32))
            continue
        distances.append((distance_transform_edt(mask)
                          - distance_transform_edt(~mask)).astype(np.float32))
        views.append(i)
        observed.append(images[i][mask][::32].astype(np.float64) / 255.0)
        yy, xx = np.nonzero(mask)
        us = (float(xx.min()) - 1.0, float(xx.max()) + 1.0)
        vs = (float(yy.min()) - 1.0, float(yy.max()) + 1.0)
        k = intrinsics[i]
        rays = np.array([[(u - k[0, 2]) / k[0, 0],
                          -(v - k[1, 2]) / k[1, 1], -1.0]
                         for v in vs for u in us])
        corners = np.concatenate((2.0 * rays, 6.0 * rays), axis=0)
        corners = corners @ cameras[i, :3, :3].T + cameras[i, :3, 3]
        frustum_lo.append(corners.min(axis=0))
        frustum_hi.append(corners.max(axis=0))

    if not views:
        raise ValueError('No foreground pixels were found.')
    fallback_color = np.median(np.concatenate(observed, axis=0), axis=0)
    lo = np.max(np.asarray(frustum_lo), axis=0)
    hi = np.min(np.asarray(frustum_hi), axis=0)
    if np.any(hi <= lo):
        raise ValueError('The silhouette frustum bounds do not intersect.')

    # Two predetermined spatial resolutions, without reconstruction scoring.
    coarse, _ = _grid(lo, hi, (64, 64, 64))
    active = _carve(coarse, cameras, intrinsics, distances, views, ih, iw)
    if active.size == 0:
        raise ValueError('The coarse silhouette intersection is empty.')
    spacing = (hi - lo) / 63.0
    surviving = coarse[active]
    refined_lo = np.maximum(lo, surviving.min(axis=0) - 1.5 * spacing)
    refined_hi = np.minimum(hi, surviving.max(axis=0) + 1.5 * spacing)
    del coarse, surviving, active

    nx, ny, nz = 80, 80, 256
    points, axes = _grid(refined_lo, refined_hi, (nx, ny, nz))
    active = _carve(points, cameras, intrinsics, distances, views, ih, iw)
    if active.size == 0:
        raise ValueError('The refined silhouette intersection is empty.')
    volume = np.zeros((nz, ny, nx), dtype=bool)
    volume.reshape(-1)[active] = True
    del points, active
    xaxis, yaxis, zaxis = axes
    dx, dy, dz = xaxis[1] - xaxis[0], yaxis[1] - yaxis[0], zaxis[1] - zaxis[0]
    occupied_z = np.flatnonzero(volume.any(axis=(1, 2)))
    occupied_x = np.flatnonzero(volume.any(axis=(0, 1)))
    occupied_y = np.flatnonzero(volume.any(axis=(0, 2)))
    zlo = zaxis[occupied_z[0]] - 0.5 * dz
    zhi = zaxis[occupied_z[-1]] + 0.5 * dz
    extent = zhi - zlo
    if extent <= 0.0:
        raise ValueError('Degenerate axial extent.')

    nside = 24
    angles_geometry = 2.0 * np.pi * np.arange(nside) / nside
    normals = np.stack((np.cos(angles_geometry), np.sin(angles_geometry)), axis=1)
    supports_raw = np.empty((len(occupied_z), nside))
    centers = np.empty((len(occupied_z), 2))
    radii = np.empty_like(centers)
    voxel_support = 0.35 * (np.abs(normals[:, 0]) * dx + np.abs(normals[:, 1]) * dy)
    for j, iz in enumerate(occupied_z):
        yi, xi = np.nonzero(volume[iz])
        xx, yy = xaxis[xi], yaxis[yi]
        supports_raw[j] = np.max(xx[:, None] * normals[None, :, 0]
                                 + yy[:, None] * normals[None, :, 1], axis=0) + voxel_support
        centers[j] = ((xx.min() + xx.max()) * 0.5, (yy.min() + yy.max()) * 0.5)
        radii[j] = ((xx.max() - xx.min() + dx) * 0.5,
                    (yy.max() - yy.min() + dy) * 0.5)
    body = ((zaxis[occupied_z] >= zlo + 0.15 * extent)
            & (zaxis[occupied_z] <= zlo + 0.85 * extent))
    if not np.any(body):
        body = np.ones(len(occupied_z), dtype=bool)
    center = np.median(centers[body], axis=0)
    reference_radii = 0.98 * np.median(radii[body], axis=0)
    rx = max(float(reference_radii[0]), 2.0 * dx)
    ry = max(float(reference_radii[1]), 2.0 * dy)
    cx, cy = float(center[0]), float(center[1])

    # Ten texture heights are included exactly among 28 geometric/color heights.
    texture_fractions = np.linspace(0.0, 1.0, 10)
    fractions = np.unique(np.concatenate((texture_fractions,
                            (np.arange(16) + 0.5) / 16.0, [0.015, 0.985])))
    nk = len(fractions)
    texture_indices = np.searchsorted(fractions, texture_fractions)
    zknots = zlo + extent * fractions
    texture_z = zknots[texture_indices]
    supports_raw = gaussian_filter1d(supports_raw, 0.55, axis=0, mode='nearest')
    supports = np.stack([np.interp(zknots, zaxis[occupied_z], supports_raw[:, k])
                         for k in range(nside)], axis=1)

    # Upper boundary heights are geometric observations, not estimated by regression.
    top_indices = np.max(np.where(volume, np.arange(nz)[:, None, None], -1), axis=0)
    top_valid = top_indices >= 0
    top_map = zaxis[np.maximum(top_indices, 0)] + 0.5 * dz
    nearest = distance_transform_edt(~top_valid, return_distances=False, return_indices=True)
    top_map = top_map[nearest[0], nearest[1]]
    gx, gy = np.meshgrid(xaxis, yaxis, indexing='xy')
    central = (((gx - cx) / rx) ** 2 + ((gy - cy) / ry) ** 2 < 0.45 ** 2) & top_valid
    top_reference = float(np.median(top_map[central])) if np.any(central) else float(zhi)
    cap_level = top_reference - 0.010 * extent

    def sample_colors(surface_points, surface_normals):
        surface_points = np.asarray(surface_points, dtype=np.float64)
        surface_normals = np.asarray(surface_normals, dtype=np.float64)
        surface_normals = surface_normals / np.maximum(
            np.sqrt(np.sum(surface_normals * surface_normals, axis=1, keepdims=True)), 1.e-12)
        sums = np.zeros((len(surface_points), 3), dtype=np.float64)
        totals = np.zeros(len(surface_points), dtype=np.float64)
        for i in views:
            u, v, depth = _project(surface_points, cameras[i], intrinsics[i])
            outward = cameras[i, :3, 3] - surface_points
            outward /= np.maximum(np.sqrt(np.sum(outward * outward, axis=1, keepdims=True)), 1.e-12)
            incidence = np.maximum(np.sum(outward * surface_normals, axis=1), 0.0)
            interior = np.clip((_bilinear(distances[i], u, v) - 0.4) / 1.5, 0.0, 1.0)
            valid = ((depth > 0.0) & (u >= 0.0) & (u <= iw - 1)
                     & (v >= 0.0) & (v <= ih - 1))
            weights = incidence ** 12 * interior * valid
            rgb = _bilinear(images[i], u, v) / 255.0
            sums += weights[:, None] * rgb
            totals += weights
        result = np.tile(fallback_color, (len(surface_points), 1))
        good = totals > 1.e-14
        result[good] = sums[good] / totals[good, None]
        return np.clip(result, 0.025, 0.975)

    na, nt = 8, 10
    angular_nodes = 2.0 * np.pi * np.arange(na) / na
    side_points, side_normals = [], []
    minimum_sample_z = zlo + 0.025 * extent
    maximum_sample_z = max(minimum_sample_z, top_reference - 0.045 * extent)
    for z in zknots:
        zs = float(np.clip(z, minimum_sample_z, maximum_sample_z))
        support_at_z = np.array([np.interp(zs, zknots, supports[:, k]) for k in range(nside)])
        gap = support_at_z - normals @ center
        for theta in angular_nodes:
            direction = np.array([rx * np.cos(theta), ry * np.sin(theta)])
            denominators = normals @ direction
            forward = denominators > 1.e-10
            radial_extent = max(0.0, float(np.min(gap[forward] / denominators[forward])))
            xy = center + radial_extent * direction
            side_points.append([xy[0], xy[1], zs])
            side_normals.append([np.cos(theta) / rx, np.sin(theta) / ry, 0.0])
    side_rgb = sample_colors(side_points, side_normals).reshape(nk, na, 3)
    side_logits = np.log(side_rgb / (1.0 - side_rgb))
    common_logits = side_logits.mean(axis=1)

    cap_offset = 0.6
    cap_xy = np.array([[cx, cy], [cx + cap_offset * rx, cy],
                       [cx - cap_offset * rx, cy], [cx, cy + cap_offset * ry],
                       [cx, cy - cap_offset * ry]])
    cap_heights = _bilinear(top_map, (cap_xy[:, 0] - xaxis[0]) / dx,
                            (cap_xy[:, 1] - yaxis[0]) / dy) - 0.25 * dz
    cap_points = np.column_stack((cap_xy, cap_heights))
    cap_rgb = sample_colors(cap_points, np.tile([0.0, 0.0, 1.0], (5, 1)))
    cap_logits = np.log(cap_rgb / (1.0 - cap_rgb))

    # Allocate precisely the required architecture.
    W = [np.zeros((128, 63), dtype=np.float64)]
    W += [np.zeros((128, 128), dtype=np.float64) for _ in range(3)]
    B = [np.zeros(128, dtype=np.float64) for _ in range(4)]
    for a in range(3):
        W[0][2 * a, a] = 10.0
        W[0][2 * a + 1, a] = -10.0

    axial_start = 6
    tangent_start = axial_start + nk
    mixed_start = tangent_start + na
    cap_first = mixed_start + na * nt
    cosine_first = cap_first + 2
    if cosine_first + 2 > 128:
        raise ValueError('Analytic channel allocation exceeded the architecture.')

    for j, f in enumerate(fractions):
        W[0][axial_start + j, 2] = 10.0 / extent
        B[0][axial_start + j] = -zlo / extent - f

    angular_spacing = 2.0 * np.pi / na
    texture_spacing = extent / (nt - 1)
    tangents = []
    tangent_biases = []
    for a, theta in enumerate(angular_nodes):
        tangent = np.array([-np.sin(theta) / (rx * np.sin(angular_spacing)),
                             np.cos(theta) / (ry * np.sin(angular_spacing)), 0.0])
        bias = -tangent[0] * cx - tangent[1] * cy
        tangents.append(tangent)
        tangent_biases.append(bias)
        W[0][tangent_start + a, :3] = 10.0 * tangent
        B[0][tangent_start + a] = bias
        for j in range(nt):
            index = mixed_start + a * nt + j
            vector = tangent.copy()
            vector[2] -= 1.0 / texture_spacing
            W[0][index, :3] = 10.0 * vector
            B[0][index] = bias + texture_z[j] / texture_spacing

    # A cosine supplies an analytic near-quadratic radial coordinate.
    # Frequency 16 in q is frequency 1.6 in the original world coordinates.
    frequency_level = 4
    world_frequency = 1.6
    sin_start = 3 + 6 * frequency_level
    cos_start = sin_start + 3
    cap_depth = 0.60 * np.sqrt(rx * ry)
    cap_width = max(0.0015 * extent, 0.35 * dz)
    gate_vector = np.zeros(63, dtype=np.float64)
    gate_vector[2] = 10.0
    gate_bias = -cap_level + cap_depth
    for a, coordinate, radius in ((0, cx, rx), (1, cy, ry)):
        multiplier = 2.0 * cap_depth / (world_frequency ** 2 * radius ** 2)
        gate_bias -= multiplier
        gate_vector[sin_start + a] = multiplier * np.sin(world_frequency * coordinate)
        gate_vector[cos_start + a] = multiplier * np.cos(world_frequency * coordinate)
        W[0][cosine_first + a, sin_start + a] = np.sin(world_frequency * coordinate)
        W[0][cosine_first + a, cos_start + a] = np.cos(world_frequency * coordinate)
        B[0][cosine_first + a] = 1.0
    W[0][cap_first] = gate_vector / cap_width
    W[0][cap_first + 1] = gate_vector / cap_width
    B[0][cap_first] = gate_bias / cap_width
    B[0][cap_first + 1] = gate_bias / cap_width - 1.0

    npatches = na * nt
    guard_start = npatches
    geometry_start = guard_start + na
    lower_row = geometry_start + nside
    upper_row = lower_row + 1
    common_start = upper_row + 1
    cap_gate_row = common_start + 6
    cap_color_start = cap_gate_row + 1

    # Hexagonal nodal tents on a triangulated angle/height grid:
    # relu(1 + s - relu(s) - relu(v) - relu(s-v)).
    for a in range(na):
        for j in range(nt):
            row = a * nt + j
            _add_xyz(W[1][row], tangents[a])
            B[1][row] = 1.0 + tangent_biases[a]
            W[1][row, tangent_start + a] -= 1.0
            W[1][row, axial_start + texture_indices[j]] -= nt - 1
            W[1][row, mixed_start + row] -= 1.0
        theta = angular_nodes[a]
        radial = np.array([np.cos(theta) / rx, np.sin(theta) / ry, 0.0])
        row = guard_start + a
        _add_xyz(W[1][row], -4.0 * radial)
        B[1][row] = 4.0 * (0.25 + radial[0] * cx + radial[1] * cy)

    epsilon = max(0.0035 * extent, 0.8 * max(dx, dy))
    for a in range(nside):
        row = geometry_start + a
        initial, coefficients = _pwl_coefficients(supports[:, a], fractions)
        _add_xyz(W[1][row], np.array([normals[a, 0], normals[a, 1], 0.0]) / epsilon)
        W[1][row, axial_start:axial_start + nk] -= coefficients / epsilon
        B[1][row] = 1.0 - initial / epsilon
    _add_xyz(W[1][lower_row], np.array([0.0, 0.0, -1.0 / epsilon]))
    B[1][lower_row] = 1.0 + zlo / epsilon
    _add_xyz(W[1][upper_row], np.array([0.0, 0.0, 1.0 / epsilon]))
    B[1][upper_row] = 1.0 - zhi / epsilon

    for c in range(3):
        initial, coefficients = _pwl_coefficients(common_logits[:, c], fractions)
        row = common_start + 2 * c
        W[1][row, axial_start:axial_start + nk] = coefficients
        B[1][row] = initial
        W[1][row + 1] = -W[1][row]
        B[1][row + 1] = -initial
    W[1][cap_gate_row, cap_first] = 1.0
    W[1][cap_gate_row, cap_first + 1] = -1.0

    # Explicit five-point separable interpolation of cap logits.
    # These are interpolation differences, not solved or optimized coefficients.
    denominator_x = 1.0 - np.cos(world_frequency * cap_offset * rx)
    denominator_y = 1.0 - np.cos(world_frequency * cap_offset * ry)
    linear_x = (cap_logits[1] - cap_logits[2]) / (2.0 * cap_offset * rx)
    linear_y = (cap_logits[3] - cap_logits[4]) / (2.0 * cap_offset * ry)
    even_x = 0.5 * (cap_logits[1] + cap_logits[2]) - cap_logits[0]
    even_y = 0.5 * (cap_logits[3] + cap_logits[4]) - cap_logits[0]
    for c in range(3):
        row = cap_color_start + 2 * c
        _add_xyz(W[1][row], np.array([linear_x[c], linear_y[c], 0.0]))
        W[1][row, cosine_first] = -even_x[c] / denominator_x
        W[1][row, cosine_first + 1] = -even_y[c] / denominator_y
        B[1][row] = (cap_logits[0, c] - linear_x[c] * cx - linear_y[c] * cy
                      + 2.0 * even_x[c] / denominator_x
                      + 2.0 * even_y[c] / denominator_y)
        W[1][row + 1] = -W[1][row]
        B[1][row + 1] = -B[1][row]

    # Bound the cap interpolant analytically for exact off-state suppression.
    xb = max(abs(xaxis[occupied_x[0]] - cx), abs(xaxis[occupied_x[-1]] - cx)) + dx
    yb = max(abs(yaxis[occupied_y[0]] - cy), abs(yaxis[occupied_y[-1]] - cy)) + dy
    ex = ((1.0 - np.cos(world_frequency * xb)) if world_frequency * xb < np.pi else 2.0) / denominator_x
    ey = ((1.0 - np.cos(world_frequency * yb)) if world_frequency * yb < np.pi else 2.0) / denominator_y
    cap_bounds = (np.abs(cap_logits[0]) + np.abs(linear_x) * xb + np.abs(linear_y) * yb
                  + np.abs(even_x) * ex + np.abs(even_y) * ey + 0.1)
    common_bounds = np.max(np.abs(common_logits), axis=0) + 0.1

    common_third = npatches
    cap_third = common_third + 6
    density_third = cap_third + 6
    for a in range(na):
        for j in range(nt):
            row = a * nt + j
            W[2][row, row] = 1.0
            W[2][row, guard_start + a] = -1.0
            W[2][row, cap_gate_row] = -1.0
    for c in range(3):
        for sign in range(2):
            row = common_third + 2 * c + sign
            W[2][row, common_start + 2 * c + sign] = 1.0
            W[2][row, cap_gate_row] = -common_bounds[c]
            row = cap_third + 2 * c + sign
            W[2][row, cap_color_start + 2 * c + sign] = 1.0
            W[2][row, cap_gate_row] = cap_bounds[c]
            B[2][row] = -cap_bounds[c]
    W[2][density_third, geometry_start:upper_row + 1] = -1.0
    B[2][density_third] = 1.0

    for c in range(3):
        row = 2 * c
        for a in range(na):
            for j in range(nt):
                index = a * nt + j
                iz = texture_indices[j]
                W[3][row, index] = side_logits[iz, a, c] - common_logits[iz, c]
        W[3][row, common_third + 2 * c] = 1.0
        W[3][row, common_third + 2 * c + 1] = -1.0
        W[3][row, cap_third + 2 * c] = 1.0
        W[3][row, cap_third + 2 * c + 1] = -1.0
        W[3][row + 1] = -W[3][row]
    W[3][6, density_third] = 1.0

    result = {}
    for j in range(4):
        result['pts_linears.%d.weight' % j] = W[j].astype(np.float32)
        result['pts_linears.%d.bias' % j] = B[j].astype(np.float32)
    alpha_weight = np.zeros((1, 128), dtype=np.float32)
    alpha_weight[0, 6] = 350.0 / extent
    result['alpha_linear.weight'] = alpha_weight
    result['alpha_linear.bias'] = np.zeros(1, dtype=np.float32)
    feature_weight = np.zeros((128, 128), dtype=np.float32)
    view_weight = np.zeros((64, 155), dtype=np.float32)
    for j in range(6):
        feature_weight[j, j] = 1.0
        view_weight[j, j] = 1.0
    result['feature_linear.weight'] = feature_weight
    result['feature_linear.bias'] = np.zeros(128, dtype=np.float32)
    result['views_linears.0.weight'] = view_weight
    result['views_linears.0.bias'] = np.zeros(64, dtype=np.float32)
    rgb_weight = np.zeros((3, 64), dtype=np.float32)
    for c in range(3):
        rgb_weight[c, 2 * c] = 1.0
        rgb_weight[c, 2 * c + 1] = -1.0
    result['rgb_linear.weight'] = rgb_weight
    result['rgb_linear.bias'] = np.zeros(3, dtype=np.float32)
    assert sum(value.size for value in result.values()) == 84548
    assert all(np.isfinite(value).all() for value in result.values())
    return result
