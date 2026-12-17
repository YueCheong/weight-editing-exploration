import numpy as np
from scipy import ndimage


def build(images, cameras, intrinsics):
    images = np.asarray(images)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    V, H, W, channels = images.shape
    if channels != 3 or cameras.shape != (V, 4, 4):
        raise ValueError('Invalid input shapes')

    masks = []
    fields = []
    foreground_medians = []
    lower = np.full(3, -np.inf)
    upper = np.full(3, np.inf)
    structure = np.ones((3, 3), dtype=bool)

    # Intersect conservative world AABBs of the foreground camera frusta.
    for v in range(V):
        deficit = 255 - images[v].astype(np.int16)
        mask = np.max(deficit, axis=2) > 8
        mask = ndimage.binary_closing(mask, structure=structure)
        mask = ndimage.binary_fill_holes(mask)
        yy, xx = np.nonzero(mask)
        if xx.size == 0:
            raise ValueError('An input image has no detectable foreground')
        masks.append(mask)
        inside = ndimage.distance_transform_edt(mask)
        outside = ndimage.distance_transform_edt(~mask)
        fields.append((inside - outside).astype(np.float32))
        foreground_medians.append(np.median(images[v][mask], axis=0) / 255.0)
        uv = np.array([
            [xx.min() - 1.0, yy.min() - 1.0],
            [xx.min() - 1.0, yy.max() + 1.0],
            [xx.max() + 1.0, yy.min() - 1.0],
            [xx.max() + 1.0, yy.max() + 1.0]
        ], dtype=np.float64)
        K = intrinsics[v]
        rays = np.column_stack(((uv[:, 0] - K[0, 2]) / K[0, 0],
                                -(uv[:, 1] - K[1, 2]) / K[1, 1],
                                -np.ones(4)))
        world_rays = rays @ cameras[v, :3, :3].T
        origin = cameras[v, :3, 3]
        corners = np.concatenate((origin + 2.0 * world_rays,
                                  origin + 6.0 * world_rays), axis=0)
        lower = np.maximum(lower, corners.min(axis=0))
        upper = np.minimum(upper, corners.max(axis=0))
    if np.any(upper <= lower) or not np.all(np.isfinite(lower + upper)):
        raise ValueError('Foreground frusta have inconsistent bounds')

    def project(points, view):
        # Row-vector equivalent of R.T @ (point - translation).
        pc = (points - cameras[view, :3, 3]) @ cameras[view, :3, :3]
        depth = -pc[:, 2]
        denominator = np.maximum(depth, 1.0e-9)
        K = intrinsics[view]
        u = K[0, 0] * pc[:, 0] / denominator + K[0, 2]
        vv = K[1, 2] - K[1, 1] * pc[:, 1] / denominator
        return u, vv, depth

    def sample_scalar(array, u, vv, outside_value=-1000.0):
        return ndimage.map_coordinates(array, np.vstack((vv, u)), order=1,
                                       mode='constant', cval=outside_value,
                                       prefilter=False)

    def carve(points):
        live = np.arange(points.shape[0])
        for view in range(V):
            if live.size == 0:
                break
            u, vv, depth = project(points[live], view)
            signed_distance = sample_scalar(fields[view], u, vv)
            keep = ((depth >= 2.0) & (depth <= 6.0) &
                    (signed_distance >= -0.15))
            live = live[keep]
        return live

    axis = int(np.argmax(upper - lower))
    transverse = [j for j in range(3) if j != axis]
    a, b = transverse

    # A coarse geometric intersection establishes tighter bounds.
    coarse_shape = np.full(3, 49, dtype=int)
    coarse_shape[axis] = 193
    coarse_axes = [np.linspace(lower[j], upper[j], int(coarse_shape[j]))
                   for j in range(3)]
    mesh = np.meshgrid(*coarse_axes, indexing='ij')
    coarse = np.stack(mesh, axis=-1).reshape(-1, 3)
    del mesh
    occupied = coarse[carve(coarse)]
    if occupied.shape[0] == 0:
        raise ValueError('The silhouette intersection is empty')
    coarse_step = (upper - lower) / (coarse_shape - 1)
    tight_lower = np.maximum(lower, occupied.min(axis=0) - 2.0 * coarse_step)
    tight_upper = np.minimum(upper, occupied.max(axis=0) + 2.0 * coarse_step)
    del coarse, occupied

    # Dense, independent cross-section intersections; no shape parameters
    # are optimized against images.
    nx = 144
    ny = 144
    nz = 385
    xv = np.linspace(tight_lower[a], tight_upper[a], nx)
    yv = np.linspace(tight_lower[b], tight_upper[b], ny)
    zv = np.linspace(tight_lower[axis], tight_upper[axis], nz)
    dx = float(xv[1] - xv[0])
    dy = float(yv[1] - yv[0])
    dz = float(zv[1] - zv[0])
    angles = 2.0 * np.pi * np.arange(16) / 16.0
    normals2 = np.column_stack((np.cos(angles), np.sin(angles)))
    voxel_pad = 0.5 * (np.abs(normals2[:, 0]) * dx +
                       np.abs(normals2[:, 1]) * dy)
    dense_support = np.full((nz, 16), np.nan)
    dense_center = np.full((nz, 2), np.nan)

    for first in range(0, nz, 8):
        last = min(first + 8, nz)
        X, Y, Z = np.meshgrid(xv, yv, zv[first:last], indexing='ij')
        points = np.empty((X.size, 3), dtype=np.float64)
        points[:, a] = X.ravel()
        points[:, b] = Y.ravel()
        points[:, axis] = Z.ravel()
        retained = carve(points)
        surviving = points[retained]
        slots = retained % (last - first)
        for local in range(last - first):
            section = surviving[slots == local][:, transverse]
            if section.shape[0] == 0:
                continue
            j = first + local
            dense_center[j] = 0.5 * (section.min(axis=0) + section.max(axis=0))
            dense_support[j] = (section @ normals2.T).max(axis=0) + voxel_pad
    del X, Y, Z, points, surviving

    valid = np.isfinite(dense_support[:, 0])
    valid_indices = np.flatnonzero(valid)
    if valid_indices.size < 4:
        raise ValueError('Insufficient nonempty cross-sections')
    for j in range(2):
        dense_center[:, j] = np.interp(zv, zv[valid], dense_center[valid, j])
    for j in range(16):
        dense_support[:, j] = np.interp(zv, zv[valid], dense_support[valid, j])
    dense_center = ndimage.gaussian_filter1d(dense_center, 0.65, axis=0,
                                             mode='nearest')
    dense_support = ndimage.gaussian_filter1d(dense_support, 0.65, axis=0,
                                              mode='nearest')
    zlow = zv[valid_indices[0]] - 0.5 * dz
    zhigh = zv[valid_indices[-1]] + 0.5 * dz
    count = 124
    knots = np.linspace(zlow, zhigh, count)
    center = np.column_stack([np.interp(knots, zv, dense_center[:, j])
                              for j in range(2)])
    support = np.column_stack([np.interp(knots, zv, dense_support[:, j])
                               for j in range(16)])
    support[0] = center[0] @ normals2.T
    support[-1] = center[-1] @ normals2.T

    # Twelve angular surface samples per section. Global transverse scales
    # define only the color sectors; density uses the measured support planes.
    sx = max(float(np.median(0.5 * (support[:, 0] + support[:, 8]))), 2.0 * dx)
    sy = max(float(np.median(0.5 * (support[:, 4] + support[:, 12]))), 2.0 * dy)
    sectors = 12
    theta = 2.0 * np.pi * np.arange(sectors) / sectors
    radial = np.column_stack((sx * np.cos(theta), sy * np.sin(theta)))
    gaps = np.maximum(support - center @ normals2.T, 0.0)
    denominator = radial @ normals2.T
    positive = denominator > 1.0e-12
    distances = gaps[:, None, :] / np.where(positive[None, :, :],
                                            denominator[None, :, :], 1.0)
    distances = np.where(positive[None, :, :], distances, np.inf)
    active = np.argmin(distances, axis=2)
    radial_length = np.min(distances, axis=2)
    surface_xy = center[:, None, :] + radial_length[:, :, None] * radial[None, :, :]
    surface = np.empty((count, sectors, 3), dtype=np.float64)
    surface[:, :, a] = surface_xy[:, :, 0]
    surface[:, :, b] = surface_xy[:, :, 1]
    surface[:, :, axis] = knots[:, None]
    derivative = np.gradient(support, knots, axis=0)
    surface_normals = np.zeros_like(surface)
    surface_normals[:, :, a] = normals2[active, 0]
    surface_normals[:, :, b] = normals2[active, 1]
    surface_normals[:, :, axis] = -derivative[np.arange(count)[:, None], active]
    planar_normals = surface_normals.copy()
    planar_normals[:, :, axis] = 0.0
    surface_normals /= np.maximum(np.sqrt(np.sum(surface_normals ** 2,
                                                 axis=2, keepdims=True)), 1.0e-12)
    P = surface.reshape(-1, 3)
    SN = surface_normals.reshape(-1, 3)
    PN = planar_normals.reshape(-1, 3)

    def inside_profile(points, margin):
        z = points[:, axis]
        indices = np.searchsorted(knots, z, side='right') - 1
        indices = np.clip(indices, 0, count - 2)
        fraction = (z - knots[indices]) / (knots[indices + 1] - knots[indices])
        bounds = ((1.0 - fraction[:, None]) * support[indices] +
                  fraction[:, None] * support[indices + 1])
        transverse_projection = points[:, transverse] @ normals2.T
        return ((z > knots[0]) & (z < knots[-1]) &
                np.all(transverse_projection < bounds - margin, axis=1))

    # Direct image statistics, with finite geometric occlusion tests.
    sums = np.zeros((P.shape[0], 3), dtype=np.float64)
    totals = np.zeros(P.shape[0], dtype=np.float64)
    fallback_sums = np.zeros_like(sums)
    fallback_totals = np.zeros_like(totals)
    diagonal = float(np.sqrt(np.sum((tight_upper - tight_lower) ** 2)))
    visibility_steps = np.geomspace(max(2.0 * max(dx, dy), 0.003),
                                    max(2.0 * diagonal, 0.1), 32)
    visibility_margin = 0.75 * max(dx, dy)

    for view in range(V):
        u, vv, depth = project(P, view)
        sd = sample_scalar(fields[view], u, vv)
        in_frame = ((u >= 0.0) & (u <= W - 1.0) &
                    (vv >= 0.0) & (vv <= H - 1.0) &
                    (depth >= 2.0) & (depth <= 6.0))
        toward_camera = cameras[view, :3, 3] - P
        toward_camera /= np.maximum(np.sqrt(np.sum(toward_camera ** 2,
                                                   axis=1, keepdims=True)), 1.0e-12)
        facing = np.maximum(np.sum(SN * toward_camera, axis=1), 0.0)
        planar_facing = np.maximum(np.sum(PN * toward_camera, axis=1), 0.0)
        weights = facing ** 4 * np.clip(sd / 2.0, 0.0, 1.0) * in_frame
        fallback_weights = (planar_facing ** 4 * np.clip(sd + 0.2, 0.0, 1.0)
                            * in_frame)

        # Extend opaque interior colors to the silhouette boundary to avoid
        # copying the white compositing background into the radiance field.
        core = fields[view] > 1.2
        if not np.any(core):
            core = masks[view]
        nearest = ndimage.distance_transform_edt(~core, return_distances=False,
                                                 return_indices=True)
        original = images[view].astype(np.float64) / 255.0
        extended = original[nearest[0], nearest[1]]
        coords = np.vstack((np.clip(vv, 0, H - 1), np.clip(u, 0, W - 1)))
        observed = np.column_stack([
            ndimage.map_coordinates(extended[:, :, c], coords, order=1,
                                    mode='nearest', prefilter=False)
            for c in range(3)
        ])
        fallback_sums += fallback_weights[:, None] * observed
        fallback_totals += fallback_weights

        occluded = np.zeros(P.shape[0], dtype=bool)
        eligible = weights > 1.0e-8
        for distance in visibility_steps:
            ids = np.flatnonzero(eligible & ~occluded)
            if ids.size == 0:
                break
            probes = P[ids] + float(distance) * toward_camera[ids]
            blocked = inside_profile(probes, visibility_margin)
            occluded[ids[blocked]] = True
        weights[occluded] = 0.0
        sums += weights[:, None] * observed
        totals += weights

    default_color = np.median(np.asarray(foreground_medians), axis=0)
    fallback_colors = fallback_sums / np.maximum(fallback_totals[:, None], 1.0e-12)
    fallback_colors[fallback_totals <= 1.0e-12] = default_color
    colors = sums / np.maximum(totals[:, None], 1.0e-12)
    colors[totals <= 1.0e-12] = fallback_colors[totals <= 1.0e-12]
    colors = colors.reshape(count, sectors, 3)
    colors[0] = colors[1]
    colors[-1] = colors[-2]
    colors = ndimage.gaussian_filter1d(colors, 0.55, axis=0, mode='nearest')
    colors = np.clip(colors, 0.04, 0.96)
    logit_offset = 4.0
    color_values = np.log(colors / (1.0 - colors)) + logit_offset

    # Exact compilation of linear interpolants into shared ReLU hinges.
    parameters = {}
    sizes = [(128, 63), (128, 128), (128, 128), (128, 128)]
    for layer, shape in enumerate(sizes):
        parameters['pts_linears.%d.weight' % layer] = np.zeros(shape, np.float32)
        parameters['pts_linears.%d.bias' % layer] = np.zeros(128, np.float32)
    for name, shape in [
        ('alpha_linear', (1, 128)),
        ('feature_linear', (128, 128)),
        ('views_linears.0', (64, 155)),
        ('rgb_linear', (3, 64))
    ]:
        parameters[name + '.weight'] = np.zeros(shape, np.float32)
        parameters[name + '.bias'] = np.zeros(shape[0], np.float32)

    W0 = parameters['pts_linears.0.weight']
    B0 = parameters['pts_linears.0.bias']
    W1 = parameters['pts_linears.1.weight']
    B1 = parameters['pts_linears.1.bias']
    W2 = parameters['pts_linears.2.weight']
    B2 = parameters['pts_linears.2.bias']
    W3 = parameters['pts_linears.3.weight']

    # The first three encoding channels are original XYZ divided by ten.
    for j in range(3):
        W0[2 * j, j] = 10.0
        W0[2 * j + 1, j] = -10.0
    for j in range(1, count - 1):
        row = 6 + j - 1
        W0[row, axis] = 10.0
        B0[row] = -knots[j]

    def spline_coefficients(values):
        slopes = np.diff(values) / np.diff(knots)
        coefficients = np.zeros(128, dtype=np.float64)
        coefficients[2 * axis] = slopes[0]
        coefficients[2 * axis + 1] = -slopes[0]
        coefficients[6:6 + count - 2] = np.diff(slopes)
        bias = float(values[0] - slopes[0] * knots[0])
        return coefficients, bias

    def add_coordinate(coefficients, coordinate, amount):
        coefficients[2 * coordinate] += amount
        coefficients[2 * coordinate + 1] -= amount

    epsilon = max(1.2 * max(dx, dy), 0.0008)
    for j in range(16):
        coefficients, bias = spline_coefficients(support[:, j])
        coefficients = -coefficients
        add_coordinate(coefficients, a, normals2[j, 0])
        add_coordinate(coefficients, b, normals2[j, 1])
        W1[j] = coefficients
        B1[j] = -bias + 0.5 * epsilon
    W1[16, 2 * axis] = -1.0
    W1[16, 2 * axis + 1] = 1.0
    B1[16] = knots[0] + 0.5 * epsilon
    W1[17, 2 * axis] = 1.0
    W1[17, 2 * axis + 1] = -1.0
    B1[17] = -knots[-1] + 0.5 * epsilon
    W2[0, :18] = -1.0 / epsilon
    B2[0] = 1.0
    W3[0, 0] = 1.0
    parameters['alpha_linear.weight'][0, 0] = 260.0

    cx_coeff, cx_bias = spline_coefficients(center[:, 0])
    cy_coeff, cy_bias = spline_coefficients(center[:, 1])
    sharpness = 128.0
    half_angle = np.pi / sectors

    # Each color-sector gate uses two oriented boundary hinges. At a shared
    # boundary the adjacent sectors each contribute half their local value.
    for sector in range(sectors):
        angle = theta[sector]
        left_angle = angle - half_angle
        right_angle = angle + half_angle
        boundaries = [
            np.array([-np.sin(left_angle) / sx, np.cos(left_angle) / sy]),
            np.array([np.sin(right_angle) / sx, -np.cos(right_angle) / sy])
        ]
        base = 18 + 9 * sector
        for c in range(3):
            coefficients, bias = spline_coefficients(color_values[:, sector, c])
            color_row = base + c
            W1[color_row] = coefficients
            B1[color_row] = bias
            gate_rows = []
            for side, boundary in enumerate(boundaries):
                row = base + 3 + 2 * c + side
                gate = (0.5 * coefficients + sharpness *
                        (boundary[0] * cx_coeff + boundary[1] * cy_coeff))
                add_coordinate(gate, a, -sharpness * boundary[0])
                add_coordinate(gate, b, -sharpness * boundary[1])
                W1[row] = gate
                B1[row] = (0.5 * bias + sharpness *
                           (boundary[0] * cx_bias + boundary[1] * cy_bias))
                gate_rows.append(row)
            output_row = 1 + 3 * sector + c
            W2[output_row, color_row] = 1.0
            W2[output_row, gate_rows[0]] = -1.0
            W2[output_row, gate_rows[1]] = -1.0
            W3[1 + c, output_row] = 1.0

    for c in range(3):
        parameters['feature_linear.weight'][c, 1 + c] = 1.0
        parameters['views_linears.0.weight'][c, c] = 1.0
        parameters['rgb_linear.weight'][c, c] = 1.0
        parameters['rgb_linear.bias'][c] = -logit_offset
    # Direction weights remain zero: this is a spatial, view-independent
    # radiance field implemented by the prescribed unchanged architecture.
    return parameters
