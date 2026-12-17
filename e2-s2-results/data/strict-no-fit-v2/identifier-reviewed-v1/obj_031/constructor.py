import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
import math


def _project(points, camera, intrinsic):
    # Row-vector equivalent of R.T @ (point - translation).
    local = (points - camera[:3, 3]) @ camera[:3, :3]
    depth = -local[:, 2]
    safe = np.maximum(depth, 1.0e-12)
    u = intrinsic[0, 0] * local[:, 0] / safe + intrinsic[0, 2]
    v = intrinsic[1, 2] - intrinsic[1, 1] * local[:, 1] / safe
    return u, v, depth


def _foreground(images):
    masks = []
    distances = []
    total = np.zeros(3, dtype=np.float64)
    count = 0
    for image in images:
        mask = np.min(image, axis=2) < 248
        mask = ndi.binary_fill_holes(mask)
        if not np.any(mask):
            raise ValueError('An input view has no detectable foreground.')
        masks.append(mask)
        signed = ndi.distance_transform_edt(mask) - ndi.distance_transform_edt(~mask)
        distances.append(signed.astype(np.float32))
        samples = image[mask]
        total += samples.sum(axis=0, dtype=np.float64)
        count += samples.shape[0]
    return masks, distances, total / (255.0 * max(count, 1))


def _initial_bounds(masks, cameras, intrinsics):
    lower = np.full(3, -np.inf, dtype=np.float64)
    upper = np.full(3, np.inf, dtype=np.float64)
    for mask, camera, intrinsic in zip(masks, cameras, intrinsics):
        vv, uu = np.nonzero(mask)
        us = (float(uu.min()) - 2.0, float(uu.max()) + 2.0)
        vs = (float(vv.min()) - 2.0, float(vv.max()) + 2.0)
        corners = []
        for depth in (2.0, 6.0):
            for u in us:
                for v in vs:
                    local = np.array([
                        depth * (u - intrinsic[0, 2]) / intrinsic[0, 0],
                        -depth * (v - intrinsic[1, 2]) / intrinsic[1, 1],
                        -depth
                    ], dtype=np.float64)
                    corners.append(camera[:3, :3] @ local + camera[:3, 3])
        corners = np.asarray(corners)
        lower = np.maximum(lower, corners.min(axis=0))
        upper = np.minimum(upper, corners.max(axis=0))
    if np.any(upper <= lower):
        raise ValueError('The supplied foreground frusta have disjoint bounds.')
    return lower, upper


def _grid(lower, upper, resolution):
    step = (upper - lower) / float(resolution)
    axes = [lower[a] + (np.arange(resolution, dtype=np.float64) + 0.5) * step[a]
            for a in range(3)]
    points = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1, 3)
    return points, step


def _carve(points, distances, cameras, intrinsics):
    alive = np.ones(len(points), dtype=bool)
    for signed, camera, intrinsic in zip(distances, cameras, intrinsics):
        indices = np.flatnonzero(alive)
        if len(indices) == 0:
            break
        for start in range(0, len(indices), 131072):
            ids = indices[start:start + 131072]
            u, v, depth = _project(points[ids], camera, intrinsic)
            inside = ndi.map_coordinates(
                signed, [v, u], order=1, mode='constant',
                cval=-10000.0, prefilter=False
            )
            alive[ids] = ((inside >= -0.65) & (depth >= 2.0) & (depth <= 6.0))
    return alive


def _visual_hull(distances, masks, cameras, intrinsics):
    lower, upper = _initial_bounds(masks, cameras, intrinsics)
    coarse, coarse_step = _grid(lower, upper, 64)
    keep = _carve(coarse, distances, cameras, intrinsics)
    if not np.any(keep):
        raise ValueError('The calibrated silhouette intersection is empty.')
    occupied = coarse[keep]
    fine_lower = np.maximum(lower, occupied.min(axis=0) - 2.5 * coarse_step)
    fine_upper = np.minimum(upper, occupied.max(axis=0) + 2.5 * coarse_step)
    del coarse, occupied, keep
    resolution = 144
    points, step = _grid(fine_lower, fine_upper, resolution)
    occupancy = _carve(points, distances, cameras, intrinsics)
    occupancy = occupancy.reshape((resolution, resolution, resolution))
    labels, number = ndi.label(occupancy, structure=ndi.generate_binary_structure(3, 2))
    if number == 0:
        raise ValueError('The refined silhouette intersection is empty.')
    counts = np.bincount(labels.ravel())
    counts[0] = 0
    occupancy = labels == int(np.argmax(counts))
    return points, occupancy, step


def _surface_observations(points, occupancy, step, images, distances, cameras, intrinsics):
    interior = ndi.binary_erosion(occupancy, structure=np.ones((3, 3, 3), dtype=bool))
    ids = np.flatnonzero((occupancy & ~interior).ravel())
    surface = points[ids]
    smooth = ndi.gaussian_filter(occupancy.astype(np.float32), sigma=1.0)
    derivatives = np.gradient(smooth, float(step[0]), float(step[1]), float(step[2]))
    normals = -np.stack([g.ravel()[ids] for g in derivatives], axis=1).astype(np.float64)
    normals /= np.maximum(np.sqrt(np.sum(normals * normals, axis=1, keepdims=True)), 1.0e-12)
    del smooth, derivatives, interior
    accumulated = np.zeros((len(surface), 3), dtype=np.float64)
    weights = np.zeros(len(surface), dtype=np.float64)
    tolerance = 2.5 * float(np.sqrt(np.sum(step * step)))
    height, width = images.shape[1:3]
    for image, signed, camera, intrinsic in zip(images, distances, cameras, intrinsics):
        u, v, depth = _project(surface, camera, intrinsic)
        ui = np.rint(u).astype(np.int64)
        vi = np.rint(v).astype(np.int64)
        valid = ((ui >= 0) & (ui < width) & (vi >= 0) & (vi < height) & (depth > 0.0))
        candidates = np.flatnonzero(valid)
        if len(candidates) == 0:
            continue
        # Geometric front-surface visibility; no radiance rendering or image loss.
        front = np.full(height * width, np.inf, dtype=np.float64)
        pixels = vi[candidates] * width + ui[candidates]
        np.minimum.at(front, pixels, depth[candidates])
        front = ndi.minimum_filter(front.reshape(height, width), size=5, mode='constant', cval=np.inf)
        boundary_distance = ndi.map_coordinates(
            signed, [v[candidates], u[candidates]], order=1,
            mode='constant', cval=-10000.0, prefilter=False
        )
        toward_camera = camera[:3, 3] - surface[candidates]
        toward_camera /= np.maximum(
            np.sqrt(np.sum(toward_camera * toward_camera, axis=1, keepdims=True)), 1.0e-12
        )
        facing = np.sum(normals[candidates] * toward_camera, axis=1)
        visible = ((depth[candidates] <= front[vi[candidates], ui[candidates]] + tolerance)
                   & (boundary_distance > 1.25) & (facing > 0.08))
        chosen = candidates[visible]
        if len(chosen) == 0:
            continue
        w = facing[visible] ** 2
        w *= np.clip((boundary_distance[visible] - 1.0) / 3.0, 0.0, 1.0)
        values = np.empty((len(chosen), 3), dtype=np.float64)
        for channel in range(3):
            plane = image[:, :, channel].astype(np.float32) / 255.0
            values[:, channel] = ndi.map_coordinates(
                plane, [v[chosen], u[chosen]], order=1,
                mode='nearest', prefilter=False
            )
        accumulated[chosen] += w[:, None] * values
        weights[chosen] += w
    seen = weights > 1.0e-8
    return surface[seen], accumulated[seen] / weights[seen, None]


def _pieces(cloud, step):
    # A horizontal geometric moment determines only the slab coordinate system.
    mean_xy = cloud[:, :2].mean(axis=0)
    centered = cloud[:, :2] - mean_xy
    xx = float(np.mean(centered[:, 0] ** 2))
    yy = float(np.mean(centered[:, 1] ** 2))
    xy = float(np.mean(centered[:, 0] * centered[:, 1]))
    angle = 0.5 * math.atan2(2.0 * xy, xx - yy)
    axis_u = np.array([math.cos(angle), math.sin(angle), 0.0])
    axis_v = np.array([-math.sin(angle), math.cos(angle), 0.0])
    axis_z = np.array([0.0, 0.0, 1.0])
    u = cloud @ axis_u
    v = cloud @ axis_v
    pad_u = 0.5 * float(np.sum(np.abs(axis_u) * step))
    edges = np.linspace(float(u.min()) - pad_u, float(u.max()) + pad_u, 15)
    bin_ids = np.clip(np.searchsorted(edges, u, side='right') - 1, 0, 13)
    groups = [np.flatnonzero(bin_ids == i) for i in range(14)]
    active = [i for i in range(14) if len(groups[i]) > 0]
    means_u = np.array([u[groups[i]].mean() for i in active])
    means_v = np.array([v[groups[i]].mean() for i in active])
    slopes = np.zeros(len(active), dtype=np.float64)
    for j in range(len(active)):
        left = max(0, j - 1)
        right = min(len(active) - 1, j + 1)
        if right > left:
            slopes[j] = (means_v[right] - means_v[left]) / max(means_u[right] - means_u[left], 1.0e-9)
    slopes = np.clip(slopes, -4.0, 4.0)
    root_half = math.sqrt(0.5)
    directions = [(1.0, 0.0), (root_half, root_half), (0.0, 1.0),
                  (-root_half, root_half), (-1.0, 0.0), (0.0, -1.0)]
    pieces = []
    v_lower = np.inf
    v_upper = -np.inf
    z_lower = np.inf
    z_upper = -np.inf
    for j, group_index in enumerate(active):
        local_cloud = cloud[groups[group_index]]
        low_u = float(edges[group_index])
        high_u = float(edges[group_index + 1])
        slope = float(slopes[j])
        radial = axis_v - slope * axis_u
        planes = [(-axis_u, -low_u), (axis_u, high_u)]
        supports = []
        for radial_coefficient, vertical_coefficient in directions:
            normal = radial_coefficient * radial + vertical_coefficient * axis_z
            normal /= math.sqrt(float(normal @ normal))
            support = float(np.max(local_cloud @ normal))
            support += 0.5 * float(np.sum(np.abs(normal) * step))
            planes.append((normal.copy(), support))
            supports.append(support)
        radial_length = math.sqrt(1.0 + slope * slope)
        shift_low = min(slope * low_u, slope * high_u)
        shift_high = max(slope * low_u, slope * high_u)
        v_lower = min(v_lower, -supports[4] * radial_length + shift_low)
        v_upper = max(v_upper, supports[0] * radial_length + shift_high)
        z_lower = min(z_lower, -supports[5])
        z_upper = max(z_upper, supports[2])
        pieces.append(planes)
    epsilon = max(0.45 * float(np.sqrt(np.sum(step * step))), 1.0e-5)
    largest_slope = float(np.max(np.abs(slopes))) if len(slopes) else 0.0
    v_padding = epsilon * (math.sqrt(1.0 + largest_slope ** 2) + largest_slope + 1.0)
    lower = np.array([edges[0] - 2.0 * epsilon, v_lower - v_padding, z_lower - 2.0 * epsilon])
    upper = np.array([edges[-1] + 2.0 * epsilon, v_upper + v_padding, z_upper + 2.0 * epsilon])
    return pieces, np.stack([axis_u, axis_v, axis_z]), lower, upper, epsilon


def _color_controls(surface, colors, basis, lower, upper, step, fallback):
    dimensions = (5, 5, 2)
    nodes = list(np.ndindex(dimensions))
    spacing = (upper - lower) / (np.array(dimensions, dtype=np.float64) - 1.0)
    local = lower[None, :] + np.asarray(nodes, dtype=np.float64) * spacing[None, :]
    world = local @ basis
    if len(surface) == 0:
        values = np.tile(fallback, (len(nodes), 1))
    else:
        tree = cKDTree(surface)
        count = min(128, len(surface))
        distance, indices = tree.query(world, k=count)
        if count == 1:
            distance = distance[:, None]
            indices = indices[:, None]
        floor = 2.0 * float(np.sqrt(np.sum(step * step)))
        weights = 1.0 / (distance * distance + floor * floor + 1.0e-12)
        values = np.sum(weights[:, :, None] * colors[indices], axis=1)
        values /= np.sum(weights, axis=1, keepdims=True)
    values = np.clip(values, 0.015, 0.985)
    logits = np.log(values) - np.log1p(-values)
    return nodes, spacing, logits


def _empty_weights():
    result = {}
    for layer in range(4):
        input_size = 63 if layer == 0 else 128
        result['pts_linears.%d.weight' % layer] = np.zeros((128, input_size), dtype=np.float32)
        result['pts_linears.%d.bias' % layer] = np.zeros(128, dtype=np.float32)
    for name, output_size, input_size in [
        ('alpha_linear', 1, 128),
        ('feature_linear', 128, 128),
        ('views_linears.0', 64, 155),
        ('rgb_linear', 3, 64)
    ]:
        result[name + '.weight'] = np.zeros((output_size, input_size), dtype=np.float32)
        result[name + '.bias'] = np.zeros(output_size, dtype=np.float32)
    return result


def build(images, cameras, intrinsics):
    images = np.asarray(images, dtype=np.uint8)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    if images.ndim != 4 or images.shape[-1] != 3:
        raise ValueError('Expected images with shape (V,H,W,3).')
    if cameras.shape != (len(images), 4, 4) or intrinsics.shape != (len(images), 3, 3):
        raise ValueError('Camera arrays do not match the images.')
    masks, distances, fallback = _foreground(images)
    points, occupancy, step = _visual_hull(distances, masks, cameras, intrinsics)
    cloud = points[occupancy.ravel()]
    pieces, basis, lower, upper, epsilon = _pieces(cloud, step)
    surface, observed_colors = _surface_observations(
        points, occupancy, step, images, distances, cameras, intrinsics
    )
    nodes, spacing, color_logits = _color_controls(
        surface, observed_colors, basis, lower, upper, step, fallback
    )
    result = _empty_weights()
    w0 = result['pts_linears.0.weight']
    b0 = result['pts_linears.0.bias']
    w1 = result['pts_linears.1.weight']
    b1 = result['pts_linears.1.bias']
    w2 = result['pts_linears.2.weight']
    b2 = result['pts_linears.2.bias']
    w3 = result['pts_linears.3.weight']
    number = len(pieces)
    # Each primitive is one inside plateau with a compact exterior ramp.
    # Only the raw XYZ/10 channels are needed; the factor ten restores world units.
    for piece_index, planes in enumerate(pieces):
        for plane_index, (normal, support) in enumerate(planes):
            row = 8 * piece_index + plane_index
            w0[row, :3] = 10.0 * normal
            b0[row] = -support
            w1[piece_index, row] = -1.0 / epsilon
        b1[piece_index] = 1.0
        w2[piece_index, piece_index] = 1.0
        w3[piece_index, piece_index] = 1.0
    density_scale = 220.0 / max(float(np.max(np.ptp(cloud, axis=0))), 1.0e-3)
    result['alpha_linear.weight'][0, :number] = density_scale
    # Analytic nodal hats for the Freudenthal tetrahedral lattice:
    # H(x,y,z) = ReLU(1 - max(0,x,y,z) + min(0,x,y,z)).
    # Shared coordinate hinges make all fifty hats fit in the fixed widths.
    offset = 8.0
    coordinate_rows = []
    cursor = 8 * number
    linear = basis / spacing[:, None]
    constants = -lower / spacing
    for axis in range(3):
        coordinate_rows.append(cursor)
        w0[cursor, :3] = 10.0 * linear[axis]
        b0[cursor] = constants[axis] + offset
        cursor += 1
    difference_rows = {}
    for delta in range(-4, 5):
        difference_rows[delta] = cursor
        w0[cursor, :3] = 10.0 * (linear[0] - linear[1])
        b0[cursor] = constants[0] - constants[1] - delta
        cursor += 1
    vertical_rows = []
    for level in range(2):
        vertical_rows.append(cursor)
        w0[cursor, :3] = 10.0 * linear[2]
        b0[cursor] = constants[2] - level
        cursor += 1
    if cursor > 128:
        raise ValueError('Construction exceeded the first-layer width.')
    vertical_forward = number + 2 * len(nodes)
    coordinate_forward = vertical_forward + 2
    for level in range(2):
        w1[vertical_forward + level, vertical_rows[level]] = 1.0
    w1[coordinate_forward, coordinate_rows[2]] = 1.0
    for node_index, (i, j, k) in enumerate(nodes):
        plus = number + 2 * node_index
        minus = plus + 1
        difference = difference_rows[i - j]
        vertical = vertical_rows[k]
        # max(x,y) versus max(0,z), and its negative counterpart.
        w1[plus, difference] = 1.0
        w1[plus, coordinate_rows[1]] = 1.0
        w1[plus, vertical] = -1.0
        b1[plus] = -j - offset
        w1[minus, difference] = 1.0
        w1[minus, coordinate_rows[0]] = -1.0
        w1[minus, vertical] = -1.0
        w1[minus, coordinate_rows[2]] = 1.0
        b1[minus] = i - k
        row = number + node_index
        w2[row, plus] = -1.0
        w2[row, minus] = -1.0
        w2[row, vertical_forward + k] = -2.0
        w2[row, coordinate_forward] = 1.0
        b2[row] = 1.0 - k - offset
        w3[row, row] = 1.0
        result['feature_linear.weight'][:3, row] = color_logits[node_index]
    # Signed identity through the mandated view ReLU. Direction weights are zero.
    for channel in range(3):
        result['views_linears.0.weight'][channel, channel] = 1.0
        result['views_linears.0.weight'][channel + 3, channel] = -1.0
        result['rgb_linear.weight'][channel, channel] = 1.0
        result['rgb_linear.weight'][channel, channel + 3] = -1.0
    return result
