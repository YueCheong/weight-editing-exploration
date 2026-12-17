import numpy as np
import scipy.ndimage as ndi
from scipy.spatial import cKDTree


def _empty_state():
    state = {}
    for i, width in enumerate((63, 128, 128, 128)):
        state['pts_linears.%d.weight' % i] = np.zeros((128, width), np.float32)
        state['pts_linears.%d.bias' % i] = np.zeros(128, np.float32)
    for name, shape in (
        ('alpha_linear.weight', (1, 128)),
        ('alpha_linear.bias', (1,)),
        ('feature_linear.weight', (128, 128)),
        ('feature_linear.bias', (128,)),
        ('views_linears.0.weight', (64, 155)),
        ('views_linears.0.bias', (64,)),
        ('rgb_linear.weight', (3, 64)),
        ('rgb_linear.bias', (3,)),
    ):
        state[name] = np.zeros(shape, np.float32)
    return state


def _project(points, camera, intrinsic):
    # Row-vector equivalent of R.T @ (world_point - translation).
    local = (points - camera[:3, 3]) @ camera[:3, :3]
    depth = -local[:, 2]
    safe_depth = np.maximum(depth, 1.0e-12)
    u = intrinsic[0, 0] * local[:, 0] / safe_depth + intrinsic[0, 2]
    v = intrinsic[1, 2] - intrinsic[1, 1] * local[:, 1] / safe_depth
    return u, v, depth


def _carve(lo, hi, resolution, masks, cameras, intrinsics):
    shape = (resolution, resolution, resolution)
    step = (hi - lo) / (resolution - 1)
    indices = np.indices(shape, dtype=np.int32).reshape(3, -1).T
    points = lo + indices * step
    del indices
    identifiers = np.arange(resolution ** 3, dtype=np.int64)
    height, width = masks[0].shape
    for camera, intrinsic, mask in zip(cameras, intrinsics, masks):
        keep = np.zeros(len(points), dtype=bool)
        for start in range(0, len(points), 200000):
            stop = min(start + 200000, len(points))
            u, v, depth = _project(points[start:stop], camera, intrinsic)
            ui = np.rint(np.clip(u, -1, width)).astype(np.int64)
            vi = np.rint(np.clip(v, -1, height)).astype(np.int64)
            valid = ((depth >= 2.0) & (depth <= 6.0) &
                     (ui >= 0) & (ui < width) &
                     (vi >= 0) & (vi < height))
            sampled = mask[np.clip(vi, 0, height - 1),
                           np.clip(ui, 0, width - 1)]
            keep[start:stop] = valid & sampled
        points = points[keep]
        identifiers = identifiers[keep]
        if not len(points):
            break
    occupied = np.zeros(shape, dtype=bool)
    occupied.reshape(-1)[identifiers] = True
    return points, occupied, step


def _hull2(points):
    # Monotone-chain planar convex hull: only sorting and cross products.
    points = np.unique(np.asarray(points, dtype=np.float64), axis=0)
    if len(points) <= 2:
        return points

    def cross(a, b, c):
        ab = b - a
        bc = c - b
        return ab[0] * bc[1] - ab[1] * bc[0]

    lower = []
    for p in points:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper = []
    for p in points[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.asarray(lower[:-1] + upper[:-1], dtype=np.float64)


def _section_normals(points, surface_normals, section):
    hull = _hull2(points[:, :2])
    horizontal = np.zeros((8, 3), dtype=np.float64)
    if len(hull) >= 2:
        edges = np.roll(hull, -1, axis=0) - hull
        outward = np.column_stack((edges[:, 1], -edges[:, 0]))
        angles = np.arctan2(outward[:, 1], outward[:, 0])
        bins = np.floor(np.mod(angles + np.pi / 8, 2 * np.pi) /
                        (np.pi / 4)).astype(int)
        for b in range(8):
            horizontal[b, :2] = outward[bins == b].sum(axis=0)
    for b in range(8):
        length = np.sqrt(np.sum(horizontal[b] ** 2))
        if length < 1.0e-12:
            angle = b * np.pi / 4
            horizontal[b] = (np.cos(angle), np.sin(angle), 0.0)
        else:
            horizontal[b] /= length

    sign_z = -1.0 if section < 2 else 1.0
    tilted = np.zeros((4, 3), dtype=np.float64)
    nz = surface_normals[:, 2]
    eligible = (sign_z * nz > 0.15) & (np.abs(nz) < 0.94)
    angles = np.arctan2(surface_normals[:, 1], surface_normals[:, 0])
    bins = np.floor(np.mod(angles + np.pi / 4, 2 * np.pi) /
                    (np.pi / 2)).astype(int)
    for b in range(4):
        chosen = surface_normals[eligible & (bins == b)]
        if len(chosen):
            normal = chosen.sum(axis=0)
        else:
            angle = b * np.pi / 2
            normal = np.array((np.cos(angle), np.sin(angle), 0.75 * sign_z))
        length = np.sqrt(np.sum(normal * normal))
        if length < 1.0e-12:
            normal = np.array((1.0, 0.0, 0.75 * sign_z))
            length = np.sqrt(np.sum(normal * normal))
        tilted[b] = normal / length
    return np.vstack((horizontal, (0.0, 0.0, -1.0),
                      (0.0, 0.0, 1.0), tilted))


def _bilinear(image, u, v):
    height, width = image.shape[:2]
    u = np.clip(u, 0, width - 1)
    v = np.clip(v, 0, height - 1)
    x0 = np.floor(u).astype(np.int64)
    y0 = np.floor(v).astype(np.int64)
    x1 = np.minimum(x0 + 1, width - 1)
    y1 = np.minimum(y0 + 1, height - 1)
    a = (u - x0)[:, None]
    b = (v - y0)[:, None]
    return ((1 - a) * (1 - b) * image[y0, x0] +
            a * (1 - b) * image[y0, x1] +
            (1 - a) * b * image[y1, x0] +
            a * b * image[y1, x1]) / 255.0


def _observed_colors(points, normals, step, images, raw_masks,
                     cameras, intrinsics, fallback):
    count = len(points)
    total = np.zeros((count, 3), dtype=np.float64)
    weight_sum = np.zeros(count, dtype=np.float64)
    center = 0.5 * (points.min(axis=0) + points.max(axis=0))
    directions = cameras[:, :3, 3] - center
    directions /= np.maximum(np.sqrt(np.sum(directions ** 2, axis=1))[:, None],
                             1.0e-12)
    similarities = np.clip(directions @ directions.T, -1.0, 1.0)
    camera_weights = 1.0 / np.exp((similarities - 1.0) / 0.025).sum(axis=1)
    tolerance = 2.0 * np.sqrt(np.sum(step ** 2))
    height, width = images.shape[1:3]

    for i in range(len(images)):
        u, v, depth = _project(points, cameras[i], intrinsics[i])
        ui = np.rint(np.clip(u, 0, width - 1)).astype(np.int64)
        vi = np.rint(np.clip(v, 0, height - 1)).astype(np.int64)
        valid = ((depth >= 2.0) & (depth <= 6.0) &
                 (u >= 0) & (u <= width - 1) &
                 (v >= 0) & (v <= height - 1))
        zbuffer = np.full((height, width), np.inf, dtype=np.float64)
        np.minimum.at(zbuffer, (vi[valid], ui[valid]), depth[valid])
        zbuffer = ndi.minimum_filter(zbuffer, size=3, mode='constant', cval=np.inf)
        visible = depth <= zbuffer[vi, ui] + tolerance
        interior = ndi.distance_transform_edt(raw_masks[i])
        valid &= visible & (interior[vi, ui] >= 2.0)
        toward_camera = cameras[i, :3, 3] - points
        toward_camera /= np.maximum(
            np.sqrt(np.sum(toward_camera ** 2, axis=1))[:, None], 1.0e-12)
        facing = np.maximum(np.sum(normals * toward_camera, axis=1), 0.0)
        weights = np.where(valid, facing ** 4 * camera_weights[i], 0.0)
        total += weights[:, None] * _bilinear(images[i], u, v)
        weight_sum += weights

    known = weight_sum > 1.0e-12
    colors = np.tile(fallback, (count, 1))
    colors[known] = total[known] / weight_sum[known, None]
    if np.any(known) and np.any(~known):
        tree = cKDTree(points[known])
        nearest = tree.query(points[~known], k=1)[1]
        colors[~known] = colors[known][nearest]
    return np.clip(colors, 0.015, 0.985)


def _color_statistics(points, colors, lo, span, knot_count):
    unit = (points - lo) / span
    signed = 2.0 * unit - 1.0
    dominant_axis = np.argmax(np.abs(signed), axis=1)
    selected_sign = signed[np.arange(len(points)), dominant_axis]
    face = 2 * dominant_axis + (selected_sign < 0).astype(np.int64)
    zbin = np.clip(np.rint(unit[:, 2] * (knot_count - 1)).astype(int),
                   0, knot_count - 1)
    profiles = np.empty((4, 4, knot_count, 3), dtype=np.float64)
    grid = np.arange(knot_count)

    for f in range(4):
        horizontal_axis = 1 if f < 2 else 0
        column = np.clip(np.floor(4 * unit[:, horizontal_axis]).astype(int), 0, 3)
        face_mask = face == f
        if not np.any(face_mask):
            face_mask = np.ones(len(points), dtype=bool)
        for c in range(4):
            selected = face_mask & (column == c)
            if not np.any(selected):
                selected = face_mask
            table = np.full((knot_count, 3), np.nan)
            for k in range(knot_count):
                subset = selected & (zbin == k)
                if np.any(subset):
                    table[k] = np.median(colors[subset], axis=0)
            for channel in range(3):
                known = np.flatnonzero(np.isfinite(table[:, channel]))
                if len(known):
                    profiles[f, c, :, channel] = np.interp(
                        grid, known, table[known, channel])
                else:
                    profiles[f, c, :, channel] = np.median(colors[selected, channel])

    tiles = []
    for f, ny in ((4, 4), (5, 2)):
        face_mask = face == f
        if not np.any(face_mask):
            face_mask = np.ones(len(points), dtype=bool)
        ix = np.clip(np.floor(4 * unit[:, 0]).astype(int), 0, 3)
        iy = np.clip(np.floor(ny * unit[:, 1]).astype(int), 0, ny - 1)
        table = np.empty((4, ny, 3), dtype=np.float64)
        for x in range(4):
            for y in range(ny):
                selected = face_mask & (ix == x) & (iy == y)
                if not np.any(selected):
                    selected = face_mask
                table[x, y] = np.median(colors[selected], axis=0)
        tiles.append(table)
    return profiles, tiles


def build(images, cameras, intrinsics):
    images = np.asarray(images, dtype=np.uint8)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    state = _empty_state()
    if len(images) == 0:
        return state
    if images.ndim != 4 or images.shape[-1] != 3:
        raise ValueError('Expected RGB images with shape (V,H,W,3).')
    if cameras.shape != (len(images), 4, 4) or intrinsics.shape != (len(images), 3, 3):
        raise ValueError('Camera and intrinsic array shapes do not match images.')

    raw_masks = []
    masks = []
    samples = []
    lo = np.full(3, -np.inf)
    hi = np.full(3, np.inf)
    for i in range(len(images)):
        raw = np.min(images[i], axis=2) < 248
        raw_masks.append(raw)
        if not np.any(raw):
            return state
        samples.append(images[i][raw][::16].astype(np.float64) / 255.0)
        mask = ndi.binary_closing(raw, structure=np.ones((3, 3), dtype=bool))
        mask = ndi.binary_fill_holes(mask)
        mask = ndi.binary_dilation(mask, iterations=1)
        masks.append(mask)
        rows, columns = np.nonzero(mask)
        camera = cameras[i]
        intrinsic = intrinsics[i]
        corners = []
        for depth in (2.0, 6.0):
            for u in (columns.min() - 0.5, columns.max() + 0.5):
                for v in (rows.min() - 0.5, rows.max() + 0.5):
                    ray = np.array(((u - intrinsic[0, 2]) / intrinsic[0, 0],
                                    -(v - intrinsic[1, 2]) / intrinsic[1, 1], -1.0))
                    corners.append(camera[:3, 3] + camera[:3, :3] @ (depth * ray))
        corners = np.asarray(corners)
        lo = np.maximum(lo, corners.min(axis=0))
        hi = np.minimum(hi, corners.max(axis=0))
    fallback = np.median(np.concatenate(samples, axis=0), axis=0)
    if np.any(hi <= lo):
        return state
    lo = lo - 1.0e-4
    hi = hi + 1.0e-4

    coarse_points, coarse_volume, coarse_step = _carve(
        lo, hi, 65, masks, cameras, intrinsics)
    if len(coarse_points):
        fine_lo = np.maximum(lo, coarse_points.min(axis=0) - 2 * coarse_step)
        fine_hi = np.minimum(hi, coarse_points.max(axis=0) + 2 * coarse_step)
    else:
        fine_lo, fine_hi = lo.copy(), hi.copy()
    points, occupied, step = _carve(
        fine_lo, fine_hi, 129, masks, cameras, intrinsics)
    origin = fine_lo
    if not len(points):
        if not len(coarse_points):
            return state
        occupied, step, origin = coarse_volume, coarse_step, lo
    closed = ndi.binary_closing(occupied, structure=ndi.generate_binary_structure(3, 1))
    if np.any(closed):
        occupied = closed
    occupied = ndi.binary_fill_holes(occupied)
    boundary = occupied & ~ndi.binary_erosion(occupied)
    indices = np.argwhere(boundary)
    points = origin + indices * step
    smooth = ndi.gaussian_filter(occupied.astype(np.float32), sigma=1.1)
    gradients = np.gradient(smooth, float(step[0]), float(step[1]), float(step[2]))
    address = tuple(indices.T)
    normals = -np.column_stack([g[address] for g in gradients]).astype(np.float64)
    normals /= np.maximum(np.sqrt(np.sum(normals ** 2, axis=1))[:, None], 1.0e-12)
    world_lo = points.min(axis=0) - 0.5 * step
    world_hi = points.max(axis=0) + 0.5 * step
    span = np.maximum(world_hi - world_lo, 1.0e-6)

    colors = _observed_colors(points, normals, step, images, raw_masks,
                              cameras, intrinsics, fallback)
    knot_count = 52
    profiles, tiles = _color_statistics(points, colors, world_lo, span, knot_count)
    profiles = np.clip(profiles, 0.015, 0.985)
    profile_logits = np.log(profiles / (1.0 - profiles))
    tile_logits = [np.log(np.clip(t, 0.015, 0.985) /
                          (1.0 - np.clip(t, 0.015, 0.985))) for t in tiles]

    A0 = state['pts_linears.0.weight']
    b0 = state['pts_linears.0.bias']
    A1 = state['pts_linears.1.weight']
    b1 = state['pts_linears.1.bias']
    A2 = state['pts_linears.2.weight']
    b2 = state['pts_linears.2.bias']
    A3 = state['pts_linears.3.weight']
    used = 0

    def add_first(normal, offset):
        nonlocal used
        index = used
        used += 1
        if used > 128:
            raise ValueError('Analytic construction exceeded first-layer capacity.')
        # The supplied positional encoding begins with world XYZ / 10.
        A0[index, :3] = 10.0 * np.asarray(normal)
        b0[index] = offset
        return index

    z_hinges = []
    for t in np.linspace(0.0, 1.0, knot_count):
        normal = np.array((0.0, 0.0, 1.0 / span[2]))
        z_hinges.append(add_first(normal, -world_lo[2] / span[2] - t))
    raw_coordinate = {}
    coordinate_hinge = {}
    for axis in (0, 1):
        normal = np.zeros(3)
        normal[axis] = 1.0 / span[axis]
        raw_coordinate[axis] = add_first(normal, 2.0 - world_lo[axis] / span[axis])
        for t in (0.25, 0.5, 0.75):
            coordinate_hinge[(axis, t)] = add_first(
                normal, -world_lo[axis] / span[axis] - t)

    comparisons = {}
    for a, b in ((0, 1), (0, 2), (1, 2)):
        for sa in (-1, 1):
            for sb in (-1, 1):
                normal = np.zeros(3)
                normal[a] = 2.0 * sa / span[a]
                normal[b] = 2.0 * sb / span[b]
                offset = (-sa * (1.0 + 2.0 * world_lo[a] / span[a]) -
                          sb * (1.0 + 2.0 * world_lo[b] / span[b]))
                comparisons[(a, b, sa, sb)] = add_first(normal, offset)

    cuts = np.linspace(world_lo[2], world_hi[2], 5)
    plane_groups = []
    for section in range(4):
        selected = ((points[:, 2] >= cuts[section] - 0.51 * step[2]) &
                    (points[:, 2] <= cuts[section + 1] + 0.51 * step[2]))
        if not np.any(selected):
            selected = np.ones(len(points), dtype=bool)
        section_points = points[selected]
        directions = _section_normals(section_points, normals[selected], section)
        supports = np.max(section_points @ directions.T, axis=0)
        supports += 0.55 * (np.abs(directions) @ step)
        supports[8] = -cuts[section]
        supports[9] = cuts[section + 1]
        group = []
        for normal, support in zip(directions, supports):
            group.append(add_first(normal, -support))
        plane_groups.append(group)
    assert used == 128

    color_offset = 5.0
    for face in range(4):
        for column in range(4):
            for channel in range(3):
                row = (face * 4 + column) * 3 + channel
                values = profile_logits[face, column, :, channel]
                slopes = np.diff(values) * (knot_count - 1)
                coefficients = np.empty(knot_count)
                coefficients[0] = slopes[0]
                coefficients[1:-1] = slopes[1:] - slopes[:-1]
                coefficients[-1] = -slopes[-1]
                A1[row, z_hinges] = coefficients
                b1[row] = values[0] + color_offset

    gate_scale = 2048.0
    four_intervals = ((None, 0.25), (0.25, 0.5),
                      (0.5, 0.75), (0.75, None))
    two_intervals = ((None, 0.5), (0.5, None))

    def add_interval_penalty(row, axis, interval):
        left, right = interval
        if left is not None:
            # relu(left - x) = relu(x - left) - x + left.
            A1[row, coordinate_hinge[(axis, left)]] += gate_scale
            A1[row, raw_coordinate[axis]] -= gate_scale
            b1[row] += gate_scale * (2.0 + left)
        if right is not None:
            A1[row, coordinate_hinge[(axis, right)]] += gate_scale

    for axis in (0, 1):
        for column, interval in enumerate(four_intervals):
            add_interval_penalty(48 + axis * 4 + column, axis, interval)
    for x in range(4):
        for y in range(4):
            row = 56 + x * 4 + y
            add_interval_penalty(row, 0, four_intervals[x])
            add_interval_penalty(row, 1, four_intervals[y])
    for x in range(4):
        for y in range(2):
            row = 72 + x * 2 + y
            add_interval_penalty(row, 0, four_intervals[x])
            add_interval_penalty(row, 1, two_intervals[y])

    for face in range(6):
        axis = face // 2
        sign = 1 if face % 2 == 0 else -1
        for other in range(3):
            if other == axis:
                continue
            for other_sign in (-1, 1):
                if axis < other:
                    key = (axis, other, -sign, other_sign)
                else:
                    key = (other, axis, other_sign, -sign)
                A1[80 + face, comparisons[key]] += 8192.0
    epsilon = max(0.45 * float(np.min(step)), 1.0e-6)
    for section, group in enumerate(plane_groups):
        A1[86 + section, group] = -1.0 / epsilon
        b1[86 + section] = 1.0

    for face in range(4):
        horizontal_axis = 1 if face < 2 else 0
        for column in range(4):
            for channel in range(3):
                row = (face * 4 + column) * 3 + channel
                A2[row, row] = 1.0
                A2[row, 48 + horizontal_axis * 4 + column] = -1.0
    for x in range(4):
        for y in range(4):
            for channel in range(3):
                row = 48 + (x * 4 + y) * 3 + channel
                A2[row, 56 + x * 4 + y] = -1.0
                b2[row] = tile_logits[0][x, y, channel] + color_offset
    for x in range(4):
        for y in range(2):
            for channel in range(3):
                row = 96 + (x * 2 + y) * 3 + channel
                A2[row, 72 + x * 2 + y] = -1.0
                b2[row] = tile_logits[1][x, y, channel] + color_offset
    for face in range(6):
        A2[120 + face, 80 + face] = 1.0
    A2[127, 86:90] = 1.0

    for row in range(120):
        face = row // 12 if row < 48 else (4 if row < 96 else 5)
        A3[row, row] = 1.0
        A3[row, 120 + face] = -1.0
    A3[127, 127] = 1.0
    state['alpha_linear.weight'][0, 127] = 180.0
    for channel in range(3):
        state['feature_linear.weight'][channel, np.arange(channel, 120, 3)] = 1.0
    state['views_linears.0.weight'][:3, :3] = np.eye(3, dtype=np.float32)
    state['rgb_linear.weight'][:3, :3] = np.eye(3, dtype=np.float32)
    state['rgb_linear.bias'][:] = -color_offset

    assert sum(value.size for value in state.values()) == 84548
    for value in state.values():
        assert value.dtype == np.float32 and np.all(np.isfinite(value))
    return state
