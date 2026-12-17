import numpy as np
import scipy.ndimage as ndi
from scipy.spatial import cKDTree


def _project(p, camera, intrinsic):
    a = (p - camera[:3, 3]) @ camera[:3, :3]
    depth = -a[:, 2]
    den = np.maximum(depth, 1e-12)
    u = intrinsic[0, 2] + intrinsic[0, 0] * a[:, 0] / den
    v = intrinsic[1, 2] - intrinsic[1, 1] * a[:, 1] / den
    return u, v, depth


def _mask_sample(mask, u, v):
    height, width = mask.shape
    valid = (u >= 0) & (u <= width - 1) & (v >= 0) & (v <= height - 1)
    ix = np.clip(np.rint(u), 0, width - 1).astype(np.int64)
    iy = np.clip(np.rint(v), 0, height - 1).astype(np.int64)
    return valid & mask[iy, ix]


def _frustum_bounds(masks, cameras, intrinsics):
    lower = np.full(3, -np.inf)
    upper = np.full(3, np.inf)
    for mask, camera, intrinsic in zip(masks, cameras, intrinsics):
        yy, xx = np.nonzero(mask)
        if len(xx) == 0:
            raise ValueError('An input image has no foreground.')
        us = [float(xx.min()) - 1.0, float(xx.max()) + 1.0]
        vs = [float(yy.min()) - 1.0, float(yy.max()) + 1.0]
        corners = []
        for depth in (2.0, 6.0):
            for u in us:
                for v in vs:
                    ray = np.array([(u - intrinsic[0, 2]) / intrinsic[0, 0],
                                    -(v - intrinsic[1, 2]) / intrinsic[1, 1], -1.0])
                    corners.append(camera[:3, 3] + depth * (camera[:3, :3] @ ray))
        corners = np.asarray(corners)
        lower = np.maximum(lower, corners.min(axis=0))
        upper = np.minimum(upper, corners.max(axis=0))
    if np.any(upper <= lower):
        raise ValueError('The supplied foreground frusta have inconsistent bounds.')
    return lower, upper


def _carve(masks, cameras, intrinsics, lower, upper, resolution):
    spacing = float(np.max(upper - lower) / (resolution - 1))
    axes = [lower[a] + spacing * np.arange(int(np.ceil((upper[a] - lower[a]) / spacing)) + 1)
            for a in range(3)]
    shape = tuple(len(a) for a in axes)
    nx, ny, nz = shape
    count = nx * ny * nz
    points = np.empty((count, 3), dtype=np.float32)
    points[:, 0] = np.repeat(axes[0], ny * nz)
    points[:, 1] = np.tile(np.repeat(axes[1], nz), nx)
    points[:, 2] = np.tile(axes[2], nx * ny)
    active = np.arange(count, dtype=np.int64)
    for mask, camera, intrinsic in zip(masks, cameras, intrinsics):
        keep = np.empty(len(active), dtype=bool)
        for start in range(0, len(active), 180000):
            end = min(start + 180000, len(active))
            u, v, depth = _project(points[active[start:end]], camera, intrinsic)
            keep[start:end] = _mask_sample(mask, u, v) & (depth >= 2.0) & (depth <= 6.0)
        active = active[keep]
        if len(active) == 0:
            raise ValueError('Silhouette intersection is empty.')
    occupied = np.zeros(count, dtype=bool)
    occupied[active] = True
    return points[active].astype(np.float64), occupied.reshape(shape), axes, spacing


def _surface(occupied, axes, spacing):
    boundary = occupied & ~ndi.binary_erosion(occupied)
    indices = np.nonzero(boundary)
    points = np.column_stack([axes[a][indices[a]] for a in range(3)])
    smooth = ndi.gaussian_filter(occupied.astype(np.float32), 1.2)
    gradients = np.gradient(smooth, spacing)
    normals = -np.column_stack([g[indices] for g in gradients]).astype(np.float64)
    normals /= np.maximum(np.sqrt(np.sum(normals * normals, axis=1, keepdims=True)), 1e-12)
    return points, normals


def _support_planes(points, spacing):
    i = np.arange(72, dtype=np.float64)
    z = 1.0 - 2.0 * (i + 0.5) / 72.0
    angle = i * np.pi * (3.0 - np.sqrt(5.0))
    radial = np.sqrt(1.0 - z * z)
    directions = np.column_stack([radial * np.cos(angle), radial * np.sin(angle), z])
    directions = np.vstack([np.eye(3), -np.eye(3), directions])
    bounds = np.array([np.max(points @ direction) + 0.35 * spacing for direction in directions])
    return directions, bounds


def _roof(xy, directions, bounds):
    choices = np.flatnonzero(directions[:, 2] > 0.08)
    heights = (bounds[choices][None, :] - xy @ directions[choices, :2].T) / directions[choices, 2][None, :]
    local = np.argmin(heights, axis=1)
    return heights[np.arange(len(xy)), local], directions[choices[local]].copy()


def _central_region(images, masks, cameras, intrinsics, body_points, directions, bounds):
    lower, upper = -bounds[3:6], bounds[:3]
    center = 0.5 * (lower + upper)
    extent = float(np.max(upper - lower))
    selected = {}
    for index in range(len(images)):
        outward = cameras[index, :3, 3] - center
        elevation = outward[2] / np.sqrt(np.sum(outward * outward))
        if elevation < 0.58 or elevation > 0.97:
            continue
        sector = int(np.floor((np.arctan2(outward[1], outward[0]) + np.pi) * 8.0 / (2.0 * np.pi))) % 8
        if sector in selected:
            continue
        yy, xx = np.nonzero(masks[index])
        width = max(float(xx.max() - xx.min()), 1.0)
        height = max(float(yy.max() - yy.min()), 1.0)
        mx = 0.5 * (xx.min() + xx.max())
        my = 0.5 * (yy.min() + yy.max())
        grid_y, grid_x = np.ogrid[:images.shape[1], :images.shape[2]]
        central = ((grid_x - mx) / width) ** 2 + ((grid_y - my) / height) ** 2 < 0.29 ** 2
        rgb = images[index].astype(np.float32) / 255.0
        r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
        region = masks[index] & central & (r > 0.12) & (r < 0.92)
        region &= (g > 0.78 * r) & (g < 1.10 * r) & (b > 0.20 * r) & (b < 0.91 * g)
        region = ndi.binary_opening(region, structure=np.ones((3, 3), dtype=bool))
        labels, number = ndi.label(region)
        if number == 0:
            continue
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        label = int(np.argmax(sizes))
        component = ndi.binary_fill_holes(labels == label)
        area = int(component.sum())
        if area < 25 or area > 0.08 * int(masks[index].sum()):
            continue
        selected[sector] = (index, ndi.binary_dilation(component, iterations=3), area)
    if len(selected) < 3:
        return None
    intersection = body_points
    records = [selected[key] for key in sorted(selected)]
    for index, region, area in records:
        u, v, depth = _project(intersection, cameras[index], intrinsics[index])
        intersection = intersection[_mask_sample(region, u, v) & (depth > 0)]
        if len(intersection) == 0:
            return None
    location = np.median(intersection, axis=0)
    if location[2] < lower[2] + 0.45 * (upper[2] - lower[2]):
        return None
    radii = []
    for index, region, area in records:
        outward = cameras[index, :3, 3] - location
        distance = np.sqrt(np.sum(outward * outward))
        cosine = max(outward[2] / max(distance, 1e-12), 0.1)
        depth = float(outward @ cameras[index, :3, 2])
        focal = np.sqrt(intrinsics[index, 0, 0] * intrinsics[index, 1, 1])
        radii.append(depth / focal * np.sqrt(area / (np.pi * cosine)))
    radius = float(np.clip(np.median(radii), 0.03 * extent, 0.14 * extent))
    roof, unused = _roof(location[None, :2], directions, bounds)
    floor_upper = float(roof[0] - 0.015 * (upper[2] - lower[2]))
    floor_lower = float(lower[2] + 0.45 * (upper[2] - lower[2]))
    if floor_upper <= floor_lower:
        return None
    location[2] = np.clip(location[2], floor_lower, floor_upper)
    coefficient = float((roof[0] - location[2]) / (2.4 * radius) ** 2)
    return location, radius, coefficient


def _cup_height(xy, cup):
    location, radius, coefficient = cup
    frequency = 0.4
    delta = xy - location[None, :2]
    return location[2] + coefficient * (2.0 / frequency ** 2) * np.sum(1.0 - np.cos(frequency * delta), axis=1)


def _cup_value(points, cup):
    return points[:, 2] - _cup_height(points[:, :2], cup)


def _cup_normals(xy, cup):
    location, radius, coefficient = cup
    delta = xy - location[None, :2]
    normals = np.column_stack([-coefficient * (2.0 / 0.4) * np.sin(0.4 * delta), np.ones(len(xy))])
    return normals / np.sqrt(np.sum(normals * normals, axis=1, keepdims=True))


def _add_depression_surface(points, normals, cup, directions, bounds, spacing):
    if cup is None:
        return points, normals
    keep = _cup_value(points, cup) <= 0.0
    location, radius, coefficient = cup
    reach = 3.1 * radius
    offsets = np.arange(-reach, reach + spacing, spacing)
    gx, gy = np.meshgrid(location[0] + offsets, location[1] + offsets, indexing='ij')
    xy = np.column_stack([gx.ravel(), gy.ravel()])
    extra = np.column_stack([xy, _cup_height(xy, cup)])
    inside = np.ones(len(extra), dtype=bool)
    for direction, bound in zip(directions, bounds):
        inside &= extra @ direction <= bound
    extra = extra[inside]
    extra_normals = _cup_normals(extra[:, :2], cup)
    return np.vstack([points[keep], extra]), np.vstack([normals[keep], extra_normals])


def _transfer(points, normals, images, masks, cameras, intrinsics, directions, bounds, cup, spacing, fallback):
    total = np.zeros((len(points), 3), dtype=np.float64)
    weight_sum = np.zeros(len(points), dtype=np.float64)
    plane_values = points @ directions.T
    for index in range(len(images)):
        origin = cameras[index, :3, 3]
        outward = origin - points
        distance = np.sqrt(np.sum(outward * outward, axis=1))
        cosine = np.sum(normals * outward, axis=1) / np.maximum(distance, 1e-12)
        u, v, depth = _project(points, cameras[index], intrinsics[index])
        valid = (cosine > 0.12) & (depth >= 2.0) & (depth <= 6.0)
        valid &= _mask_sample(masks[index], u, v)
        indices = np.flatnonzero(valid)
        if len(indices) == 0:
            continue
        origin_planes = origin @ directions.T
        denominator = plane_values[indices] - origin_planes[None, :]
        crossings = np.full(denominator.shape, -1e20, dtype=np.float64)
        np.divide(bounds[None, :] - origin_planes[None, :], denominator,
                  out=crossings, where=denominator < -1e-10)
        entry_t = np.maximum(0.0, np.max(crossings, axis=1))
        entry = origin[None, :] + entry_t[:, None] * (points[indices] - origin[None, :])
        gap = np.sqrt(np.sum((entry - points[indices]) ** 2, axis=1))
        visible = gap <= 3.0 * spacing
        if cup is not None:
            visible |= _cup_value(entry, cup) >= -spacing
        indices = indices[visible]
        if len(indices) == 0:
            continue
        coordinates = np.vstack([v[indices], u[indices]])
        color = np.column_stack([
            ndi.map_coordinates(images[index, :, :, channel].astype(np.float32), coordinates,
                                order=1, mode='nearest', prefilter=False)
            for channel in range(3)]) / 255.0
        weight = cosine[indices] ** 4
        total[indices] += color * weight[:, None]
        weight_sum[indices] += weight
    color = np.tile(np.asarray(fallback), (len(points), 1))
    observed = weight_sum > 1e-12
    color[observed] = total[observed] / weight_sum[observed, None]
    return color, weight_sum


def _logit(color):
    color = np.clip(color, 0.005, 0.995)
    return np.log(color / (1.0 - color))


def _nodal_basis(points, nodes, step):
    delta = (points[:, None, :] - nodes[None, :, :]) / step[None, None, :]
    positive = np.maximum(0.0, np.max(delta, axis=2))
    negative = np.maximum(0.0, np.max(-delta, axis=2))
    return np.maximum(0.0, 1.0 - positive - negative)


def _compile(grid_axes, patch_axes, node_logits, patch_values, directions, bounds, cup, spacing, extent):
    weights = [np.zeros((128, 63), dtype=np.float32)]
    weights += [np.zeros((128, 128), dtype=np.float32) for unused in range(3)]
    biases = [np.zeros(128, dtype=np.float32) for unused in range(4)]
    used = [0, 0, 0, 0]

    def add(layer, terms, bias=0.0):
        index = used[layer]
        if index >= 128:
            raise ValueError('Analytic circuit exceeds layer width.')
        used[layer] += 1
        for source, coefficient in terms.items():
            weights[layer][index, source] = coefficient
        biases[layer][index] = bias
        return index

    step = np.array([axis[1] - axis[0] for axis in grid_axes])
    h0 = {}
    for axis in range(3):
        for index, knot in enumerate(grid_axes[axis]):
            for sign_index, sign in enumerate((1.0, -1.0)):
                h0[axis, index, sign_index] = add(0, {axis: sign * 10.0 / step[axis]}, -sign * knot / step[axis])
    p0 = {}
    patch_step = np.array([axis[1] - axis[0] for axis in patch_axes])
    for axis in range(2):
        for index, knot in enumerate(patch_axes[axis]):
            for sign_index, sign in enumerate((1.0, -1.0)):
                p0[axis, index, sign_index] = add(0, {axis: sign * 10.0 / patch_step[axis]}, -sign * knot / patch_step[axis])
    epsilon = max(0.20 * spacing, 0.0015 * extent)
    geometric = []
    for direction, bound in zip(directions, bounds):
        geometric.append(add(0, {a: 10.0 * direction[a] for a in range(3)}, -bound + epsilon))
    if cup is not None:
        location, radius, coefficient = cup
        frequency = 0.4
        amplitude = 2.0 * coefficient / frequency ** 2
        terms = {2: 10.0,
                 15: amplitude * np.sin(frequency * location[0]),
                 16: amplitude * np.sin(frequency * location[1]),
                 18: amplitude * np.cos(frequency * location[0]),
                 19: amplitude * np.cos(frequency * location[1])}
        geometric.append(add(0, terms, -location[2] - 2.0 * amplitude + epsilon))
        fade = 0.12 * extent
        cutoff = location[2] - 0.02 * extent
        gate0 = add(0, {2: -10.0 / fade}, cutoff / fade)
    else:
        geometric.append(add(0, {}))
        gate0 = add(0, {})

    nx, ny, nz = [len(axis) for axis in grid_axes]
    pairs = {}
    for i in range(nx):
        for j in range(ny):
            for sign in range(2):
                pairs[i, j, sign] = add(1, {h0[0, i, sign]: 1.0, h0[1, j, sign]: -1.0})
    by = {(j, sign): add(1, {h0[1, j, sign]: 1.0}) for j in range(ny) for sign in range(2)}
    cz = {(k, sign): add(1, {h0[2, k, sign]: 1.0}) for k in range(nz) for sign in range(2)}
    patch_pairs = {}
    for i in range(5):
        for j in range(5):
            for sign in range(2):
                patch_pairs[i, j, sign] = add(1, {p0[0, i, sign]: 1.0, p0[1, j, sign]: -1.0})
    patch_y = {(j, sign): add(1, {p0[1, j, sign]: 1.0}) for j in range(5) for sign in range(2)}
    gate1 = add(1, {gate0: 1.0})
    density1 = add(1, {index: -1.0 / epsilon for index in geometric}, 1.0)

    triples = {}
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                for sign in range(2):
                    triples[i, j, k, sign] = add(2, {pairs[i, j, sign]: 1.0,
                                                                  by[j, sign]: 1.0,
                                                                  cz[k, sign]: -1.0})
    zcopy = {(k, sign): add(2, {cz[k, sign]: 1.0}) for k in range(nz) for sign in range(2)}
    patch2 = {}
    for i in range(5):
        for j in range(5):
            patch2[i, j] = add(2, {patch_pairs[i, j, 0]: -1.0,
                                   patch_pairs[i, j, 1]: -1.0,
                                   patch_y[j, 0]: -1.0,
                                   patch_y[j, 1]: -1.0,
                                   gate1: -1.0}, 1.0)
    density2 = add(2, {density1: 1.0})

    node_outputs = []
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                node_outputs.append(add(3, {triples[i, j, k, 0]: -1.0,
                                            triples[i, j, k, 1]: -1.0,
                                            zcopy[k, 0]: -1.0,
                                            zcopy[k, 1]: -1.0}, 1.0))
    patch_outputs = [add(3, {patch2[i, j]: 1.0}) for i in range(5) for j in range(5)]
    density3 = add(3, {density2: 1.0})

    result = {}
    for layer in range(4):
        result['pts_linears.%d.weight' % layer] = weights[layer]
        result['pts_linears.%d.bias' % layer] = biases[layer]
    result['alpha_linear.weight'] = np.zeros((1, 128), dtype=np.float32)
    result['alpha_linear.bias'] = np.zeros(1, dtype=np.float32)
    result['alpha_linear.weight'][0, density3] = 160.0 / extent
    result['feature_linear.weight'] = np.zeros((128, 128), dtype=np.float32)
    result['feature_linear.bias'] = np.zeros(128, dtype=np.float32)
    for index, output in enumerate(node_outputs):
        result['feature_linear.weight'][:3, output] = node_logits[index]
    for index, output in enumerate(patch_outputs):
        result['feature_linear.weight'][:3, output] = patch_values[index]
    result['views_linears.0.weight'] = np.zeros((64, 155), dtype=np.float32)
    result['views_linears.0.bias'] = np.zeros(64, dtype=np.float32)
    result['rgb_linear.weight'] = np.zeros((3, 64), dtype=np.float32)
    result['rgb_linear.bias'] = np.zeros(3, dtype=np.float32)
    for channel in range(3):
        result['views_linears.0.weight'][channel, channel] = 1.0
        result['views_linears.0.weight'][channel + 3, channel] = -1.0
        result['rgb_linear.weight'][channel, channel] = 1.0
        result['rgb_linear.weight'][channel, channel + 3] = -1.0
    return result


def build(images, cameras, intrinsics):
    images = np.asarray(images)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    if images.ndim != 4 or images.shape[-1] != 3 or len(images) != len(cameras) or len(images) != len(intrinsics):
        raise ValueError('Invalid input array shapes.')
    masks = np.stack([ndi.binary_fill_holes(np.min(image, axis=2) < 245) for image in images])
    lower, upper = _frustum_bounds(masks, cameras, intrinsics)
    coarse, unused_occupied, unused_axes, coarse_spacing = _carve(masks, cameras, intrinsics, lower, upper, 48)
    refined_lower = np.maximum(lower, coarse.min(axis=0) - 2.0 * coarse_spacing)
    refined_upper = np.minimum(upper, coarse.max(axis=0) + 2.0 * coarse_spacing)
    del coarse, unused_occupied, unused_axes
    body_points, occupied, axes, spacing = _carve(masks, cameras, intrinsics, refined_lower, refined_upper, 112)
    surface_points, surface_normals = _surface(occupied, axes, spacing)
    directions, bounds = _support_planes(surface_points, spacing)
    cup = _central_region(images, masks, cameras, intrinsics, body_points, directions, bounds)
    del body_points, occupied
    lower, upper = -bounds[3:6], bounds[:3]
    extent = max(float(np.max(upper - lower)), 1e-6)
    grid_axes = [np.linspace(lower[a] - 2.0 * spacing, upper[a] + 2.0 * spacing, count)
                 for a, count in enumerate((4, 4, 3))]
    nodes = np.array([[x, y, z] for x in grid_axes[0] for y in grid_axes[1] for z in grid_axes[2]])
    step = np.array([axis[1] - axis[0] for axis in grid_axes])
    if cup is not None:
        location, radius, coefficient = cup
        patch_axes = [location[a] + np.arange(-2, 3) * (0.95 * radius) for a in range(2)]
    else:
        center = 0.5 * (lower + upper)
        patch_axes = [center[a] + np.arange(-2, 3) * (0.08 * extent) for a in range(2)]
    patch_xy = np.array([[x, y] for x in patch_axes[0] for y in patch_axes[1]])
    patch_z, patch_normals = _roof(patch_xy, directions, bounds)
    if cup is not None:
        depression_z = _cup_height(patch_xy, cup)
        depression = depression_z < patch_z
        patch_z[depression] = depression_z[depression]
        patch_normals[depression] = _cup_normals(patch_xy[depression], cup)
    patch_points = np.column_stack([patch_xy, patch_z])
    surface_points, surface_normals = _add_depression_surface(surface_points, surface_normals, cup,
                                                              directions, bounds, spacing)
    surface_count = len(surface_points)
    samples = [image[mask][::64] for image, mask in zip(images, masks)]
    fallback = np.median(np.concatenate(samples, axis=0), axis=0) / 255.0
    safe_masks = np.stack([ndi.binary_erosion(mask, iterations=2) for mask in masks])
    all_points = np.vstack([surface_points, patch_points])
    all_normals = np.vstack([surface_normals, patch_normals])
    colors, confidence = _transfer(all_points, all_normals, images, safe_masks, cameras, intrinsics,
                                   directions, bounds, cup, spacing, fallback)
    observed = confidence[:surface_count] > 1e-10
    pool = observed.copy()
    if cup is not None:
        location, radius, coefficient = cup
        radial_squared = np.sum((surface_points[:, :2] - location[None, :2]) ** 2, axis=1)
        small_cap = (radial_squared < (1.5 * radius) ** 2) & (surface_points[:, 2] > location[2] - 0.08 * extent)
        pool &= ~small_cap
    if pool.sum() < 16:
        pool = observed
    if pool.sum() == 0:
        node_colors = np.tile(fallback, (len(nodes), 1))
    else:
        tree = cKDTree(surface_points[pool])
        neighborhood = min(int(pool.sum()), max(32, min(2048, int(np.pi * (0.13 * extent / spacing) ** 2))))
        unused_distances, indices = tree.query(nodes, k=neighborhood)
        if neighborhood == 1:
            indices = indices[:, None]
        node_colors = np.median(colors[:surface_count][pool][indices], axis=1)
    node_logits = _logit(node_colors)
    patch_values = np.zeros((25, 3), dtype=np.float64)
    if cup is not None:
        patch_colors = colors[surface_count:].copy()
        missing = confidence[surface_count:] <= 1e-10
        if np.any(missing) and np.any(observed):
            tree = cKDTree(surface_points[observed])
            unused_distances, nearest = tree.query(patch_points[missing], k=1)
            patch_colors[missing] = colors[:surface_count][observed][nearest]
        interpolated = _nodal_basis(patch_points, nodes, step) @ node_logits
        patch_values = _logit(patch_colors) - interpolated
        for i in range(5):
            for j in range(5):
                if i == 0 or i == 4 or j == 0 or j == 4:
                    patch_values[5 * i + j] = 0.0
    return _compile(grid_axes, patch_axes, node_logits, patch_values, directions, bounds,
                    cup, spacing, extent)
