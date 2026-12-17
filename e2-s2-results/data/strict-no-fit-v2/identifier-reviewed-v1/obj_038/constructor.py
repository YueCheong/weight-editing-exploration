import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree


def _state():
    out = {}
    for i, n in enumerate((63, 128, 128, 128)):
        out['pts_linears.%d.weight' % i] = np.zeros((128, n), np.float32)
        out['pts_linears.%d.bias' % i] = np.zeros(128, np.float32)
    for name, shape in (
        ('alpha_linear.weight', (1, 128)),
        ('alpha_linear.bias', (1,)),
        ('feature_linear.weight', (128, 128)),
        ('feature_linear.bias', (128,)),
        ('views_linears.0.weight', (64, 155)),
        ('views_linears.0.bias', (64,)),
        ('rgb_linear.weight', (3, 64)),
        ('rgb_linear.bias', (3,))):
        out[name] = np.zeros(shape, np.float32)
    return out


def _length(x):
    return np.sqrt(np.sum(x * x, axis=-1))


def _unit(x):
    return x / np.maximum(_length(x)[..., None], 1.0e-12)


def _project(p, camera, intrinsic):
    # Row-vector version of R.T @ (world - translation).
    pc = (p - camera[:3, 3]) @ camera[:3, :3]
    depth = -pc[:, 2]
    denominator = np.maximum(depth, 1.0e-10)
    u = intrinsic[0, 0] * pc[:, 0] / denominator + intrinsic[0, 2]
    v = intrinsic[1, 2] - intrinsic[1, 1] * pc[:, 1] / denominator
    return u, v, depth


def _grid(origin, step, shape):
    ijk = np.indices(shape, dtype=np.float32).reshape(3, -1).T
    return origin[None, :] + ijk * np.asarray(step)


def _carve(points, cameras, intrinsics, signed_masks, open_edges):
    active = np.arange(len(points), dtype=np.int64)
    height, width = signed_masks[0].shape
    for i in range(len(cameras)):
        if active.size == 0:
            break
        u, v, depth = _project(points[active], cameras[i], intrinsics[i])
        inside = (u >= 0) & (u <= width - 1) & (v >= 0) & (v <= height - 1)
        distance = ndi.map_coordinates(
            signed_masks[i], np.array([v, u]), order=1,
            mode='constant', cval=-10000.0, prefilter=False)
        left, right, top, bottom = open_edges[i]
        permitted_outside = ((u >= 0) | left) & ((u <= width - 1) | right)
        permitted_outside &= ((v >= 0) | top) & ((v <= height - 1) | bottom)
        supported = (inside & (distance >= -0.45)) | ((~inside) & permitted_outside)
        keep = supported & (depth >= 2.0) & (depth <= 6.0)
        active = active[keep]
    return active


def _medial_balls(occupied, origin, step, limit=40):
    distance = ndi.distance_transform_edt(occupied) * step
    smooth = ndi.gaussian_filter(distance, 0.8)
    gradient = np.gradient(smooth, step)
    gradient_squared = sum(g * g for g in gradient)
    ridge = occupied & (distance > 2.0 * step) & (gradient_squared < 0.85 ** 2)
    ijk = np.argwhere(ridge)
    if len(ijk) == 0:
        ijk = np.array([np.unravel_index(np.argmax(distance), distance.shape)])
    radii = distance[tuple(ijk.T)] - 0.35 * step
    centers = origin + step * ijk
    order = np.argsort(-radii, kind='stable')
    accepted_centers = []
    accepted_radii = []
    # One-pass geometric containment and proximity suppression.
    # Radii are fixed distance-transform measurements, never optimized.
    for index in order:
        c = centers[index]
        r = float(radii[index])
        if r <= 0:
            continue
        if accepted_centers:
            cc = np.asarray(accepted_centers)
            rr = np.asarray(accepted_radii)
            separation = _length(cc - c)
            if np.any(separation + r <= rr + step):
                continue
            if np.any(separation < 0.24 * np.minimum(rr, r)):
                continue
        accepted_centers.append(c)
        accepted_radii.append(r)
        if len(accepted_centers) == limit:
            break
    if not accepted_centers:
        return np.empty((0, 3)), np.empty(0), distance
    return np.asarray(accepted_centers), np.asarray(accepted_radii), distance


def _surface_colors(points, normals, images, cameras, intrinsics, signed_masks, step, fallback):
    count = len(points)
    total = np.zeros(count, np.float64)
    color_sum = np.zeros((count, 3), np.float64)
    height, width = images.shape[1:3]
    for i in range(len(images)):
        u, v, depth = _project(points, cameras[i], intrinsics[i])
        valid = (depth > 0) & (u >= 1) & (u <= width - 2) & (v >= 1) & (v <= height - 2)
        ids = np.flatnonzero(valid)
        if len(ids) == 0:
            continue
        ui = np.rint(u[ids]).astype(np.int64)
        vi = np.rint(v[ids]).astype(np.int64)
        depth_image = np.full((height, width), 1.0e6, np.float64)
        np.minimum.at(depth_image.ravel(), vi * width + ui, depth[ids])
        depth_image = ndi.minimum_filter(depth_image, size=5, mode='constant', cval=1.0e6)
        visible = depth[ids] <= depth_image[vi, ui] + 2.8 * step
        silhouette_distance = ndi.map_coordinates(
            signed_masks[i], np.array([v[ids], u[ids]]), order=1,
            mode='constant', cval=-1000.0, prefilter=False)
        toward_camera = _unit(cameras[i, :3, 3] - points[ids])
        facing = np.maximum(np.sum(normals[ids] * toward_camera, axis=1), 0.0)
        weights = facing ** 4
        weights *= visible & (silhouette_distance > 1.0)
        useful = weights > 1.0e-8
        ids = ids[useful]
        weights = weights[useful]
        if len(ids) == 0:
            continue
        coordinates = np.array([v[ids], u[ids]])
        rgb = np.empty((len(ids), 3), np.float64)
        for channel in range(3):
            plane = images[i, :, :, channel].astype(np.float32) / 255.0
            rgb[:, channel] = ndi.map_coordinates(
                plane, coordinates, order=1, mode='nearest', prefilter=False)
        color_sum[ids] += weights[:, None] * rgb
        total[ids] += weights
    observed = total > 1.0e-7
    colors = np.tile(fallback, (count, 1))
    colors[observed] = color_sum[observed] / total[observed, None]
    if np.any(observed) and np.any(~observed):
        tree = cKDTree(points[observed])
        nearest = tree.query(points[~observed], k=1)[1]
        colors[~observed] = colors[observed][nearest]
    return np.clip(colors, 0.005, 0.995)


def _details(points, normals, colors, surface_ijk, shape, step, center, main_radius, limit=28):
    red, green, blue = colors.T
    luminance = colors @ np.array([0.2126, 0.7152, 0.0722])
    blue_mask = (blue > red + 0.035) & (blue > 1.18 * green) & (blue > 0.12)
    dark_mask = (luminance < 0.23) | blue_mask
    bright_mask = (luminance > 0.48) & (green > red - 0.035) & (blue > red - 0.015)
    red_mask = (red > 1.50 * green + 0.025) & (red > 1.18 * blue + 0.02)
    masks = (dark_mask, blue_mask, bright_mask, red_mask)
    records = []
    structure = np.ones((3, 3, 3), bool)
    minimum_count = 5
    maximum_area = 0.22 * main_radius * main_radius
    for kind, mask in enumerate(masks):
        marked = np.zeros(shape, bool)
        marked[tuple(surface_ijk[mask].T)] = True
        expanded = ndi.binary_dilation(marked, structure=structure, iterations=1)
        labels, number = ndi.label(expanded, structure=structure)
        point_labels = labels[tuple(surface_ijk.T)]
        identifiers, counts = np.unique(point_labels[mask], return_counts=True)
        for label, count in zip(identifiers, counts):
            if label == 0 or count < minimum_count or count * step * step > maximum_area:
                continue
            ids = np.flatnonzero(mask & (point_labels == label))
            p = points[ids]
            low = np.quantile(p, 0.02, axis=0)
            high = np.quantile(p, 0.98, axis=0)
            if np.max(high - low) > 1.10 * main_radius:
                continue
            normal = np.mean(normals[ids], axis=0)
            if _length(normal) < 1.0e-5:
                normal = np.mean(p, axis=0) - center
            normal = _unit(normal)
            c = (low + high) * 0.5 - 0.012 * main_radius * normal
            half_extent = 0.5 * (high - low)
            tangent_extent = 1.08 * half_extent + 0.45 * step
            radius = np.sqrt(tangent_extent ** 2 + (0.15 * main_radius * normal) ** 2)
            radius = np.maximum(radius, 1.5 * step)
            sample = colors[ids]
            if kind == 0:
                strict_dark = (luminance[ids] < 0.20) & (~blue_mask[ids])
                if np.count_nonzero(strict_dark) >= 3:
                    sample = sample[strict_dark]
                color = np.median(sample, axis=0)
                gain, transition = 32.0, 0.28
            elif kind == 1:
                color = np.median(sample, axis=0)
                gain, transition = 128.0, 0.35
            elif kind == 2:
                color = np.quantile(sample, 0.65, axis=0)
                gain, transition = 512.0, 0.30
            else:
                color = np.median(sample, axis=0)
                if color[0] > 2.5 * max(color[1], 0.02):
                    gain, transition = 192.0, 0.35
                else:
                    gain, transition = 6.0, 0.85
            records.append((kind, int(count), c, radius, np.clip(color, 0.005, 0.995), gain, transition, ids))
    records.sort(key=lambda item: (item[0], -item[1]))
    records = records[:limit]
    excluded = np.zeros(len(points), bool)
    for record in records:
        excluded[record[7]] = True
    return records, excluded


def _broad_colors(points, normals, colors, excluded, center, main_radius, step, count):
    index = np.arange(count, dtype=np.float64)
    z = 1.0 - 2.0 * (index + 0.5) / count
    angle = index * np.pi * (3.0 - np.sqrt(5.0))
    radius = np.sqrt(np.maximum(1.0 - z * z, 0.0))
    directions = np.column_stack((radius * np.cos(angle), radius * np.sin(angle), z))
    radial = _unit(points - center)
    assignment = np.empty(len(points), np.int64)
    for start in range(0, len(points), 8192):
        assignment[start:start + 8192] = np.argmax(radial[start:start + 8192] @ directions.T, axis=1)
    tree = cKDTree(points)
    clean = ~excluded
    if np.count_nonzero(clean) < 16:
        clean[:] = True
    clean_points = points[clean]
    clean_colors = colors[clean]
    clean_tree = cKDTree(clean_points)
    centers = []
    surface_normals = []
    patch_extents = []
    color_values = []
    for i in range(count):
        ids = np.flatnonzero(assignment == i)
        if len(ids) == 0:
            ids = np.array([np.argmax(radial @ directions[i])])
        mean_point = np.mean(points[ids], axis=0)
        closest = int(tree.query(mean_point, k=1)[1])
        c = points[closest]
        centers.append(c)
        surface_normals.append(normals[closest])
        patch_extents.append(float(np.quantile(_length(points[ids] - c), 0.90)))
        k = min(256, len(clean_points))
        neighbors = np.atleast_1d(clean_tree.query(c, k=k)[1])
        color_values.append(np.median(clean_colors[neighbors], axis=0))
    centers = np.asarray(centers)
    surface_normals = np.asarray(surface_normals)
    nearest_spacing = cKDTree(centers).query(centers, k=2)[0][:, 1]
    tangent = np.maximum(1.40 * np.asarray(patch_extents), 1.10 * nearest_spacing)
    tangent = np.maximum(tangent, max(3.0 * step, 0.06 * main_radius))
    normal_extent = np.maximum(0.55 * tangent, 2.0 * step)
    squared_normal = np.clip(surface_normals ** 2, 0.0, 1.0)
    radii = np.sqrt(tangent[:, None] ** 2 * (1.0 - squared_normal) + normal_extent[:, None] ** 2 * squared_normal)
    return centers, radii, np.clip(np.asarray(color_values), 0.005, 0.995)


def _kernel(weight, bias, row, center, radii, level):
    # The supplied encoder uses q = XYZ / 10, without pi.
    frequency = float(2 ** level) / 10.0
    radii = np.asarray(radii, np.float64)
    coefficient = 2.0 / (frequency * frequency * radii * radii)
    offset = 3 + 6 * level
    weight[row, offset:offset + 3] = coefficient * np.sin(frequency * center)
    weight[row, offset + 3:offset + 6] = coefficient * np.cos(frequency * center)
    bias[row] = 1.0 - np.sum(coefficient)


def build(images, cameras, intrinsics):
    images = np.asarray(images, dtype=np.uint8)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    out = _state()
    views, height, width, channels = images.shape
    if views == 0:
        return out
    masks = []
    signed_masks = []
    open_edges = []
    lower_bounds = []
    upper_bounds = []
    image_medians = []
    for i in range(views):
        mask = ndi.binary_fill_holes(np.min(images[i], axis=2) < 248)
        ys, xs = np.nonzero(mask)
        if len(xs) == 0:
            return out
        masks.append(mask)
        signed = ndi.distance_transform_edt(mask) - ndi.distance_transform_edt(~mask)
        signed_masks.append(signed.astype(np.float32))
        open_edges.append((xs.min() <= 1, xs.max() >= width - 2, ys.min() <= 1, ys.max() >= height - 2))
        image_medians.append(np.median(images[i][mask], axis=0) / 255.0)
        x0, x1 = float(xs.min() - 8), float(xs.max() + 8)
        y0, y1 = float(ys.min() - 8), float(ys.max() + 8)
        pixels = np.array([[x0, y0], [x0, y1], [x1, y0], [x1, y1]])
        k = intrinsics[i]
        rays = np.column_stack(((pixels[:, 0] - k[0, 2]) / k[0, 0], -(pixels[:, 1] - k[1, 2]) / k[1, 1], -np.ones(4)))
        world_directions = rays @ cameras[i, :3, :3].T
        corners = np.concatenate((cameras[i, :3, 3] + 2.0 * world_directions, cameras[i, :3, 3] + 6.0 * world_directions))
        lower_bounds.append(corners.min(axis=0))
        upper_bounds.append(corners.max(axis=0))
    fallback = np.clip(np.median(np.asarray(image_medians), axis=0), 0.2, 0.8)
    low = np.max(np.asarray(lower_bounds), axis=0) - 0.04
    high = np.min(np.asarray(upper_bounds), axis=0) + 0.04
    if np.any(high <= low):
        return out
    coarse_step = (high - low) / 48.0
    coarse_points = _grid(low, coarse_step, (49, 49, 49))
    active = _carve(coarse_points, cameras, intrinsics, signed_masks, open_edges)
    if len(active) == 0:
        return out
    coarse_kept = coarse_points[active]
    low = coarse_kept.min(axis=0) - 2.0 * coarse_step
    high = coarse_kept.max(axis=0) + 2.0 * coarse_step
    del coarse_points, coarse_kept
    step = float(np.max(high - low) / 144.0)
    shape = tuple((np.ceil((high - low) / step).astype(np.int64) + 1).tolist())
    points = _grid(low, step, shape)
    active = _carve(points, cameras, intrinsics, signed_masks, open_edges)
    occupied = np.zeros(len(points), bool)
    occupied[active] = True
    occupied = occupied.reshape(shape)
    del points, active
    occupied = ndi.binary_fill_holes(occupied)
    if not np.any(occupied):
        return out
    geometry_centers, geometry_radii, distance = _medial_balls(occupied, low, step, limit=40)
    ng = len(geometry_centers)
    if ng == 0:
        return out
    center = geometry_centers[0]
    main_radius = float(geometry_radii[0])
    boundary = occupied & (~ndi.binary_erosion(occupied, structure=ndi.generate_binary_structure(3, 1)))
    surface_ijk = np.argwhere(boundary)
    smoothed_occupancy = ndi.gaussian_filter(occupied.astype(np.float32), 1.0)
    derivatives = np.gradient(smoothed_occupancy, step)
    normals = -np.column_stack([g[tuple(surface_ijk.T)] for g in derivatives])
    surface_points = low + surface_ijk * step
    invalid_normals = _length(normals) < 1.0e-10
    normals[invalid_normals] = surface_points[invalid_normals] - center
    normals = _unit(normals)
    surface_points = surface_points + 0.35 * step * normals
    del derivatives, smoothed_occupancy, distance, boundary
    colors = _surface_colors(surface_points, normals, images, cameras, intrinsics, signed_masks, step, fallback)
    details, excluded = _details(surface_points, normals, colors, surface_ijk, shape, step, center, main_radius, limit=28)
    nd = len(details)
    nb = 128 - ng - nd
    base_centers, base_radii, base_colors = _broad_colors(surface_points, normals, colors, excluded, center, main_radius, step, nb)
    color_tree = cKDTree(surface_points)
    geometry_colors = []
    for c in geometry_centers:
        neighbors = np.atleast_1d(color_tree.query(c, k=min(128, len(surface_points)))[1])
        geometry_colors.append(np.median(colors[neighbors], axis=0))
    geometry_colors = np.asarray(geometry_colors)
    w0 = out['pts_linears.0.weight']
    b0 = out['pts_linears.0.bias']
    w1 = out['pts_linears.1.weight']
    b1 = out['pts_linears.1.bias']
    w2 = out['pts_linears.2.weight']
    b2 = out['pts_linears.2.bias']
    w3 = out['pts_linears.3.weight']
    for i in range(ng):
        r = geometry_radii[i] + 0.60 * step
        _kernel(w0, b0, i, geometry_centers[i], np.full(3, r), 2)
        w1[0, i] = 6000.0
        w1[1:4, i] = 0.03 * geometry_colors[i]
        w1[4:7, i] = 0.03 * (1.0 - geometry_colors[i])
    for i in range(nb):
        row = ng + i
        _kernel(w0, b0, row, base_centers[i], base_radii[i], 4)
        w1[1:4, row] = base_colors[i]
        w1[4:7, row] = 1.0 - base_colors[i]
    b1[1:4] = 0.02 * fallback
    b1[4:7] = 0.02 * (1.0 - fallback)
    for j, detail in enumerate(details):
        kind, count, c, r, color, gain, transition, ids = detail
        row = ng + nb + j
        _kernel(w0, b0, row, c, r, 4)
        positive = 7 + 2 * j
        negative = positive + 1
        w1[positive, row] = 1.0 / transition
        w1[negative, row] = 1.0 / transition
        b1[negative] = -1.0
    # Each detail's pair represents clip(kernel / transition, 0, 1).
    # Approximate log of six positive weighted sums by fixed secants.
    upper = 1.10 * (nb + 0.03 * ng + 0.02 + sum(d[5] for d in details))
    upper = max(upper, 32.0)
    nodes = np.geomspace(0.004, upper, 21)
    w2[0, 0] = 1.0
    for argument in range(6):
        channel = argument % 3
        complement = argument >= 3
        for j, node in enumerate(nodes):
            row = 1 + argument * 21 + j
            w2[row, 1 + argument] = 1.0
            b2[row] = -node
            for k, detail in enumerate(details):
                color = detail[4]
                gain = detail[5]
                value = 1.0 - color[channel] if complement else color[channel]
                coefficient = gain * value
                w2[row, 7 + 2 * k] = coefficient
                w2[row, 8 + 2 * k] = -coefficient
    w3[0, 0] = 1.0
    for argument in range(6):
        for j in range(20):
            row = 1 + argument * 20 + j
            scale = 1.0 / (nodes[j + 1] - nodes[j])
            w3[row, 1 + argument * 21 + j] = scale
            w3[row, 1 + argument * 21 + j + 1] = -scale
    # The last spatial layer contains bounded interval ramps.
    # log(C) - log(D), followed by sigmoid, approximates C / (C + D).
    increments = np.log(nodes[1:] / nodes[:-1])
    feature_weight = out['feature_linear.weight']
    feature_bias = out['feature_linear.bias']
    for channel in range(3):
        feature_weight[channel, 1 + channel * 20:1 + (channel + 1) * 20] = increments
        start = 1 + (channel + 3) * 20
        feature_weight[channel, start:start + 20] = -increments
        feature_bias[channel] = 32.0
        out['views_linears.0.weight'][channel, channel] = 1.0
        out['rgb_linear.weight'][channel, channel] = 1.0
        out['rgb_linear.bias'][channel] = -32.0
    out['alpha_linear.weight'][0, 0] = 1.0
    return out
