import numpy as np
from scipy import ndimage


def _foreground(im):
    h, w = im.shape[:2]
    border = np.concatenate((im[:4].reshape(-1, 3), im[-4:].reshape(-1, 3),
                             im[4:-4, :4].reshape(-1, 3),
                             im[4:-4, -4:].reshape(-1, 3)), axis=0).astype(np.float32)
    bg = np.median(border, axis=0)
    noise = np.max(np.abs(border - bg), axis=1)
    threshold = max(10.0, float(np.quantile(noise, 0.995)) + 3.0)
    difference = np.max(np.abs(im.astype(np.float32) - bg), axis=2)
    mask = difference > threshold
    mask = ndimage.binary_closing(mask, structure=np.ones((3, 3), dtype=bool))
    labels, count = ndimage.label(mask)
    if count == 0:
        raise ValueError('No foreground could be extracted.')
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    mask = labels == int(np.argmax(sizes))
    return ndimage.binary_fill_holes(mask)


def _visual_bounds(masks, cameras, intrinsics):
    # Frustum corner bounds use only the given rigid camera transformations.
    lower = np.full(3, -np.inf, dtype=np.float64)
    upper = np.full(3, np.inf, dtype=np.float64)
    carving_masks = []
    areas = []
    for i, mask in enumerate(masks):
        expanded = ndimage.binary_dilation(mask, iterations=1)
        carving_masks.append(expanded)
        areas.append(int(expanded.sum()))
        yy, xx = np.nonzero(expanded)
        u0, u1 = float(xx.min()) - 0.5, float(xx.max()) + 0.5
        v0, v1 = float(yy.min()) - 0.5, float(yy.max()) + 0.5
        k = intrinsics[i]
        uv = np.array([[u0, v0], [u1, v0], [u0, v1], [u1, v1]])
        ray = np.empty((4, 3), dtype=np.float64)
        ray[:, 0] = (uv[:, 0] - k[0, 2]) / k[0, 0]
        ray[:, 1] = -(uv[:, 1] - k[1, 2]) / k[1, 1]
        ray[:, 2] = -1.0
        rotation = cameras[i, :3, :3]
        translation = cameras[i, :3, 3]
        world_ray = ray @ rotation.T
        corners = np.concatenate((translation + 2.0 * world_ray,
                                  translation + 6.0 * world_ray), axis=0)
        lower = np.maximum(lower, corners.min(axis=0))
        upper = np.minimum(upper, corners.max(axis=0))
    if np.any(upper <= lower):
        raise ValueError('Foreground frusta have no common bounding box.')
    thin = int(np.argmin(upper - lower))
    counts = np.full(3, 192, dtype=np.int64)
    counts[thin] = 72
    axes = [np.linspace(lower[j], upper[j], int(counts[j])) for j in range(3)]
    spacing = (upper - lower) / (counts - 1)
    points = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1, 3)
    # A single finite silhouette-intersection operation, without color scoring.
    for i in np.argsort(np.asarray(areas), kind='stable'):
        rotation = cameras[i, :3, :3]
        translation = cameras[i, :3, 3]
        pc = (points - translation) @ rotation
        depth = -pc[:, 2]
        safe_depth = np.maximum(depth, 1.0e-8)
        k = intrinsics[i]
        u = k[0, 0] * pc[:, 0] / safe_depth + k[0, 2]
        v = -k[1, 1] * pc[:, 1] / safe_depth + k[1, 2]
        h, w = carving_masks[i].shape
        iu = np.floor(u + 0.5).astype(np.int64)
        iv = np.floor(v + 0.5).astype(np.int64)
        keep = ((depth >= 2.0) & (depth <= 6.0) &
                (iu >= 0) & (iu < w) & (iv >= 0) & (iv < h))
        keep &= carving_masks[i][np.clip(iv, 0, h - 1), np.clip(iu, 0, w - 1)]
        points = points[keep]
        if len(points) == 0:
            raise ValueError('The silhouette intersection is empty.')
    lower = np.maximum(lower, points.min(axis=0) - 0.5 * spacing)
    upper = np.minimum(upper, points.max(axis=0) + 0.5 * spacing)
    return lower, upper


def _projected_colors(images, masks, cameras, intrinsics,
                      points, normals, powers, fallback):
    views = len(images)
    count = len(points)
    samples = np.empty((views, count, 3), dtype=np.float32)
    weights = np.zeros((views, count), dtype=np.float64)
    for i in range(views):
        rotation = cameras[i, :3, :3]
        translation = cameras[i, :3, 3]
        pc = (points - translation) @ rotation
        depth = -pc[:, 2]
        safe_depth = np.maximum(depth, 1.0e-8)
        k = intrinsics[i]
        u = k[0, 0] * pc[:, 0] / safe_depth + k[0, 2]
        v = -k[1, 1] * pc[:, 1] / safe_depth + k[1, 2]
        h, w = masks[i].shape
        valid = ((depth > 0.0) & (u >= 0.0) & (u <= w - 1.0) &
                 (v >= 0.0) & (v <= h - 1.0))
        coordinates = np.stack((np.clip(v, 0, h - 1), np.clip(u, 0, w - 1)))
        blurred = ndimage.gaussian_filter(images[i].astype(np.float32) / 255.0,
                                           sigma=(1.25, 1.25, 0.0), mode='nearest')
        for channel in range(3):
            samples[i, :, channel] = ndimage.map_coordinates(
                blurred[:, :, channel], coordinates, order=1,
                mode='nearest', prefilter=False)
        distance = ndimage.distance_transform_edt(masks[i])
        confidence = ndimage.map_coordinates(distance, coordinates, order=1,
                                             mode='nearest', prefilter=False)
        confidence = np.clip(confidence / 2.0, 0.0, 1.0) * valid
        toward_camera = translation - points
        length = np.sqrt(np.sum(toward_camera * toward_camera, axis=1))
        cosine = np.sum(toward_camera * normals, axis=1) / np.maximum(length, 1.0e-8)
        weights[i] = np.maximum(cosine, 0.0) ** powers * confidence
    total = weights.sum(axis=0)
    result = np.empty((count, 3), dtype=np.float64)
    # Direct weighted medians of observed pixels suppress isolated highlights.
    for channel in range(3):
        order = np.argsort(samples[:, :, channel], axis=0, kind='stable')
        sorted_values = np.take_along_axis(samples[:, :, channel], order, axis=0)
        sorted_weights = np.take_along_axis(weights, order, axis=0)
        cumulative = np.cumsum(sorted_weights, axis=0)
        index = np.argmax(cumulative >= 0.5 * total[None, :], axis=0)
        result[:, channel] = sorted_values[index, np.arange(count)]
    missing = total < 1.0e-8
    result[missing] = fallback[missing]
    return np.clip(result, 0.015, 0.985)


def _empty_weights():
    result = {}
    for layer in range(4):
        input_width = 63 if layer == 0 else 128
        result['pts_linears.%d.weight' % layer] = np.zeros((128, input_width), dtype=np.float64)
        result['pts_linears.%d.bias' % layer] = np.zeros(128, dtype=np.float64)
    result['alpha_linear.weight'] = np.zeros((1, 128), dtype=np.float64)
    result['alpha_linear.bias'] = np.zeros(1, dtype=np.float64)
    result['feature_linear.weight'] = np.zeros((128, 128), dtype=np.float64)
    result['feature_linear.bias'] = np.zeros(128, dtype=np.float64)
    result['views_linears.0.weight'] = np.zeros((64, 155), dtype=np.float64)
    result['views_linears.0.bias'] = np.zeros(64, dtype=np.float64)
    result['rgb_linear.weight'] = np.zeros((3, 64), dtype=np.float64)
    result['rgb_linear.bias'] = np.zeros(3, dtype=np.float64)
    return result


def build(images, cameras, intrinsics):
    images = np.asarray(images, dtype=np.uint8)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    if images.ndim != 4 or images.shape[1:] != (400, 400, 3):
        raise ValueError('Expected images with shape (V,400,400,3).')
    if cameras.shape != (len(images), 4, 4) or intrinsics.shape != (len(images), 3, 3):
        raise ValueError('Camera array shapes do not match the images.')
    masks = [_foreground(im) for im in images]
    image_medians = np.array([np.median(im[mask], axis=0) / 255.0
                              for im, mask in zip(images, masks)], dtype=np.float64)
    lower, upper = _visual_bounds(masks, cameras, intrinsics)
    center = 0.5 * (lower + upper)
    extent = upper - lower
    axis = int(np.argmin(extent))
    transverse = [j for j in range(3) if j != axis]
    yaxis, zaxis = transverse
    toward_cameras = cameras[:, :3, 3] - center
    lengths = np.sqrt(np.sum(toward_cameras * toward_cameras, axis=1))
    cosine = toward_cameras[:, axis] / np.maximum(lengths, 1.0e-8)
    brightness = image_medians.mean(axis=1)
    wp = np.maximum(cosine, 0.0) ** 16
    wn = np.maximum(-cosine, 0.0) ** 16
    bp = float(np.sum(wp * brightness) / max(float(wp.sum()), 1.0e-12))
    bn = float(np.sum(wn * brightness) / max(float(wn.sum()), 1.0e-12))
    sign = 1.0 if bp >= bn else -1.0
    normal = np.zeros(3, dtype=np.float64)
    normal[axis] = sign
    xlow = min(sign * lower[axis], sign * upper[axis])
    xhigh = max(sign * lower[axis], sign * upper[axis])
    thickness = xhigh - xlow
    cy, cz = center[yaxis], center[zaxis]
    ry, rz = 0.5 * extent[yaxis], 0.5 * extent[zaxis]
    radius = min(ry, rz)
    if thickness <= 0.0 or radius <= 0.0:
        raise ValueError('Degenerate geometric bounds.')

    # Fixed proportions express the visible shell, recessed face, round rear
    # housing, and small rectangular rear relief. Their scale and placement
    # come entirely from the silhouette bounds.
    inner = 0.956
    core = 0.720
    face_front = xhigh - 0.10 * thickness
    floor_back = face_front - 0.18 * thickness
    core_back = xlow + 0.18 * thickness
    mechanism_back = xlow + 0.08 * thickness
    split = 0.5 * (floor_back + face_front)
    half_box_y = 0.35 * ry
    half_box_z = 0.34 * rz

    columns, rows = 49, 28
    yknots = np.linspace(cy - 1.035 * ry, cy + 1.035 * ry, columns)
    zedges = np.linspace(cz - 1.035 * rz, cz + 1.035 * rz, rows + 1)
    zcenters = 0.5 * (zedges[:-1] + zedges[1:])
    yy, zz = np.meshgrid(yknots, zcenters, indexing='xy')
    yy, zz = yy.ravel(), zz.ravel()
    uy, uz = (yy - cy) / ry, (zz - cz) / rz
    rr = np.sqrt(uy * uy + uz * uz)
    count = len(rr)

    front_points = np.broadcast_to(center, (count, 3)).copy()
    shrink = np.minimum(1.0, (inner - 0.012) / np.maximum(rr, 1.0e-8))
    front_points[:, axis] = sign * face_front
    front_points[:, yaxis] = cy + ry * uy * shrink
    front_points[:, zaxis] = cz + rz * uz * shrink
    front_normals = np.broadcast_to(normal, (count, 3)).copy()

    back_points = np.broadcast_to(center, (count, 3)).copy()
    back_depth = np.where(rr <= core, core_back, floor_back)
    box = (np.abs(yy - cy) <= half_box_y) & (np.abs(zz - cz) <= half_box_z)
    back_depth[box] = mechanism_back
    back_points[:, axis] = sign * back_depth
    back_points[:, yaxis] = yy
    back_points[:, zaxis] = zz
    back_normals = np.broadcast_to(-normal, (count, 3)).copy()
    rim = rr >= inner
    back_points[rim, axis] = sign * 0.5 * (xlow + xhigh)
    back_points[rim, yaxis] = cy + ry * uy[rim] / np.maximum(rr[rim], 1.0e-8)
    back_points[rim, zaxis] = cz + rz * uz[rim] / np.maximum(rr[rim], 1.0e-8)
    back_normals[rim] = 0.0
    back_normals[rim, yaxis] = uy[rim] / ry
    back_normals[rim, zaxis] = uz[rim] / rz
    normal_length = np.sqrt(np.sum(back_normals * back_normals, axis=1))
    back_normals /= np.maximum(normal_length[:, None], 1.0e-8)

    signed_cosine = sign * cosine
    front_fallback = image_medians[int(np.argmax(signed_cosine))]
    back_fallback = image_medians[int(np.argmin(signed_cosine))]
    edge_views = np.abs(cosine) < 0.15
    if np.any(edge_views):
        rim_fallback = np.median(image_medians[edge_views], axis=0)
    else:
        rim_fallback = np.median(image_medians, axis=0)
    fallback_front = np.broadcast_to(front_fallback, (count, 3)).copy()
    fallback_back = np.broadcast_to(back_fallback, (count, 3)).copy()
    fallback_back[rim] = rim_fallback
    powers = np.concatenate((np.full(count, 32.0), np.where(rim, 10.0, 32.0)))
    sampled = _projected_colors(
        images, masks, cameras, intrinsics,
        np.concatenate((front_points, back_points), axis=0),
        np.concatenate((front_normals, back_normals), axis=0), powers,
        np.concatenate((fallback_front, fallback_back), axis=0))
    front_rgb, back_rgb = sampled[:count], sampled[count:]
    front_logits = np.log(front_rgb / (1.0 - front_rgb))
    back_logits = np.log(back_rgb / (1.0 - back_rgb))
    back_scalar = back_logits.mean(axis=1)
    back_chroma = np.median(back_logits - back_scalar[:, None], axis=0)
    values = np.concatenate((front_logits, back_scalar[:, None]), axis=1).reshape(rows, columns, 4)

    state = _empty_weights()
    w0 = state['pts_linears.0.weight']
    b0 = state['pts_linears.0.bias']
    w1 = state['pts_linears.1.weight']
    b1 = state['pts_linears.1.bias']
    w2 = state['pts_linears.2.weight']
    b2 = state['pts_linears.2.bias']
    w3 = state['pts_linears.3.weight']
    ex = np.zeros(63, dtype=np.float64)
    ey = np.zeros(63, dtype=np.float64)
    ez = np.zeros(63, dtype=np.float64)
    # The first encoding channels are XYZ/10. These weights recover the
    # supplied world coordinates, without changing the external coordinate frame.
    ex[axis] = 10.0 * sign
    ey[yaxis] = 10.0
    ez[zaxis] = 10.0

    # Low-frequency cosine differences give a compact, nearly quadratic
    # elliptical radial coordinate, exactly normalized at each principal radius.
    radial = np.zeros(63, dtype=np.float64)
    radial_bias = 0.0
    for coordinate, origin, scale in ((yaxis, cy, ry), (zaxis, cz, rz)):
        denominator = max(1.0 - float(np.cos(0.2 * scale)), 1.0e-10)
        radial[9 + coordinate] = -np.sin(0.2 * origin) / denominator
        radial[12 + coordinate] = -np.cos(0.2 * origin) / denominator
        radial_bias += 1.0 / denominator
    next_first = 0

    def first(coefficients, bias):
        nonlocal next_first
        index = next_first
        next_first += 1
        if next_first > 128:
            raise ValueError('First-layer construction exceeded its fixed width.')
        w0[index] = coefficients
        b0[index] = bias
        return index

    yhinges = [first(ey, -value) for value in yknots]
    row_hinges = [(first(-ez, zedges[j]), first(ez, -zedges[j + 1]))
                  for j in range(rows)]
    outer_violation = first(radial, radial_bias - 1.0)
    inner_violation = first(-radial, inner * inner - radial_bias)
    face_violation = first(radial, radial_bias - inner * inner)
    core_violation = first(radial, radial_bias - core * core)
    shell_low = first(-ex, xlow)
    shell_high = first(ex, -xhigh)
    face_low = first(-ex, floor_back)
    face_high = first(ex, -face_front)
    core_low = first(-ex, core_back)
    core_high = first(ex, -(floor_back + 0.025 * thickness))
    mechanism_low = first(-ex, mechanism_back)
    mechanism_high = first(ex, -(core_back + 0.025 * thickness))
    box_ylow = first(-ey, cy - half_box_y)
    box_yhigh = first(ey, -(cy + half_box_y))
    box_zlow = first(-ez, cz - half_box_z)
    box_zhigh = first(ez, -(cz + half_box_z))
    radial_scale = 0.5 * radius
    material_hinge = first(ex + radial_scale * radial,
                           -split + radial_scale * (radial_bias - inner * inner))
    xoffset = 16.0 + abs(xlow) + abs(xhigh)
    xwire = first(ex, xoffset)

    # Explicit nodal interpolation: successive differences of neighboring
    # secant slopes are the coefficients of the linear hinge expansion.
    # No coefficients are estimated through a regression or linear solve.
    logit_offset = 6.0
    row_sharpness = 30000.0 / rz
    knot_steps = np.diff(yknots)
    for j in range(rows):
        low_hinge, high_hinge = row_hinges[j]
        for channel in range(4):
            index = 4 * j + channel
            nodal = values[j, :, channel]
            slopes = np.diff(nodal) / knot_steps
            coefficients = np.empty(columns, dtype=np.float64)
            coefficients[0] = slopes[0]
            coefficients[1:-1] = np.diff(slopes)
            coefficients[-1] = -slopes[-1]
            w1[index, yhinges] = coefficients
            w1[index, low_hinge] -= row_sharpness
            w1[index, high_hinge] -= row_sharpness
            b1[index] = logit_offset + nodal[0]

    density_start = 4 * rows
    sigma = 250.0 / radius
    edge_width = 0.0015 * radius
    density_parts = [
        [(outer_violation, radial_scale), (inner_violation, radial_scale),
         (shell_low, 1.0), (shell_high, 1.0)],
        [(face_violation, radial_scale), (face_low, 1.0), (face_high, 1.0)],
        [(core_violation, radial_scale), (core_low, 1.0), (core_high, 1.0)],
        [(box_ylow, 1.0), (box_yhigh, 1.0), (box_zlow, 1.0), (box_zhigh, 1.0),
         (mechanism_low, 1.0), (mechanism_high, 1.0)]
    ]
    for part, terms in enumerate(density_parts):
        index = density_start + part
        b1[index] = sigma
        for source, multiplier in terms:
            w1[index, source] -= sigma * multiplier / edge_width
    second_x = density_start + 4
    second_hinge = density_start + 5
    w1[second_x, xwire] = 1.0
    w1[second_hinge, material_hinge] = 1.0

    w2[0, density_start:density_start + 4] = 1.0
    back_rows = np.arange(rows) * 4 + 3
    w2[1, back_rows] = 1.0
    material_sharpness = 4000.0 / radius
    # t is a scaled minimum of the axial and radial front-material margins.
    # ReLU(delta+t)-ReLU(t) selects the front color difference away from
    # a narrow transition, while retaining the back/rim field elsewhere.
    for channel in range(3):
        index = 2 + channel
        front_rows = np.arange(rows) * 4 + channel
        w2[index, front_rows] = 1.0
        w2[index, back_rows] = -1.0
        w2[index, second_x] = material_sharpness
        w2[index, second_hinge] = -material_sharpness
        b2[index] = -material_sharpness * (xoffset + split) - back_chroma[channel]
    w2[5, second_x] = material_sharpness
    w2[5, second_hinge] = -material_sharpness
    b2[5] = -material_sharpness * (xoffset + split)

    for index in range(6):
        w3[index, index] = 1.0
        state['feature_linear.weight'][index, index] = 1.0
    state['alpha_linear.weight'][0, 0] = 1.0
    view = state['views_linears.0.weight']
    view[0, 1] = 1.0
    view[1, 2] = 1.0
    view[2, 3] = 1.0
    view[3, 4] = 1.0
    view[4, 5] = 1.0
    # Direction-encoding weights remain zero: observed surface colors are
    # baked into the field, without an invented specular model.
    rgb = state['rgb_linear.weight']
    for channel in range(3):
        rgb[channel, 0] = 1.0
        rgb[channel, channel + 1] = 1.0
        rgb[channel, 4] = -1.0
    state['rgb_linear.bias'][:] = -logit_offset + back_chroma
    result = {name: value.astype(np.float32) for name, value in state.items()}
    if not all(np.all(np.isfinite(value)) for value in result.values()):
        raise ValueError('Construction produced a non-finite parameter.')
    return result
