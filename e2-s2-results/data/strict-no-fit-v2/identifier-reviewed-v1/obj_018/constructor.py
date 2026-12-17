import numpy as np
from scipy.ndimage import binary_fill_holes, distance_transform_edt, gaussian_filter
from scipy.spatial import ConvexHull, cKDTree


def _directions(n):
    i = np.arange(n, dtype=np.float64)
    z = 1.0 - 2.0 * (i + 0.5) / n
    angle = i * np.pi * (3.0 - np.sqrt(5.0))
    r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    return np.column_stack((r * np.cos(angle), r * np.sin(angle), z))


def _project(points, camera, intrinsic):
    local = (points - camera[:3, 3]) @ camera[:3, :3]
    depth = -local[:, 2]
    safe = np.where(depth > 1e-10, depth, 1.0)
    u = intrinsic[0, 0] * local[:, 0] / safe + intrinsic[0, 2]
    v = intrinsic[1, 2] - intrinsic[1, 1] * local[:, 1] / safe
    return u, v, depth


def _sample(field, u, v):
    height, width = field.shape[:2]
    x = np.clip(u, 0.0, width - 1.0)
    y = np.clip(v, 0.0, height - 1.0)
    x0 = np.floor(x).astype(np.intp)
    y0 = np.floor(y).astype(np.intp)
    x1 = np.minimum(x0 + 1, width - 1)
    y1 = np.minimum(y0 + 1, height - 1)
    a = x - x0
    b = y - y0
    if field.ndim == 3:
        a = a[:, None]
        b = b[:, None]
    return ((1.0 - a) * (1.0 - b) * field[y0, x0]
            + a * (1.0 - b) * field[y0, x1]
            + (1.0 - a) * b * field[y1, x0]
            + a * b * field[y1, x1])


def _blank_state():
    state = {}
    for i in range(4):
        width = 63 if i == 0 else 128
        state['pts_linears.%d.weight' % i] = np.zeros((128, width), np.float32)
        state['pts_linears.%d.bias' % i] = np.zeros(128, np.float32)
    for name, out_size, in_size in (
            ('alpha_linear', 1, 128),
            ('feature_linear', 128, 128),
            ('views_linears.0', 64, 155),
            ('rgb_linear', 3, 64)):
        state[name + '.weight'] = np.zeros((out_size, in_size), np.float32)
        state[name + '.bias'] = np.zeros(out_size, np.float32)
    return state


def _install_kernels(weight, bias, rows, sources, centers, radii):
    # Source channels are sin(1.6*XYZ)+1, then cos(1.6*XYZ)+1.
    # Each output is ReLU(1 - sum_j(1-cos(1.6*(x_j-c_j)))/den).
    frequency = 1.6
    phase = frequency * centers
    den = np.maximum(1.0 - np.cos(frequency * radii), 1e-7)
    scale = 1.0 / den
    coefficients = np.concatenate((np.sin(phase), np.cos(phase)), axis=1)
    coefficients *= scale[:, None]
    weight[np.ix_(rows, sources)] = coefficients.astype(np.float32)
    bias[rows] = (1.0 - 3.0 * scale - coefficients.sum(axis=1)).astype(np.float32)


def build(images, cameras, intrinsics):
    images = np.asarray(images)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    if images.ndim != 4 or images.shape[1:] != (400, 400, 3):
        raise ValueError('Expected images with shape (V,400,400,3).')
    count, height, width, _ = images.shape
    if count == 0 or cameras.shape != (count, 4, 4) or intrinsics.shape != (count, 3, 3):
        raise ValueError('Incompatible camera or intrinsic arrays.')

    # Foreground segmentation and conservative world-space frustum bounds.
    masks = []
    lower = np.full(3, -np.inf, dtype=np.float64)
    upper = np.full(3, np.inf, dtype=np.float64)
    for view in range(count):
        mask = binary_fill_holes(np.min(images[view], axis=2) < 245)
        yy, xx = np.nonzero(mask)
        if len(xx) == 0:
            raise ValueError('A supplied image contains no detectable foreground.')
        masks.append(mask)
        left = max(0, int(xx.min()) - 1)
        right = min(width - 1, int(xx.max()) + 1)
        top = max(0, int(yy.min()) - 1)
        bottom = min(height - 1, int(yy.max()) + 1)
        us = np.array([left, right, right, left], dtype=np.float64)
        vs = np.array([top, top, bottom, bottom], dtype=np.float64)
        intrinsic = intrinsics[view]
        local_rays = np.column_stack(((us - intrinsic[0, 2]) / intrinsic[0, 0],
                                      -(vs - intrinsic[1, 2]) / intrinsic[1, 1],
                                      -np.ones(4)))
        world_rays = local_rays @ cameras[view, :3, :3].T
        origin = cameras[view, :3, 3]
        corners = np.concatenate((origin + 2.0 * world_rays,
                                  origin + 6.0 * world_rays), axis=0)
        lower = np.maximum(lower, corners.min(axis=0))
        upper = np.minimum(upper, corners.max(axis=0))
    span = upper - lower
    if np.any(span <= 0.0) or not np.all(np.isfinite(span)):
        raise ValueError('The foreground frustum bounds have no finite intersection.')

    # A fixed-resolution geometric silhouette intersection, without image losses.
    nominal_step = float(span.max()) / 128.0
    sizes = np.maximum(4, np.ceil(span / nominal_step).astype(np.intp))
    spacing = span / sizes
    axes = [lower[j] + (np.arange(sizes[j]) + 0.5) * spacing[j] for j in range(3)]
    points = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1, 3)
    for view in range(count):
        u, v, depth = _project(points, cameras[view], intrinsics[view])
        valid = ((depth >= 2.0) & (depth <= 6.0)
                 & (u >= 0.0) & (u <= width - 1.0)
                 & (v >= 0.0) & (v <= height - 1.0))
        ix = np.clip(np.floor(u + 0.5), 0, width - 1).astype(np.intp)
        iy = np.clip(np.floor(v + 0.5), 0, height - 1).astype(np.intp)
        valid &= masks[view][iy, ix]
        points = points[valid]
        if len(points) < 4:
            raise ValueError('The supplied silhouettes have no volumetric intersection at this resolution.')

    center = points.mean(axis=0)
    extent = float(np.max(np.ptp(points, axis=0)))
    if extent <= 0.0:
        raise ValueError('Degenerate visual hull.')

    # Convex-hull triangulation is a geometric operation. Face normals below
    # are computed by cross products, with no fitted plane coefficients.
    hull = ConvexHull(points)
    triangles = points[hull.simplices]
    crosses = np.cross(triangles[:, 1] - triangles[:, 0],
                       triangles[:, 2] - triangles[:, 0])
    lengths = np.sqrt(np.sum(crosses * crosses, axis=1))
    usable = lengths > 1e-14
    triangles = triangles[usable]
    crosses = crosses[usable]
    lengths = lengths[usable]
    inward = np.sum(crosses * (triangles.mean(axis=1) - center), axis=1) < 0.0
    crosses[inward] *= -1.0
    face_normals = crosses / lengths[:, None]
    areas = 0.5 * lengths

    # One prominent observed facet per fixed angular bin; six axis planes
    # additionally ensure bounded support. Empty bins retain fixed directions.
    bins = _directions(116)
    selected_normals = bins.copy()
    assignments = np.argmax(face_normals @ bins.T, axis=1)
    for j in range(116):
        members = np.flatnonzero(assignments == j)
        if len(members):
            chosen = members[np.argmax(areas[members])]
            selected_normals[j] = face_normals[chosen]
    normals = np.concatenate((np.eye(3), -np.eye(3), selected_normals), axis=0)
    vertices = points[hull.vertices]
    supports = np.max(vertices @ normals.T, axis=0)
    supports += 0.35 * (np.abs(normals) @ spacing)

    # Fixed directional samples intersect the compiled polytope analytically.
    directions = _directions(357)
    denominators = directions @ normals.T
    offsets = supports - normals @ center
    intersections = np.full_like(denominators, np.inf)
    np.divide(offsets[None, :], denominators, out=intersections,
              where=denominators > 1e-10)
    active_faces = np.argmin(intersections, axis=1)
    distances = intersections[np.arange(357), active_faces]
    centers = center + distances[:, None] * directions
    surface_normals = normals[active_faces]
    if not np.all(np.isfinite(centers)):
        raise ValueError('Unbounded geometric construction.')

    # Sample RGB values directly from geometrically visible camera projections.
    pixels = np.concatenate([images[i, ::4, ::4][masks[i][::4, ::4]]
                             for i in range(count)], axis=0).astype(np.float64) / 255.0
    mean_color = np.mean(pixels, axis=0)
    dark_color = np.quantile(pixels, 0.10, axis=0)
    colors = np.tile(mean_color, (357, 1))
    colors[surface_normals[:, 2] < -0.1] = dark_color
    camera_vectors = cameras[:, :3, 3] - center
    camera_vectors /= np.maximum(np.sqrt(np.sum(camera_vectors ** 2, axis=1))[:, None], 1e-12)
    angular_counts = np.sum(camera_vectors @ camera_vectors.T > 0.985, axis=1)
    camera_weights = 1.0 / np.maximum(angular_counts, 1)
    color_sum = np.zeros((357, 3), dtype=np.float64)
    color_mass = np.zeros(357, dtype=np.float64)
    for view in range(count):
        u, v, depth = _project(centers, cameras[view], intrinsics[view])
        valid = ((depth >= 2.0) & (depth <= 6.0)
                 & (u >= 0.0) & (u <= width - 1.0)
                 & (v >= 0.0) & (v <= height - 1.0))
        margin = _sample(distance_transform_edt(masks[view]), u, v)
        valid &= margin >= 2.0
        toward_camera = cameras[view, :3, 3] - centers
        toward_camera /= np.maximum(np.sqrt(np.sum(toward_camera ** 2, axis=1))[:, None], 1e-12)
        cosine = np.clip(np.sum(surface_normals * toward_camera, axis=1), 0.0, 1.0)
        weights = valid.astype(np.float64) * cosine ** 10 * camera_weights[view]
        filtered = gaussian_filter(images[view].astype(np.float64) / 255.0,
                                   sigma=(0.65, 0.65, 0.0), mode='nearest')
        samples = _sample(filtered, u, v)
        color_sum += weights[:, None] * samples
        color_mass += weights
    observed = color_mass > 1e-12
    colors[observed] = color_sum[observed] / color_mass[observed, None]
    colors = np.clip(colors, 0.0005, 0.9995)
    mean_color = np.clip(mean_color, 0.0005, 0.9995)

    # Kernel widths are fixed local spacing statistics, not fitted parameters.
    neighbor_distances = cKDTree(centers).query(centers, k=7)[0][:, -1]
    minimum_radius = max(3.0 * float(spacing.max()), 0.045 * extent)
    maximum_radius = max(minimum_radius, 0.28 * extent)
    radii = np.clip(1.08 * neighbor_distances, minimum_radius, maximum_radius)
    color_coefficients = np.concatenate((colors, 1.0 - colors), axis=1)

    state = _blank_state()
    w0 = state['pts_linears.0.weight']
    b0 = state['pts_linears.0.bias']
    w1 = state['pts_linears.1.weight']
    b1 = state['pts_linears.1.bias']
    w2 = state['pts_linears.2.weight']
    b2 = state['pts_linears.2.bias']
    w3 = state['pts_linears.3.weight']
    b3 = state['pts_linears.3.bias']

    # Raw position channels contain XYZ/10, so multiply plane normals by 10.
    w0[:122, :3] = (10.0 * normals).astype(np.float32)
    b0[:122] = (-supports).astype(np.float32)
    # Frequency level 4 is 16: sin((XYZ/10)*16) = sin(1.6*XYZ).
    for axis in range(3):
        w0[122 + axis, 27 + axis] = 1.0
        w0[125 + axis, 30 + axis] = 1.0
    b0[122:128] = 1.0

    # Density equals a positive plateau inside the intersection, with a thin
    # continuous exterior transition. It remains independent of ray direction.
    skin = max(0.0025 * extent, 0.15 * float(spacing.max()))
    w1[0, :122] = -1.0 / skin
    b1[0] = 1.0
    w2[0, 0] = 1.0
    w3[0, 0] = 1.0
    state['alpha_linear.weight'][0, 0] = 160.0 / extent

    # Carry six nonnegative trigonometric channels through the first blocks.
    for j in range(6):
        w1[1 + j, 122 + j] = 1.0
        w2[1 + j, 1 + j] = 1.0

    # The three successive blocks introduce 121, 115, and 121 color kernels.
    _install_kernels(w1, b1, np.arange(7, 128), np.arange(122, 128),
                     centers[:121], radii[:121])
    w2[np.ix_(np.arange(7, 13), np.arange(7, 128))] = color_coefficients[:121].T.astype(np.float32)
    _install_kernels(w2, b2, np.arange(13, 128), np.arange(1, 7),
                     centers[121:236], radii[121:236])
    w3[np.ix_(np.arange(1, 7), np.arange(7, 13))] = np.eye(6, dtype=np.float32)
    w3[np.ix_(np.arange(1, 7), np.arange(13, 128))] = color_coefficients[121:236].T.astype(np.float32)
    _install_kernels(w3, b3, np.arange(7, 128), np.arange(1, 7),
                     centers[236:], radii[236:])

    # Six positive sums: R,G,B and their complements. A small constant term
    # supplies a defined color wherever compact kernels have little support.
    feature_weight = state['feature_linear.weight']
    feature_bias = state['feature_linear.bias']
    feature_weight[:6, 1:7] = np.eye(6, dtype=np.float32)
    feature_weight[:6, 7:128] = color_coefficients[236:].T.astype(np.float32)
    feature_bias[:6] = (0.015 * np.concatenate((mean_color, 1.0 - mean_color))).astype(np.float32)

    # sigmoid(log(A)-log(B)) = A/(A+B). Explicit secant slopes interpolate
    # the logarithm; no coefficients are obtained by a linear solve.
    view_weight = state['views_linears.0.weight']
    view_bias = state['views_linears.0.bias']
    rgb_weight = state['rgb_linear.weight']
    rgb_bias = state['rgb_linear.bias']
    row = 0
    for component in range(6):
        channel = component % 3
        sign = 1.0 if component < 3 else -1.0
        segments = 10 if channel == 2 else 11
        knots = np.geomspace(0.002, 16.0, segments + 1)
        slopes = np.diff(np.log(knots)) / np.diff(knots)
        increments = np.concatenate((slopes[:1], np.diff(slopes)))
        for j in range(segments):
            view_weight[row, component] = 1.0
            view_bias[row] = -knots[j]
            rgb_weight[channel, row] = sign * increments[j]
            row += 1
        rgb_bias[channel] += sign * np.log(knots[0])
    # All 27 viewing-direction columns stay zero; the specified architecture
    # is unchanged and the entire runtime representation is this state dict.
    if row != 64 or sum(array.size for array in state.values()) != 84548:
        raise AssertionError('Incorrect architecture construction.')
    if not all(array.dtype == np.float32 and np.all(np.isfinite(array))
               for array in state.values()):
        raise ValueError('Nonfinite network coefficients.')
    return state
