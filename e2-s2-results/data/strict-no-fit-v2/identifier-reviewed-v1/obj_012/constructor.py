import numpy as np
from scipy import ndimage


def _state():
    s = {}
    for i in range(4):
        s['pts_linears.%d.weight' % i] = np.zeros((128, 63 if i == 0 else 128), dtype=np.float32)
        s['pts_linears.%d.bias' % i] = np.zeros(128, dtype=np.float32)
    for name, shape in [('alpha_linear', (1, 128)), ('feature_linear', (128, 128)), ('views_linears.0', (64, 155)), ('rgb_linear', (3, 64))]:
        s[name + '.weight'] = np.zeros(shape, dtype=np.float32)
        s[name + '.bias'] = np.zeros(shape[0], dtype=np.float32)
    return s


def _sample(a, u, v):
    h, w = a.shape[:2]
    u = np.clip(u, 0.0, w - 1.0)
    v = np.clip(v, 0.0, h - 1.0)
    x0 = np.floor(u).astype(np.int64)
    y0 = np.floor(v).astype(np.int64)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    du = u - x0
    dv = v - y0
    if a.ndim == 3:
        du = du[:, None]
        dv = dv[:, None]
    return ((1.0 - du) * (1.0 - dv) * a[y0, x0]
            + du * (1.0 - dv) * a[y0, x1]
            + (1.0 - du) * dv * a[y1, x0]
            + du * dv * a[y1, x1])


def _project(p, camera, intrinsics):
    # Row-vector form of R transpose applied to world displacement.
    local = (p - camera[:3, 3]) @ camera[:3, :3]
    depth = -local[:, 2]
    den = np.maximum(depth, 1e-10)
    u = intrinsics[0, 0] * local[:, 0] / den + intrinsics[0, 2]
    v = intrinsics[1, 2] - intrinsics[1, 1] * local[:, 1] / den
    return u, v, depth


def _normals():
    values = []
    for x in range(-2, 3):
        for y in range(-2, 3):
            for z in range(-2, 3):
                r2 = x*x + y*y + z*z
                if r2 in (1, 2, 3, 5):
                    values.append(np.array([x, y, z], dtype=np.float64) / np.sqrt(float(r2)))
    return np.asarray(values)


def _face_point(axis, side, uv, normals, bounds):
    other = [j for j in range(3) if j != axis]
    p = np.zeros(3, dtype=np.float64)
    p[other] = uv
    rhs = bounds - normals @ p
    a = normals[:, axis]
    positive = np.flatnonzero(a > 1e-10)
    negative = np.flatnonzero(a < -1e-10)
    parallel = np.abs(a) <= 1e-10
    if np.any(rhs[parallel] < -1e-8):
        return None
    upper_values = rhs[positive] / a[positive]
    lower_values = rhs[negative] / a[negative]
    upper_index = int(np.argmin(upper_values))
    lower_index = int(np.argmax(lower_values))
    upper = float(upper_values[upper_index])
    lower = float(lower_values[lower_index])
    if lower > upper + 1e-8:
        return None
    if side > 0:
        p[axis] = upper
        normal = normals[positive[upper_index]]
    else:
        p[axis] = lower
        normal = normals[negative[lower_index]]
    return p, normal


def build(images, cameras, intrinsics):
    images = np.asarray(images)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    state = _state()
    count = len(images)
    if count == 0:
        return state
    height, width = images.shape[1:3]
    masks = []
    distances = []
    lower = np.full(3, -np.inf)
    upper = np.full(3, np.inf)
    global_sum = np.zeros(3, dtype=np.float64)
    global_count = 0

    # Conservative bounds from the supplied near/far frusta and silhouettes.
    for i in range(count):
        mask = ndimage.binary_fill_holes(np.min(images[i], axis=2) < 249)
        if not np.any(mask):
            return state
        masks.append(mask)
        signed = ndimage.distance_transform_edt(mask) - ndimage.distance_transform_edt(~mask)
        distances.append(signed.astype(np.float32))
        yy, xx = np.nonzero(mask)
        u0 = max(0.0, float(xx.min()) - 1.5)
        u1 = min(width - 1.0, float(xx.max()) + 1.5)
        v0 = max(0.0, float(yy.min()) - 1.5)
        v1 = min(height - 1.0, float(yy.max()) + 1.5)
        k = intrinsics[i]
        vertices = []
        for depth in (2.0, 6.0):
            for u in (u0, u1):
                for v in (v0, v1):
                    ray = np.array([(u-k[0, 2])/k[0, 0], -(v-k[1, 2])/k[1, 1], -1.0])
                    vertices.append(cameras[i, :3, 3] + cameras[i, :3, :3] @ (depth * ray))
        vertices = np.asarray(vertices)
        lower = np.maximum(lower, vertices.min(axis=0))
        upper = np.minimum(upper, vertices.max(axis=0))
        global_sum += images[i][mask].astype(np.float64).sum(axis=0) / 255.0
        global_count += int(mask.sum())
    if not np.all(np.isfinite(lower)) or np.any(upper <= lower):
        return state
    global_color = np.clip(global_sum / max(global_count, 1), 0.003, 0.997)

    # A single fixed-resolution silhouette intersection, without refinement.
    nominal_step = float(np.max(upper-lower)) / 160.0
    sizes = np.maximum(3, np.ceil((upper-lower)/nominal_step).astype(np.int64) + 1)
    axes = [np.linspace(lower[j], upper[j], int(sizes[j])) for j in range(3)]
    spacing = np.array([a[1]-a[0] for a in axes])
    nx, ny, nz = [int(n) for n in sizes]
    points = np.empty((nx*ny*nz, 3), dtype=np.float32)
    points[:, 0] = np.repeat(axes[0], ny*nz)
    points[:, 1] = np.tile(np.repeat(axes[1], nz), nx)
    points[:, 2] = np.tile(axes[2], nx*ny)
    active = np.arange(len(points), dtype=np.int64)
    for i in range(count):
        keep = np.zeros(len(active), dtype=bool)
        for start in range(0, len(active), 65536):
            stop = min(start + 65536, len(active))
            p = points[active[start:stop]]
            u, v, depth = _project(p, cameras[i], intrinsics[i])
            valid = ((depth >= 2.0) & (depth <= 6.0)
                     & (u >= 0.0) & (u <= width-1.0)
                     & (v >= 0.0) & (v <= height-1.0))
            valid &= _sample(distances[i], u, v) >= -0.65
            keep[start:stop] = valid
        active = active[keep]
        if len(active) == 0:
            return state
    occupied = points[active].astype(np.float64)
    del points, active

    # Fixed support directions; bounds are maxima, not estimated coefficients.
    normals = _normals()
    bounds = np.full(len(normals), -np.inf)
    for start in range(0, len(occupied), 32768):
        bounds = np.maximum(bounds, (occupied[start:start+32768] @ normals.T).max(axis=0))
    bounds += 0.35 * (np.abs(normals) @ spacing)
    del occupied
    low = np.array([-bounds[int(np.argmin(normals[:, j]))] for j in range(3)])
    high = np.array([bounds[int(np.argmax(normals[:, j]))] for j in range(3)])
    extent = np.maximum(high-low, 1e-5)
    midpoint = 0.5 * (low+high)
    grid_step = float(np.max(spacing))

    # Allocate a fixed kernel budget by face area, using largest remainders.
    faces = []
    area_weights = []
    for axis in range(3):
        other = [j for j in range(3) if j != axis]
        area = extent[other[0]] * extent[other[1]]
        for side in (-1, 1):
            visible = bool(np.max(side * (cameras[:, axis, 3]-midpoint[axis]))
                           > 0.5*extent[axis] + 0.02*np.max(extent))
            faces.append((axis, side, visible))
            area_weights.append(area if visible else 0.0)
    area_weights = np.asarray(area_weights)
    if area_weights.sum() <= 0.0:
        area_weights[:] = 1.0
    quotas = 72.0 * area_weights / area_weights.sum()
    allocations = 1 + np.floor(quotas).astype(np.int64)
    remaining = 78 - int(allocations.sum())
    order = np.argsort(-(quotas-np.floor(quotas)), kind='mergesort')
    allocations[order[:remaining]] += 1

    centers = []
    radii = []
    sample_points = []
    sample_normals = []
    owners = []
    for face_index, (axis, side, visible) in enumerate(faces):
        other = [j for j in range(3) if j != axis]
        a, b = other
        number = int(allocations[face_index])
        rows = int(np.floor(np.sqrt(number * extent[b]/extent[a]) + 0.5))
        rows = max(1, min(number, rows))
        columns = np.full(rows, number//rows, dtype=np.int64)
        extra = number % rows
        if extra:
            extra_rows = np.floor((np.arange(extra)+0.5)*rows/extra).astype(np.int64)
            columns[extra_rows] += 1
        for row in range(rows):
            ncols = int(columns[row])
            steps = np.array([extent[a]/ncols, extent[b]/rows])
            for col in range(ncols):
                uv = np.array([low[a]+(col+0.5)*steps[0], low[b]+(row+0.5)*steps[1]])
                hit = _face_point(axis, side, uv, normals, bounds)
                if hit is None:
                    continue
                center, normal = hit
                local_points = [center]
                local_normals = [normal]
                for offset in ((0.22, 0.0), (-0.22, 0.0), (0.0, 0.22), (0.0, -0.22)):
                    sample_hit = _face_point(axis, side, uv + steps*np.asarray(offset), normals, bounds)
                    if sample_hit is not None:
                        local_points.append(sample_hit[0])
                        local_normals.append(sample_hit[1])
                local_points = np.asarray(local_points)
                curvature_span = float(np.max(np.abs(local_points[:, axis]-center[axis])))
                radius = np.empty(3)
                radius[a] = 1.45 * steps[0]
                radius[b] = 1.45 * steps[1]
                if visible:
                    normal_radius = max(3.0*grid_step, 0.35*np.min(steps)+1.5*curvature_span)
                    radius[axis] = min(0.45*extent[axis], normal_radius)
                else:
                    radius[axis] = max(3.0*grid_step, 0.12*np.min(extent))
                radius = np.maximum(radius, 2.0*grid_step)
                owner = len(centers)
                centers.append(center)
                radii.append(radius)
                sample_points.extend(local_points)
                sample_normals.extend(local_normals)
                owners.extend([owner]*len(local_points))
    if len(centers) == 0:
        return state
    centers = np.asarray(centers, dtype=np.float64)
    radii = np.asarray(radii, dtype=np.float64)
    sample_points = np.asarray(sample_points, dtype=np.float64)
    sample_normals = np.asarray(sample_normals, dtype=np.float64)
    owners = np.asarray(owners, dtype=np.int64)
    kernel_count = len(centers)
    color_sum = np.zeros((kernel_count, 3), dtype=np.float64)
    color_weight = np.zeros(kernel_count, dtype=np.float64)

    # Direct surface observations, averaged over small geometric footprints.
    for i in range(count):
        u, v, depth = _project(sample_points, cameras[i], intrinsics[i])
        valid = ((depth > 0.0) & (u >= 0.0) & (u <= width-1.0)
                 & (v >= 0.0) & (v <= height-1.0))
        toward_camera = cameras[i, :3, 3] - sample_points
        length = np.sqrt(np.sum(toward_camera*toward_camera, axis=1))
        cosine = np.sum(toward_camera*sample_normals, axis=1) / np.maximum(length, 1e-10)
        edge_distance = _sample(distances[i], u, v)
        weights = np.maximum(cosine, 0.0)**4
        weights *= np.clip((edge_distance-1.0)/4.0, 0.0, 1.0) * valid
        mask_float = masks[i].astype(np.float32)
        denominator = ndimage.gaussian_filter(mask_float, 1.2)
        rgb = images[i].astype(np.float32) / 255.0
        filtered = ndimage.gaussian_filter(rgb*mask_float[:, :, None], (1.2, 1.2, 0.0))
        filtered /= np.maximum(denominator[:, :, None], 1e-6)
        observed = _sample(filtered, u, v)
        np.add.at(color_sum, owners, observed*weights[:, None])
        np.add.at(color_weight, owners, weights)
    known = color_weight > 1e-10
    colors = np.tile(global_color, (kernel_count, 1))
    colors[known] = color_sum[known] / color_weight[known, None]
    known_indices = np.flatnonzero(known)
    if len(known_indices):
        known_colors = colors[known_indices].copy()
        for index in np.flatnonzero(~known):
            delta = (centers[known_indices]-centers[index]) / extent
            distance_squared = np.sum(delta*delta, axis=1)
            nearest = np.argsort(distance_squared, kind='mergesort')[:4]
            weights = 1.0 / (distance_squared[nearest] + 1e-3)
            colors[index] = np.sum(known_colors[nearest]*weights[:, None], axis=0) / weights.sum()
    colors = np.clip(colors, 0.003, 0.997)

    # Compile the geometry and color arithmetic into the exact architecture.
    w0 = state['pts_linears.0.weight']
    b0 = state['pts_linears.0.bias']
    plane_count = len(normals)
    w0[:plane_count, :3] = 10.0 * normals
    b0[:plane_count] = -bounds

    # 1 - sum 2*(1-cos(omega*(x-center)))/(omega*radius)^2.
    # Its positive part is a locally supported, approximately quadratic kernel.
    level = int(np.clip(np.floor(np.log2(16.0/float(np.max(extent)))), 0, 9))
    omega = float(2**level) / 10.0
    sin_start = 3 + 6*level
    cos_start = sin_start + 3
    for i in range(kernel_count):
        coefficients = 2.0 / (omega*omega*radii[i]*radii[i])
        row = plane_count + i
        w0[row, sin_start:sin_start+3] = coefficients*np.sin(omega*centers[i])
        w0[row, cos_start:cos_start+3] = coefficients*np.cos(omega*centers[i])
        b0[row] = 1.0 - coefficients.sum()

    w1 = state['pts_linears.1.weight']
    b1 = state['pts_linears.1.bias']
    density = 160.0
    margin = max(0.45*grid_step, 1e-4)
    w1[0, :plane_count] = -density/margin
    b1[0] = density
    normalization = float(kernel_count) + 0.01
    kernel_slice = slice(plane_count, plane_count+kernel_count)
    w1[1:4, kernel_slice] = colors.T / normalization
    w1[4:7, kernel_slice] = (1.0-colors).T / normalization
    channel_biases = np.concatenate([0.01*global_color/normalization,
                                     0.01*(1.0-global_color)/normalization])
    b1[1:7] = channel_biases

    # For each RGB channel, sigmoid(log(A)-log(B)) = A/(A+B).
    # Approximate log by fixed interpolation at geometric knots, not regression.
    floor = max(1e-7, min(1e-5, 0.5*float(channel_biases.min())))
    knots = np.geomspace(floor, 1.0, 22)
    slopes = np.diff(np.log(knots)) / np.diff(knots)
    hinge_coefficients = np.concatenate([slopes[:1], np.diff(slopes)])
    w2 = state['pts_linears.2.weight']
    b2 = state['pts_linears.2.bias']
    w3 = state['pts_linears.3.weight']
    b3 = state['pts_linears.3.bias']
    w2[0, 0] = 1.0
    w3[0, 0] = 1.0
    for channel in range(6):
        start = 1 + 21*channel
        stop = start + 21
        w2[start:stop, 1+channel] = 1.0
        b2[start:stop] = -knots[:-1]
        w3[1+channel, start:stop] = hinge_coefficients
        b3[1+channel] = 1.0
    state['alpha_linear.weight'][0, 0] = 1.0
    for channel in range(3):
        state['feature_linear.weight'][channel, 1+channel] = 1.0
        state['feature_linear.weight'][channel, 4+channel] = -1.0
        state['views_linears.0.weight'][2*channel, channel] = 1.0
        state['views_linears.0.weight'][2*channel+1, channel] = -1.0
        state['rgb_linear.weight'][channel, 2*channel] = 1.0
        state['rgb_linear.weight'][channel, 2*channel+1] = -1.0
    return state
