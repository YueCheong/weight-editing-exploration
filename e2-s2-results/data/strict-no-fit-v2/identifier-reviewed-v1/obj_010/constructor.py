import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree


def _foreground(images):
    masks = []
    for im in images:
        m = np.min(im, axis=2) < 250
        lab, count = ndi.label(m)
        if count == 0:
            raise ValueError('An input image has no foreground.')
        sizes = np.bincount(lab.ravel())
        sizes[0] = 0
        m = lab == int(np.argmax(sizes))
        masks.append(ndi.binary_fill_holes(m))
    return np.asarray(masks, dtype=bool)


def _visual_bounds(masks, cameras, intrinsics):
    height, width = masks.shape[1:]
    lower = np.full(3, -np.inf)
    upper = np.full(3, np.inf)
    for m, cam, k in zip(masks, cameras, intrinsics):
        vv, uu = np.nonzero(m)
        us = (float(uu.min()) - 1.0, float(uu.max()) + 1.0)
        vs = (float(vv.min()) - 1.0, float(vv.max()) + 1.0)
        corners = []
        for depth in (2.0, 6.0):
            for u in us:
                for v in vs:
                    ray = np.array([(u-k[0, 2])/k[0, 0],
                                    -(v-k[1, 2])/k[1, 1], -1.0])
                    corners.append(cam[:3, 3] + depth * (cam[:3, :3] @ ray))
        corners = np.asarray(corners)
        lower = np.maximum(lower, corners.min(axis=0))
        upper = np.minimum(upper, corners.max(axis=0))
    if np.any(upper <= lower):
        raise ValueError('The foreground frustum bounds do not intersect.')

    nominal_step = float(np.max(upper-lower)) / 300.0
    shape = np.maximum(2, np.ceil((upper-lower)/nominal_step).astype(np.int64))
    step = (upper-lower)/shape
    nx, ny, nz = [int(x) for x in shape]
    normals = np.asarray([(a, b, c) for a in (-1, 0, 1)
                          for b in (-1, 0, 1) for c in (-1, 0, 1)
                          if a != 0 or b != 0 or c != 0], dtype=np.float64)
    normals /= np.sqrt(np.sum(normals*normals, axis=1))[:, None]
    supports = np.full(len(normals), -np.inf)
    pmin = np.full(3, np.inf)
    pmax = np.full(3, -np.inf)
    column_min = np.full(nx*ny, np.inf)
    column_max = np.full(nx*ny, -np.inf)
    order = np.argsort(cameras[:, 2, 3], kind='stable')
    total = nx*ny*nz
    retained = 0

    # Boolean intersection of silhouette cones, with no candidate model scoring.
    for first in range(0, total, 131072):
        index = np.arange(first, min(first+131072, total), dtype=np.int64)
        iz = index % nz
        col = index // nz
        iy = col % ny
        ix = col // ny
        p = lower + (np.column_stack((ix, iy, iz)) + 0.5)*step
        for view in order:
            cam = cameras[view]
            k = intrinsics[view]
            pc = (p-cam[:3, 3]) @ cam[:3, :3]
            depth = -pc[:, 2]
            safe_depth = np.maximum(depth, 1e-12)
            u = k[0, 0]*pc[:, 0]/safe_depth + k[0, 2]
            v = k[1, 2] - k[1, 1]*pc[:, 1]/safe_depth
            valid = ((depth >= 2.0) & (depth <= 6.0) &
                     (u >= 0.0) & (u <= width-1.0) &
                     (v >= 0.0) & (v <= height-1.0))
            ids = np.flatnonzero(valid)
            keep = np.zeros(len(p), dtype=bool)
            if len(ids):
                ui = np.rint(u[ids]).astype(np.int64)
                vi = np.rint(v[ids]).astype(np.int64)
                keep[ids] = masks[view, vi, ui]
            p = p[keep]
            col = col[keep]
            if len(p) == 0:
                break
        if len(p) == 0:
            continue
        retained += len(p)
        pmin = np.minimum(pmin, p.min(axis=0))
        pmax = np.maximum(pmax, p.max(axis=0))
        supports = np.maximum(supports, (p @ normals.T).max(axis=0))
        np.minimum.at(column_min, col, p[:, 2])
        np.maximum.at(column_max, col, p[:, 2])
    if retained == 0:
        raise ValueError('The fixed silhouette intersection is empty.')

    lo = pmin - 0.5*step
    hi = pmax + 0.5*step
    supports += 0.5*(np.abs(normals) @ step)

    # The cameras are above the object. A statistic of long occupied columns
    # avoids extending the unseen bottom to the apex of its silhouette cones.
    valid_columns = np.isfinite(column_min) & np.isfinite(column_max)
    long_columns = valid_columns & ((column_max-column_min) > 0.82*(pmax[2]-pmin[2]))
    if np.any(long_columns):
        bottom = np.quantile(column_min[long_columns], 0.88) - 0.5*step[2]
        lo[2] = max(lo[2], float(bottom))
    for j, normal in enumerate(normals):
        nonzero = np.flatnonzero(normal)
        if len(nonzero) == 1:
            a = int(nonzero[0])
            supports[j] = hi[a] if normal[a] > 0 else -lo[a]
    return lo, hi, normals, supports, float(np.max(step))


def _sample_colors(points, normal, images, masks, cameras, intrinsics, fallback):
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    normal = np.asarray(normal, dtype=np.float64)
    sums = np.zeros((len(points), 3), dtype=np.float64)
    weights = np.zeros(len(points), dtype=np.float64)
    height, width = masks.shape[1:]
    for view in range(len(cameras)):
        cam = cameras[view]
        k = intrinsics[view]
        to_camera = cam[:3, 3]-points
        distance2 = np.sum(to_camera*to_camera, axis=1)
        cosine = (to_camera @ normal)/np.sqrt(np.maximum(distance2, 1e-12))
        pc = (points-cam[:3, 3]) @ cam[:3, :3]
        depth = -pc[:, 2]
        safe_depth = np.maximum(depth, 1e-12)
        u = k[0, 0]*pc[:, 0]/safe_depth+k[0, 2]
        v = k[1, 2]-k[1, 1]*pc[:, 1]/safe_depth
        good = ((cosine > 0.08) & (depth > 0.0) &
                (u >= 0.0) & (u < width-1.0) &
                (v >= 0.0) & (v < height-1.0))
        ids = np.flatnonzero(good)
        if len(ids) == 0:
            continue
        x = np.floor(u[ids]).astype(np.int64)
        y = np.floor(v[ids]).astype(np.int64)
        m = masks[view]
        inside = m[y, x] & m[y, x+1] & m[y+1, x] & m[y+1, x+1]
        ids, x, y = ids[inside], x[inside], y[inside]
        if len(ids) == 0:
            continue
        dx = (u[ids]-x)[:, None]
        dy = (v[ids]-y)[:, None]
        im = images[view]
        color = ((1-dx)*(1-dy)*im[y, x] + dx*(1-dy)*im[y, x+1] +
                 (1-dx)*dy*im[y+1, x] + dx*dy*im[y+1, x+1])
        w = cosine[ids]**10/np.maximum(distance2[ids], 1e-12)
        sums[ids] += w[:, None]*color
        weights[ids] += w
    good = weights > 1e-14
    result = np.empty_like(sums)
    result[good] = sums[good]/weights[good, None]
    if np.any(~good):
        if np.any(good):
            tree = cKDTree(points[good])
            nearest = tree.query(points[~good], k=1)[1]
            result[~good] = result[good][nearest]
        else:
            result[:] = fallback
    return np.clip(result, 0.025, 0.975)


def _interpolation_coefficients(nodes, colors, base_logit):
    # Direct slope-jump formula for the continuous linear interpolant.
    # No system of equations is formed or solved.
    colors = np.clip(colors, 0.025, 0.975)
    values = base_logit-np.log(colors/(1.0-colors))
    slopes = (values[1:]-values[:-1])/(nodes[1:]-nodes[:-1])[:, None]
    coefficients = np.zeros_like(values)
    coefficients[0] = slopes[0]
    coefficients[1:-1] = slopes[1:]-slopes[:-1]
    coefficients[-1] = -slopes[-1]
    return coefficients, values[0].copy()


def build(images, cameras, intrinsics):
    images = np.asarray(images, dtype=np.uint8)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    if images.ndim != 4 or images.shape[1:] != (400, 400, 3):
        raise ValueError('Expected images with shape (V,400,400,3).')
    if cameras.shape != (len(images), 4, 4) or intrinsics.shape != (len(images), 3, 3):
        raise ValueError('Camera array shapes do not match the images.')
    masks = _foreground(images)
    lo, hi, normals, supports, pitch = _visual_bounds(masks, cameras, intrinsics)
    extent = hi-lo
    if np.any(extent <= 0.0):
        raise ValueError('Invalid geometric bounds.')
    fallback_samples = [im[m][::37] for im, m in zip(images, masks)]
    fallback = np.median(np.concatenate(fallback_samples, axis=0), axis=0)/255.0
    filtered = ndi.gaussian_filter(images.astype(np.float32),
                                   sigma=(0.0, 0.55, 0.55, 0.0),
                                   mode='nearest')/255.0

    def face_color(face, a, b):
        a, b = np.broadcast_arrays(np.asarray(a, dtype=np.float64),
                                   np.asarray(b, dtype=np.float64))
        a = np.clip(a, 0.008, 0.992)
        b = np.clip(b, 0.008, 0.992)
        p = np.empty(a.shape+(3,), dtype=np.float64)
        if face in ('front', 'back'):
            p[..., 0] = lo[0]+extent[0]*a
            p[..., 1] = lo[1] if face == 'front' else hi[1]
            p[..., 2] = lo[2]+extent[2]*b
            normal = (0.0, -1.0, 0.0) if face == 'front' else (0.0, 1.0, 0.0)
        elif face in ('left', 'right'):
            p[..., 0] = lo[0] if face == 'left' else hi[0]
            p[..., 1] = lo[1]+extent[1]*a
            p[..., 2] = lo[2]+extent[2]*b
            normal = (-1.0, 0.0, 0.0) if face == 'left' else (1.0, 0.0, 0.0)
        else:
            p[..., 0] = lo[0]+extent[0]*a
            p[..., 1] = lo[1]+extent[1]*b
            p[..., 2] = hi[2]
            normal = (0.0, 0.0, 1.0)
        c = _sample_colors(p.reshape(-1, 3), normal, filtered, masks,
                           cameras, intrinsics, fallback)
        return c.reshape(a.shape+(3,))

    # A fixed cumulative-gradient sampling rule allocates vertical bands.
    # It is an image statistic, not an objective or parameter search.
    probe_z = np.linspace(0.0, 1.0, 193)
    probe_x = np.linspace(0.02, 0.98, 31)
    px, pz = np.meshgrid(probe_x, probe_z)
    gradient = np.zeros(192, dtype=np.float64)
    for face in ('front', 'back'):
        colors = face_color(face, px, pz)
        gradient += np.mean(np.abs(colors[1:]-colors[:-1]), axis=(1, 2))
    gradient = ndi.gaussian_filter1d(gradient, 2.0, mode='nearest')
    importance = 0.4+np.sqrt(gradient/(np.mean(gradient)+1e-9))
    cumulative = np.concatenate(([0.0], np.cumsum(importance)))
    z_nodes = np.interp(np.linspace(0.0, cumulative[-1], 27), cumulative, probe_z)
    z_nodes[0], z_nodes[-1] = 0.0, 1.0
    knots = {'x': np.linspace(0.0, 1.0, 53),
             'z': z_nodes,
             'y': np.linspace(0.0, 1.0, 6)}
    base_logit = float(np.log(0.98/0.02))
    quadrature = np.array([0.2, 0.5, 0.8])
    quadrature_weights = np.array([0.25, 0.5, 0.25])
    tasks = []

    def add_task(face, axis, band_axis, lower_index, upper_index, colors):
        coefficients, intercept = _interpolation_coefficients(knots[axis], colors, base_logit)
        tasks.append((face, axis, band_axis, lower_index, upper_index,
                      coefficients, intercept))

    band_z = z_nodes[:-1, None]+np.diff(z_nodes)[:, None]*quadrature[None, :]
    aa = np.broadcast_to(knots['x'][None, None, :], (26, 3, 53))
    bb = np.broadcast_to(band_z[:, :, None], (26, 3, 53))
    for face in ('front', 'back'):
        sampled = face_color(face, aa, bb)
        rows = np.sum(sampled*quadrature_weights[None, :, None, None], axis=1)
        for j in range(26):
            add_task(face, 'x', 'z', j, j+1, rows[j])
    side_boundaries = (0, 2, 3, 5)
    for face in ('left', 'right'):
        for j in range(3):
            il, iu = side_boundaries[j], side_boundaries[j+1]
            ya, yb = knots['y'][il], knots['y'][iu]
            ys = ya+(yb-ya)*quadrature
            zz, yy = np.meshgrid(knots['z'], ys)
            sampled = face_color(face, yy, zz)
            row = np.sum(sampled*quadrature_weights[:, None, None], axis=0)
            add_task(face, 'z', 'y', il, iu, row)
    for j in range(5):
        ya, yb = knots['y'][j], knots['y'][j+1]
        ys = ya+(yb-ya)*quadrature
        xx, yy = np.meshgrid(knots['x'], ys)
        sampled = face_color('top', xx, yy)
        row = np.sum(sampled*quadrature_weights[:, None, None], axis=0)
        add_task('top', 'x', 'y', j, j+1, row)
    assert len(tasks) == 63

    weights = [np.zeros((128, 63), dtype=np.float64)]
    weights += [np.zeros((128, 128), dtype=np.float64) for _ in range(3)]
    biases = [np.zeros(128, dtype=np.float64) for _ in range(4)]
    axis_number = {'x': 0, 'y': 1, 'z': 2}
    first_map = {}
    cursor = 0

    def first_affine(normal, offset):
        nonlocal cursor
        index = cursor
        cursor += 1
        # The supplied positional encoding starts with world XYZ / 10.
        weights[0][index, :3] = 10.0*np.asarray(normal)
        biases[0][index] = offset
        return index

    def coordinate_ramp(axis, sign, offset):
        a = axis_number[axis]
        normal = np.zeros(3)
        normal[a] = sign/extent[a]
        return first_affine(normal, offset-sign*lo[a]/extent[a])

    for axis in ('x', 'z', 'y'):
        for j, knot in enumerate(knots[axis]):
            first_map[(axis, j)] = coordinate_ramp(axis, 1.0, -float(knot))
    edge_world = 2.5/350.0+0.5*pitch
    tx = float(np.clip(edge_world/extent[0], 0.006, 0.04))
    tz = float(np.clip(edge_world/extent[2], 0.004, 0.025))
    yf = coordinate_ramp('y', 1.0, -0.5)
    yb = coordinate_ramp('y', -1.0, 0.5)
    xin_left = coordinate_ramp('x', -1.0, tx)
    xin_right = coordinate_ramp('x', 1.0, tx-1.0)
    top_out = coordinate_ramp('z', 1.0, tz-1.0)
    left_out = coordinate_ramp('x', 1.0, -tx)
    right_out = coordinate_ramp('x', -1.0, 1.0-tx)
    top_in = coordinate_ramp('z', -1.0, 1.0-tz)
    raw_gates = {'front': (yf, xin_left, xin_right, top_out),
                 'back': (yb, xin_left, xin_right, top_out),
                 'left': (left_out, top_out),
                 'right': (right_out, top_out),
                 'top': (top_in,)}
    plane_indices = [first_affine(n, -h) for n, h in zip(normals, supports)]
    assert cursor <= 128

    common_map = {}
    cursor = 0
    for axis in ('x', 'z', 'y'):
        for j in range(len(knots[axis])):
            common_map[(axis, j)] = cursor
            weights[1][cursor, first_map[(axis, j)]] = 1.0
            cursor += 1
    gate_strength = 4096.0
    band_strength = 4096.0
    gate_map = {}
    for face in ('front', 'back', 'left', 'right', 'top'):
        gate_map[face] = cursor
        for source in raw_gates[face]:
            weights[1][cursor, source] += gate_strength
        cursor += 1
    density_index = cursor
    epsilon = max(0.002, 0.65*pitch)
    weights[1][density_index, plane_indices] = -1.0/epsilon
    biases[1][density_index] = 1.0
    cursor += 1
    assert cursor == 92

    def emit_task(layer, start, task, source_map, combined):
        face, axis, band_axis, il, iu, coefficients, intercept = task
        sources = [source_map[(axis, j)] for j in range(len(knots[axis]))]
        lower_source = source_map[(band_axis, il)]
        upper_source = source_map[(band_axis, iu)]
        zero_source = source_map[(band_axis, 0)]
        lower_value = float(knots[band_axis][il])
        for c in range(3):
            row = start+c
            weights[layer][row, sources] += coefficients[:, c]
            biases[layer][row] = intercept[c]-band_strength*lower_value
            # Distance to a band, using shared positive coordinate hinges.
            weights[layer][row, lower_source] -= band_strength
            weights[layer][row, upper_source] -= band_strength
            weights[layer][row, zero_source] += band_strength
            if combined:
                weights[layer][row, gate_map[face]] -= 1.0
            else:
                for source in raw_gates[face]:
                    weights[layer][row, source] -= gate_strength

    # Layer 2: shared coordinates, geometric gates, density, and 12 RGB rows.
    for j, task in enumerate(tasks[:12]):
        emit_task(1, 92+3*j, task, first_map, False)

    # Layer 3: carry shared features, sum completed rows, emit 11 more rows.
    weights[2][:92, :92] = np.eye(92)
    for c in range(3):
        weights[2][92+c, 92+c:128:3] = 1.0
    for j, task in enumerate(tasks[12:23]):
        emit_task(2, 95+3*j, task, common_map, True)

    # Layer 4: finish the remaining 40 RGB rows and preserve density.
    weights[3][0, density_index] = 1.0
    for c in range(3):
        weights[3][1+c, 92+c] = 1.0
        weights[3][1+c, 95+c:128:3] = 1.0
    for j, task in enumerate(tasks[23:]):
        emit_task(3, 4+3*j, task, common_map, True)

    alpha_weight = np.zeros((1, 128), dtype=np.float64)
    alpha_weight[0, 0] = 350.0
    alpha_bias = np.zeros(1, dtype=np.float64)
    feature_weight = np.zeros((128, 128), dtype=np.float64)
    feature_bias = np.zeros(128, dtype=np.float64)
    for c in range(3):
        feature_weight[c, 1+c] = -1.0
        feature_weight[c, 4+c:124:3] = -1.0
        feature_bias[c] = base_logit

    # Preserve signed RGB logits through the required view-layer ReLU.
    # Direction channels are deliberately zero: appearance is view independent.
    view_weight = np.zeros((64, 155), dtype=np.float64)
    view_bias = np.zeros(64, dtype=np.float64)
    rgb_weight = np.zeros((3, 64), dtype=np.float64)
    rgb_bias = np.zeros(3, dtype=np.float64)
    for c in range(3):
        view_weight[c, c] = 1.0
        view_weight[3+c, c] = -1.0
        rgb_weight[c, c] = 1.0
        rgb_weight[c, 3+c] = -1.0

    result = {}
    for j in range(4):
        result['pts_linears.%d.weight' % j] = weights[j].astype(np.float32)
        result['pts_linears.%d.bias' % j] = biases[j].astype(np.float32)
    result['alpha_linear.weight'] = alpha_weight.astype(np.float32)
    result['alpha_linear.bias'] = alpha_bias.astype(np.float32)
    result['feature_linear.weight'] = feature_weight.astype(np.float32)
    result['feature_linear.bias'] = feature_bias.astype(np.float32)
    result['views_linears.0.weight'] = view_weight.astype(np.float32)
    result['views_linears.0.bias'] = view_bias.astype(np.float32)
    result['rgb_linear.weight'] = rgb_weight.astype(np.float32)
    result['rgb_linear.bias'] = rgb_bias.astype(np.float32)
    assert sum(value.size for value in result.values()) == 84548
    assert all(np.all(np.isfinite(value)) for value in result.values())
    return result
