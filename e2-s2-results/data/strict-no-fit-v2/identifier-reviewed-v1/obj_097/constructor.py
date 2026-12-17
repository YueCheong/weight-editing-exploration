import numpy as np
from scipy.ndimage import binary_opening, binary_fill_holes, binary_erosion, distance_transform_edt, label
from scipy.spatial import cKDTree


def _largest(mask):
    lab, count = label(mask)
    if count == 0:
        return mask.copy()
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    return lab == np.argmax(sizes)


def _sample(a, u, v):
    h, w = a.shape[:2]
    u = np.clip(np.asarray(u, dtype=np.float64), 0.0, w - 1.000001)
    v = np.clip(np.asarray(v, dtype=np.float64), 0.0, h - 1.000001)
    x = np.floor(u).astype(np.int64)
    y = np.floor(v).astype(np.int64)
    du, dv = u - x, v - y
    weights = [(1-du)*(1-dv), du*(1-dv), (1-du)*dv, du*dv]
    if a.ndim == 3:
        weights = [q[:, None] for q in weights]
    return (a[y, x]*weights[0] + a[y, x+1]*weights[1]
            + a[y+1, x]*weights[2] + a[y+1, x+1]*weights[3])


def _project(points, camera, intrinsic):
    local = (points - camera[:3, 3]) @ camera[:3, :3]
    depth = -local[:, 2]
    safe = np.where(depth > 1.e-10, depth, 1.0)
    u = intrinsic[0, 0]*local[:, 0]/safe + intrinsic[0, 2]
    v = intrinsic[1, 2] - intrinsic[1, 1]*local[:, 1]/safe
    return u, v, depth


def _frustum_bounds(masks, cameras, intrinsics):
    lower = np.full(3, -np.inf)
    upper = np.full(3, np.inf)
    for mask, camera, intrinsic in zip(masks, cameras, intrinsics):
        yy, xx = np.nonzero(mask)
        if len(xx) == 0:
            continue
        us = [float(xx.min())-2.0, float(xx.max())+2.0]
        vs = [float(yy.min())-2.0, float(yy.max())+2.0]
        pixels = np.array([(u, v) for u in us for v in vs])
        rays = np.column_stack(((pixels[:, 0]-intrinsic[0, 2])/intrinsic[0, 0],
                                -(pixels[:, 1]-intrinsic[1, 2])/intrinsic[1, 1],
                                -np.ones(4)))
        directions = rays @ camera[:3, :3].T
        corners = np.concatenate([camera[:3, 3] + t*directions for t in (2.0, 6.0)])
        lower = np.maximum(lower, corners.min(axis=0))
        upper = np.minimum(upper, corners.max(axis=0))
    if not np.all(np.isfinite(lower)) or np.any(upper <= lower):
        raise ValueError('Foreground frusta have no finite common bounding box.')
    return lower, upper


def _carve(points, masks, cameras, intrinsics):
    active = np.arange(len(points), dtype=np.int64)
    for mask, camera, intrinsic in zip(masks, cameras, intrinsics):
        if len(active) == 0:
            break
        field = (distance_transform_edt(mask) - distance_transform_edt(~mask)).astype(np.float32)
        keep = np.empty(len(active), dtype=bool)
        h, w = mask.shape
        for start in range(0, len(active), 100000):
            stop = min(start+100000, len(active))
            u, v, depth = _project(points[active[start:stop]], camera, intrinsic)
            valid = ((depth >= 2.0) & (depth <= 6.0) &
                     (u >= 0.0) & (u <= w-1) & (v >= 0.0) & (v <= h-1))
            keep[start:stop] = valid & (_sample(field, u, v) >= -0.65)
        active = active[keep]
    return active


def _directions():
    k = np.arange(45, dtype=np.float64)
    z = 1.0 - 2.0*(k+0.5)/45.0
    angle = k*np.pi*(3.0-np.sqrt(5.0))
    r = np.sqrt(1.0-z*z)
    return np.vstack((np.column_stack((r*np.cos(angle), r*np.sin(angle), z)),
                      np.eye(3), -np.eye(3)))


def _surfaces(xy, normals, bounds):
    positive = np.flatnonzero(normals[:, 2] > 1.e-9)
    negative = np.flatnonzero(normals[:, 2] < -1.e-9)
    horizontal = np.flatnonzero(np.abs(normals[:, 2]) <= 1.e-9)
    remainder = bounds[None, :] - xy @ normals[:, :2].T
    upper_limits = remainder[:, positive]/normals[positive, 2]
    lower_limits = remainder[:, negative]/normals[negative, 2]
    ui = np.argmin(upper_limits, axis=1)
    li = np.argmax(lower_limits, axis=1)
    rows = np.arange(len(xy))
    high = upper_limits[rows, ui]
    low = lower_limits[rows, li]
    valid = high >= low
    if len(horizontal):
        valid &= np.all(remainder[:, horizontal] >= -1.e-8, axis=1)
    return high, low, normals[positive[ui]], normals[negative[li]], valid


def _clear_of_core(points, origin, normals, bounds, margin):
    # Intersect finite camera-to-point segments with the convex solid.
    delta = points-origin
    denominator = delta @ normals.T
    numerator = bounds-origin @ normals.T
    enter = np.zeros(len(points))
    leave = np.ones(len(points))
    possible = np.ones(len(points), dtype=bool)
    for j in range(len(normals)):
        d = denominator[:, j]
        entering = d < -1.e-12
        leaving = d > 1.e-12
        parallel = ~(entering | leaving)
        possible &= ~(parallel & (numerator[j] < 0.0))
        if np.any(entering):
            enter[entering] = np.maximum(enter[entering], numerator[j]/d[entering])
        if np.any(leaving):
            leave[leaving] = np.minimum(leave[leaving], numerator[j]/d[leaving])
    distance = np.sqrt(np.sum(delta*delta, axis=1))
    hit = possible & (leave >= enter) & (enter < 1.0-margin/np.maximum(distance, 1.e-8))
    return ~hit


def _observe(points, normals, images, masks, cameras, intrinsics, core=None):
    total = np.zeros((len(points), 3), dtype=np.float64)
    mass = np.zeros(len(points), dtype=np.float64)
    for image, mask, camera, intrinsic in zip(images, masks, cameras, intrinsics):
        u, v, depth = _project(points, camera, intrinsic)
        h, w = mask.shape
        valid = ((depth > 0.0) & (u >= 1.0) & (u < w-2.0) &
                 (v >= 1.0) & (v < h-2.0))
        if normals is None:
            weight = np.ones(len(points))
            safe_mask = mask
            color = _sample(image, u, v)/255.0
        else:
            toward_camera = camera[:3, 3]-points
            length = np.sqrt(np.sum(toward_camera*toward_camera, axis=1))
            cosine = np.sum(normals*toward_camera, axis=1)/np.maximum(length, 1.e-12)
            weight = np.maximum(cosine, 0.0)**4
            safe_mask = binary_erosion(mask, iterations=1)
            color = 4.0*_sample(image, u, v)
            for du, dv in ((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)):
                color += _sample(image, u+du, v+dv)
            color /= (8.0*255.0)
        valid &= _sample(safe_mask, u, v) > 0.98
        valid &= np.min(color, axis=1) < 0.97
        if core is not None:
            nn, bb, margin = core
            valid &= _clear_of_core(points, camera[:3, 3], nn, bb, margin)
        weight *= valid
        total += weight[:, None]*color
        mass += weight
    colors = total/np.maximum(mass[:, None], 1.e-20)
    return colors, mass


def _fill_colors(colors, mass, xy, fallback):
    colors = colors.copy()
    good = mass > 1.e-10
    if np.any(good):
        if np.any(~good):
            tree = cKDTree(xy[good])
            _, indices = tree.query(xy[~good])
            colors[~good] = colors[good][indices]
    else:
        colors[:] = fallback
    return np.clip(colors, 0.004, 0.996)


def _stem_segments(full, core, core_indices, spacing, diameter):
    exterior = np.ones(len(full), dtype=bool)
    exterior[core_indices] = False
    exterior = full[exterior]
    if len(exterior) < 12:
        return []
    tree = cKDTree(core)
    distance, _ = tree.query(exterior)
    substantial = distance > max(2.5*spacing, 0.025*diameter)
    if np.count_nonzero(substantial) < 12 or distance.max() < 0.075*diameter:
        return []
    branch = exterior[substantial]
    dd = distance[substantial]
    tip = np.mean(branch[dd >= np.quantile(dd, 0.95)], axis=0)
    _, root_index = tree.query(tip)
    root = core[int(root_index)]
    axis = tip-root
    length = np.sqrt(np.dot(axis, axis))
    if length < 4.0*spacing:
        return []
    axis /= length
    projection = (branch-root) @ axis
    transverse = branch-root-projection[:, None]*axis
    use = ((projection > -spacing) &
           (np.sum(transverse*transverse, axis=1) < (0.24*diameter)**2))
    branch, projection = branch[use], projection[use]
    if len(branch) < 12:
        return []
    extent = float(np.max(projection))
    nodes = [root]
    for j in range(1, 7):
        target = extent*j/6.0
        if j == 6:
            use = projection >= np.quantile(projection, 0.95)
        else:
            use = np.abs(projection-target) <= extent/12.0
        if np.any(use):
            node = np.mean(branch[use], axis=0)
        else:
            node = root+target*axis
        nodes.append(node)
    segments = []
    for p0, p1 in zip(nodes[:-1], nodes[1:]):
        direction = p1-p0
        length = float(np.sqrt(np.dot(direction, direction)))
        if length < 0.25*spacing:
            continue
        direction /= length
        helper = np.eye(3)[np.argmin(np.abs(direction))]
        e1 = np.cross(direction, helper)
        e1 /= np.sqrt(np.dot(e1, e1))
        e2 = np.cross(direction, e1)
        center = 0.5*(p0+p1)
        along = (branch-center) @ direction
        local = branch[np.abs(along) <= 0.6*length+spacing]-center
        if len(local) >= 3:
            r1 = 1.3*np.quantile(np.abs(local @ e1), 0.90)+0.4*spacing
            r2 = 1.3*np.quantile(np.abs(local @ e2), 0.90)+0.4*spacing
        else:
            r1 = r2 = max(1.1*spacing, 0.012*diameter)
        r1 = float(np.clip(r1, 0.9*spacing, 0.04*diameter))
        r2 = float(np.clip(r2, 0.9*spacing, 0.04*diameter))
        segments.append((center, direction, e1, e2,
                         0.5*length+0.35*spacing, r1, r2))
    return segments[:6]


def _empty_state():
    state = {}
    for j, channels in enumerate((63, 128, 128, 128)):
        state['pts_linears.%d.weight' % j] = np.zeros((128, channels), dtype=np.float32)
        state['pts_linears.%d.bias' % j] = np.zeros(128, dtype=np.float32)
    for name, shape in (('alpha_linear', (1, 128)),
                        ('feature_linear', (128, 128)),
                        ('views_linears.0', (64, 155)),
                        ('rgb_linear', (3, 64))):
        state[name+'.weight'] = np.zeros(shape, dtype=np.float32)
        state[name+'.bias'] = np.zeros(shape[0], dtype=np.float32)
    return state


def build(images, cameras, intrinsics):
    images = np.asarray(images, dtype=np.uint8)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    if images.ndim != 4 or images.shape[-1] != 3 or len(images) == 0:
        raise ValueError('Expected nonempty V,H,W,3 RGB images.')
    yy, xx = np.mgrid[-5:6, -5:6]
    disk = xx*xx+yy*yy <= 25
    masks, main_masks, foreground_samples = [], [], []
    for image in images:
        mask = binary_fill_holes(_largest(np.min(image, axis=2) < 247))
        main = binary_fill_holes(_largest(binary_opening(mask, structure=disk)))
        if np.count_nonzero(main) < 32:
            main = mask.copy()
        masks.append(mask)
        main_masks.append(main)
        values = image[::8, ::8][mask[::8, ::8]]
        if len(values):
            foreground_samples.append(values)
    if not foreground_samples:
        raise ValueError('No foreground pixels were found.')
    fallback = np.median(np.concatenate(foreground_samples), axis=0)/255.0

    lower, upper = _frustum_bounds(masks, cameras, intrinsics)
    spacing = float(np.max(upper-lower)/208.0)
    axes = [np.arange(lower[j]+0.5*spacing, upper[j], spacing, dtype=np.float64).astype(np.float32)
            for j in range(3)]
    grid = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1, 3)
    indices = _carve(grid, masks, cameras, intrinsics)
    full = grid[indices].astype(np.float64)
    del grid, indices
    if len(full) < 32:
        raise ValueError('The silhouette intersection contains too few voxels.')
    core_indices = _carve(full, main_masks, cameras, intrinsics)
    if len(core_indices) < 32:
        core_indices = np.arange(len(full), dtype=np.int64)
    core = full[core_indices]
    diameter = float(np.max(np.ptp(core, axis=0)))
    diameter = max(diameter, 8.0*spacing)
    normals = _directions()
    bounds = np.array([np.max(core @ n) for n in normals])-0.15*spacing
    softness = 0.65*spacing
    segments = _stem_segments(full, core, core_indices, spacing, diameter)

    # A fixed 10 by 10 triangular lattice in the original world X,Y coordinates.
    x0, x1 = -bounds[48]-2.0*softness, bounds[45]+2.0*softness
    y0, y1 = -bounds[49]-2.0*softness, bounds[46]+2.0*softness
    hx, hy = (x1-x0)/9.0, (y1-y0)/9.0
    lattice = np.array([(x0+i*hx, y0+j*hy) for i in range(10) for j in range(10)])
    xy = lattice.copy()
    color_bounds = bounds+0.25*softness
    high, low, nt, nb, valid = _surfaces(xy, normals, color_bounds)
    center_xy = np.mean(core[:, :2], axis=0)
    if np.any(~valid):
        footprint = np.unique(core[:, :2], axis=0)
        _, nearest = cKDTree(footprint).query(xy[~valid])
        xy[~valid] = 0.96*footprint[nearest]+0.04*center_xy
    high, low, nt, nb, valid = _surfaces(xy, normals, color_bounds)
    narrow = valid & ((high-low) < 4.0*spacing)
    xy[narrow] = 0.98*xy[narrow]+0.02*center_xy
    high, low, nt, nb, valid = _surfaces(xy, normals, color_bounds)
    if np.any(~valid):
        xy[~valid] = center_xy
        high, low, nt, nb, valid = _surfaces(xy, normals, color_bounds)
    top_points = np.column_stack((xy, high))
    bottom_points = np.column_stack((xy, low))
    colors, mass = _observe(np.vstack((top_points, bottom_points)), np.vstack((nt, nb)),
                            images, masks, cameras, intrinsics)
    top_color = _fill_colors(colors[:100], mass[:100], xy, fallback)
    skin_color = _fill_colors(colors[100:], mass[100:], xy, fallback)
    stem_color = np.median(skin_color, axis=0)
    if segments:
        samples = np.array([segment[0] for segment in segments])
        sc, sm = _observe(samples, None, images, masks, cameras, intrinsics,
                          core=(normals, color_bounds, 1.5*spacing))
        visible = sm > 1.e-10
        if np.any(visible):
            stem_color = np.median(sc[visible], axis=0)
    stem_color = np.clip(stem_color, 0.004, 0.996)
    top_logits = np.log(top_color/(1.0-top_color))
    skin_logits = np.log(skin_color/(1.0-skin_color))
    stem_logits = np.log(stem_color/(1.0-stem_color))

    state = _empty_state()
    w0, w1, w2, w3 = [state['pts_linears.%d.weight' % j] for j in range(4)]
    b0, b1, b2, b3 = [state['pts_linears.%d.bias' % j] for j in range(4)]

    # The first three encoding channels are world XYZ/10. All other PE weights remain zero.
    w0[:51, :3] = 10.0*normals
    b0[:51] = -bounds
    w1[0, :51] = -1.0/softness
    b1[0] = 1.0

    for i in range(10):
        w0[51+i, 0] = 10.0/hx
        b0[51+i] = -x0/hx-i
        w0[61+i, 1] = 10.0/hy
        b0[61+i] = -y0/hy-i
    for k in range(-9, 10):
        row = 71+k+9
        w0[row, 0] = 10.0/hx
        w0[row, 1] = -10.0/hy
        b0[row] = -x0/hx+y0/hy-k
    coordinate_offset = 16.0
    w0[90, 0] = 10.0/hx
    b0[90] = coordinate_offset-x0/hx
    z_offset = 4.0*diameter+abs(float(core[:, 2].min()))+abs(float(core[:, 2].max()))+1.0
    w0[91, 2] = 10.0
    b0[91] = z_offset
    w1[7, 91] = 1.0

    # phi_ij = ReLU(1 - (|a-i|+|b-j|+|a-b-i+j|)/2).
    # These are nodal hats for a fixed diagonal triangulation and form a partition of unity.
    for i in range(10):
        for j in range(10):
            row = 8+10*i+j
            w1[row, 90] = 1.0
            w1[row, 51+i] = -1.0
            w1[row, 61+j] = -1.0
            w1[row, 71+i-j+9] = -1.0
            b1[row] = 1.0-i-coordinate_offset

    for s, segment in enumerate(segments):
        center, direction, e1, e2, half_length, r1, r2 = segment
        vectors = (direction, -direction, e1, -e1, e2, -e2)
        for j, vector in enumerate(vectors):
            row = 92+6*s+j
            w0[row, :3] = 10.0*vector
            b0[row] = -np.dot(vector, center)-(half_length if j < 2 else 0.0)
        end_radius = np.sqrt(r1*r2)
        w1[1+s, 92+6*s:98+6*s] = -np.array([1/end_radius, 1/end_radius,
                                                           1/r1, 1/r1, 1/r2, 1/r2])
        b1[1+s] = 1.0

    # Preserve densities while interpolating observed color logits and upper-surface height.
    for j in range(7):
        w2[j, j] = 1.0
        w3[j, j] = 1.0
    color_offset = 8.0
    for channel in range(3):
        w2[7+channel, 8:108] = top_logits[:, channel]
        b2[7+channel] = color_offset
        w2[10+channel, 8:108] = skin_logits[:, channel]
        b2[10+channel] = color_offset
    transition = max(0.75*spacing, 0.006*diameter)
    surface_band = max(1.5*spacing, 0.012*diameter)
    for row in (13, 14):
        w2[row, 7] = 1.0/transition
        w2[row, 8:108] = -high/transition
        b2[row] = (surface_band-z_offset)/transition+0.5
    b2[14] -= 1.0

    selector = 24.0
    for channel in range(3):
        w3[7+channel, 10+channel] = 1.0
        w3[10+channel, 7+channel] = 1.0
        w3[10+channel, 10+channel] = -1.0
        w3[10+channel, 13] = selector
        w3[10+channel, 14] = -selector
        b3[10+channel] = -0.5*selector
    w3[13, 13] = selector
    w3[13, 14] = -selector
    b3[13] = -0.5*selector

    alpha = state['alpha_linear.weight']
    alpha[0, 0] = 240.0/diameter
    alpha[0, 1:7] = 500.0/diameter
    feature = state['feature_linear.weight']
    feature_bias = state['feature_linear.bias']
    for channel in range(3):
        feature[channel, 7+channel] = 1.0
        feature[channel, 10+channel] = 1.0
        feature[channel, 13] = -1.0
        feature_bias[channel] = -color_offset
    feature[3, 0] = 1.0

    # Outside the main solid, any protrusion density receives its directly observed color.
    # Direction channels are deliberately zero: the constructed radiance is view independent.
    view = state['views_linears.0.weight']
    view_bias = state['views_linears.0.bias']
    rgb = state['rgb_linear.weight']
    rgb_bias = state['rgb_linear.bias']
    for channel in range(3):
        view[channel, channel] = 1.0
        view[channel, 3] = selector*64.0
        view_bias[channel] = -stem_logits[channel]-0.5*selector
        rgb[channel, channel] = 1.0
        rgb[channel, 3] = -1.0
        rgb_bias[channel] = stem_logits[channel]
    view[3, 3] = selector*64.0
    view_bias[3] = -0.5*selector
    return state
