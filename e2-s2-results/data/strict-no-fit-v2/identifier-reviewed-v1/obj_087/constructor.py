import numpy as np
from scipy import ndimage as ndi


def _project(p, camera, intr):
    r = camera[:3, :3]
    a = p[:, 0] - camera[0, 3]
    b = p[:, 1] - camera[1, 3]
    c = p[:, 2] - camera[2, 3]
    x = a*r[0, 0] + b*r[1, 0] + c*r[2, 0]
    y = a*r[0, 1] + b*r[1, 1] + c*r[2, 1]
    depth = -(a*r[0, 2] + b*r[1, 2] + c*r[2, 2])
    safe = np.maximum(depth, 1e-8)
    u = intr[0, 2] + intr[0, 0]*x/safe
    v = intr[1, 2] - intr[1, 1]*y/safe
    return u, v, depth


def _distance_samples(field, u, v):
    return ndi.map_coordinates(field, np.stack((v, u)), order=1,
                               mode='constant', cval=-10000.0,
                               prefilter=False, output=np.float64)


def _foreground(im):
    border = np.concatenate((im[:2].reshape(-1, 3),
                             im[-2:].reshape(-1, 3),
                             im[:, :2].reshape(-1, 3),
                             im[:, -2:].reshape(-1, 3)), axis=0)
    background = np.median(border, axis=0)
    mask = np.max(np.abs(im.astype(np.float32)-background), axis=2) > 8.0
    labels, number = ndi.label(mask)
    if number == 0:
        raise ValueError('An input image has no detectable foreground.')
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    mask = ndi.binary_fill_holes(labels == int(np.argmax(sizes)))
    distance = (ndi.distance_transform_edt(mask)
                - ndi.distance_transform_edt(~mask)).astype(np.float32)
    return mask, distance


def _frustum_bounds(masks, cameras, intrinsics):
    lower = np.full(3, -np.inf)
    upper = np.full(3, np.inf)
    for mask, camera, intr in zip(masks, cameras, intrinsics):
        vv, uu = np.nonzero(mask)
        u0, u1 = float(uu.min())-1.0, float(uu.max())+1.0
        v0, v1 = float(vv.min())-1.0, float(vv.max())+1.0
        uv = np.array([[u0, v0], [u0, v1], [u1, v0], [u1, v1]])
        rays = np.column_stack(((uv[:, 0]-intr[0, 2])/intr[0, 0],
                                -(uv[:, 1]-intr[1, 2])/intr[1, 1],
                                -np.ones(4)))
        directions = rays @ camera[:3, :3].T
        vertices = np.concatenate((camera[:3, 3]+2.0*directions,
                                   camera[:3, 3]+6.0*directions), axis=0)
        lower = np.maximum(lower, vertices.min(axis=0))
        upper = np.minimum(upper, vertices.max(axis=0))
    if np.any(upper <= lower):
        raise ValueError('Foreground frustum bounds do not intersect.')
    return lower, upper


def _carve(lower, upper, dimensions, cameras, intrinsics, distances, order):
    axes = [np.linspace(lower[a], upper[a], int(dimensions[a]),
                        dtype=np.float32) for a in range(3)]
    points = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1, 3)
    spacing = (upper-lower)/(dimensions-1)
    for i in order:
        if len(points) == 0:
            break
        u, v, depth = _project(points, cameras[i], intrinsics[i])
        inside = ((depth >= 2.0) & (depth <= 6.0)
                  & (_distance_samples(distances[i], u, v) >= -0.25))
        points = points[inside]
    return points, spacing


def _section_bounds(points, lower, spacing, dimensions, thin, wide, long_axis,
                    count=80, plane_count=16):
    nz = int(dimensions[long_axis])
    indices = np.rint((points[:, long_axis]-lower[long_axis])
                      /spacing[long_axis]).astype(np.int64)
    indices = np.clip(indices, 0, nz-1)
    angles = 2.0*np.pi*np.arange(plane_count)/plane_count
    normals = np.column_stack((np.cos(angles), np.sin(angles)))
    raw = np.full((plane_count, nz), -np.inf)
    for j, normal in enumerate(normals):
        values = normal[0]*points[:, thin] + normal[1]*points[:, wide]
        np.maximum.at(raw[j], indices, values)
        raw[j] += 0.5*(abs(normal[0])*spacing[thin]
                      + abs(normal[1])*spacing[wide])
    valid = np.isfinite(raw[0])
    raw = raw[:, valid]
    positions = lower[long_axis] + np.flatnonzero(valid)*spacing[long_axis]
    if len(positions) < 2:
        raise ValueError('Insufficient occupied cross sections.')
    minimum = positions[0] - 0.5*spacing[long_axis]
    maximum = positions[-1] + 0.5*spacing[long_axis]
    knots = np.linspace(minimum, maximum, count)

    def endpoint(column):
        cx = 0.5*(column[0]-column[plane_count//2])
        hx = max(0.0, 0.5*(column[0]+column[plane_count//2]))
        cy = 0.5*(column[plane_count//4]-column[3*plane_count//4])
        return normals[:, 0]*cx + normals[:, 1]*cy + np.abs(normals[:, 0])*hx

    first, last = endpoint(raw[:, 0]), endpoint(raw[:, -1])
    positions = np.concatenate(([minimum], positions, [maximum]))
    supports = np.empty((plane_count, count))
    for j in range(plane_count):
        values = np.concatenate(([first[j]], raw[j], [last[j]]))
        supports[j] = np.interp(knots, positions, values)
    return knots, normals, supports


def _surface_samples(knots, supports, spacing, thin, wide, long_axis, kind):
    n = len(knots)
    planes = len(supports)
    xm, xp = -supports[planes//2], supports[0]
    ym, yp = -supports[3*planes//4], supports[planes//4]
    cx, hx = 0.5*(xm+xp), np.maximum(0.0, 0.5*(xp-xm))
    cy, hy = 0.5*(ym+yp), np.maximum(0.0, 0.5*(yp-ym))
    points, normals = [], []

    def append(x, y, normal_axis, sign):
        p = np.zeros((n, 3))
        p[:, thin], p[:, wide], p[:, long_axis] = x, y, knots
        normal = np.zeros_like(p)
        normal[:, normal_axis] = sign
        points.append(p)
        normals.append(normal)

    if kind == 'rim':
        inset = np.minimum(0.7*spacing[wide], 0.2*hy)
        for sign in (-1, 1):
            y = ym+inset if sign < 0 else yp-inset
            for fraction in (-0.45, 0.0, 0.45):
                append(cx+fraction*hx, y, wide, sign)
    else:
        sign = int(kind)
        inset = np.minimum(0.8*spacing[thin], 0.2*hx)
        x = xm+inset if sign < 0 else xp-inset
        for fraction in np.linspace(-0.72, 0.72, 9):
            append(x, cy+fraction*hy, thin, sign)
    ids = np.tile(np.arange(n), len(points))
    return np.concatenate(points), np.concatenate(normals), ids


def _color_profile(knots, points, normals, ids, images, cameras, intrinsics,
                   distances, thin, rim, fallback):
    bins = [[] for _ in knots]
    for i in range(len(images)):
        vector = cameras[i, :3, 3]-points
        length = np.maximum(np.sqrt(np.sum(vector*vector, axis=1)), 1e-9)
        incidence = np.sum(vector*normals, axis=1)/length
        u, v, depth = _project(points, cameras[i], intrinsics[i])
        good = ((depth >= 2.0) & (depth <= 6.0)
                & (incidence >= (0.35 if rim else 0.50))
                & (_distance_samples(distances[i], u, v) >= 1.1))
        if rim:
            good &= np.abs(vector[:, thin])/length < 0.22
        selected = np.flatnonzero(good)
        if len(selected) == 0:
            continue
        coordinates = np.stack((v[selected], u[selected]))
        colors = np.column_stack([
            ndi.map_coordinates(images[i, :, :, channel], coordinates,
                                order=1, mode='nearest', prefilter=False,
                                output=np.float64)
            for channel in range(3)])
        selected_ids = ids[selected]
        for k in np.unique(selected_ids):
            bins[int(k)].append(colors[selected_ids == k])
    profile = np.array(fallback, dtype=np.float64, copy=True)
    known = np.zeros(len(knots), dtype=bool)
    for k, observations in enumerate(bins):
        if observations:
            profile[k] = np.median(np.concatenate(observations), axis=0)/255.0
            known[k] = True
    if np.any(known):
        for channel in range(3):
            profile[:, channel] = np.interp(knots, knots[known],
                                           profile[known, channel])
    profile = ndi.median_filter(profile, size=(3, 1), mode='nearest')
    return np.clip(profile, 1.0/255.0, 254.0/255.0)


def _spline_coefficients(knots, values):
    slopes = np.diff(values)/np.diff(knots)
    coefficients = np.empty(len(knots))
    coefficients[0] = slopes[0]
    coefficients[1:-1] = np.diff(slopes)
    coefficients[-1] = -slopes[-1]
    return coefficients


def _compile(knots, normals, supports, profiles, spacing, thin, wide, long_axis):
    count = len(knots)
    planes = len(normals)
    state = {}
    for layer in range(4):
        inputs = 63 if layer == 0 else 128
        state['pts_linears.%d.weight' % layer] = np.zeros((128, inputs), np.float32)
        state['pts_linears.%d.bias' % layer] = np.zeros(128, np.float32)
    for name, shape in [('alpha_linear.weight', (1, 128)),
                        ('alpha_linear.bias', (1,)),
                        ('feature_linear.weight', (128, 128)),
                        ('feature_linear.bias', (128,)),
                        ('views_linears.0.weight', (64, 155)),
                        ('views_linears.0.bias', (64,)),
                        ('rgb_linear.weight', (3, 64)),
                        ('rgb_linear.bias', (3,))]:
        state[name] = np.zeros(shape, np.float32)
    w0 = state['pts_linears.0.weight']
    b0 = state['pts_linears.0.bias']
    w1 = state['pts_linears.1.weight']
    b1 = state['pts_linears.1.bias']
    w2 = state['pts_linears.2.weight']
    b2 = state['pts_linears.2.bias']
    w3 = state['pts_linears.3.weight']

    # Recover world coordinates from the unencoded XYZ/10 channels.
    w0[:count, long_axis] = 10.0
    b0[:count] = -knots
    for axis in range(3):
        w0[count+2*axis, axis] = 10.0
        w0[count+2*axis+1, axis] = -10.0

    def coordinate(row, axis, coefficient):
        w1[row, count+2*axis] += coefficient
        w1[row, count+2*axis+1] -= coefficient

    index = np.arange(count)
    w1[index, index] = 1.0
    w2[index, index] = 1.0
    soft = max(0.0003, 0.35*max(spacing[wide], spacing[long_axis]))
    coefficients = np.stack([_spline_coefficients(knots, h) for h in supports])
    for j, normal in enumerate(normals):
        row = count+j
        w1[row, :count] = -coefficients[j]
        b1[row] = soft-supports[j, 0]
        coordinate(row, thin, normal[0])
        coordinate(row, wide, normal[1])
    coordinate(count+planes, long_axis, -1.0)
    b1[count+planes] = knots[0]+soft
    coordinate(count+planes+1, long_axis, 1.0)
    b1[count+planes+1] = soft-knots[-1]

    # A compact nonnegative density plateau with an inward boundary ramp.
    density_index = count
    core_index = count+1
    w2[density_index, count:count+planes+2] = -1.0/soft
    b2[density_index] = 1.0

    # An inset in the wide/long plane distinguishes the narrow perimeter.
    rim_width = max(1.5*max(spacing[wide], spacing[long_axis]),
                    0.008*(knots[-1]-knots[0]))
    rim_start = count+planes+2
    for offset, j in enumerate((planes//4, 3*planes//4)):
        row = rim_start+offset
        w1[row, :count] = -coefficients[j]/rim_width
        b1[row] = 1.0-supports[j, 0]/rim_width
        coordinate(row, thin, normals[j, 0]/rim_width)
        coordinate(row, wide, normals[j, 1]/rim_width)
    coordinate(rim_start+2, long_axis, 1.0/rim_width)
    b1[rim_start+2] = 1.0-knots[-1]/rim_width
    coordinate(rim_start+3, long_axis, -1.0/rim_width)
    b1[rim_start+3] = 1.0+knots[0]/rim_width
    w2[core_index, rim_start:rim_start+4] = -1.0
    b2[core_index] = 1.0
    copied = np.arange(count+2)
    w3[copied, copied] = 1.0

    thickness = np.maximum(supports[0]+supports[planes//2], 1e-5)
    sigma = float(np.clip(24.0/np.median(thickness), 300.0, 1600.0))
    state['alpha_linear.weight'][0, density_index] = sigma

    feature_w = state['feature_linear.weight']
    feature_b = state['feature_linear.bias']
    for side, profile in enumerate(profiles):
        logits = np.log(profile/(1.0-profile))
        for channel in range(3):
            row = 3*side+channel
            feature_w[row, :count] = _spline_coefficients(knots, logits[:, channel])
            feature_b[row] = logits[0, channel]
    feature_w[9, core_index] = 1.0

    view_w = state['views_linears.0.weight']
    view_b = state['views_linears.0.bias']
    rgb_w = state['rgb_linear.weight']
    rgb_b = state['rgb_linear.bias']
    scale = 80.0
    for channel in range(3):
        row = 5*channel
        # Signed logit profiles pass through the view ReLU using an offset.
        view_w[row, 6+channel] = 1.0
        view_b[row] = 10.0
        rgb_w[channel, row] = 1.0
        rgb_b[channel] = -10.0
        for side, direction_sign in ((0, 1.0), (1, -1.0)):
            first = row+1+2*side
            second = first+1
            for neuron in (first, second):
                view_w[neuron, 9] = 2.0*scale
                view_w[neuron, 128+thin] = direction_sign*scale
                view_b[neuron] = -2.0*scale-0.015*scale
            view_w[first, 3*side+channel] = 1.0
            view_w[first, 6+channel] = -1.0
            rgb_w[channel, first] = 1.0
            rgb_w[channel, second] = -1.0
    assert sum(value.size for value in state.values()) == 84548
    return state


def build(images, cameras, intrinsics):
    images = np.asarray(images)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    if images.ndim != 4 or images.shape[1:] != (400, 400, 3):
        raise ValueError('Expected images with shape (V,400,400,3).')
    if cameras.shape != (len(images), 4, 4) or intrinsics.shape != (len(images), 3, 3):
        raise ValueError('Camera arrays do not match the image count.')
    masks, distances = [], []
    for im in images:
        mask, distance = _foreground(im)
        masks.append(mask)
        distances.append(distance)
    order = np.argsort(np.array([np.count_nonzero(mask) for mask in masks]),
                       kind='stable')
    lower, upper = _frustum_bounds(masks, cameras, intrinsics)
    coarse_dimensions = np.full(3, 64, dtype=np.int64)
    coarse, coarse_spacing = _carve(lower, upper, coarse_dimensions,
                                    cameras, intrinsics, distances, order)
    if len(coarse) < 12:
        raise ValueError('The silhouette intersection contains too few voxels.')
    axis_order = np.argsort(np.ptp(coarse, axis=0), kind='stable')
    thin, wide, long_axis = [int(a) for a in axis_order]
    fine_lower = np.maximum(lower, coarse.min(axis=0)-1.5*coarse_spacing)
    fine_upper = np.minimum(upper, coarse.max(axis=0)+1.5*coarse_spacing)
    dimensions = np.empty(3, dtype=np.int64)
    dimensions[thin], dimensions[wide], dimensions[long_axis] = 72, 176, 256
    points, spacing = _carve(fine_lower, fine_upper, dimensions,
                             cameras, intrinsics, distances, order)
    if len(points) < 12:
        points, spacing = coarse, coarse_spacing
        fine_lower, dimensions = lower, coarse_dimensions
    knots, normals, supports = _section_bounds(
        points, fine_lower, spacing, dimensions, thin, wide, long_axis)

    observed = []
    for im, mask in zip(images, masks):
        pixels = im[mask]
        observed.append(pixels[::max(1, len(pixels)//1024)])
    typical = np.median(np.concatenate(observed), axis=0)/255.0
    fallback = np.broadcast_to(typical, (len(knots), 3)).copy()
    profiles = []
    for side in (-1, 1):
        p, n, ids = _surface_samples(knots, supports, spacing,
                                      thin, wide, long_axis, side)
        profiles.append(_color_profile(knots, p, n, ids, images, cameras,
                                       intrinsics, distances, thin, False,
                                       fallback))
    p, n, ids = _surface_samples(knots, supports, spacing,
                                  thin, wide, long_axis, 'rim')
    edge_fallback = 0.5*(profiles[0]+profiles[1])
    profiles.append(_color_profile(knots, p, n, ids, images, cameras,
                                   intrinsics, distances, thin, True,
                                   edge_fallback))
    return _compile(knots, normals, supports, profiles, spacing,
                    thin, wide, long_axis)
