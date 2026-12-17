import numpy as np
from scipy import ndimage


def _unit(x):
    x = np.asarray(x, dtype=np.float64)
    return x / max(float(np.sqrt(np.sum(x * x))), 1e-12)


def _masks(images):
    result = []
    structure = np.ones((3, 3), dtype=bool)
    for im in images:
        m = np.min(im, axis=2) < 247
        m = ndimage.binary_closing(m, structure=structure)
        lab, count = ndimage.label(m)
        if count:
            sizes = np.bincount(lab.ravel())
            sizes[0] = 0
            m = lab == int(np.argmax(sizes))
        m = ndimage.binary_fill_holes(m)
        if not np.any(m):
            raise ValueError('An input image has no identifiable foreground.')
        result.append(m)
    return np.asarray(result, dtype=bool)


def _visual_hull(masks, cameras, intrinsics):
    lower = np.full(3, -np.inf)
    upper = np.full(3, np.inf)
    for m, cam, k in zip(masks, cameras, intrinsics):
        yy, xx = np.nonzero(m)
        us = (float(xx.min()) - 0.5, float(xx.max()) + 0.5)
        vs = (float(yy.min()) - 0.5, float(yy.max()) + 0.5)
        dirs = np.asarray([[(u - k[0, 2]) / k[0, 0],
                            -(v - k[1, 2]) / k[1, 1], -1.0]
                           for u in us for v in vs])
        world_dirs = dirs @ cam[:3, :3].T
        ends = np.concatenate([cam[:3, 3] + t * world_dirs
                               for t in (2.0, 6.0)], axis=0)
        lower = np.maximum(lower, ends.min(axis=0))
        upper = np.minimum(upper, ends.max(axis=0))
    span = upper - lower
    if not np.all(np.isfinite(span)) or np.any(span <= 0):
        raise ValueError('Foreground frusta have inconsistent bounds.')
    cell_size = float(span.max()) / 176.0
    counts = np.clip(np.ceil(span / cell_size).astype(np.int64), 48, 176)
    step = span / counts
    coords = [lower[a] + (np.arange(int(counts[a])) + 0.5) * step[a]
              for a in range(3)]
    points = np.stack(np.meshgrid(*coords, indexing='ij'), axis=-1).reshape(-1, 3)
    votes = np.zeros(len(points), dtype=np.uint16)
    chunk = 131072
    height, width = masks.shape[1:]
    for m, cam, k in zip(masks, cameras, intrinsics):
        for begin in range(0, len(points), chunk):
            end = min(begin + chunk, len(points))
            pc = (points[begin:end] - cam[:3, 3]) @ cam[:3, :3]
            depth = -pc[:, 2]
            denominator = np.maximum(depth, 1e-8)
            u = k[0, 2] + k[0, 0] * pc[:, 0] / denominator
            v = k[1, 2] - k[1, 1] * pc[:, 1] / denominator
            valid = ((depth >= 2.0) & (depth <= 6.0) &
                     (u >= -0.5) & (u < width - 0.5) &
                     (v >= -0.5) & (v < height - 0.5))
            iu = np.floor(np.clip(u, 0, width - 1) + 0.5).astype(np.int64)
            iv = np.floor(np.clip(v, 0, height - 1) + 0.5).astype(np.int64)
            votes[begin:end] += (valid & m[iv, iu]).astype(np.uint16)
    allowance = min(len(masks) - 1, max(1, len(masks) // 48))
    keep = votes >= len(masks) - allowance
    if not np.any(keep):
        keep = votes == votes.max()
    return points[keep], step


def _frame_and_bounds(points, step):
    # Secants between opposite geometric slices; no plane regression or PCA.
    secants = []
    for axis in (1, 2):
        low, high = np.quantile(points[:, axis], [0.18, 0.82])
        a = points[points[:, axis] <= low].mean(axis=0)
        b = points[points[:, axis] >= high].mean(axis=0)
        secants.append(b - a)
    normal = np.cross(secants[0], secants[1])
    if np.sum(normal * normal) < 1e-16:
        normal = np.array([1.0, 0.0, 0.0])
    normal = _unit(normal)
    if normal[0] < 0:
        normal = -normal
    width_axis = np.cross(np.array([0.0, 0.0, 1.0]), normal)
    if np.sum(width_axis * width_axis) < 1e-12:
        width_axis = np.cross(np.array([0.0, 1.0, 0.0]), normal)
    width_axis = _unit(width_axis)
    height_axis = _unit(np.cross(normal, width_axis))
    axes = np.column_stack([normal, width_axis, height_axis])
    local = points @ axes
    radius = 0.5 * (np.abs(axes).T @ step)
    lo = np.quantile(local, 0.002, axis=0) - radius
    hi = np.quantile(local, 0.998, axis=0) + radius
    if np.any(hi <= lo):
        raise ValueError('Degenerate reconstructed bounds.')
    return axes, lo, hi


def _bilinear(a, u, v):
    height, width = a.shape[:2]
    u = np.clip(u, 0.0, width - 1.000001)
    v = np.clip(v, 0.0, height - 1.000001)
    x = np.floor(u).astype(np.int64)
    y = np.floor(v).astype(np.int64)
    du = u - x
    dv = v - y
    if a.ndim == 3:
        du = du[:, None]
        dv = dv[:, None]
    return ((1 - du) * (1 - dv) * a[y, x] +
            du * (1 - dv) * a[y, x + 1] +
            (1 - du) * dv * a[y + 1, x] +
            du * dv * a[y + 1, x + 1])


def _project_colors(points, normal, images, cameras, intrinsics, masks, cache):
    center = points.mean(axis=0)
    toward = cameras[:, :3, 3] - center
    alignment = (toward @ normal) / np.maximum(
        np.sqrt(np.sum(toward * toward, axis=1)), 1e-12)
    eligible = np.flatnonzero(alignment > 0.15)
    if len(eligible) == 0:
        return np.full((len(points), 3), np.nan)
    order = eligible[np.argsort(-alignment[eligible], kind='stable')[:8]]
    total = np.zeros((len(points), 3), dtype=np.float64)
    weight = np.zeros(len(points), dtype=np.float64)
    height, width = images.shape[1:3]
    for view in order:
        view = int(view)
        cam = cameras[view]
        k = intrinsics[view]
        pc = (points - cam[:3, 3]) @ cam[:3, :3]
        depth = -pc[:, 2]
        denominator = np.maximum(depth, 1e-8)
        u = k[0, 2] + k[0, 0] * pc[:, 0] / denominator
        v = k[1, 2] - k[1, 1] * pc[:, 1] / denominator
        valid = ((depth > 0) & (u >= 0) & (u < width - 1) &
                 (v >= 0) & (v < height - 1))
        coverage = _bilinear(masks[view].astype(np.float64), u, v)
        valid &= coverage > 0.95
        if view not in cache:
            cache[view] = ndimage.gaussian_filter(
                images[view].astype(np.float64) / 255.0,
                sigma=(0.55, 0.55, 0.0))
        color = _bilinear(cache[view], u, v)
        valid &= np.min(color, axis=1) < 0.97
        toward = cam[:3, 3] - points
        cosine = (toward @ normal) / np.maximum(
            np.sqrt(np.sum(toward * toward, axis=1)), 1e-12)
        w = np.maximum(cosine, 0.0) ** 6
        w *= valid
        total += w[:, None] * color
        weight += w
    answer = np.full_like(total, np.nan)
    valid = weight > 1e-12
    answer[valid] = total[valid] / weight[valid, None]
    return answer


def _fill_missing(a, fallback):
    valid = np.all(np.isfinite(a), axis=-1)
    if np.all(valid):
        return a
    if not np.any(valid):
        return np.broadcast_to(fallback, a.shape).copy()
    indices = ndimage.distance_transform_edt(
        ~valid, return_distances=False, return_indices=True)
    return a[tuple(indices)]


def _logit(a):
    a = np.clip(a, 0.012, 0.988)
    return np.log(a) - np.log1p(-a)


def build(images, cameras, intrinsics):
    images = np.asarray(images, dtype=np.uint8)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    if images.ndim != 4 or images.shape[1:] != (400, 400, 3):
        raise ValueError('Expected images with shape (V,400,400,3).')
    if cameras.shape != (len(images), 4, 4) or intrinsics.shape != (len(images), 3, 3):
        raise ValueError('Camera arrays do not match the images.')
    masks = _masks(images)
    points, step = _visual_hull(masks, cameras, intrinsics)
    axes, lo, hi = _frame_and_bounds(points, step)
    lengths = hi - lo
    del points
    cache = {}
    fallback = np.median(images[0][masks[0]], axis=0).astype(np.float64) / 255.0
    nz = 96
    z_knots = np.linspace(0.0, 1.0, nz)
    sample_z = np.clip(z_knots, 0.004, 0.996)
    row_counts = (20, 10)
    shift = 5.0

    def read_local(local, normal):
        shape = local.shape[:-1]
        world = local.reshape(-1, 3) @ axes.T
        rgb = _project_colors(world, normal, images, cameras, intrinsics, masks, cache)
        rgb = rgb.reshape(shape + (3,))
        return _fill_missing(rgb, fallback)

    face_samples = []
    offsets = np.array([-0.4, -0.2, 0.0, 0.2, 0.4])
    for side, rows in enumerate(row_counts):
        local = np.empty((rows, nz, 5, 3), dtype=np.float64)
        local[..., 0] = lo[0] if side == 0 else hi[0]
        fractions = (np.arange(rows)[:, None] + 0.5 + offsets[None, :]) / rows
        local[..., 1] = lo[1] + lengths[1] * fractions[:, None, :]
        local[..., 2] = lo[2] + lengths[2] * sample_z[None, :, None]
        normal = axes[:, 0] * (-1.0 if side == 0 else 1.0)
        face_samples.append(read_local(local, normal).mean(axis=2))

    spine_local = np.empty((nz, 5, 3), dtype=np.float64)
    spine_local[..., 0] = lo[0] + lengths[0] * np.linspace(0.1, 0.9, 5)[None, :]
    spine_local[..., 1] = hi[1]
    spine_local[..., 2] = lo[2] + lengths[2] * sample_z[:, None]
    spine = read_local(spine_local, axes[:, 1]).mean(axis=1)

    def constant_face(axis, upper):
        other = [a for a in range(3) if a != axis]
        aa, bb = np.meshgrid(np.linspace(0.1, 0.9, 9),
                             np.linspace(0.025, 0.975, 48), indexing='ij')
        local = np.empty(aa.shape + (3,), dtype=np.float64)
        local[..., axis] = hi[axis] if upper else lo[axis]
        local[..., other[0]] = lo[other[0]] + lengths[other[0]] * aa
        local[..., other[1]] = lo[other[1]] + lengths[other[1]] * bb
        normal = axes[:, axis] * (1.0 if upper else -1.0)
        colors = read_local(local, normal)
        return np.median(colors.reshape(-1, 3), axis=0)

    top = constant_face(2, True)
    fore_edge = constant_face(1, False)
    # The lower face is unobserved by the supplied upper-hemisphere cameras.
    bottom = top.copy()
    row_values = np.concatenate(face_samples, axis=0)
    row_values = _logit(row_values) + shift
    spine_values = _logit(spine) + shift

    result = {}
    widths = (63, 128, 128, 128)
    for layer, incoming in enumerate(widths):
        result['pts_linears.%d.weight' % layer] = np.zeros((128, incoming), dtype=np.float32)
        result['pts_linears.%d.bias' % layer] = np.zeros(128, dtype=np.float32)
    for name, shape in (
        ('alpha_linear.weight', (1, 128)), ('alpha_linear.bias', (1,)),
        ('feature_linear.weight', (128, 128)), ('feature_linear.bias', (128,)),
        ('views_linears.0.weight', (64, 155)), ('views_linears.0.bias', (64,)),
        ('rgb_linear.weight', (3, 64)), ('rgb_linear.bias', (3,))):
        result[name] = np.zeros(shape, dtype=np.float32)
    W = [result['pts_linears.%d.weight' % i] for i in range(4)]
    b = [result['pts_linears.%d.bias' % i] for i in range(4)]
    next_unit = 0

    def affine_coordinate(axis, threshold=0.0, offset=0.0):
        nonlocal next_unit
        index = next_unit
        next_unit += 1
        W[0][index, :3] = 10.0 * axes[:, axis] / lengths[axis]
        b[0][index] = -lo[axis] / lengths[axis] - threshold + offset
        return index

    # All position Fourier channels remain zero-weighted. The first three
    # channels are q=XYZ/10, hence the factor ten in every spatial affine.
    z_hinges = [affine_coordinate(2, threshold=t) for t in z_knots[1:-1]]
    y_hinges = [affine_coordinate(1, threshold=i / 20.0) for i in range(21)]
    raw = [affine_coordinate(a, offset=2.0) for a in range(3)]
    geometry = []
    for axis in range(3):
        for side in range(2):
            index = next_unit
            next_unit += 1
            if side == 0:
                W[0][index, :3] = -10.0 * axes[:, axis]
                b[0][index] = lo[axis]
            else:
                W[0][index, :3] = 10.0 * axes[:, axis]
                b[0][index] = -hi[axis]
            geometry.append(index)
    if next_unit > 128:
        raise ValueError('Analytic circuit exceeds the first layer width.')

    def spline(output, values):
        slopes = np.diff(values) * (nz - 1)
        W[1][output, raw[2]] = slopes[0]
        W[1][output, z_hinges] = np.diff(slopes)
        b[1][output] = values[0] - 2.0 * slopes[0]

    # Layer 1: ninety positive color splines, thirty interval distances,
    # three spine splines, density support, and three local coordinates.
    for row in range(30):
        for channel in range(3):
            spline(3 * row + channel, row_values[row, :, channel])
        if row < 20:
            left, right = row, row + 1
        else:
            left, right = 2 * (row - 20), 2 * (row - 20 + 1)
        index = 90 + row
        W[1][index, y_hinges[left]] += 1.0
        W[1][index, y_hinges[right]] += 1.0
        W[1][index, raw[1]] -= 1.0
        b[1][index] = 2.0 + left / 20.0
    for channel in range(3):
        spline(120 + channel, spine_values[:, channel])
    feather = max(1e-6, min(0.002 * lengths.max(), 0.04 * lengths.min()))
    W[1][123, geometry] = -1.0 / feather
    b[1][123] = 1.0
    for axis in range(3):
        W[1][124 + axis, raw[axis]] = 1.0

    # Layer 2: narrow interval gates and all pairwise face-distance comparisons.
    strip_gate = 32768.0
    for row in range(30):
        for channel in range(3):
            index = 3 * row + channel
            W[2][index, index] = 1.0
            W[2][index, 90 + row] = -strip_gate
    for channel in range(3):
        W[2][90 + channel, 120 + channel] = 1.0
    W[2][93, 123] = 1.0
    score_coefficients = np.zeros((6, 3), dtype=np.float64)
    score_biases = np.zeros(6, dtype=np.float64)
    for axis in range(3):
        score_coefficients[2 * axis, axis] = -lengths[axis]
        score_biases[2 * axis] = 2.0 * lengths[axis]
        score_coefficients[2 * axis + 1, axis] = lengths[axis]
        score_biases[2 * axis + 1] = -3.0 * lengths[axis]
    pair_index = 94
    for face in range(6):
        for other in range(6):
            if other == face:
                continue
            W[2][pair_index, 124:127] = score_coefficients[other] - score_coefficients[face]
            b[2][pair_index] = score_biases[other] - score_biases[face]
            W[3][9 + face, pair_index] = 1.0
            pair_index += 1

    # Layer 3: complete face colors and nonnegative nearest-face penalties.
    for row in range(30):
        base = 0 if row < 20 else 3
        for channel in range(3):
            W[3][base + channel, 3 * row + channel] = 1.0
    for channel in range(3):
        W[3][6 + channel, 90 + channel] = 1.0
    W[3][15, 93] = 1.0
    result['alpha_linear.weight'][0, 15] = 1200.0 / float(lengths.max())
    for index in range(16):
        result['feature_linear.weight'][index, index] = 1.0

    view_w = result['views_linears.0.weight']
    view_b = result['views_linears.0.bias']
    rgb_w = result['rgb_linear.weight']
    face_gate = 32768.0 / float(lengths.max())
    constants = {2: _logit(fore_edge) + shift,
                 4: _logit(bottom) + shift,
                 5: _logit(top) + shift}
    varying = {0: 0, 1: 3, 3: 6}
    for face in range(6):
        for channel in range(3):
            index = 3 * face + channel
            if face in varying:
                view_w[index, varying[face] + channel] = 1.0
            else:
                view_b[index] = constants[face][channel]
            view_w[index, 9 + face] = -face_gate
            rgb_w[channel, index] = 1.0
    result['rgb_linear.bias'][:] = -shift
    # The 27 direction inputs are deliberately unused: this is a diffuse field.
    for value in result.values():
        if value.dtype != np.float32 or not np.all(np.isfinite(value)):
            raise ValueError('Non-finite analytic network parameter.')
    return result
