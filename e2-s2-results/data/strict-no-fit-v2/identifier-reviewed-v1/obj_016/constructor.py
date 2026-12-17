import numpy as np
import scipy.ndimage as ndi


def _foreground(im):
    m = np.min(im, axis=2) < 248
    m = ndi.binary_fill_holes(m)
    labels, count = ndi.label(m)
    if count == 0:
        raise ValueError('An input image has no detectable foreground')
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    m = labels == int(np.argmax(sizes))
    return ndi.binary_fill_holes(m)


def _grid(lo, hi, n):
    step = (hi - lo) / float(n)
    axes = [lo[a] + (np.arange(n, dtype=np.float64) + 0.5) * step[a]
            for a in range(3)]
    grids = np.meshgrid(*axes, indexing='ij')
    return np.stack(grids, axis=-1).reshape(-1, 3), step


def _carve(points, masks, cameras, intrinsics):
    for v in range(len(cameras)):
        rotation = cameras[v, :3, :3]
        origin = cameras[v, :3, 3]
        k = intrinsics[v]
        height, width = masks[v].shape
        keep = np.zeros(len(points), dtype=bool)
        for start in range(0, len(points), 100000):
            stop = min(start + 100000, len(points))
            pc = (points[start:stop] - origin) @ rotation
            depth = -pc[:, 2]
            ids = np.flatnonzero((depth >= 2.0) & (depth <= 6.0))
            if len(ids) == 0:
                continue
            u = np.rint(k[0, 0] * pc[ids, 0] / depth[ids] + k[0, 2]).astype(np.int64)
            w = np.rint(-k[1, 1] * pc[ids, 1] / depth[ids] + k[1, 2]).astype(np.int64)
            valid = (u >= 0) & (u < width) & (w >= 0) & (w < height)
            ids, u, w = ids[valid], u[valid], w[valid]
            keep[start + ids] = masks[v][w, u]
        points = points[keep]
        if len(points) == 0:
            raise ValueError('The supplied silhouettes have an empty sampled intersection')
    return points


def _directions():
    rows = []
    for x in (-1.0, 0.0, 1.0):
        for y in (-1.0, 0.0, 1.0):
            for z in (-1.0, 0.0, 1.0):
                a = np.array([x, y, z], dtype=np.float64)
                length = np.sqrt(np.sum(a * a))
                if length > 0.0:
                    rows.append(a / length)
    golden_angle = np.pi * (3.0 - np.sqrt(5.0))
    for j in range(24):
        z = 1.0 - 2.0 * (j + 0.5) / 24.0
        radius = np.sqrt(max(0.0, 1.0 - z * z))
        angle = j * golden_angle
        rows.append(np.array([radius * np.cos(angle), radius * np.sin(angle), z]))
    return np.asarray(rows, dtype=np.float64)


def _profile(sums, counts, fallback):
    result = np.empty_like(sums, dtype=np.float64)
    valid = counts > 1.0e-10
    if not np.any(valid):
        result[:] = fallback
        return result
    values = sums[valid] / counts[valid, None]
    locations = np.flatnonzero(valid)
    for channel in range(3):
        result[:, channel] = np.interp(np.arange(len(counts)), locations, values[:, channel])
    return result


def _logit(rgb):
    rgb = np.clip(rgb, 0.007, 0.993)
    return np.log(rgb) - np.log1p(-rgb)


def _spline(knots, values):
    slopes = np.diff(values) / np.diff(knots)
    coefficients = np.empty_like(values, dtype=np.float64)
    coefficients[0] = slopes[0]
    coefficients[1:-1] = np.diff(slopes)
    coefficients[-1] = -slopes[-1]
    return float(values[0]), coefficients


def build(images, cameras, intrinsics):
    images = np.asarray(images)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    views, height, width, channels = images.shape
    if channels != 3 or cameras.shape != (views, 4, 4) or intrinsics.shape != (views, 3, 3):
        raise ValueError('Unexpected input shapes')

    masks = []
    carve_masks = []
    lo = np.full(3, -np.inf, dtype=np.float64)
    hi = np.full(3, np.inf, dtype=np.float64)
    for v in range(views):
        m = _foreground(images[v])
        masks.append(m)
        carve_masks.append(ndi.binary_dilation(m, iterations=1))
        yy, xx = np.nonzero(m)
        u0, u1 = float(xx.min()) - 1.0, float(xx.max()) + 1.0
        v0, v1 = float(yy.min()) - 1.0, float(yy.max()) + 1.0
        pixels = np.array([[u0, v0], [u0, v1], [u1, v0], [u1, v1]])
        k = intrinsics[v]
        rays = np.stack(((pixels[:, 0] - k[0, 2]) / k[0, 0],
                         -(pixels[:, 1] - k[1, 2]) / k[1, 1],
                         -np.ones(4)), axis=1)
        rays = rays @ cameras[v, :3, :3].T
        origin = cameras[v, :3, 3]
        corners = np.concatenate((origin + 2.0 * rays, origin + 6.0 * rays), axis=0)
        lo = np.maximum(lo, corners.min(axis=0))
        hi = np.minimum(hi, corners.max(axis=0))
    if np.any(hi <= lo):
        raise ValueError('The camera frusta do not share a bounding volume')

    # Two predetermined spatial discretizations, with silhouette membership only.
    points, coarse_step = _grid(lo, hi, 80)
    points = _carve(points, carve_masks, cameras, intrinsics)
    refined_lo = np.maximum(lo, points.min(axis=0) - 2.0 * coarse_step)
    refined_hi = np.minimum(hi, points.max(axis=0) + 2.0 * coarse_step)
    points, fine_step = _grid(refined_lo, refined_hi, 104)
    points = _carve(points, carve_masks, cameras, intrinsics)

    normals = _directions()
    support = np.array([np.max(points @ normal) for normal in normals])
    box_lo = points.min(axis=0)
    box_hi = points.max(axis=0)
    span = np.maximum(box_hi - box_lo, 1.0e-5)
    center = 0.5 * (box_lo + box_hi)
    half = 0.5 * span
    scale = float(np.median(span))
    del points

    # These local scores are affine functions of original world coordinates.
    face_normals = np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0],
                             [0.0, 1.0, 0.0], [0.0, -1.0, 0.0],
                             [0.0, 0.0, 1.0]])
    score_a = face_normals / half[None, :]
    score_b = -(score_a @ center)
    nz, nh = 40, 8
    z_knots = np.linspace(box_lo[2], box_hi[2], nz)
    x_knots = np.linspace(box_lo[0], box_hi[0], nh)
    y_knots = np.linspace(box_lo[1], box_hi[1], nh)
    face_sum = np.zeros((5, 3), dtype=np.float64)
    face_count = np.zeros(5, dtype=np.float64)
    z_sum = np.zeros((5, nz, 3), dtype=np.float64)
    z_count = np.zeros((5, nz), dtype=np.float64)
    x_sum = np.zeros((5, nh, 3), dtype=np.float64)
    x_count = np.zeros((5, nh), dtype=np.float64)
    y_sum = np.zeros((5, nh, 3), dtype=np.float64)
    y_count = np.zeros((5, nh), dtype=np.float64)

    # Source-pixel backprojection onto the geometric envelope; no rendered comparison.
    grid_v, grid_u = np.meshgrid(np.arange(1, height, 3), np.arange(1, width, 3), indexing='ij')
    grid_v, grid_u = grid_v.ravel(), grid_u.ravel()
    for v in range(views):
        safe = ndi.binary_erosion(masks[v], iterations=2)
        take = safe[grid_v, grid_u]
        vv, uu = grid_v[take], grid_u[take]
        if len(uu) == 0:
            continue
        k = intrinsics[v]
        ray = np.stack(((uu - k[0, 2]) / k[0, 0],
                        -(vv - k[1, 2]) / k[1, 1],
                        -np.ones(len(uu))), axis=1)
        ray = ray @ cameras[v, :3, :3].T
        origin = cameras[v, :3, 3]
        denominator = ray @ normals.T
        numerator = support - normals @ origin
        ratio = np.zeros_like(denominator)
        np.divide(numerator[None, :], denominator, out=ratio,
                  where=np.abs(denominator) > 1.0e-12)
        enter = np.maximum(2.0, np.max(np.where(denominator < -1.0e-12, ratio, -np.inf), axis=1))
        leave = np.minimum(6.0, np.min(np.where(denominator > 1.0e-12, ratio, np.inf), axis=1))
        parallel_outside = np.any((np.abs(denominator) <= 1.0e-12) & (numerator[None, :] < 0.0), axis=1)
        valid = (enter <= leave) & ~parallel_outside & np.isfinite(enter)
        if not np.any(valid):
            continue
        ray = ray[valid]
        pos = origin + enter[valid, None] * ray
        colors = images[v, vv[valid], uu[valid]].astype(np.float64) / 255.0
        face = np.argmax(pos @ score_a.T + score_b[None, :], axis=1)
        towards_camera = -ray / np.sqrt(np.sum(ray * ray, axis=1))[:, None]
        frontal = np.maximum(0.0, np.sum(towards_camera * face_normals[face], axis=1))
        weights = frontal ** 4
        iz = np.clip(np.rint((pos[:, 2] - box_lo[2]) * (nz - 1) / span[2]), 0, nz - 1).astype(np.int64)
        ix = np.clip(np.rint((pos[:, 0] - box_lo[0]) * (nh - 1) / span[0]), 0, nh - 1).astype(np.int64)
        iy = np.clip(np.rint((pos[:, 1] - box_lo[1]) * (nh - 1) / span[1]), 0, nh - 1).astype(np.int64)
        for f in range(5):
            select = face == f
            if not np.any(select):
                continue
            wf = weights[select]
            cf = colors[select]
            face_count[f] += np.sum(wf)
            face_sum[f] += np.sum(wf[:, None] * cf, axis=0)
            for ids, counts, sums, bins in ((iz, z_count, z_sum, nz),
                                            (ix, x_count, x_sum, nh),
                                            (iy, y_count, y_sum, nh)):
                selected_ids = ids[select]
                counts[f] += np.bincount(selected_ids, weights=wf, minlength=bins)
                for channel in range(3):
                    sums[f, :, channel] += np.bincount(selected_ids,
                        weights=wf * cf[:, channel], minlength=bins)

    total_count = float(np.sum(face_count))
    if total_count <= 1.0e-10:
        raise ValueError('No source pixels could be backprojected')
    overall = np.sum(face_sum, axis=0) / total_count
    face_mean = np.tile(overall[None, :], (5, 1))
    present = face_count > 1.0e-10
    face_mean[present] = face_sum[present] / face_count[present, None]
    zp, xp, yp = [], [], []
    for f in range(5):
        zp.append(_logit(_profile(z_sum[f], z_count[f], face_mean[f])))
        xp.append(_logit(_profile(x_sum[f], x_count[f], face_mean[f])))
        yp.append(_logit(_profile(y_sum[f], y_count[f], face_mean[f])))
    face_logit = _logit(face_mean)

    result = {}
    def affine(name, out_features, in_features):
        result[name + '.weight'] = np.zeros((out_features, in_features), dtype=np.float32)
        result[name + '.bias'] = np.zeros(out_features, dtype=np.float32)
        return result[name + '.weight'], result[name + '.bias']

    w0, b0 = affine('pts_linears.0', 128, 63)
    w1, b1 = affine('pts_linears.1', 128, 128)
    w2, b2 = affine('pts_linears.2', 128, 128)
    w3, b3 = affine('pts_linears.3', 128, 128)
    wa, ba = affine('alpha_linear', 1, 128)
    wf, bf = affine('feature_linear', 128, 128)
    wv, bv = affine('views_linears.0', 64, 155)
    wr, br = affine('rgb_linear', 3, 64)

    # Only the raw XYZ/10 encoding channels are needed by this construction.
    plane_count = len(normals)
    band = 0.012 * scale
    w0[:plane_count, :3] = 10.0 * normals / band
    b0[:plane_count] = -(support - 0.6 * band) / band
    w1[0, :plane_count] = -1.0
    b1[0] = 1.0
    w2[0, 0] = 1.0
    w3[0, 0] = 1.0
    wa[0, 0] = 160.0 / scale

    cursor = plane_count
    z_ids = np.arange(cursor, cursor + nz)
    cursor += nz
    x_ids = np.arange(cursor, cursor + nh)
    cursor += nh
    y_ids = np.arange(cursor, cursor + nh)
    cursor += nh
    for ids, knots, axis in ((z_ids, z_knots, 2), (x_ids, x_knots, 0), (y_ids, y_knots, 1)):
        w0[ids, axis] = 10.0
        b0[ids] = -knots

    # A unique dominant face has gate one. Two-way transitions sum to one.
    epsilon = 0.025
    for f in range(5):
        compare_ids = []
        for other in range(5):
            if other == f:
                continue
            index = cursor
            cursor += 1
            w0[index, :3] = 10.0 * (score_a[other] - score_a[f]) / epsilon
            b0[index] = (score_b[other] - score_b[f]) / epsilon + 1.0
            compare_ids.append(index)
        w1[1 + f, compare_ids] = -0.5
        b1[1 + f] = 1.0
        w2[1 + f, 1 + f] = 1.0
    if cursor > 128:
        raise ValueError('Construction exceeds the fixed width')

    # Constant-extrapolating spline coefficients are explicit adjacent differences.
    logit_bound = 8.0
    for f in range(5):
        for channel in range(3):
            out = 6 + 3 * f + channel
            b1[out] = 0.5
            if f < 4:
                if f < 2:
                    horizontal, horizontal_ids, horizontal_knots = yp[f], y_ids, y_knots
                else:
                    horizontal, horizontal_ids, horizontal_knots = xp[f], x_ids, x_knots
                offset = np.clip(0.35 * (horizontal[:, channel] - face_logit[f, channel]), -0.65, 0.65)
                components = [(z_ids, z_knots, zp[f][:, channel]),
                              (horizontal_ids, horizontal_knots, offset)]
            else:
                components = [(x_ids, x_knots, 0.5 * xp[f][:, channel]),
                              (y_ids, y_knots, 0.5 * yp[f][:, channel])]
            for ids, knots, values in components:
                constant, coefficients = _spline(knots, values)
                w1[out, ids] += coefficients / (2.0 * logit_bound)
                b1[out] += constant / (2.0 * logit_bound)

    # Fixed piecewise-quadratic multiplication identity:
    # g*u = ((g+u)^2 - (g-u)^2)/4, using a fixed linear square interpolant.
    # The compiled identity is exact at g=0 and g=1 for every u in [0,1].
    multiplier = 0.5 * logit_bound
    square_coefficients = np.array([0.5, 1.0, 1.0, 1.0, 1.5, -1.0, -1.0, -1.0])
    positive_shift = 20.0
    for channel in range(3):
        out = 1 + channel
        b3[out] = positive_shift - 5.0 * multiplier
        for f in range(5):
            gate_index = 1 + f
            value_index = 6 + 3 * f + channel
            first = 6 + 8 * (3 * f + channel)
            for j, threshold in enumerate((0.0, 0.5, 1.0, 1.5)):
                w2[first + j, gate_index] = 1.0
                w2[first + j, value_index] = 1.0
                b2[first + j] = -threshold
            for j, offset in enumerate((1.0, 0.5, 0.0, -0.5)):
                w2[first + 4 + j, gate_index] = 1.0
                w2[first + 4 + j, value_index] = -1.0
                b2[first + 4 + j] = offset
            w3[out, first:first + 8] = multiplier * square_coefficients
            w3[out, gate_index] = -logit_bound
        wf[channel, out] = 1.0
        wv[channel, channel] = 1.0
        wr[channel, channel] = 1.0
        br[channel] = -positive_shift

    if sum(array.size for array in result.values()) != 84548:
        raise ValueError('Incorrect parameter count')
    for array in result.values():
        if not np.all(np.isfinite(array)):
            raise ValueError('Nonfinite constructed weights')
    return result
