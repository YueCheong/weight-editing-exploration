import numpy as np
import scipy.ndimage as ndi


def _bilinear(a, u, v):
    h, w = a.shape[:2]
    u = np.clip(u, 0.0, w - 1.0)
    v = np.clip(v, 0.0, h - 1.0)
    x0 = np.floor(u).astype(np.int64)
    y0 = np.floor(v).astype(np.int64)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    dx = u - x0
    dy = v - y0
    if a.ndim == 3:
        dx = dx[:, None]
        dy = dy[:, None]
    return ((1.0 - dx) * (1.0 - dy) * a[y0, x0]
            + dx * (1.0 - dy) * a[y0, x1]
            + (1.0 - dx) * dy * a[y1, x0]
            + dx * dy * a[y1, x1])


def _grid(lo, hi, counts):
    axes = [np.linspace(lo[k], hi[k], int(counts[k])) for k in range(3)]
    steps = np.array([a[1] - a[0] for a in axes])
    p = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1, 3)
    return p, steps


def _carve(points, distances, cameras, intrinsics, tolerance):
    p = points
    for i in range(len(cameras)):
        if len(p) == 0:
            break
        pc = (p - cameras[i, :3, 3]) @ cameras[i, :3, :3]
        depth = -pc[:, 2]
        safe = np.maximum(depth, 1.0e-9)
        u = intrinsics[i, 0, 0] * pc[:, 0] / safe + intrinsics[i, 0, 2]
        v = -intrinsics[i, 1, 1] * pc[:, 1] / safe + intrinsics[i, 1, 2]
        h, w = distances[i].shape
        keep = ((depth >= 2.0) & (depth <= 6.0)
                & (u >= 0.0) & (u <= w - 1.0)
                & (v >= 0.0) & (v <= h - 1.0))
        keep &= _bilinear(distances[i], u, v) >= -tolerance
        p = p[keep]
    return p


def _frame(points):
    low, high = np.quantile(points[:, 2], [0.2, 0.8])
    z = (points[points[:, 2] >= high].mean(axis=0)
         - points[points[:, 2] <= low].mean(axis=0))
    length = np.sqrt(np.dot(z, z))
    if length < 1.0e-10:
        z = np.array([0.0, 0.0, 1.0])
    else:
        z /= length
    if z[2] < 0.0:
        z = -z
    seed = np.array([1.0, 0.0, 0.0])
    if abs(np.dot(seed, z)) > 0.95:
        seed = np.array([0.0, 1.0, 0.0])
    x = seed - np.dot(seed, z) * z
    x /= np.sqrt(np.dot(x, x))
    y = np.cross(z, x)
    centered = points - points.mean(axis=0)
    a = centered @ x
    b = centered @ y
    angle = 0.5 * np.arctan2(2.0 * np.mean(a * b), np.mean(a * a - b * b))
    x = np.cos(angle) * x + np.sin(angle) * y
    if x[0] < 0.0:
        x = -x
    y = np.cross(z, x)
    return np.column_stack((x, y, z))


def _spline(knots, values):
    # Exact fixed linear interpolation, constant beyond the endpoint knots.
    values = np.asarray(values, dtype=np.float64)
    slopes = np.diff(values, axis=0) / np.diff(knots)[:, None]
    changes = np.zeros_like(values)
    changes[0] = slopes[0]
    changes[1:-1] = slopes[1:] - slopes[:-1]
    changes[-1] = -slopes[-1]
    return values[0].copy(), changes


def _finish_samples(total, count, fallback):
    good = count > 0.0
    result = np.zeros_like(total)
    np.divide(total, count[..., None], out=result, where=good[..., None])
    if np.any(good):
        if not np.all(good):
            nearest = ndi.distance_transform_edt(
                ~good, return_distances=False, return_indices=True)
            filled = result[tuple(nearest)]
            result[~good] = filled[~good]
    else:
        result[...] = fallback
    return result


def build(images, cameras, intrinsics):
    images = np.asarray(images, dtype=np.uint8)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    if images.ndim != 4 or images.shape[1:] != (400, 400, 3):
        raise ValueError('Expected images with shape (V,400,400,3)')
    V, H, W, _ = images.shape
    if cameras.shape != (V, 4, 4) or intrinsics.shape != (V, 3, 3):
        raise ValueError('Camera arrays do not match the images')

    masks = np.empty((V, H, W), dtype=bool)
    distances = np.empty((V, H, W), dtype=np.float32)
    filtered = np.empty(images.shape, dtype=np.float32)
    lo = np.full(3, -np.inf)
    hi = np.full(3, np.inf)
    for i in range(V):
        raw = np.min(images[i], axis=2) < 250
        labels, number = ndi.label(raw)
        if number == 0:
            raise ValueError('An input image has no detectable foreground')
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        mask = ndi.binary_fill_holes(labels == int(np.argmax(sizes)))
        masks[i] = mask
        distances[i] = (ndi.distance_transform_edt(mask)
                        - ndi.distance_transform_edt(~mask)).astype(np.float32)
        filtered[i] = ndi.gaussian_filter(
            images[i].astype(np.float32) / 255.0,
            sigma=(0.6, 0.6, 0.0), mode='nearest')
        yy, xx = np.nonzero(mask)
        corners = np.array([
            [xx.min() - 0.5, yy.min() - 0.5],
            [xx.min() - 0.5, yy.max() + 0.5],
            [xx.max() + 0.5, yy.min() - 0.5],
            [xx.max() + 0.5, yy.max() + 0.5]], dtype=np.float64)
        rc = np.column_stack((
            (corners[:, 0] - intrinsics[i, 0, 2]) / intrinsics[i, 0, 0],
            -(corners[:, 1] - intrinsics[i, 1, 2]) / intrinsics[i, 1, 1],
            -np.ones(4)))
        rw = rc @ cameras[i, :3, :3].T
        origin = cameras[i, :3, 3]
        endpoints = np.concatenate((origin + 2.0 * rw, origin + 6.0 * rw))
        lo = np.maximum(lo, endpoints.min(axis=0))
        hi = np.minimum(hi, endpoints.max(axis=0))
    if np.any(hi <= lo):
        raise ValueError('Foreground frusta have empty coordinate bounds')

    coarse, coarse_steps = _grid(lo, hi, np.array([72, 72, 72]))
    coarse = _carve(coarse, distances, cameras, intrinsics, 1.0)
    if len(coarse) == 0:
        raise ValueError('The silhouette intersection is empty')
    fine_lo = np.maximum(lo, coarse.min(axis=0) - 2.0 * coarse_steps)
    fine_hi = np.minimum(hi, coarse.max(axis=0) + 2.0 * coarse_steps)
    spacing = np.max(fine_hi - fine_lo) / 224.0
    counts = np.maximum(3, np.ceil((fine_hi - fine_lo) / spacing).astype(int) + 1)
    points, steps = _grid(fine_lo, fine_hi, counts)
    points = _carve(points, distances, cameras, intrinsics, 0.0)
    if len(points) == 0:
        points, steps = coarse, coarse_steps

    E = _frame(points)
    local_points = points @ E
    axis_margin = 0.35 * (np.abs(E).T @ steps)
    lower = local_points.min(axis=0) - axis_margin
    upper = local_points.max(axis=0) + axis_margin
    center = E @ (0.5 * (lower + upper))
    half = np.maximum(0.5 * (upper - lower), 1.0e-5)

    directions = []
    for a in range(-2, 3):
        for b in range(-2, 3):
            for c in range(-2, 3):
                av = sorted([abs(a), abs(b), abs(c)])
                if av[-1] == 0:
                    continue
                use = (av[-1] <= 1 or av == [0, 1, 2]
                       or (av == [1, 1, 2] and abs(a) != 2))
                if use:
                    n = np.array([a, b, c], dtype=np.float64)
                    directions.append(E @ (n / np.sqrt(np.dot(n, n))))
    normals = np.array(directions)
    if len(normals) != 66:
        raise ValueError('Internal support-plane count error')
    bounds = np.array([
        np.max(points @ n) + 0.35 * np.dot(np.abs(n), steps)
        for n in normals])

    sparse = images[:, ::8, ::8, :][masks[:, ::8, ::8]].astype(np.float64) / 255.0
    brightness = sparse.mean(axis=1)
    fallback = np.median(sparse[brightness >= np.quantile(brightness, 0.75)], axis=0)
    inset = np.minimum(0.015 * np.max(half), 0.1 * half)
    limits = half - inset

    def surface(local, axis, sign):
        local = np.asarray(local, dtype=np.float64).copy()
        local[:, axis] = 0.0
        base = center + local @ E.T
        denominator = normals @ E[:, axis]
        rhs = bounds[None, :] - base @ normals.T
        positive = np.flatnonzero(denominator > 1.0e-10)
        negative = np.flatnonzero(denominator < -1.0e-10)
        parallel = np.abs(denominator) <= 1.0e-10
        ups = rhs[:, positive] / denominator[positive][None, :]
        downs = rhs[:, negative] / denominator[negative][None, :]
        iu = np.argmin(ups, axis=1)
        il = np.argmax(downs, axis=1)
        high = ups[np.arange(len(base)), iu]
        low = downs[np.arange(len(base)), il]
        valid = low <= high
        if np.any(parallel):
            valid &= np.all(rhs[:, parallel] >= -1.0e-8, axis=1)
        if sign > 0:
            position = high
            active = positive[iu]
        else:
            position = low
            active = negative[il]
        position = np.where(valid, position, 0.0)
        return base + position[:, None] * E[:, axis], normals[active], valid

    def read_surface(local, axis, sign):
        p, active_normals, valid_surface = surface(local, axis, sign)
        nominal_normal = sign * E[:, axis]
        accum = np.zeros((len(p), 3), dtype=np.float64)
        weights = np.zeros(len(p), dtype=np.float64)
        for i in range(V):
            toward = cameras[i, :3, 3] - p
            length = np.sqrt(np.sum(toward * toward, axis=1))
            unit = toward / np.maximum(length[:, None], 1.0e-12)
            nominal_cos = unit @ nominal_normal
            visible = np.sum(unit * active_normals, axis=1) > 0.015
            pc = (p - cameras[i, :3, 3]) @ cameras[i, :3, :3]
            depth = -pc[:, 2]
            safe = np.maximum(depth, 1.0e-9)
            u = intrinsics[i, 0, 0] * pc[:, 0] / safe + intrinsics[i, 0, 2]
            v = -intrinsics[i, 1, 1] * pc[:, 1] / safe + intrinsics[i, 1, 2]
            inside = ((depth > 0.0) & (u >= 0.0) & (u <= W - 1.0)
                      & (v >= 0.0) & (v <= H - 1.0))
            distance = _bilinear(distances[i], u, v)
            weight = (np.maximum(nominal_cos, 0.0) ** 10
                      * np.clip(distance / 1.5, 0.0, 1.0)
                      * visible * inside * valid_surface)
            accum += weight[:, None] * _bilinear(filtered[i], u, v)
            weights += weight
        color = np.broadcast_to(fallback, accum.shape).copy()
        good = weights > 1.0e-12
        np.divide(accum, weights[:, None], out=color, where=good[:, None])
        return color, good

    NX, NZ, NT = 35, 38, 14
    SEP = 1.25
    G = 30000.0
    BASE = 4.6
    xknots = np.linspace(0.0, 1.0, NX)
    zknots = np.linspace(0.0, 1.0, NZ + 1)
    topknots = np.linspace(0.0, 1.0, NT)

    def main_face(sign):
        tx, tz = np.meshgrid(xknots, (np.arange(NZ) + 0.5) / NZ)
        total = np.zeros((NZ, NX, 3), dtype=np.float64)
        count = np.zeros((NZ, NX), dtype=np.float64)
        for ox in (-0.25, 0.25):
            for oz in (-0.25, 0.25):
                ux = np.clip(tx + ox / (NX - 1), 0.0, 1.0)
                uz = np.clip(tz + oz / NZ, 0.0, 1.0)
                local = np.zeros((NZ * NX, 3), dtype=np.float64)
                local[:, 0] = np.clip((2.0 * ux.ravel() - 1.0) * half[0], -limits[0], limits[0])
                local[:, 2] = np.clip((2.0 * uz.ravel() - 1.0) * half[2], -limits[2], limits[2])
                color, good = read_surface(local, 1, sign)
                color = color.reshape(NZ, NX, 3)
                good = good.reshape(NZ, NX)
                total += color * good[..., None]
                count += good
        return _finish_samples(total, count, fallback)

    def minor_face(axis, sign):
        knots = zknots if axis == 0 else topknots
        tangent = 2 if axis == 0 else 0
        total = np.zeros((len(knots), 3), dtype=np.float64)
        count = np.zeros(len(knots), dtype=np.float64)
        for transverse in (-0.7, -0.35, 0.0, 0.35, 0.7):
            local = np.zeros((len(knots), 3), dtype=np.float64)
            local[:, tangent] = np.clip((2.0 * knots - 1.0) * half[tangent], -limits[tangent], limits[tangent])
            local[:, 1] = transverse * half[1]
            color, good = read_surface(local, axis, sign)
            total += color * good[:, None]
            count += good
        return _finish_samples(total, count, fallback)

    def deficit(color):
        color = np.clip(color, 0.015, 0.985)
        return BASE - np.log(color) + np.log1p(-color)

    negative_face = deficit(main_face(-1))
    positive_face = deficit(main_face(1))
    specs = [(0, -1), (0, 1), (2, -1), (2, 1)]
    minor_colors = [deficit(minor_face(axis, sign)) for axis, sign in specs]

    weights = [np.zeros((128, 63), dtype=np.float64)]
    weights += [np.zeros((128, 128), dtype=np.float64) for _ in range(3)]
    biases = [np.zeros(128, dtype=np.float64) for _ in range(4)]
    next_row = 0

    def put_first(vector, offset):
        nonlocal next_row
        index = next_row
        next_row += 1
        weights[0][index, :3] = 10.0 * vector
        biases[0][index] = offset
        return index

    geom = [put_first(n, -b) for n, b in zip(normals, bounds)]
    signed = np.empty((3, 2), dtype=int)
    for axis in range(3):
        vector = E[:, axis] / half[axis]
        offset = -np.dot(center, vector)
        signed[axis, 0] = put_first(vector, offset)
        signed[axis, 1] = put_first(-vector, -offset)
    vector = E[:, 1] / (0.4 * half[1])
    offset = -np.dot(center, vector)
    flag_a = put_first(vector, offset + 0.5)
    flag_b = put_first(vector, offset - 0.5)
    vz = 0.5 * E[:, 2] / half[2]
    bz = 0.5 - np.dot(center, vz)
    zhinges = np.array([put_first(vz, bz - k) for k in zknots])
    vx = 0.5 * E[:, 0] / half[0]
    bx = 0.5 - np.dot(center, vx)
    thinges = np.array([put_first(vx, bx - k) for k in topknots])
    if next_row > 128:
        raise ValueError('Internal first-layer capacity error')

    # Layer two: shared texture abscissa, strip distances, face comparisons,
    # small-face profiles, and the convex density.
    uk = np.concatenate((xknots, SEP + xknots))
    uidx = np.arange(2 * NX)
    w2, b2 = weights[1], biases[1]
    for j, knot in enumerate(uk):
        w2[j, signed[0, 0]] = 0.5
        w2[j, signed[0, 1]] = -0.5
        w2[j, flag_a] = SEP
        w2[j, flag_b] = -SEP
        b2[j] = 0.5 - knot
    stripidx = np.arange(2 * NX, 2 * NX + NZ)
    for j, row in enumerate(stripidx):
        w2[row, zhinges[j]] += 1.0
        w2[row, zhinges[j + 1]] += 1.0
        w2[row, signed[2, 0]] -= 0.5
        w2[row, signed[2, 1]] += 0.5
        b2[row] = j / NZ - 0.5
    cursor = 2 * NX + NZ
    pair = {}
    for a in range(3):
        for b in range(3):
            if a == b:
                continue
            pair[(a, b)] = cursor
            # Compare physical distances to the respective box faces.
            w2[cursor, signed[a]] = half[a]
            w2[cursor, signed[b]] = -half[b]
            b2[cursor] = half[b] - half[a]
            cursor += 1
    minoridx = []
    for fi, (axis, sign) in enumerate(specs):
        knots = zknots if axis == 0 else topknots
        hinges = zhinges if axis == 0 else thinges
        constant, changes = _spline(knots, minor_colors[fi])
        rows = []
        for channel in range(3):
            row = cursor
            cursor += 1
            rows.append(row)
            w2[row, hinges] = changes[:, channel]
            b2[row] = constant[channel]
            wrong_sign = signed[axis, 1 if sign > 0 else 0]
            w2[row, wrong_sign] -= G
        minoridx.append(rows)
    rho2 = cursor
    cursor += 1
    w2[rho2, geom] = -400000.0
    b2[rho2] = 800.0
    if cursor > 128:
        raise ValueError('Internal second-layer capacity error')

    # Layer three evaluates the explicitly sampled strip interpolants.
    w3, b3 = weights[2], biases[2]
    for j in range(NZ):
        values = np.concatenate((negative_face[j], positive_face[j]), axis=0)
        constant, changes = _spline(uk, values)
        for channel in range(3):
            row = 3 * j + channel
            w3[row, uidx] = changes[:, channel]
            w3[row, stripidx[j]] = -G
            b3[row] = constant[channel]
    primary_count = 3 * NZ
    for fi, (axis, sign) in enumerate(specs):
        for channel in range(3):
            row = primary_count + 3 * fi + channel
            w3[row, minoridx[fi][channel]] = 1.0
            for other in range(3):
                if other != axis:
                    w3[row, pair[(other, axis)]] -= G
    main_penalty = primary_count + 12
    rho3 = main_penalty + 1
    w3[main_penalty, pair[(0, 1)]] = 1.0
    w3[main_penalty, pair[(2, 1)]] = 1.0
    w3[rho3, rho2] = 1.0

    # Layer four restricts the main texture to the two broad surface regions.
    w4 = weights[3]
    for row in range(primary_count):
        w4[row, row] = 1.0
        w4[row, main_penalty] = -G
    for row in range(primary_count, primary_count + 12):
        w4[row, row] = 1.0
    rho4 = primary_count + 12
    w4[rho4, rho3] = 1.0

    state = {}
    for i in range(4):
        state['pts_linears.' + str(i) + '.weight'] = weights[i]
        state['pts_linears.' + str(i) + '.bias'] = biases[i]
    alpha_w = np.zeros((1, 128), dtype=np.float64)
    alpha_w[0, rho4] = 1.0
    state['alpha_linear.weight'] = alpha_w
    state['alpha_linear.bias'] = np.zeros(1, dtype=np.float64)
    feature_w = np.zeros((128, 128), dtype=np.float64)
    for channel in range(3):
        feature_w[channel, np.arange(channel, primary_count + 12, 3)] = 1.0
    state['feature_linear.weight'] = feature_w
    state['feature_linear.bias'] = np.zeros(128, dtype=np.float64)
    view_w = np.zeros((64, 155), dtype=np.float64)
    for channel in range(3):
        view_w[channel, channel] = 1.0
    state['views_linears.0.weight'] = view_w
    state['views_linears.0.bias'] = np.zeros(64, dtype=np.float64)
    rgb_w = np.zeros((3, 64), dtype=np.float64)
    for channel in range(3):
        rgb_w[channel, channel] = -1.0
    state['rgb_linear.weight'] = rgb_w
    state['rgb_linear.bias'] = np.full(3, BASE, dtype=np.float64)
    return {name: value.astype(np.float32) for name, value in state.items()}
