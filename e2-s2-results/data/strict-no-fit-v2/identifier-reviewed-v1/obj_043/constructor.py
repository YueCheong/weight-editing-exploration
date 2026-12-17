import numpy as np
from scipy import ndimage as ndi


def _unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / max(float(np.sqrt(np.sum(v * v))), 1e-12)


def _logit(c):
    c = np.clip(np.asarray(c, dtype=np.float64), 0.018, 0.982)
    return np.log(c / (1.0 - c))


def _state():
    w = {}
    for i, ni in enumerate((63, 128, 128, 128)):
        w['pts_linears.%d.weight' % i] = np.zeros((128, ni), np.float32)
        w['pts_linears.%d.bias' % i] = np.zeros(128, np.float32)
    for name, no, ni in (('alpha_linear', 1, 128),
                         ('feature_linear', 128, 128),
                         ('views_linears.0', 64, 155),
                         ('rgb_linear', 3, 64)):
        w[name + '.weight'] = np.zeros((no, ni), np.float32)
        w[name + '.bias'] = np.zeros(no, np.float32)
    return w


def _masks(images):
    masks, distances, medians = [], [], []
    for im in images:
        a = im.astype(np.float32)
        border = np.concatenate((a[0], a[-1], a[:, 0], a[:, -1]), axis=0)
        bg = np.median(border, axis=0)
        m = np.max(np.abs(a - bg), axis=2) > 8.0
        lab, count = ndi.label(m)
        if count:
            sizes = np.bincount(lab.ravel())
            sizes[0] = 0
            m = lab == int(np.argmax(sizes))
        m = ndi.binary_fill_holes(m)
        masks.append(m)
        distances.append((ndi.distance_transform_edt(m) -
                          ndi.distance_transform_edt(~m)).astype(np.float32))
        if np.any(m):
            medians.append(np.median(a[m], axis=0) / 255.0)
    fallback = np.median(np.asarray(medians), axis=0) if medians else np.full(3, 0.65)
    return np.asarray(masks), np.asarray(distances), fallback


def _bounds(masks, cameras, intrinsics):
    lower = np.full(3, -np.inf)
    upper = np.full(3, np.inf)
    for m, cam, k in zip(masks, cameras, intrinsics):
        yy, xx = np.nonzero(m)
        if len(xx) == 0:
            continue
        u0, u1 = float(xx.min()) - 2.0, float(xx.max()) + 2.0
        v0, v1 = float(yy.min()) - 2.0, float(yy.max()) + 2.0
        uv = np.array(((u0, v0), (u0, v1), (u1, v0), (u1, v1)))
        ray = np.column_stack(((uv[:, 0] - k[0, 2]) / k[0, 0],
                               -(uv[:, 1] - k[1, 2]) / k[1, 1],
                               -np.ones(4)))
        ray = ray @ cam[:3, :3].T
        corners = np.concatenate((cam[:3, 3] + 2.0 * ray,
                                  cam[:3, 3] + 6.0 * ray), axis=0)
        lower = np.maximum(lower, corners.min(axis=0))
        upper = np.minimum(upper, corners.max(axis=0))
    return lower, upper


def _grid(lower, upper, resolution):
    pitch = float(np.max(upper - lower)) / float(resolution)
    shape = np.maximum(3, np.ceil((upper - lower) / pitch).astype(int) + 1)
    axes = [np.linspace(lower[j], upper[j], int(shape[j])) for j in range(3)]
    step = np.array([a[1] - a[0] for a in axes])
    points = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1, 3)
    return points, tuple(int(n) for n in shape), step


def _project(points, camera, k):
    p = (points - camera[:3, 3]) @ camera[:3, :3]
    depth = -p[:, 2]
    den = np.maximum(depth, 1e-12)
    u = k[0, 0] * p[:, 0] / den + k[0, 2]
    v = -k[1, 1] * p[:, 1] / den + k[1, 2]
    return u, v, depth


def _carve(points, distances, masks, cameras, intrinsics, tolerance):
    alive = np.arange(len(points))
    order = np.argsort(masks.reshape(len(masks), -1).sum(axis=1), kind='stable')
    height, width = masks.shape[1:]
    for i in order:
        if len(alive) == 0:
            break
        u, v, depth = _project(points[alive], cameras[i], intrinsics[i])
        good = ((depth >= 2.0) & (depth <= 6.0) &
                (u >= 0.0) & (u <= width - 1.0) &
                (v >= 0.0) & (v <= height - 1.0))
        jj = np.flatnonzero(good)
        if len(jj):
            sd = ndi.map_coordinates(distances[i], np.vstack((v[jj], u[jj])),
                                     order=1, mode='constant', cval=-1000.0,
                                     prefilter=False)
            alive = alive[jj[sd >= -tolerance]]
        else:
            alive = alive[:0]
    return alive


def _bilinear(im, u, v):
    h, w = im.shape[:2]
    x = np.clip(np.floor(u).astype(int), 0, w - 2)
    y = np.clip(np.floor(v).astype(int), 0, h - 2)
    a = np.clip(u - x, 0.0, 1.0)[:, None]
    b = np.clip(v - y, 0.0, 1.0)[:, None]
    return ((1.0 - a) * (1.0 - b) * im[y, x].astype(np.float64) +
            a * (1.0 - b) * im[y, x + 1].astype(np.float64) +
            (1.0 - a) * b * im[y + 1, x].astype(np.float64) +
            a * b * im[y + 1, x + 1].astype(np.float64)) / 255.0


def _surface_colors(occupancy, lower, step, images, distances, cameras, intrinsics):
    surface = occupancy & ~ndi.binary_erosion(occupancy, structure=np.ones((3, 3, 3)))
    index = np.column_stack(np.nonzero(surface))
    points = lower + index * step
    smoothed = ndi.gaussian_filter(occupancy.astype(np.float32), 1.0, mode='constant')
    gradients = np.gradient(smoothed, *step)
    ix = tuple(index.T)
    normals = -np.column_stack([g[ix] for g in gradients]).astype(np.float64)
    normals /= np.maximum(np.sqrt(np.sum(normals * normals, axis=1))[:, None], 1e-12)
    total = np.zeros((len(points), 3), np.float64)
    weights = np.zeros(len(points), np.float64)
    height, width = images.shape[1:3]
    tolerance = 2.5 * float(np.max(step))
    for im, sd, cam, k in zip(images, distances, cameras, intrinsics):
        u, v, depth = _project(points, cam, k)
        valid = ((depth > 0.0) & (u >= 0.0) & (u < width - 1.0) &
                 (v >= 0.0) & (v < height - 1.0))
        ids = np.flatnonzero(valid)
        if not len(ids):
            continue
        ui = np.clip(np.rint(u[ids]).astype(int), 0, width - 1)
        vi = np.clip(np.rint(v[ids]).astype(int), 0, height - 1)
        zbuffer = np.full((height, width), np.inf, np.float64)
        np.minimum.at(zbuffer, (vi, ui), depth[ids])
        zbuffer = ndi.minimum_filter(zbuffer, size=3, mode='constant', cval=np.inf)
        to_camera = cam[:3, 3] - points[ids]
        to_camera /= np.maximum(np.sqrt(np.sum(to_camera * to_camera, axis=1))[:, None], 1e-12)
        facing = np.sum(normals[ids] * to_camera, axis=1)
        margin = ndi.map_coordinates(sd, np.vstack((v[ids], u[ids])), order=1,
                                     mode='constant', cval=-1000.0, prefilter=False)
        visible = ((depth[ids] <= zbuffer[vi, ui] + tolerance) &
                   (facing > 0.12) & (margin > 0.35))
        ids2 = ids[visible]
        if not len(ids2):
            continue
        weight = facing[visible] ** 3 * np.clip(margin[visible] / 2.0, 0.0, 1.0)
        color = _bilinear(im, u[ids2], v[ids2])
        total[ids2] += weight[:, None] * color
        weights[ids2] += weight
    good = weights > 1e-8
    return points[good], normals[good], total[good] / weights[good, None], index[good]


def _support(points, normals, padding):
    result = []
    for n in normals:
        n = _unit(n)
        result.append((n, float(np.max(points @ n)) + padding))
    return result


def _shader(points, axes, surface, normals, colors, selection, fallback):
    axes = np.asarray(axes, dtype=np.float64)
    projected = points @ axes.T
    lo, hi = projected.min(axis=0), projected.max(axis=0)
    middle = (lo + hi) * 0.5
    radius = np.maximum((hi - lo) * 0.5, 1e-4)
    base = np.median(colors[selection], axis=0) if np.any(selection) else fallback
    corner = []
    for a, b in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
        direction = _unit(a * axes[0] + b * axes[1])
        choose = selection & ((normals @ direction) > 0.65)
        value = np.median(colors[choose], axis=0) if np.count_nonzero(choose) >= 5 else base
        corner.append(_logit(value))
    return dict(axes=axes, middle=middle, radius=radius, corner=np.asarray(corner))


def _colored_patch(selection, surface, normals, colors, index, shape, center, h):
    ids = np.flatnonzero(selection)
    if len(ids) < 5:
        return None
    marked = np.zeros(shape, bool)
    marked[tuple(index[ids].T)] = True
    labels, number = ndi.label(ndi.binary_dilation(marked, iterations=1))
    lab = labels[tuple(index[ids].T)]
    counts = np.bincount(lab, minlength=number + 1)
    counts[0] = 0
    ids = ids[lab == int(np.argmax(counts))]
    if len(ids) < 5:
        return None
    q = surface[ids]
    lo = np.quantile(q, 0.03, axis=0) - h
    hi = np.quantile(q, 0.97, axis=0) + h
    normal = np.mean(normals[ids], axis=0)
    j = int(np.argmax(np.abs(normal[:2])))
    if normal[j] >= 0.0:
        lo[j] = min(lo[j], center[j] - h)
        hi[j] += 3.0 * h
    else:
        hi[j] = max(hi[j], center[j] + h)
        lo[j] -= 3.0 * h
    planes = []
    for j in range(3):
        n = np.eye(3)[j]
        planes.extend(((n, float(hi[j])), (-n, float(-lo[j]))))
    return dict(owner=1, planes=planes, color=np.median(colors[ids], axis=0), additive=False)


def _compile(parts, patches, h):
    w = _state()
    a0, b0 = w['pts_linears.0.weight'], w['pts_linears.0.bias']
    a1, b1 = w['pts_linears.1.weight'], w['pts_linears.1.bias']
    a2, b2 = w['pts_linears.2.weight'], w['pts_linears.2.bias']
    counters = [0, 0, 0]

    def first(n, bias):
        j = counters[0]
        counters[0] += 1
        if j >= 128:
            raise ValueError('Analytic circuit exceeds first-layer width')
        a0[j, :3] = 10.0 * np.asarray(n)
        b0[j] = bias
        return j

    def second(terms, bias=0.0):
        j = counters[1]
        counters[1] += 1
        for k, value in terms:
            a1[j, k] += value
        b1[j] = bias
        return j

    def third(terms, bias=0.0):
        j = counters[2]
        counters[2] += 1
        for k, value in terms:
            a2[j, k] += value
        b2[j] = bias
        return j

    def polyhedron(planes, softness):
        ids = []
        for n, bound in planes:
            length = max(float(np.sqrt(np.sum(np.asarray(n) ** 2))), 1e-12)
            ids.append(first(np.asarray(n) / (length * softness),
                             -bound / (length * softness)))
        return second([(j, -1.0) for j in ids], 1.0)

    geometry = [polyhedron(p['planes'], max(0.60 * h, 0.002)) for p in parts]
    interpolation = []
    for p in parts:
        sh = p['shader']
        hinges = []
        for j in range(2):
            scale = np.sqrt(2.0) * sh['radius'][j]
            n = sh['axes'][j] / scale
            bias = 0.5 - sh['middle'][j] / scale
            hinges.append((first(n, bias), first(n, bias - 1.0)))
        t0, t1 = hinges[0]
        s0, s1 = hinges[1]
        t = second(((t0, 1.0), (t1, -1.0)))
        s = second(((s0, 1.0), (s1, -1.0)))
        diagonal = second(((t0, 1.0), (t1, -1.0), (s0, 1.0), (s1, -1.0)), -1.0)
        interpolation.append((t, s, diagonal))
    patch_nodes = [polyhedron(p['planes'], max(h, 0.003)) for p in patches]
    density_nodes = [third(((g, 1.0),)) for g in geometry]
    clipped_patch = [third(((g, 1.0), (geometry[p['owner']], 1.0)), -1.0)
                     for g, p in zip(patch_nodes, patches)]
    base = np.mean(parts[0]['shader']['corner'], axis=0)
    limit = 8.0 + max(float(np.max(np.abs(p['shader']['corner'] - base))) for p in parts)
    shader_nodes = []
    for i, p in enumerate(parts):
        c00, c10, c01, c11 = p['shader']['corner']
        t, s, diagonal = interpolation[i]
        suppress = [(g, -limit) for g, patch in zip(patch_nodes, patches)
                    if patch['owner'] == i and not patch['additive']]
        channels = []
        for c in range(3):
            constant = c00[c] - base[c]
            linear = [(t, c10[c] - c00[c]), (s, c01[c] - c00[c]),
                      (diagonal, c11[c] - c10[c] - c01[c] + c00[c])]
            gate = [(geometry[i], limit)] + suppress
            positive = third(linear + gate, constant - limit)
            negative = third([(j, -v) for j, v in linear] + gate, -constant - limit)
            channels.append((positive, negative))
        shader_nodes.append(channels)
    n3 = counters[2]
    w['pts_linears.3.weight'][:n3, :n3] = np.eye(n3, dtype=np.float32)
    for j in density_nodes:
        w['alpha_linear.weight'][0, j] = 160.0
    feature = w['feature_linear.weight']
    w['feature_linear.bias'][:3] = base
    for channels in shader_nodes:
        for c, (positive, negative) in enumerate(channels):
            feature[c, positive] += 1.0
            feature[c, negative] -= 1.0
    for j, patch in zip(clipped_patch, patches):
        delta = patch['delta'] if patch['additive'] else _logit(patch['color']) - base
        feature[:3, j] += delta.astype(np.float32)
    for c in range(3):
        w['views_linears.0.weight'][2 * c, c] = 1.0
        w['views_linears.0.weight'][2 * c + 1, c] = -1.0
        w['rgb_linear.weight'][c, 2 * c] = 1.0
        w['rgb_linear.weight'][c, 2 * c + 1] = -1.0
    return w


def build(images, cameras, intrinsics):
    images = np.asarray(images, dtype=np.uint8)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    masks, distances, fallback = _masks(images)
    lower, upper = _bounds(masks, cameras, intrinsics)
    if not np.all(np.isfinite(lower + upper)) or np.any(upper <= lower):
        return _state()
    coarse, _, coarse_step = _grid(lower, upper, 88)
    keep = _carve(coarse, distances, masks, cameras, intrinsics, 0.85)
    if not len(keep):
        return _state()
    lower = np.maximum(lower, coarse[keep].min(axis=0) - 2.0 * coarse_step)
    upper = np.minimum(upper, coarse[keep].max(axis=0) + 2.0 * coarse_step)
    grid, shape, step = _grid(lower, upper, 190)
    keep = _carve(grid, distances, masks, cameras, intrinsics, 0.65)
    if not len(keep):
        return _state()
    occupancy = np.zeros(len(grid), bool)
    occupancy[keep] = True
    occupancy = occupancy.reshape(shape)
    points = grid[keep]
    h = float(np.max(step))
    surface, normals, colors, surface_index = _surface_colors(
        occupancy, lower, step, images, distances, cameras, intrinsics)
    if not len(surface):
        return _state()

    # The long horizontal member is identified from carved geometric extents.
    extent = np.ptp(points, axis=0)
    long_axis = int(np.argmax(extent[:2]))
    along = points[:, long_axis]
    amin, amax = float(along.min()), float(along.max())
    length = amax - amin
    end0 = points[along <= amin + 0.22 * length]
    end1 = points[along >= amax - 0.22 * length]
    axis = _unit(np.mean(end1, axis=0) - np.mean(end0, axis=0))
    if axis[long_axis] < 0.0:
        axis = -axis
    ez = np.array((0.0, 0.0, 1.0))
    cross0 = _unit(np.cross(axis, ez))
    cross1 = _unit(np.cross(cross0, axis))
    outer = np.concatenate((end0, end1), axis=0)
    head_low = float(np.min(outer[:, 2]))
    head = points[points[:, 2] >= head_low - 0.4 * h]
    body_normals = [np.cos(t) * cross0 + np.sin(t) * cross1
                    for t in np.arange(16) * (2.0 * np.pi / 16.0)]
    body_planes = _support(outer, body_normals, 0.10 * h)
    bevel_normals = [axis, -axis]
    for sign in (-1.0, 1.0):
        for t in np.arange(8) * (2.0 * np.pi / 8.0):
            bevel_normals.append(np.cos(t) * cross0 + np.sin(t) * cross1 + sign * 2.0 * axis)
    body_planes += _support(head, bevel_normals, 0.10 * h)

    # Separate the narrow descending member using the crossbar's lower bound.
    narrow = points[points[:, 2] < head_low - 0.7 * h]
    if len(narrow) < 16:
        narrow = points[points[:, 2] < np.quantile(points[:, 2], 0.35)]
    lower_narrow = narrow[narrow[:, 2] <= np.quantile(narrow[:, 2], 0.60)]
    xylo = lower_narrow[:, :2].min(axis=0) - 2.0 * h
    xyhi = lower_narrow[:, :2].max(axis=0) + 2.0 * h
    narrow = narrow[np.all((narrow[:, :2] >= xylo) & (narrow[:, :2] <= xyhi), axis=1)]
    iz = np.clip(np.rint((narrow[:, 2] - lower[2]) / step[2]).astype(int), 0, shape[2] - 1)
    area = np.bincount(iz, minlength=shape[2]).astype(np.float64)
    area = ndi.median_filter(area, size=3, mode='nearest')
    nonzero = area[area > 0.0]
    reference = float(np.quantile(nonzero, 0.75)) if len(nonzero) else 1.0
    broad = np.flatnonzero(area >= 0.58 * reference)
    zmin = float(narrow[:, 2].min())
    tip_cut = lower[2] + float(broad[0]) * step[2] if len(broad) else zmin + 0.15 * (head_low - zmin)
    tip_cut = float(np.clip(tip_cut, zmin + 2.0 * h, head_low - 0.20 * (head_low - zmin)))
    handle = narrow[narrow[:, 2] >= tip_cut - h]
    tip = narrow[narrow[:, 2] <= tip_cut + h]
    top = handle[handle[:, 2] >= handle[:, 2].max() - 2.0 * h].copy()
    top[:, 2] = head_low + 2.0 * h
    handle = np.concatenate((handle, top), axis=0)
    hz0, hz1 = float(handle[:, 2].min()), float(handle[:, 2].max())
    bottom_section = handle[handle[:, 2] <= hz0 + 0.22 * (hz1 - hz0)]
    top_section = handle[handle[:, 2] >= hz1 - 0.22 * (hz1 - hz0)]
    cb, ct = bottom_section.mean(axis=0), top_section.mean(axis=0)
    tilt = (ct[:2] - cb[:2]) / max(ct[2] - cb[2], h)
    handle_normals = []
    for t in np.arange(12) * (2.0 * np.pi / 12.0):
        xy = np.array((np.cos(t), np.sin(t)))
        handle_normals.append(np.array((xy[0], xy[1], -float(xy @ tilt))))
    handle_normals.extend((ez, -ez))
    for sign in (-1.0, 1.0):
        for t in np.arange(8) * (2.0 * np.pi / 8.0):
            xy = np.array((np.cos(t), np.sin(t)))
            handle_normals.append(np.array((xy[0], xy[1], -float(xy @ tilt) + sign * 0.65)))
    handle_planes = _support(handle, handle_normals, 0.10 * h)
    tz0, tz1 = float(tip[:, 2].min()), float(tip[:, 2].max())
    bottom_section = tip[tip[:, 2] <= tz0 + 0.25 * (tz1 - tz0)]
    top_section = tip[tip[:, 2] >= tz1 - 0.25 * (tz1 - tz0)]
    dz = max(float(top_section[:, 2].mean() - bottom_section[:, 2].mean()), h)
    tip_normals = []
    for t in np.arange(8) * (2.0 * np.pi / 8.0):
        xy = np.array((np.cos(t), np.sin(t)))
        slope = (float(np.max(top_section[:, :2] @ xy)) -
                 float(np.max(bottom_section[:, :2] @ xy))) / dz
        tip_normals.append(np.array((xy[0], xy[1], -slope)))
    tip_normals.extend((ez, -ez))
    tip_planes = _support(tip, tip_normals, 0.10 * h)

    projected_head = head @ axis
    smin, smax = float(projected_head.min()), float(projected_head.max())
    axial_length = smax - smin
    ss = surface @ axis
    body_selection = ((surface[:, 2] >= head_low - h) &
                      (ss >= smin + 0.10 * axial_length) &
                      (ss <= smax - 0.10 * axial_length))
    handle_selection = ((surface[:, 2] > tip_cut + 2.0 * h) &
                        (surface[:, 2] < head_low - h))
    tip_selection = surface[:, 2] < tip_cut - 0.5 * h
    horizontal_axes = np.eye(3)[:2]
    parts = [dict(planes=body_planes,
                  shader=_shader(head, (cross0, cross1), surface, normals, colors, body_selection, fallback)),
             dict(planes=handle_planes,
                  shader=_shader(handle, horizontal_axes, surface, normals, colors, handle_selection, fallback)),
             dict(planes=tip_planes,
                  shader=_shader(tip, horizontal_axes, surface, normals, colors, tip_selection, fallback))]
    patches = []

    # End-face colors are direct interior-cap observations; the rim stays unpainted.
    for sign in (-1.0, 1.0):
        endpoint = smin if sign < 0.0 else smax
        if sign < 0.0:
            end_points = head[projected_head <= smin + 0.055 * axial_length]
            near_end = ss <= smin + 0.075 * axial_length
        else:
            end_points = head[projected_head >= smax - 0.055 * axial_length]
            near_end = ss >= smax - 0.075 * axial_length
        end_uv = np.column_stack((end_points @ cross0, end_points @ cross1))
        uvlo, uvhi = end_uv.min(axis=0), end_uv.max(axis=0)
        middle = (uvlo + uvhi) * 0.5
        radius = np.maximum((uvhi - uvlo) * 0.5, 2.0 * h)
        center = axis * endpoint + cross0 * middle[0] + cross1 * middle[1]
        uv = np.column_stack((surface @ cross0, surface @ cross1))
        radial = np.sum(((uv - middle) / radius) ** 2, axis=1)
        selection = near_end & (radial < 0.72 ** 2) & ((normals @ (sign * axis)) > 0.35)
        if np.count_nonzero(selection) < 5:
            selection = near_end & (radial < 0.72 ** 2)
        color = np.median(colors[selection], axis=0) if np.any(selection) else fallback
        planes = []
        for t in np.arange(12) * (2.0 * np.pi / 12.0):
            n = (np.cos(t) * cross0 / (0.84 * radius[0]) +
                 np.sin(t) * cross1 / (0.84 * radius[1]))
            planes.append((n, 1.0 + float(n @ center)))
        depth = max(5.0 * h, 0.36 * float(np.min(radius)))
        n = -sign * axis
        planes.append((n, float(n @ center) + depth))
        patches.append(dict(owner=0, planes=planes, color=color, additive=False))

    # Chromatic connected regions identify the small colored handle controls.
    handle_center = (handle.min(axis=0) + handle.max(axis=0)) * 0.5
    red, green, blue = colors.T
    cyan = handle_selection & (green - red > 0.018) & (blue - red > 0.012)
    bronze = (handle_selection & (red - blue > 0.09) & (red - green > 0.035) &
              (np.mean(colors, axis=1) < 0.60))
    for selection in (cyan, bronze):
        patch = _colored_patch(selection, surface, normals, colors, surface_index,
                               shape, handle_center, h)
        if patch is not None:
            patches.append(patch)

    # A single dark axial-profile feature supplies the circumferential seam.
    bins = 96
    bin_id = np.clip(((ss - smin) / max(axial_length, h) * bins).astype(int), 0, bins - 1)
    profile = np.tile(fallback, (bins, 1))
    present = np.zeros(bins, bool)
    for j in range(bins):
        selection = body_selection & (bin_id == j)
        if np.count_nonzero(selection) >= 4:
            profile[j] = np.median(colors[selection], axis=0)
            present[j] = True
    luminance = np.mean(profile, axis=1)
    local_median = ndi.median_filter(luminance, size=9, mode='nearest')
    darkness = local_median - luminance
    eligible = present & (np.arange(bins) >= int(0.22 * bins)) & (np.arange(bins) <= int(0.78 * bins))
    darkness[~eligible] = -np.inf
    j = int(np.argmax(darkness))
    if darkness[j] > 0.020:
        left = smin + j * axial_length / bins
        right = smin + (j + 1) * axial_length / bins
        delta = _logit(profile[j]) - np.mean(parts[0]['shader']['corner'], axis=0)
        patches.append(dict(owner=0, planes=[(axis, right), (-axis, -left)],
                            delta=delta, additive=True))
    return _compile(parts, patches, h)
