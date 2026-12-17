import numpy as np
import scipy.ndimage as ndi


def _empty_network():
    out = {}
    for k in range(4):
        out['pts_linears.%d.weight' % k] = np.zeros((128, 63 if k == 0 else 128), np.float32)
        out['pts_linears.%d.bias' % k] = np.zeros(128, np.float32)
    out['alpha_linear.weight'] = np.zeros((1, 128), np.float32)
    out['alpha_linear.bias'] = np.zeros(1, np.float32)
    out['feature_linear.weight'] = np.zeros((128, 128), np.float32)
    out['feature_linear.bias'] = np.zeros(128, np.float32)
    out['views_linears.0.weight'] = np.zeros((64, 155), np.float32)
    out['views_linears.0.bias'] = np.zeros(64, np.float32)
    out['rgb_linear.weight'] = np.zeros((3, 64), np.float32)
    out['rgb_linear.bias'] = np.zeros(3, np.float32)
    return out


def _foreground(images):
    masks = []
    for im in images:
        border = np.concatenate((im[:10, :10].reshape(-1, 3),
                                 im[:10, -10:].reshape(-1, 3),
                                 im[-10:, :10].reshape(-1, 3),
                                 im[-10:, -10:].reshape(-1, 3)), axis=0)
        background = np.median(border, axis=0)
        mask = np.max(np.abs(im.astype(np.float32) - background), axis=2) > 12.0
        masks.append(ndi.binary_fill_holes(mask))
    return masks


def _world_bounds(masks, cameras, intrinsics):
    low = np.full(3, -np.inf)
    high = np.full(3, np.inf)
    for mask, camera, K in zip(masks, cameras, intrinsics):
        yy, xx = np.nonzero(mask)
        if len(xx) == 0:
            continue
        corners = np.array([[xx.min() - 2, yy.min() - 2],
                            [xx.min() - 2, yy.max() + 2],
                            [xx.max() + 2, yy.min() - 2],
                            [xx.max() + 2, yy.max() + 2]], dtype=np.float64)
        directions = np.column_stack(((corners[:, 0] - K[0, 2]) / K[0, 0],
                                      -(corners[:, 1] - K[1, 2]) / K[1, 1],
                                      -np.ones(4)))
        rays = directions @ camera[:3, :3].T
        endpoints = np.concatenate((camera[:3, 3] + 2.0 * rays,
                                    camera[:3, 3] + 6.0 * rays), axis=0)
        low = np.maximum(low, endpoints.min(axis=0))
        high = np.minimum(high, endpoints.max(axis=0))
    return low - 0.002, high + 0.002


def _points(flat, shape, low, step):
    indices = np.column_stack(np.unravel_index(flat, tuple(shape)))
    return low + step * indices, indices


def _carve(low, high, masks, cameras, intrinsics):
    step = float(np.max(high - low) / 223.0)
    shape = np.maximum(2, np.ceil((high - low) / step).astype(np.int64) + 1)
    active = np.arange(int(np.prod(shape)), dtype=np.int64)
    for mask, camera, K in zip(masks, cameras, intrinsics):
        silhouette = ndi.binary_dilation(mask, structure=np.ones((3, 3), bool))
        height, width = mask.shape
        kept = []
        for start in range(0, len(active), 196608):
            ids = active[start:start + 196608]
            points, unused = _points(ids, shape, low, step)
            # Row-vector equivalent of R-transpose times (point - translation).
            pc = (points - camera[:3, 3]) @ camera[:3, :3]
            depth = -pc[:, 2]
            denominator = np.maximum(depth, 1.0e-12)
            px = np.floor(K[0, 0] * pc[:, 0] / denominator + K[0, 2] + 0.5).astype(np.int64)
            py = np.floor(K[1, 2] - K[1, 1] * pc[:, 1] / denominator + 0.5).astype(np.int64)
            valid = ((depth >= 2.0) & (depth <= 6.0) &
                     (px >= 0) & (px < width) & (py >= 0) & (py < height))
            valid &= silhouette[np.clip(py, 0, height - 1), np.clip(px, 0, width - 1)]
            if np.any(valid):
                kept.append(ids[valid])
        active = np.concatenate(kept) if kept else np.empty(0, np.int64)
        if len(active) == 0:
            break
    return step, shape, active


def _normals(depth_axis, u_axis, v_axis, detailed):
    vectors = []
    for sign in (-1.0, 1.0):
        n = np.zeros(3)
        n[depth_axis] = sign
        vectors.append(n)
    count = 16 if detailed else 8
    for k in range(count):
        angle = 2.0 * np.pi * k / count
        n = np.zeros(3)
        n[u_axis] = np.cos(angle)
        n[v_axis] = np.sin(angle)
        vectors.append(n)
    if detailed:
        for axis in (u_axis, v_axis):
            for a in (-1.0, 1.0):
                for b in (-1.0, 1.0):
                    n = np.zeros(3)
                    n[depth_axis] = a / np.sqrt(2.0)
                    n[axis] = b / np.sqrt(2.0)
                    vectors.append(n)
    return np.asarray(vectors)


def _parts(points, indices, shape, low, step, depth_axis, u_axis, v_axis):
    projected = np.zeros((int(shape[u_axis]), int(shape[v_axis])), bool)
    projected[indices[:, u_axis], indices[:, v_axis]] = True
    row_count = projected.sum(axis=0)
    broad_rows = np.flatnonzero(row_count > 0.30 * row_count.max())
    cut = low[v_axis] + (float(broad_rows[-1]) + 0.5) * step
    minimum = points.min(axis=0)
    maximum = points.max(axis=0)
    main = points[:, v_axis] <= cut + 0.51 * step
    body_points = points[main]
    cuts = np.linspace(body_points[:, depth_axis].min(), body_points[:, depth_axis].max(), 4)
    parts = []

    def add(selected, detailed):
        p = points[selected]
        if len(p) == 0:
            return
        normals = _normals(depth_axis, u_axis, v_axis, detailed)
        support = np.max(p @ normals.T, axis=0)
        support += 0.35 * step * np.sum(np.abs(normals), axis=1)
        parts.append((normals, support))

    for k in range(3):
        selected = (main & (points[:, depth_axis] >= cuts[k] - 0.51 * step) &
                    (points[:, depth_axis] <= cuts[k + 1] + 0.51 * step))
        add(selected, True)
    middle_u = 0.5 * (minimum[u_axis] + maximum[u_axis])
    upper_cuts = np.linspace(cut, max(cut, maximum[v_axis]), 3)
    for side in range(2):
        if side == 0:
            lateral = points[:, u_axis] <= middle_u + 0.51 * step
        else:
            lateral = points[:, u_axis] >= middle_u - 0.51 * step
        for k in range(2):
            selected = (lateral & (points[:, v_axis] >= upper_cuts[k] - 0.51 * step) &
                        (points[:, v_axis] <= upper_cuts[k + 1] + 0.51 * step))
            if maximum[v_axis] > cut + step:
                add(selected, False)
    return parts


def _column_bounds(nodes, parts, depth_axis, u_axis, v_axis, softness, grid_shape, fallback):
    # Scalar ray/plane intersections, not a linear-system solve.
    front = np.full(len(nodes), -np.inf)
    back = np.full(len(nodes), np.inf)
    for normals, support in parts:
        lower = np.full(len(nodes), -np.inf)
        upper = np.full(len(nodes), np.inf)
        valid = np.ones(len(nodes), bool)
        for n, b in zip(normals, support):
            rest = nodes[:, 0] * n[u_axis] + nodes[:, 1] * n[v_axis]
            nd = n[depth_axis]
            if abs(nd) < 1.0e-10:
                valid &= rest <= b + softness
            else:
                hit = (b + softness - rest) / nd
                if nd > 0:
                    upper = np.minimum(upper, hit)
                else:
                    lower = np.maximum(lower, hit)
        valid &= lower <= upper
        front[valid] = np.maximum(front[valid], upper[valid])
        back[valid] = np.minimum(back[valid], lower[valid])
    valid = np.isfinite(front) & np.isfinite(back)
    if np.any(valid):
        nearest = ndi.distance_transform_edt(~valid.reshape(grid_shape), return_distances=False, return_indices=True)
        front = front.reshape(grid_shape)[nearest[0], nearest[1]].ravel()
        back = back.reshape(grid_shape)[nearest[0], nearest[1]].ravel()
    else:
        front[:] = fallback[1]
        back[:] = fallback[0]
    return front, back


def _surface_colors(images, cameras, intrinsics, masks, volume, points, indices,
                    low, step, shape, nodes, du, dv, depth_axis, u_axis, v_axis):
    uv_shape = (int(shape[u_axis]), int(shape[v_axis]))
    upper = np.full(uv_shape, -np.inf)
    lower = np.full(uv_shape, np.inf)
    where = (indices[:, u_axis], indices[:, v_axis])
    np.maximum.at(upper, where, points[:, depth_axis])
    np.minimum.at(lower, where, points[:, depth_axis])
    occupied = np.isfinite(upper)
    nearest = ndi.distance_transform_edt(~occupied, return_distances=False, return_indices=True)
    iu = np.clip(np.rint((nodes[:, 0] - low[u_axis]) / step).astype(np.int64), 0, uv_shape[0] - 1)
    iv = np.clip(np.rint((nodes[:, 1] - low[v_axis]) / step).astype(np.int64), 0, uv_shape[1] - 1)
    ni = nearest[0, iu, iv]
    nj = nearest[1, iu, iv]
    front_points = np.zeros((len(nodes), 3))
    front_points[:, u_axis] = low[u_axis] + step * ni
    front_points[:, v_axis] = low[v_axis] + step * nj
    back_points = front_points.copy()
    front_points[:, depth_axis] = upper[ni, nj] + 0.5 * step
    back_points[:, depth_axis] = lower[ni, nj] - 0.5 * step
    queries = np.concatenate((front_points, back_points), axis=0)
    signs = np.concatenate((np.ones(len(nodes)), -np.ones(len(nodes))))
    boundary = volume & ~ndi.binary_erosion(volume, structure=np.ones((3, 3, 3), bool), border_value=0)
    surface, unused = _points(np.flatnonzero(boundary.ravel()), shape, low, step)
    sums = np.zeros((len(queries), 3))
    weights = np.zeros(len(queries))
    fallback_sums = np.zeros_like(sums)
    fallback_weights = np.zeros_like(weights)
    side_sum = np.zeros(3)
    side_weight = 0.0
    center = 0.5 * (points.min(axis=0) + points.max(axis=0))
    for im, camera, K, mask in zip(images, cameras, intrinsics, masks):
        R = camera[:3, :3]
        t = camera[:3, 3]
        height, width = mask.shape
        offset = t - center
        distance = float(np.sqrt(np.sum(offset * offset)))
        side_w = (0.15 + np.sqrt(max(0.0, 1.0 - (offset[depth_axis] / max(distance, 1.0e-12)) ** 2))) ** 4
        pixels = im[mask]
        if len(pixels):
            sample = pixels[::max(1, len(pixels) // 4096)]
            side_sum += side_w * np.median(sample, axis=0) / 255.0
            side_weight += side_w
        sigma = float(np.clip(0.22 * min(du, dv) * K[0, 0] / max(distance, 1.0e-6), 0.7, 3.0))
        mask_float = mask.astype(np.float64)
        denominator = ndi.gaussian_filter(mask_float, sigma, mode='nearest')
        numerator = ndi.gaussian_filter((im.astype(np.float64) / 255.0) * mask_float[:, :, None],
                                        (sigma, sigma, 0.0), mode='nearest')
        filtered = numerator / np.maximum(denominator[:, :, None], 1.0e-8)
        sp = (surface - t) @ R
        sz = -sp[:, 2]
        sx = np.floor(K[0, 0] * sp[:, 0] / np.maximum(sz, 1.0e-12) + K[0, 2] + 0.5).astype(np.int64)
        sy = np.floor(K[1, 2] - K[1, 1] * sp[:, 1] / np.maximum(sz, 1.0e-12) + 0.5).astype(np.int64)
        valid_surface = (sz > 0) & (sx >= 0) & (sx < width) & (sy >= 0) & (sy < height)
        zbuffer = np.full(height * width, np.inf)
        np.minimum.at(zbuffer, sy[valid_surface] * width + sx[valid_surface], sz[valid_surface])
        zbuffer = ndi.minimum_filter(zbuffer.reshape(height, width), size=5, mode='constant', cval=np.inf)
        qp = (queries - t) @ R
        qz = -qp[:, 2]
        qx = K[0, 0] * qp[:, 0] / np.maximum(qz, 1.0e-12) + K[0, 2]
        qy = K[1, 2] - K[1, 1] * qp[:, 1] / np.maximum(qz, 1.0e-12)
        xi = np.clip(np.floor(qx + 0.5).astype(np.int64), 0, width - 1)
        yi = np.clip(np.floor(qy + 0.5).astype(np.int64), 0, height - 1)
        valid = ((qz > 0) & (qx >= 0) & (qx <= width - 1) &
                 (qy >= 0) & (qy <= height - 1) & mask[yi, xi])
        toward_camera = t - queries
        lengths = np.sqrt(np.sum(toward_camera * toward_camera, axis=1))
        angular = np.maximum(signs * toward_camera[:, depth_axis] / np.maximum(lengths, 1.0e-12), 0.0) ** 8
        angular *= valid
        colors = np.column_stack([ndi.map_coordinates(filtered[:, :, c], [qy, qx], order=1,
                                                       mode='nearest', prefilter=False) for c in range(3)])
        visible = qz <= zbuffer[yi, xi] + 3.0 * step
        w = angular * visible
        sums += colors * w[:, None]
        weights += w
        fallback_sums += colors * angular[:, None]
        fallback_weights += angular
    base = side_sum / max(side_weight, 1.0e-12)
    result = np.tile(base, (len(queries), 1))
    available = fallback_weights > 1.0e-12
    result[available] = fallback_sums[available] / fallback_weights[available, None]
    visible = weights > 1.0e-12
    result[visible] = sums[visible] / weights[visible, None]
    return result[:len(nodes)], result[len(nodes):], base


def _logit(color):
    color = np.clip(color, 0.02, 0.98)
    return np.log(color / (1.0 - color))


def _hat(W, b, row, i, j, slots, uslot, vslot, nu, nv, coordinate_offset):
    # Courant hat: relu(1 - (abs(a)+abs(b)+abs(a-b))/2).
    # Boundary hinges are replaced by their exact affine expressions on the grid domain.
    W[row, uslot] += 1.0
    b[row] += 1.0 - i - coordinate_offset
    if i == 0:
        W[row, uslot] -= 1.0
        b[row] += coordinate_offset
    elif i != nu - 1:
        W[row, slots[('u', i)]] -= 1.0
    if j == 0:
        W[row, vslot] -= 1.0
        b[row] += coordinate_offset
    elif j != nv - 1:
        W[row, slots[('v', j)]] -= 1.0
    k = i - j
    if k == -(nv - 1):
        W[row, uslot] -= 1.0
        W[row, vslot] += 1.0
        b[row] += k
    elif k != nu - 1:
        W[row, slots[('d', k)]] -= 1.0


def build(images, cameras, intrinsics):
    images = np.asarray(images, dtype=np.uint8)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    out = _empty_network()
    masks = _foreground(images)
    if not any(np.any(m) for m in masks):
        return out
    low, high = _world_bounds(masks, cameras, intrinsics)
    if not np.all(np.isfinite(low)) or not np.all(np.isfinite(high)) or np.any(high <= low):
        return out
    step, shape, active = _carve(low, high, masks, cameras, intrinsics)
    if len(active) == 0:
        return out
    points, indices = _points(active, shape, low, step)
    minimum = points.min(axis=0)
    maximum = points.max(axis=0)
    depth_axis = int(np.argmin(maximum - minimum))
    remaining = [a for a in range(3) if a != depth_axis]
    average_up = np.mean(cameras[:, :3, 1], axis=0)
    v_axis = remaining[int(np.argmax(np.abs(average_up[remaining])))]
    u_axis = next(a for a in remaining if a != v_axis)
    parts = _parts(points, indices, shape, low, step, depth_axis, u_axis, v_axis)
    softness = max(0.005, 0.75 * step)
    nu, nv = 12, 16
    umin, umax = minimum[u_axis] - 4.0 * step, maximum[u_axis] + 4.0 * step
    vmin, vmax = minimum[v_axis] - 4.0 * step, maximum[v_axis] + 4.0 * step
    du, dv = (umax - umin) / (nu - 1), (vmax - vmin) / (nv - 1)
    uu, vv = np.meshgrid(np.linspace(umin, umax, nu), np.linspace(vmin, vmax, nv), indexing='ij')
    nodes = np.column_stack((uu.ravel(), vv.ravel()))
    node_indices = [(i, j) for i in range(nu) for j in range(nv)]
    volume = np.zeros(tuple(shape), bool)
    volume.ravel()[active] = True
    front_color, back_color, side_color = _surface_colors(
        images, cameras, intrinsics, masks, volume, points, indices,
        low, step, shape, nodes, du, dv, depth_axis, u_axis, v_axis)
    front_depth, back_depth = _column_bounds(
        nodes, parts, depth_axis, u_axis, v_axis, softness, (nu, nv),
        (minimum[depth_axis], maximum[depth_axis]))
    values = np.column_stack((_logit(front_color), _logit(back_color), front_depth, back_depth))
    W0, b0 = out['pts_linears.0.weight'], out['pts_linears.0.bias']
    W1, b1 = out['pts_linears.1.weight'], out['pts_linears.1.bias']
    W2, b2 = out['pts_linears.2.weight'], out['pts_linears.2.bias']
    W3, b3 = out['pts_linears.3.weight'], out['pts_linears.3.bias']
    plane_groups = []
    cursor = 0
    for normals, support in parts:
        count = len(normals)
        W0[cursor:cursor + count, :3] = 10.0 * normals
        b0[cursor:cursor + count] = -support
        plane_groups.append(np.arange(cursor, cursor + count))
        cursor += count
    raw_slots = [cursor + a for a in range(3)]
    assert cursor + 3 <= 128
    world_offset = 16.0 + float(np.max(np.abs(np.concatenate((minimum, maximum)))))
    for axis, slot in enumerate(raw_slots):
        W0[slot, axis] = 10.0
        b0[slot] = world_offset
    slots = {}
    h = 0
    for i in range(1, nu - 1):
        slots[('u', i)] = h
        W1[h, raw_slots[u_axis]] = 1.0 / du
        b1[h] = (-world_offset - umin) / du - i
        h += 1
    for j in range(1, nv - 1):
        slots[('v', j)] = h
        W1[h, raw_slots[v_axis]] = 1.0 / dv
        b1[h] = (-world_offset - vmin) / dv - j
        h += 1
    for k in range(-(nv - 2), nu - 1):
        slots[('d', k)] = h
        W1[h, raw_slots[u_axis]] = 1.0 / du
        W1[h, raw_slots[v_axis]] = -1.0 / dv
        b1[h] = (-world_offset - umin) / du + (world_offset + vmin) / dv - k
        h += 1
    part_slots = []
    for k, group in enumerate(plane_groups):
        slot = h + k
        W1[slot, group] = -1.0 / softness
        b1[slot] = 1.0
        part_slots.append(slot)
    u1 = h + len(parts)
    v1 = u1 + 1
    x1 = u1 + 2
    coordinate_offset = 4.0
    W1[u1, raw_slots[u_axis]] = 1.0 / du
    b1[u1] = coordinate_offset + (-world_offset - umin) / du
    W1[v1, raw_slots[v_axis]] = 1.0 / dv
    b1[v1] = coordinate_offset + (-world_offset - vmin) / dv
    W1[x1, raw_slots[depth_axis]] = 1.0
    W2[np.arange(h), np.arange(h)] = 1.0
    first_count = 124 - h
    for k in range(first_count):
        i, j = node_indices[k]
        _hat(W2, b2, h + k, i, j, slots, u1, v1, nu, nv, coordinate_offset)
    W2[124, u1] = 1.0
    W2[125, v1] = 1.0
    W2[126, x1] = 1.0
    W2[127, part_slots] = 1.0
    statistic_offset = 16.0 + float(np.max(np.abs(values)))
    for c in range(8):
        W3[c, h:h + first_count] = values[:first_count, c]
        b3[c] = statistic_offset
    for k in range(first_count, len(nodes)):
        i, j = node_indices[k]
        _hat(W3, b3, 8 + k - first_count, i, j, slots, 124, 125, nu, nv, coordinate_offset)
    x4 = 8 + len(nodes) - first_count
    density4 = x4 + 1
    assert density4 < 128
    W3[x4, 126] = 1.0
    W3[density4, 127] = 1.0
    out['alpha_linear.weight'][0, density4] = 180.0
    F, fb = out['feature_linear.weight'], out['feature_linear.bias']
    for c in range(8):
        F[c, c] = 1.0
        F[c, 8:x4] = values[first_count:, c]
        fb[c] = -statistic_offset
    F[8, x4] = 1.0
    fb[8] = -world_offset
    view_W = out['views_linears.0.weight']
    view_b = out['views_linears.0.bias']
    rgb_W = out['rgb_linear.weight']
    base = _logit(side_color)
    gain = 80.0 / max(float(maximum[depth_axis] - minimum[depth_axis]), 8.0 * step)
    for c in range(3):
        r = 4 * c
        for row in (r, r + 1):
            view_W[row, 8] = gain
            view_W[row, 6] = -0.75 * gain
            view_W[row, 7] = -0.25 * gain
        view_W[r, c] = 1.0
        view_b[r] = -base[c]
        for row in (r + 2, r + 3):
            view_W[row, 8] = -gain
            view_W[row, 6] = 0.25 * gain
            view_W[row, 7] = 0.75 * gain
        view_W[r + 2, 3 + c] = 1.0
        view_b[r + 2] = -base[c]
        rgb_W[c, r:r + 4] = [1.0, -1.0, 1.0, -1.0]
    out['rgb_linear.bias'][:] = base
    # Unused positional-frequency and direction weights remain zero.
    # All geometry and appearance information is contained in the returned arrays.
    assert sum(a.size for a in out.values()) == 84548
    assert all(a.dtype == np.float32 and np.all(np.isfinite(a)) for a in out.values())
    return out
