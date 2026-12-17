import numpy as np
import scipy.ndimage as ndi


def _empty_state():
    state = {}
    for i, nin in enumerate((63, 128, 128, 128)):
        state['pts_linears.%d.weight' % i] = np.zeros((128, nin), dtype=np.float32)
        state['pts_linears.%d.bias' % i] = np.zeros(128, dtype=np.float32)
    state['alpha_linear.weight'] = np.zeros((1, 128), dtype=np.float32)
    state['alpha_linear.bias'] = np.zeros(1, dtype=np.float32)
    state['feature_linear.weight'] = np.zeros((128, 128), dtype=np.float32)
    state['feature_linear.bias'] = np.zeros(128, dtype=np.float32)
    state['views_linears.0.weight'] = np.zeros((64, 155), dtype=np.float32)
    state['views_linears.0.bias'] = np.zeros(64, dtype=np.float32)
    state['rgb_linear.weight'] = np.zeros((3, 64), dtype=np.float32)
    state['rgb_linear.bias'] = np.zeros(3, dtype=np.float32)
    return state


def _largest_component(mask):
    lab, n = ndi.label(mask)
    if n == 0:
        return np.zeros_like(mask, dtype=bool)
    counts = np.bincount(lab.ravel())
    counts[0] = 0
    return lab == int(np.argmax(counts))


def _sample(a, u, v):
    return ndi.map_coordinates(a, np.asarray([v, u]), order=1,
                               mode='constant', cval=-10000.0,
                               prefilter=False)


def _carve(lo, hi, resolution, cameras, intrinsics, distances):
    # A finite intersection of silhouette cones, not an objective evaluation.
    extent = hi - lo
    nominal_step = float(np.max(extent)) / float(resolution - 1)
    sizes = np.maximum(3, np.ceil(extent / nominal_step).astype(np.int64) + 1)
    axes = [np.linspace(lo[j], hi[j], int(sizes[j])) for j in range(3)]
    gx, gy, gz = np.meshgrid(*axes, indexing='ij')
    points = np.column_stack((gx.ravel(), gy.ravel(), gz.ravel()))
    del gx, gy, gz
    live = np.arange(len(points), dtype=np.int64)
    height, width = distances.shape[1:]
    for k in range(len(cameras)):
        kept = []
        rotation = cameras[k, :3, :3]
        translation = cameras[k, :3, 3]
        K = intrinsics[k]
        for start in range(0, len(live), 196608):
            ids = live[start:start + 196608]
            # Row-vector form of R transpose times (p - t).
            pc = (points[ids] - translation) @ rotation
            depth = -pc[:, 2]
            safe_depth = np.maximum(depth, 1.0e-12)
            u = K[0, 0] * pc[:, 0] / safe_depth + K[0, 2]
            v = K[1, 2] - K[1, 1] * pc[:, 1] / safe_depth
            valid = ((depth >= 2.0) & (depth <= 6.0) &
                     (u >= 0.0) & (u <= width - 1.0) &
                     (v >= 0.0) & (v <= height - 1.0))
            selected = np.flatnonzero(valid)
            if len(selected):
                sd = _sample(distances[k], u[selected], v[selected])
                kept.append(ids[selected[sd >= -0.45]])
        if not kept:
            live = np.empty(0, dtype=np.int64)
            break
        live = np.concatenate(kept)
    occupancy = np.zeros(len(points), dtype=bool)
    occupancy[live] = True
    return axes, occupancy.reshape(tuple(int(n) for n in sizes))


def _ellipse_frame(mask, xaxis, yaxis):
    # Explicit two-dimensional moment formulas; no matrix decomposition or solve.
    ix, iy = np.nonzero(mask)
    xy = np.column_stack((xaxis[ix], yaxis[iy]))
    center = np.mean(xy, axis=0)
    p = xy - center
    xx = float(np.mean(p[:, 0] * p[:, 0]))
    yy = float(np.mean(p[:, 1] * p[:, 1]))
    xy_moment = float(np.mean(p[:, 0] * p[:, 1]))
    disc = np.sqrt((xx - yy) ** 2 + 4.0 * xy_moment ** 2)
    floor = min(float(xaxis[1] - xaxis[0]), float(yaxis[1] - yaxis[0])) ** 2
    lam1 = max(0.5 * (xx + yy + disc), floor)
    lam2 = max(0.5 * (xx + yy - disc), floor)
    angle = 0.5 * np.arctan2(2.0 * xy_moment, xx - yy)
    c, s = np.cos(angle), np.sin(angle)
    stretch = (lam1 / lam2) ** 0.25
    transform = np.asarray([[c / stretch, s / stretch],
                            [-s * stretch, c * stretch]], dtype=np.float64)
    return center, transform


def _section_bounds(occupancy, axes, center, transform, nbins=64):
    x, y = np.meshgrid(axes[0], axes[1], indexing='ij')
    xy = np.stack((x - center[0], y - center[1]), axis=-1)
    uv = xy @ transform.T
    radius = np.sqrt(np.sum(uv * uv, axis=-1))
    angle = np.mod(np.arctan2(uv[..., 1], uv[..., 0]), 2.0 * np.pi)
    bins = np.minimum(nbins - 1, (angle * nbins / (2.0 * np.pi)).astype(np.int64))
    ix, iy, iz = np.nonzero(occupancy)
    ids = iz * nbins + bins[ix, iy]
    outer = np.full(len(axes[2]) * nbins, -np.inf)
    inner = np.full(len(axes[2]) * nbins, np.inf)
    values = radius[ix, iy]
    np.maximum.at(outer, ids, values)
    np.minimum.at(inner, ids, values)
    outer = outer.reshape(len(axes[2]), nbins)
    inner = inner.reshape(len(axes[2]), nbins)
    ro = np.full(len(axes[2]), np.nan)
    ri = np.full(len(axes[2]), np.nan)
    for z in range(len(axes[2])):
        good = np.isfinite(outer[z])
        if np.any(good):
            ro[z] = np.median(outer[z, good])
            ri[z] = np.median(inner[z, good])
    return ro, ri


def _surface_observations(occupancy, axes, images, masks, distances,
                          cameras, intrinsics):
    spacing = np.asarray([a[1] - a[0] for a in axes], dtype=np.float64)
    inside = ndi.distance_transform_edt(occupancy, sampling=spacing)
    outside = ndi.distance_transform_edt(~occupancy, sampling=spacing)
    signed = ndi.gaussian_filter((inside - outside).astype(np.float32), 1.1)
    del inside, outside
    gradient = np.gradient(signed, *spacing)
    surface = occupancy & ~ndi.binary_erosion(occupancy, structure=np.ones((3, 3, 3)))
    indices = np.nonzero(surface)
    points = np.column_stack([axes[j][indices[j]] for j in range(3)])
    normals = -np.column_stack([gradient[j][indices] for j in range(3)])
    normals /= np.maximum(np.sqrt(np.sum(normals * normals, axis=1))[:, None], 1.0e-12)
    del signed, gradient, surface
    color_sum = np.zeros((len(points), 3), dtype=np.float64)
    weight_sum = np.zeros(len(points), dtype=np.float64)
    height, width = images.shape[1:3]
    depth_tolerance = 3.0 * float(np.max(spacing))
    for k in range(len(images)):
        pc = (points - cameras[k, :3, 3]) @ cameras[k, :3, :3]
        depth = -pc[:, 2]
        safe_depth = np.maximum(depth, 1.0e-12)
        K = intrinsics[k]
        u = K[0, 0] * pc[:, 0] / safe_depth + K[0, 2]
        v = K[1, 2] - K[1, 1] * pc[:, 1] / safe_depth
        valid = ((depth >= 2.0) & (depth <= 6.0) &
                 (u >= 0.0) & (u <= width - 1.0) &
                 (v >= 0.0) & (v <= height - 1.0))
        ids = np.flatnonzero(valid)
        if not len(ids):
            continue
        ui = np.clip(np.rint(u[ids]).astype(np.int64), 0, width - 1)
        vi = np.clip(np.rint(v[ids]).astype(np.int64), 0, height - 1)
        # Geometric depth ordering only; no candidate radiance field is rendered.
        zbuffer = np.full((height, width), np.inf, dtype=np.float64)
        np.minimum.at(zbuffer.ravel(), vi * width + ui, depth[ids])
        zbuffer = ndi.minimum_filter(zbuffer, size=3, mode='constant', cval=np.inf)
        to_camera = cameras[k, :3, 3] - points[ids]
        to_camera /= np.maximum(np.sqrt(np.sum(to_camera * to_camera, axis=1))[:, None], 1.0e-12)
        facing = np.sum(normals[ids] * to_camera, axis=1)
        visible = ((depth[ids] <= zbuffer[vi, ui] + depth_tolerance) & (facing > 0.08))
        ids = ids[visible]
        facing = facing[visible]
        if not len(ids):
            continue
        interior = _sample(distances[k], u[ids], v[ids]) > 1.0
        ids = ids[interior]
        facing = facing[interior]
        if not len(ids):
            continue
        maskf = masks[k].astype(np.float32)
        den = ndi.gaussian_filter(maskf, 0.7)
        im = images[k].astype(np.float32) / 255.0
        im = ndi.gaussian_filter(im * maskf[..., None], (0.7, 0.7, 0.0))
        im /= np.maximum(den[..., None], 1.0e-6)
        rgb = np.column_stack([_sample(im[..., c], u[ids], v[ids]) for c in range(3)])
        weight = facing ** 3
        color_sum[ids] += weight[:, None] * rgb
        weight_sum[ids] += weight
    colors = color_sum / np.maximum(weight_sum[:, None], 1.0e-12)
    confidence = np.minimum(weight_sum, 1.0)
    return points, colors, confidence


def _angular_means(colors, bins, weights, fallback, count):
    denominator = np.bincount(bins, weights=weights, minlength=count)
    result = np.zeros((count, 3), dtype=np.float64)
    for c in range(3):
        result[:, c] = np.bincount(bins, weights=weights * colors[:, c], minlength=count)
    populated = denominator > 1.0e-10
    result[populated] /= denominator[populated, None]
    occupied = np.flatnonzero(populated)
    if not len(occupied):
        return np.broadcast_to(fallback, (count, 3)).copy()
    # Fixed circular linear interpolation fills only unobserved cells.
    for i in np.flatnonzero(~populated):
        left_distance = np.mod(i - occupied, count)
        right_distance = np.mod(occupied - i, count)
        left = int(occupied[np.argmin(left_distance)])
        right = int(occupied[np.argmin(right_distance)])
        dl = float((i - left) % count)
        dr = float((right - i) % count)
        result[i] = (dr * result[left] + dl * result[right]) / max(dl + dr, 1.0)
    return result


def _hinge_coefficients(knots, values):
    # Secant slopes of a prescribed one-dimensional linear interpolant.
    slopes = np.diff(values) / np.diff(knots)
    coefficients = np.empty(len(knots), dtype=np.float64)
    coefficients[0] = slopes[0]
    coefficients[1:-1] = np.diff(slopes)
    coefficients[-1] = -slopes[-1]
    return coefficients


def build(images, cameras, intrinsics):
    images = np.asarray(images, dtype=np.uint8)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    if images.ndim != 4 or images.shape[-1] != 3 or len(images) == 0:
        raise ValueError('Expected a nonempty V,H,W,3 image array')
    if cameras.shape != (len(images), 4, 4) or intrinsics.shape != (len(images), 3, 3):
        raise ValueError('Camera arrays must match the image count')
    state = _empty_state()
    V, H, W, _ = images.shape
    masks = np.empty((V, H, W), dtype=bool)
    distances = np.empty((V, H, W), dtype=np.float32)
    lower = np.full(3, -np.inf)
    upper = np.full(3, np.inf)
    total_color = np.zeros(3, dtype=np.float64)
    total_pixels = 0
    for k in range(V):
        mask = np.min(images[k], axis=-1) < 248
        mask = ndi.binary_closing(mask, structure=np.ones((3, 3)))
        mask = _largest_component(mask)
        masks[k] = mask
        distances[k] = (ndi.distance_transform_edt(mask) -
                        ndi.distance_transform_edt(~mask)).astype(np.float32)
        vv, uu = np.nonzero(mask)
        if not len(uu):
            continue
        total_color += images[k][mask].sum(axis=0, dtype=np.float64)
        total_pixels += len(uu)
        K = intrinsics[k]
        u0, u1 = max(0.0, float(uu.min()) - 1.0), min(W - 1.0, float(uu.max()) + 1.0)
        v0, v1 = max(0.0, float(vv.min()) - 1.0), min(H - 1.0, float(vv.max()) + 1.0)
        rays = np.asarray([[(u - K[0, 2]) / K[0, 0],
                            -(v - K[1, 2]) / K[1, 1], -1.0]
                           for u in (u0, u1) for v in (v0, v1)])
        world_rays = rays @ cameras[k, :3, :3].T
        corners = (cameras[k, :3, 3][None, None, :] +
                   np.asarray([2.0, 6.0])[:, None, None] * world_rays[None, :, :])
        corners = corners.reshape(-1, 3)
        lower = np.maximum(lower, np.min(corners, axis=0))
        upper = np.minimum(upper, np.max(corners, axis=0))
    if total_pixels == 0:
        return state
    global_color = total_color / (255.0 * total_pixels)
    if not np.all(np.isfinite(lower)) or not np.all(upper > lower):
        return state

    coarse_axes, coarse = _carve(lower, upper, 94, cameras, intrinsics, distances)
    occupied = np.nonzero(coarse)
    if not len(occupied[0]):
        return state
    coarse_step = np.asarray([a[1] - a[0] for a in coarse_axes])
    tight_lower = np.asarray([coarse_axes[j][occupied[j].min()] for j in range(3)]) - 2.0 * coarse_step
    tight_upper = np.asarray([coarse_axes[j][occupied[j].max()] for j in range(3)]) + 2.0 * coarse_step
    tight_lower = np.maximum(lower, tight_lower)
    tight_upper = np.minimum(upper, tight_upper)
    del coarse, occupied
    axes, occupancy = _carve(tight_lower, tight_upper, 184, cameras, intrinsics, distances)
    if not np.any(occupancy):
        return state
    spacing = np.asarray([a[1] - a[0] for a in axes])
    h = float(np.max(spacing))

    footprint = np.any(occupancy, axis=2)
    filled = ndi.binary_fill_holes(footprint)
    outer_center, outer_transform = _ellipse_frame(filled, axes[0], axes[1])
    hole = _largest_component(filled & ~footprint)
    if np.count_nonzero(hole) < 12:
        middle = int(np.argmax(np.sum(occupancy, axis=(0, 1))))
        section = occupancy[:, :, middle]
        hole = _largest_component(ndi.binary_fill_holes(section) & ~section)
    if np.count_nonzero(hole) >= 12:
        inner_center, inner_transform = _ellipse_frame(hole, axes[0], axes[1])
    else:
        inner_center, inner_transform = outer_center.copy(), outer_transform.copy()

    outer_profile, outer_inner_profile = _section_bounds(occupancy, axes, outer_center, outer_transform)
    _, inner_profile = _section_bounds(occupancy, axes, inner_center, inner_transform)
    section_counts = np.sum(occupancy, axis=(0, 1))
    substantial = np.flatnonzero(section_counts >= 0.03 * float(np.max(section_counts)))
    zfirst, zlast = int(substantial[0]), int(substantial[-1])
    if zlast <= zfirst:
        return state
    zsamples = axes[2][zfirst:zlast + 1]

    def section_values(values):
        segment = values[zfirst:zlast + 1]
        good = np.isfinite(segment)
        if not np.any(good):
            return np.zeros(len(segment), dtype=np.float64)
        interpolated = np.interp(zsamples, zsamples[good], segment[good])
        return ndi.gaussian_filter1d(interpolated, 0.75, mode='nearest')

    outer_values = section_values(outer_profile) + 0.35 * h
    inner_values = np.maximum(0.0, section_values(inner_profile) - 0.35 * h)
    inner_in_outer_frame = section_values(outer_inner_profile)
    knots = np.linspace(float(zsamples[0]), float(zsamples[-1]), 31)
    ro = np.interp(knots, zsamples, outer_values)
    ri = np.interp(knots, zsamples, inner_values)
    outer_coeff = _hinge_coefficients(knots, ro)
    inner_coeff = _hinge_coefficients(knots, ri)
    radius_outer = float(np.max(ro))
    radius_inner = float(np.min(inner_in_outer_frame))
    major_radius = 0.5 * (radius_outer + radius_inner)
    tube_radius = max(0.5 * (radius_outer - radius_inner), 4.0 * h)

    points, point_colors, confidence = _surface_observations(
        occupancy, axes, images, masks, distances, cameras, intrinsics)
    uv = (points[:, :2] - outer_center) @ outer_transform.T
    radial = np.sqrt(np.sum(uv * uv, axis=1))
    angle = np.mod(np.arctan2(uv[:, 1], uv[:, 0]), 2.0 * np.pi)
    color_count = 32
    bins = np.minimum(color_count - 1, (angle * color_count / (2.0 * np.pi)).astype(np.int64))
    t = (radial - major_radius) / tube_radius
    height_fraction = (points[:, 2] - knots[0]) / (knots[-1] - knots[0])
    any_color = _angular_means(point_colors, bins, confidence, global_color, color_count)
    top_weight = (np.clip(1.0 - np.abs(t) / 0.45, 0.0, 1.0) *
                  np.clip((height_fraction - 0.60) / 0.40, 0.0, 1.0))
    outer_weight = (np.clip((t - 0.50) / 0.50, 0.0, 1.0) *
                    np.clip(1.0 - np.abs(height_fraction - 0.62) / 0.30, 0.0, 1.0))
    inner_weight = (np.clip((-t - 0.40) / 0.60, 0.0, 1.0) *
                    np.clip(1.0 - np.abs(height_fraction - 0.55) / 0.38, 0.0, 1.0))
    bottom_weight = (np.clip((t - 0.40) / 0.60, 0.0, 1.0) *
                     np.clip(1.0 - height_fraction / 0.25, 0.0, 1.0))
    top_color = _angular_means(point_colors, bins, confidence * top_weight, any_color, color_count)
    outer_color = _angular_means(point_colors, bins, confidence * outer_weight, any_color, color_count)
    inner_color = _angular_means(point_colors, bins, confidence * inner_weight, any_color, color_count)
    bottom_color = _angular_means(point_colors, bins, confidence * bottom_weight, outer_color, color_count)

    def logit(c):
        c = np.clip(c, 1.0 / 255.0, 254.0 / 255.0)
        return np.log(c / (1.0 - c))

    lt, lo, li, lb = [logit(c) for c in (top_color, outer_color, inner_color, bottom_color)]

    # Compile the geometry and interpolation arithmetic into the exact network.
    W0 = state['pts_linears.0.weight']
    B0 = state['pts_linears.0.bias']
    W1 = state['pts_linears.1.weight']
    B1 = state['pts_linears.1.bias']
    W2 = state['pts_linears.2.weight']
    B2 = state['pts_linears.2.bias']
    W3 = state['pts_linears.3.weight']
    B3 = state['pts_linears.3.bias']
    n_outer, n_inner = 64, 24
    delta = max(0.006, min(0.016, 0.025 * major_radius))
    for j in range(n_outer):
        beta = 2.0 * np.pi * j / n_outer
        normal = np.asarray([-np.sin(beta), np.cos(beta)]) @ outer_transform
        W0[j, :2] = 10.0 * normal
        B0[j] = -float(normal @ outer_center) + delta
    for j in range(n_inner):
        beta = 2.0 * np.pi * j / n_inner
        normal = np.asarray([-np.sin(beta), np.cos(beta)]) @ inner_transform
        row = n_outer + j
        W0[row, :2] = 10.0 * normal
        B0[row] = -float(normal @ inner_center)
    z_start = n_outer + n_inner
    for j, z in enumerate(knots):
        W0[z_start + j, 2] = 10.0
        B0[z_start + j] = -float(z)
    lower_z_row = z_start + len(knots)
    W0[lower_z_row, 2] = -10.0
    B0[lower_z_row] = float(knots[0])

    # Angular gates share the half-plane features used by the radial norm.
    for j in range(color_count):
        left = 2 * j
        right = (left + 2) % n_outer
        opposite_left = (left + n_outer // 2) % n_outer
        W1[j, opposite_left] = -1.0 / (2.0 * delta)
        W1[j, right] = -1.0 / (2.0 * delta)
        B1[j] = 1.0
    norm_outer = np.pi / n_outer
    norm_inner = np.pi / n_inner
    norm_offset = -0.5 * np.pi * delta
    zslice = slice(z_start, z_start + len(knots))
    W1[32, :n_outer] = norm_outer
    W1[32, zslice] = -outer_coeff
    B1[32] = norm_offset - ro[0]
    W1[33, n_outer:n_outer + n_inner] = -norm_inner
    W1[33, zslice] = inner_coeff
    B1[33] = ri[0]
    W1[34, lower_z_row] = 1.0
    W1[35, z_start + len(knots) - 1] = 1.0
    # Four hinges provide t clipped to [-1, 1].
    for row, sign, shift in ((36, 1.0, 0.0), (37, -1.0, 0.0),
                             (38, 1.0, -1.0), (39, -1.0, -1.0)):
        W1[row, :n_outer] = sign * norm_outer / tube_radius
        B1[row] = sign * (norm_offset - major_radius) / tube_radius + shift
    z_reference = float(knots[18])
    lower_span = z_reference - float(knots[0])
    W1[40, z_start] = -1.0 / lower_span
    W1[40, lower_z_row] = 1.0 / lower_span
    B1[40] = 1.0
    W1[41, lower_z_row] = 1.0 / lower_span

    clipped_t_weights = np.asarray([1.0, -1.0, -1.0, 1.0])
    for j in range(color_count):
        W2[j, j] = 1.0
        W2[32 + j, j] = 1.0
        W2[32 + j, 36:40] = clipped_t_weights
        B2[32 + j] = -1.0
        W2[64 + j, j] = 1.0
        W2[64 + j, 36:40] = -clipped_t_weights
        B2[64 + j] = -1.0
    W2[96, 40] = 1.0
    W2[96, 41] = -1.0
    transition = max(0.005, 0.65 * h)
    W2[97, 32:36] = -1.0 / transition
    B2[97] = 1.0
    W2[98, 36] = 1.0
    W2[98, 38] = -1.0

    # Fixed interpolation differences are not regression coefficients.
    for c in range(3):
        W3[c, :32] = lt[:, c]
        W3[c, 32:64] = lo[:, c] - lt[:, c]
        W3[c, 64:96] = li[:, c] - lt[:, c]
        B3[c] = 16.0
    for j in range(color_count):
        W3[3 + j, j] = 1.0
    W3[35, 96] = 1.0
    W3[36, 97] = 1.0
    W3[37, 98] = 1.0
    state['alpha_linear.weight'][0, 36] = 160.0

    feature = state['feature_linear.weight']
    feature[np.arange(38), np.arange(38)] = 1.0
    view = state['views_linears.0.weight']
    view_bias = state['views_linears.0.bias']
    for c in range(3):
        view[c, c] = 1.0
    for j in range(color_count):
        view[3 + j, 3 + j] = 1.0
        view[3 + j, 35] = 1.0
        view[3 + j, 37] = 1.0
        view_bias[3 + j] = -2.0
    rgb = state['rgb_linear.weight']
    for c in range(3):
        rgb[c, c] = 1.0
        rgb[c, 3:35] = lb[:, c] - lo[:, c]
    state['rgb_linear.bias'][:] = -16.0
    # Direction weights remain zero: observed surface radiance is represented
    # as a spatial field. Every returned array is an ordinary float32 weight.
    return state
