import numpy as np
from scipy import ndimage


def build(images, cameras, intrinsics):
    images = np.asarray(images, dtype=np.uint8)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    V, H, W = images.shape[:3]
    state = {}
    for i, nin in enumerate((63, 128, 128, 128)):
        state['pts_linears.%d.weight' % i] = np.zeros((128, nin), np.float32)
        state['pts_linears.%d.bias' % i] = np.zeros(128, np.float32)
    for name, shape in (
        ('alpha_linear', (1, 128)),
        ('feature_linear', (128, 128)),
        ('views_linears.0', (64, 155)),
        ('rgb_linear', (3, 64))):
        state[name + '.weight'] = np.zeros(shape, np.float32)
        state[name + '.bias'] = np.zeros(shape[0], np.float32)
    if V == 0:
        return state

    def unit(x):
        x = np.asarray(x, dtype=np.float64)
        return x / np.maximum(np.sqrt(np.sum(x * x, axis=-1, keepdims=True)), 1e-12)

    def logit(x):
        x = np.clip(np.asarray(x, dtype=np.float64), 0.012, 0.988)
        return np.log(x / (1.0 - x))

    def project(points, v):
        p = (points - cameras[v, :3, 3]) @ cameras[v, :3, :3]
        depth = -p[:, 2]
        den = np.maximum(depth, 1e-9)
        K = intrinsics[v]
        u = K[0, 0] * p[:, 0] / den + K[0, 2]
        y = -K[1, 1] * p[:, 1] / den + K[1, 2]
        return u, y, depth

    masks = []
    distances = []
    boxes = []
    color_pool = []
    for v in range(V):
        im = images[v].astype(np.float32)
        border = np.concatenate((im[:4].reshape(-1, 3), im[-4:].reshape(-1, 3),
                                 im[:, :4].reshape(-1, 3), im[:, -4:].reshape(-1, 3)))
        bg = np.median(border, axis=0)
        border_error = np.max(np.abs(border - bg), axis=1)
        threshold = max(6.0, float(np.median(border_error) +
                                   8.0 * np.median(np.abs(border_error - np.median(border_error)))))
        mask = np.max(np.abs(im - bg), axis=2) > threshold
        mask = ndimage.binary_closing(mask, structure=np.ones((3, 3), bool))
        labels, count = ndimage.label(mask)
        if count:
            sizes = np.bincount(labels.ravel())
            sizes[0] = 0
            mask = labels == int(np.argmax(sizes))
        mask = ndimage.binary_fill_holes(mask)
        yy, xx = np.nonzero(mask)
        if len(xx) == 0:
            return state
        masks.append(mask)
        distances.append((ndimage.distance_transform_edt(mask) -
                          ndimage.distance_transform_edt(~mask)).astype(np.float32))
        boxes.append((max(0, int(xx.min()) - 2), min(W - 1, int(xx.max()) + 2),
                      max(0, int(yy.min()) - 2), min(H - 1, int(yy.max()) + 2)))
        interior = ndimage.binary_erosion(mask, iterations=2)
        pix = im[interior]
        if len(pix):
            color_pool.append(pix[::max(1, len(pix) // 1200)] / 255.0)
    fallback = np.median(np.concatenate(color_pool), axis=0) if color_pool else np.full(3, 0.18)

    # Intersection of world-space AABBs of the foreground viewing frusta.
    low = np.full(3, -np.inf)
    high = np.full(3, np.inf)
    for v, (x0, x1, y0, y1) in enumerate(boxes):
        K = intrinsics[v]
        uv = np.array(((x0, y0), (x0, y1), (x1, y0), (x1, y1)), dtype=np.float64)
        rays = np.column_stack(((uv[:, 0] - K[0, 2]) / K[0, 0],
                                -(uv[:, 1] - K[1, 2]) / K[1, 1], -np.ones(4)))
        directions = rays @ cameras[v, :3, :3].T
        vertices = np.concatenate((cameras[v, :3, 3] + 2.0 * directions,
                                   cameras[v, :3, 3] + 6.0 * directions))
        low = np.maximum(low, vertices.min(axis=0))
        high = np.minimum(high, vertices.max(axis=0))
    if np.any(high <= low):
        return state

    def grid(lo, hi, shape):
        step = (hi - lo) / np.asarray(shape)
        ijk = np.indices(tuple(shape), dtype=np.float32).reshape(3, -1).T
        points = lo + (ijk + 0.5) * step
        return points, step

    def carve(points):
        ids = np.arange(len(points), dtype=np.int64)
        for v in range(V):
            remaining = []
            for start in range(0, len(ids), 180000):
                sub = ids[start:start + 180000]
                u, y, depth = project(points[sub], v)
                sd = ndimage.map_coordinates(distances[v], np.vstack((y, u)),
                                              order=1, mode='constant', cval=-1000.0,
                                              prefilter=False)
                ok = (depth >= 2.0) & (depth <= 6.0) & (sd >= -0.25)
                remaining.append(sub[ok])
            ids = np.concatenate(remaining) if remaining else np.empty(0, np.int64)
            if len(ids) == 0:
                break
        return ids

    coarse, coarse_step = grid(low, high, (72, 72, 72))
    coarse_ids = carve(coarse)
    if len(coarse_ids) == 0:
        return state
    cp = coarse[coarse_ids]
    low = np.maximum(low, cp.min(axis=0) - 2.0 * coarse_step)
    high = np.minimum(high, cp.max(axis=0) + 2.0 * coarse_step)
    del coarse, cp
    nominal = float(np.max(high - low) / 196.0)
    shape = np.maximum(24, np.ceil((high - low) / nominal).astype(int))
    points, step = grid(low, high, shape)
    ids = carve(points)
    if len(ids) < 32:
        return state
    occupied = np.zeros(len(points), bool)
    occupied[ids] = True
    occupied = occupied.reshape(tuple(shape))
    P = points[ids]
    del points
    h = float(np.max(step))
    pad = 0.40 * h
    Z = np.array((0.0, 0.0, 1.0))

    # The broad upper component and its horizontal principal direction are
    # obtained from slice counts and the explicit 2-D covariance angle.
    areas = occupied.sum(axis=(0, 1)).astype(np.float64)
    z_values = low[2] + (np.arange(shape[2]) + 0.5) * step[2]
    wide_z = np.flatnonzero(areas >= 0.80 * areas.max())
    z_peak = float(np.mean(z_values[areas >= 0.97 * areas.max()]))
    wide = P[(P[:, 2] >= z_values[wide_z.min()]) & (P[:, 2] <= z_values[wide_z.max()])]
    xy = wide[:, :2] - wide[:, :2].mean(axis=0)
    cxx = np.mean(xy[:, 0] ** 2)
    cyy = np.mean(xy[:, 1] ** 2)
    cxy = np.mean(xy[:, 0] * xy[:, 1])
    angle = 0.5 * np.arctan2(2.0 * cxy, cxx - cyy)
    axis = np.array((np.cos(angle), np.sin(angle), 0.0))
    if axis[np.argmax(np.abs(axis))] < 0:
        axis = -axis
    side = np.cross(Z, axis)
    s = P @ axis
    sw = wide @ axis
    tw = wide @ side
    sa, sb = float(sw.min()), float(sw.max())
    length = max(sb - sa, 8.0 * h)
    r_guess = max(0.5 * float(tw.max() - tw.min()), 4.0 * h)
    outside_stem = ((s < sa + 0.28 * length) | (s > sa + 0.72 * length))
    clean_mask = outside_stem & (s > sa + 0.07 * length) & (s < sb - 0.07 * length)
    clean_mask &= P[:, 2] > z_peak - 1.45 * r_guess
    clean = P[clean_mask]
    if len(clean) < 16:
        clean = P[P[:, 2] > z_peak - r_guess]
    tc = clean @ side
    center_t = 0.5 * float(tc.min() + tc.max())
    center_z = 0.5 * float(clean[:, 2].min() + clean[:, 2].max())
    radius_t = max(0.5 * float(tc.max() - tc.min()) + pad, 3.0 * h)
    radius_z = max(0.5 * float(clean[:, 2].max() - clean[:, 2].min()) + pad, 3.0 * h)
    center = center_t * side + center_z * Z
    head_bottom = center_z - radius_z
    head_points = P[P[:, 2] >= head_bottom - h]
    if len(head_points) < 16:
        head_points = clean

    def support(points_, normal):
        normal = unit(normal)
        return normal, float(np.max(points_ @ normal) + pad)

    head_planes = []
    for theta in np.arange(16) * (2.0 * np.pi / 16):
        head_planes.append(support(clean, np.cos(theta) * side + np.sin(theta) * Z))
    head_planes.append(support(head_points, axis))
    head_planes.append(support(head_points, -axis))
    end_plus = head_planes[-2][1]
    end_minus = -head_planes[-1][1]
    for sign in (-1.0, 1.0):
        for theta in np.arange(8) * (2.0 * np.pi / 8):
            n = sign * axis + np.cos(theta) * side + np.sin(theta) * Z
            head_planes.append(support(head_points, n))

    lower = P[P[:, 2] < head_bottom - h]
    if len(lower) < 16:
        return state
    lower_count = areas.copy()
    lower_count[z_values >= head_bottom - h] = 0
    stem_slices = np.flatnonzero(lower_count >= 0.55 * lower_count.max())
    core_bottom = float(z_values[stem_slices.min()] - 0.5 * step[2])
    core = lower[lower[:, 2] >= core_bottom]
    if len(core) < 16:
        core = lower
    stem_top = center_z - 0.55 * radius_z
    stem_planes = []
    for theta in np.arange(12) * (2.0 * np.pi / 12):
        stem_planes.append(support(core, np.cos(theta) * axis + np.sin(theta) * side))
    stem_planes.extend(((Z.copy(), stem_top), (-Z.copy(), -core_bottom + pad)))
    for theta in np.arange(8) * (2.0 * np.pi / 8):
        n = np.cos(theta) * axis + np.sin(theta) * side - Z
        stem_planes.append(support(core, n))

    boot_low = float(lower[:, 2].min() - pad)
    boot_high = core_bottom + 2.0 * h
    boot = lower[lower[:, 2] <= boot_high]
    if len(boot) == 0:
        boot = lower[np.argsort(lower[:, 2])[:16]]
    bh = max(boot_high - boot_low, 2.0 * h)
    upper_boot = boot[boot[:, 2] >= boot_high - 0.30 * bh]
    lower_boot = boot[boot[:, 2] <= boot_low + 0.20 * bh]
    if len(upper_boot) == 0:
        upper_boot = boot
    if len(lower_boot) == 0:
        lower_boot = boot[:1]
    boot_center = np.mean(upper_boot, axis=0)
    boot_center[2] = 0.0
    boot_planes = []
    for theta in np.arange(8) * (2.0 * np.pi / 8):
        nxy = np.cos(theta) * axis + np.sin(theta) * side
        rhi = max(float(np.max((upper_boot - boot_center) @ nxy)) + pad, h)
        rlo = max(float(np.max((lower_boot - boot_center) @ nxy)) + pad, 0.5 * h)
        slope = (rhi - rlo) / bh
        n = nxy - slope * Z
        bound = float(nxy @ boot_center + rlo - slope * boot_low)
        scale = float(np.sqrt(np.sum(n * n)))
        boot_planes.append((n / scale, bound / scale))
    boot_planes.extend(((Z.copy(), boot_high), (-Z.copy(), -boot_low)))

    # Geometric visibility maps, used only to read observed surface colors.
    surface = occupied & ~ndimage.binary_erosion(occupied)
    surface_points = low + (np.argwhere(surface) + 0.5) * step
    depth_maps = []
    for v in range(V):
        u, y, depth = project(surface_points, v)
        x0 = np.floor(u).astype(np.int32)
        y0 = np.floor(y).astype(np.int32)
        dm = np.full((H, W), np.inf, np.float32)
        for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
            xx, yy = x0 + dx, y0 + dy
            good = (xx >= 0) & (xx < W) & (yy >= 0) & (yy < H) & (depth > 0)
            np.minimum.at(dm, (yy[good], xx[good]), depth[good].astype(np.float32))
        depth_maps.append(ndimage.minimum_filter(dm, size=3, mode='constant', cval=np.inf))
    del surface_points, occupied, surface

    def read_colors(Q, normals):
        Q = np.asarray(Q, dtype=np.float64).reshape(-1, 3)
        normals = unit(np.broadcast_to(normals, Q.shape))
        n = len(Q)
        scores = np.full((V, n), -1.0, np.float32)
        samples = np.zeros((V, n, 3), np.float32)
        for v in range(V):
            direction = unit(cameras[v, :3, 3] - Q)
            facing = np.sum(direction * normals, axis=1)
            u, y, depth = project(Q, v)
            coordinates = np.vstack((y, u))
            sd = ndimage.map_coordinates(distances[v], coordinates, order=1,
                                          mode='constant', cval=-1000.0, prefilter=False)
            zd = ndimage.map_coordinates(depth_maps[v], coordinates, order=0,
                                          mode='constant', cval=np.inf, prefilter=False)
            good = (facing > 0.12) & (sd > 0.65) & (depth >= 2.0) & (depth <= 6.0)
            good &= depth <= zd + 3.0 * h + 0.008
            scores[v, good] = facing[good]
            if np.any(good):
                for c in range(3):
                    samples[v, :, c] = ndimage.map_coordinates(
                        images[v, :, :, c], coordinates, output=np.float64,
                        order=1, mode='constant', cval=0.0, prefilter=False) / 255.0
        k = min(5, V)
        chosen = np.argsort(scores, axis=0)[-k:]
        chosen_score = np.take_along_axis(scores, chosen, axis=0)
        chosen_color = np.take_along_axis(samples, chosen[:, :, None], axis=0)
        valid = chosen_score > 0
        count = valid.sum(axis=0)
        chosen_color = np.where(valid[:, :, None], chosen_color, 1000.0)
        chosen_color.sort(axis=0)
        middle = np.maximum((count - 1) // 2, 0)
        answer = np.take_along_axis(chosen_color, middle[None, :, None], axis=0)[0]
        answer[count == 0] = fallback
        return answer.astype(np.float64), count > 0

    # Axial surface statistics locate the narrow contrasting band directly.
    axial_nodes = np.linspace(end_minus + 0.07 * (end_plus - end_minus),
                              end_plus - 0.07 * (end_plus - end_minus), 97)
    azimuth = np.arange(24) * (2.0 * np.pi / 24)
    radial_offsets = (np.cos(azimuth)[:, None] * radius_t * side +
                      np.sin(azimuth)[:, None] * radius_z * Z)
    radial_normals = unit(np.cos(azimuth)[:, None] * side / radius_t +
                          np.sin(azimuth)[:, None] * Z / radius_z)
    Q = center + axial_nodes[:, None, None] * axis + radial_offsets[None, :, :]
    C, valid = read_colors(Q.reshape(-1, 3), np.tile(radial_normals, (97, 1)))
    C = C.reshape(97, 24, 3)
    valid = valid.reshape(97, 24)
    axial_color = np.tile(fallback, (97, 1))
    for j in range(97):
        if np.any(valid[j]):
            axial_color[j] = np.median(C[j, valid[j]], axis=0)
    chroma = ndimage.gaussian_filter1d(axial_color[:, 0] - axial_color[:, 2], 0.7)
    peak = int(np.argmax(chroma))
    background_chroma = float(np.median(chroma))
    strength = float(chroma[peak] - background_chroma)
    band_center = float(axial_nodes[peak])
    band_halfwidth = max(0.0045, 0.6 * float(axial_nodes[1] - axial_nodes[0]))
    band_color = axial_color[peak].copy()
    if strength > 0.018:
        threshold = background_chroma + 0.45 * strength
        left, right = peak, peak
        while left > 0 and chroma[left - 1] >= threshold:
            left -= 1
        while right < 96 and chroma[right + 1] >= threshold:
            right += 1
        weights = np.maximum(chroma[left:right + 1] - background_chroma, 0)
        band_center = float(np.sum(axial_nodes[left:right + 1] * weights) / np.sum(weights))
        band_halfwidth = max(band_halfwidth, 0.5 * float(axial_nodes[right] - axial_nodes[left]) +
                             0.5 * float(axial_nodes[1] - axial_nodes[0]))
    away = np.abs(axial_nodes - band_center) > 3.0 * band_halfwidth
    head_color = np.median(axial_color[away], axis=0) if np.any(away) else np.median(axial_color, axis=0)
    if strength <= 0.018:
        band_color = head_color.copy()

    radial_knots = np.array((0.0, 0.07, 0.14, 0.20, 0.28, 0.38, 0.50,
                             0.62, 0.74, 0.84, 0.91, 0.96, 1.04))
    face_profiles = []
    circle_angles = np.arange(72) * (2.0 * np.pi / 72)
    for endpoint, sign in ((end_plus, 1.0), (end_minus, -1.0)):
        face_q = []
        for radius in radial_knots:
            rr = min(float(radius), 0.965)
            face_q.append(center + endpoint * axis + rr * (
                np.cos(circle_angles)[:, None] * radius_t * side +
                np.sin(circle_angles)[:, None] * radius_z * Z))
        colors, good = read_colors(np.concatenate(face_q), sign * axis)
        colors = colors.reshape(len(radial_knots), 72, 3)
        good = good.reshape(len(radial_knots), 72)
        profile = []
        for j in range(len(radial_knots)):
            values = colors[j, good[j]]
            if len(values):
                lo_c, hi_c = np.percentile(values, (10, 90), axis=0)
                profile.append(np.mean(np.clip(values, lo_c, hi_c), axis=0))
            else:
                profile.append(profile[-1] if profile else head_color)
        face_profiles.append(np.asarray(profile))

    # Radial dark strokes use angular minima of actual end-face observations.
    face_chroma = [float(np.mean(p[:, 0] - p[:, 2])) for p in face_profiles]
    decorated_face = int(np.argmax(face_chroma))
    face_endpoint = end_plus if decorated_face == 0 else end_minus
    face_sign = 1.0 if decorated_face == 0 else -1.0
    circle_theta = np.arange(560) * (2.0 * np.pi / 560)
    circle_q = center + face_endpoint * axis + 0.70 * (
        np.cos(circle_theta)[:, None] * radius_t * side +
        np.sin(circle_theta)[:, None] * radius_z * Z)
    circle_rgb, circle_valid = read_colors(circle_q, face_sign * axis)
    luminance = circle_rgb @ np.array((0.2126, 0.7152, 0.0722))
    paired = 0.5 * (luminance[:280] + luminance[280:])
    paired = ndimage.gaussian_filter1d(paired, 1.0, mode='wrap')
    stroke_angles = []
    for j in range(14):
        start, stop = 20 * j, 20 * (j + 1)
        index = start + int(np.argmin(paired[start:stop]))
        stroke_angles.append(float(circle_theta[index]))
    if np.any(circle_valid):
        dark = np.percentile(circle_rgb[circle_valid], 20, axis=0)
        mid = np.percentile(circle_rgb[circle_valid], 55, axis=0)
        stroke_delta = np.clip(0.40 * (logit(dark) - logit(mid)), -1.2, 0.0)
    else:
        stroke_delta = np.zeros(3)

    # Handle colors and a localized chromatic detail, obtained from a fixed
    # cylindrical surface sampling grid and weighted image statistics.
    core_s, core_t = core @ axis, core @ side
    hs = 0.5 * float(core_s.min() + core_s.max())
    ht = 0.5 * float(core_t.min() + core_t.max())
    rs = max(0.5 * float(core_s.max() - core_s.min()) + pad, 2.0 * h)
    rt = max(0.5 * float(core_t.max() - core_t.min()) + pad, 2.0 * h)
    handle_z = np.linspace(core_bottom + 0.035, max(core_bottom + 0.04, head_bottom - 0.035), 40)
    handle_theta = np.arange(32) * (2.0 * np.pi / 32)
    handle_offset = np.cos(handle_theta)[:, None] * rs * axis + np.sin(handle_theta)[:, None] * rt * side
    handle_normal = unit(np.cos(handle_theta)[:, None] * axis / rs + np.sin(handle_theta)[:, None] * side / rt)
    handle_q = (hs * axis + ht * side + handle_z[:, None, None] * Z + handle_offset[None, :, :]).reshape(-1, 3)
    handle_n = np.tile(handle_normal, (40, 1))
    handle_rgb, handle_valid = read_colors(handle_q, handle_n)
    handle_color = np.median(handle_rgb[handle_valid], axis=0) if np.any(handle_valid) else fallback
    detail_score = np.maximum(handle_rgb[:, 0] - handle_rgb[:, 2] -
                              (handle_color[0] - handle_color[2]) - 0.035, 0.0)
    detail_score *= handle_valid
    detail_center = hs * axis + ht * side + np.mean(handle_z) * Z
    detail_normal = -axis
    detail_tangent = side
    detail_radii = np.array((0.025, 0.055, 0.035))
    detail_delta = np.zeros(3)
    if float(detail_score.max()) > 0.015:
        j = int(np.argmax(detail_score))
        nearby = (np.abs(handle_q[:, 2] - handle_q[j, 2]) < 0.13)
        nearby &= (handle_n @ handle_n[j]) > np.cos(0.55)
        weights = (detail_score ** 2) * nearby
        weights /= max(float(weights.sum()), 1e-12)
        detail_center = np.sum(weights[:, None] * handle_q, axis=0)
        detail_normal = unit(np.sum(weights[:, None] * handle_n, axis=0))
        detail_tangent = unit(np.cross(Z, detail_normal))
        relative = handle_q - detail_center
        tangent_spread = float(np.sum(weights * np.abs(relative @ detail_tangent)))
        height_spread = float(np.sum(weights * np.abs(relative[:, 2])))
        detail_radii = np.array((max(0.020, 2.5 * tangent_spread + 0.5 * np.pi * (rs + rt) / 32),
                                 max(0.030, 2.5 * height_spread + abs(handle_z[1] - handle_z[0])),
                                 max(0.025, 3.0 * h)))
        detail_color = np.sum(weights[:, None] * handle_rgb, axis=0)
        detail_delta = logit(detail_color) - logit(handle_color)

    # Compile the construction. Only the raw XYZ/10 channels are required;
    # every unused positional and directional encoding coefficient is zero.
    A = [state['pts_linears.%d.weight' % i] for i in range(4)]
    B = [state['pts_linears.%d.bias' % i] for i in range(4)]
    used = [0, 0, 0, 0]

    def position_neuron(vector, bias):
        j = used[0]
        if j >= 128:
            raise ValueError('Position-layer capacity exceeded')
        used[0] += 1
        A[0][j, :3] = 10.0 * np.asarray(vector)
        B[0][j] = bias
        return j

    def neuron(layer, terms, bias=0.0):
        j = used[layer]
        if j >= 128:
            raise ValueError('Hidden-layer capacity exceeded')
        used[layer] += 1
        for source, coefficient in terms:
            A[layer][j, source] += coefficient
        B[layer][j] = bias
        return j

    def copy(layer, source):
        return neuron(layer, ((source, 1.0),))

    def ramp_inputs(vector, start, width):
        return (position_neuron(vector / width, -start / width),
                position_neuron(vector / width, -(start + width) / width))

    transition = max(0.0025, 0.65 * h)
    plane_groups = []
    for planes in (head_planes, stem_planes, boot_planes):
        group = []
        for normal, bound in planes:
            group.append(position_neuron(normal / transition, -bound / transition))
        plane_groups.append(group)
    radial_inputs = []
    for theta in np.arange(16) * (2.0 * np.pi / 16):
        vector = np.cos(theta) * side / radius_t + np.sin(theta) * Z / radius_z
        radial_inputs.append(position_neuron(vector, -float(vector @ center)))
    face_depth = max(0.010, 1.8 * h)
    plus_inputs = ramp_inputs(axis, end_plus - face_depth, face_depth)
    minus_inputs = ramp_inputs(-axis, -end_minus - face_depth, face_depth)
    head_inputs = ramp_inputs(Z, head_bottom - 0.012, 0.037)
    band_edge = min(0.004, 0.45 * band_halfwidth)
    band_starts = (band_center - band_halfwidth,
                   band_center - band_halfwidth + band_edge,
                   band_center + band_halfwidth - band_edge,
                   band_center + band_halfwidth)
    band_inputs = [position_neuron(axis / band_edge, -x / band_edge) for x in band_starts]
    stroke_inputs = []
    for theta in stroke_angles:
        vector = -np.sin(theta) * side / radius_t + np.cos(theta) * Z / radius_z
        offset = float(vector @ center)
        stroke_inputs.append((position_neuron(vector, -offset), position_neuron(-vector, offset)))
    detail_inputs = []
    for direction, radius in zip((detail_tangent, Z, detail_normal), detail_radii):
        vector = direction / radius
        offset = float(vector @ detail_center)
        detail_inputs.extend((position_neuron(vector, -offset), position_neuron(-vector, offset)))

    shape2 = [neuron(1, [(j, -1.0) for j in group], 1.0) for group in plane_groups]
    radial_hinges = []
    for left, right in zip(radial_knots[:-1], radial_knots[1:]):
        width = float(right - left)
        terms = [(j, np.pi / (16.0 * width)) for j in radial_inputs]
        radial_hinges.append((neuron(1, terms, -left / width), neuron(1, terms, -right / width)))
    gates2 = []
    for pair in (plus_inputs, minus_inputs, head_inputs):
        gates2.append(neuron(1, ((pair[0], 1.0), (pair[1], -1.0))))
    band2 = neuron(1, list(zip(band_inputs, (1.0, -1.0, -1.0, 1.0))))
    strokes2 = [neuron(1, ((p, -1.0 / 0.018), (n, -1.0 / 0.018)), 1.0)
                for p, n in stroke_inputs]
    detail2 = neuron(1, [(j, -1.0) for j in detail_inputs], 1.0)

    shape3 = [copy(2, j) for j in shape2]
    ramps3 = [neuron(2, ((p, 1.0), (n, -1.0))) for p, n in radial_hinges]
    gates3 = [copy(2, j) for j in gates2]
    band3 = copy(2, band2)
    stroke_sum3 = neuron(2, [(j, 1.0) for j in strokes2])
    stroke_excess3 = neuron(2, [(j, 1.0) for j in strokes2], -1.0)
    annulus3 = neuron(2, ((radial_hinges[2][0], 1.0), (radial_hinges[2][1], -1.0),
                          (radial_hinges[10][0], -1.0), (radial_hinges[10][1], 1.0)))
    detail3 = copy(2, detail2)

    shape4 = [copy(3, j) for j in shape3]
    gates4 = [copy(3, j) for j in gates3]
    radial4 = []
    for j in ramps3:
        radial4.append((copy(3, j),
                        neuron(3, ((j, 1.0), (gates3[0], -1.0))),
                        neuron(3, ((j, 1.0), (gates3[1], -1.0)))))
    band4 = (copy(3, band3), neuron(3, ((band3, 1.0), (gates3[2], -1.0))))
    detail4 = copy(3, detail3)
    texture4 = (neuron(3, ((stroke_sum3, 1.0), (stroke_excess3, -1.0))),
                neuron(3, ((stroke_sum3, 1.0), (stroke_excess3, -1.0), (annulus3, -1.0))))

    for j in shape4:
        state['alpha_linear.weight'][0, j] = 240.0
    F = state['feature_linear.weight']
    Fb = state['feature_linear.bias']
    base = logit(handle_color)
    head_logit = logit(head_color)
    profiles = [logit(p) for p in face_profiles]
    Fb[:3] = base
    F[:3, gates4[2]] += head_logit - base
    for face in range(2):
        F[:3, gates4[face]] += profiles[face][0] - head_logit
    for k, (common, plus_excess, minus_excess) in enumerate(radial4):
        dp = profiles[0][k + 1] - profiles[0][k]
        dm = profiles[1][k + 1] - profiles[1][k]
        F[:3, common] += dp + dm
        F[:3, plus_excess] -= dp
        F[:3, minus_excess] -= dm
    band_delta = logit(band_color) - head_logit
    F[:3, band4[0]] += band_delta
    F[:3, band4[1]] -= band_delta
    F[:3, detail4] += detail_delta
    F[3, texture4[0]] = 1.0
    F[3, texture4[1]] = -1.0
    F[4, gates4[decorated_face]] = 1.0

    view = state['views_linears.0.weight']
    view_bias = state['views_linears.0.bias']
    rgb = state['rgb_linear.weight']
    for c in range(3):
        view[c, c] = 1.0
        view_bias[c] = 16.0
        rgb[c, c] = 1.0
    state['rgb_linear.bias'][:] = -16.0
    view[3, 3] = 1.0
    view[4, 3] = 1.0
    view[4, 4] = -1.0
    rgb[:, 3] = stroke_delta
    rgb[:, 4] = -stroke_delta
    assert sum(a.size for a in state.values()) == 84548
    return state
