import numpy as np
import scipy.ndimage as ndi


def _project(p, camera, intrinsics):
    c = (p - camera[:3, 3]) @ camera[:3, :3]
    depth = -c[:, 2]
    safe = np.maximum(depth, 1.0e-9)
    u = intrinsics[0, 0] * c[:, 0] / safe + intrinsics[0, 2]
    v = intrinsics[1, 2] - intrinsics[1, 1] * c[:, 1] / safe
    return u, v, depth


def _bilinear(a, u, v):
    h, w = a.shape[:2]
    u = np.clip(u, 0.0, w - 1.0)
    v = np.clip(v, 0.0, h - 1.0)
    x = np.minimum(np.floor(u).astype(np.int64), w - 2)
    y = np.minimum(np.floor(v).astype(np.int64), h - 2)
    fx, fy = u - x, v - y
    if a.ndim == 3:
        fx, fy = fx[:, None], fy[:, None]
    return ((1.0 - fy) * ((1.0 - fx) * a[y, x] + fx * a[y, x + 1])
            + fy * ((1.0 - fx) * a[y + 1, x] + fx * a[y + 1, x + 1]))


def _fill_colors(colors, valid, fallback):
    if not np.any(valid):
        out = np.empty_like(colors)
        out[...] = fallback
        return out
    indices = ndi.distance_transform_edt(~valid, return_distances=False,
                                         return_indices=True)
    return colors[tuple(indices)]


def _surface(points, axis, sign, normals, offsets):
    p = np.asarray(points, dtype=np.float64).copy()
    p[:, axis] = 0.0
    remaining = offsets[None, :] - p @ normals.T
    components = normals[:, axis]
    positive = np.flatnonzero(components > 1.0e-9)
    negative = np.flatnonzero(components < -1.0e-9)
    parallel = np.flatnonzero(np.abs(components) <= 1.0e-9)
    upper_values = remaining[:, positive] / components[positive][None, :]
    lower_values = remaining[:, negative] / components[negative][None, :]
    iu = np.argmin(upper_values, axis=1)
    il = np.argmax(lower_values, axis=1)
    rows = np.arange(len(p))
    upper = upper_values[rows, iu]
    lower = lower_values[rows, il]
    valid = upper >= lower - 1.0e-9
    if len(parallel):
        valid &= np.all(remaining[:, parallel] >= -1.0e-8, axis=1)
    if sign > 0:
        p[:, axis] = upper
        normal = normals[positive[iu]]
    else:
        p[:, axis] = lower
        normal = normals[negative[il]]
    return p, normal, valid


def _spline(values):
    # Constant extension of the linear interpolant on integer-spaced knots.
    # These are explicit differences of observed samples, not solved coefficients.
    slopes = values[1:] - values[:-1]
    coefficients = np.zeros_like(values)
    coefficients[0] = slopes[0]
    coefficients[1:-1] = slopes[1:] - slopes[:-1]
    coefficients[-1] = -slopes[-1]
    return values[0], coefficients


def _empty_weights():
    out = {}
    for i, inputs in enumerate((63, 128, 128, 128)):
        out['pts_linears.%d.weight' % i] = np.zeros((128, inputs), np.float64)
        out['pts_linears.%d.bias' % i] = np.zeros(128, np.float64)
    for name, outputs, inputs in (
        ('alpha_linear', 1, 128),
        ('feature_linear', 128, 128),
        ('views_linears.0', 64, 155),
        ('rgb_linear', 3, 64),
    ):
        out[name + '.weight'] = np.zeros((outputs, inputs), np.float64)
        out[name + '.bias'] = np.zeros(outputs, np.float64)
    return out


def build(images, cameras, intrinsics):
    images = np.asarray(images)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    if images.ndim != 4 or images.shape[-1] != 3 or len(images) == 0:
        raise ValueError('Expected a nonempty array of RGB images.')
    views, height, width, _ = images.shape
    masks, blurred, distances = [], [], []
    foreground_sum = np.zeros(3, np.float64)
    foreground_count = 0
    lower = np.full(3, -np.inf)
    upper = np.full(3, np.inf)

    for i in range(views):
        mask = np.min(images[i], axis=2) < 247
        mask = ndi.binary_closing(mask, iterations=1)
        labels, count = ndi.label(mask)
        if count == 0:
            raise ValueError('A source image has no detectable foreground.')
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        mask = labels == np.argmax(sizes)
        mask = ndi.binary_fill_holes(mask)
        masks.append(mask)
        distances.append(ndi.distance_transform_edt(mask).astype(np.float32))
        rgb = images[i].astype(np.float32) / 255.0
        blurred.append(ndi.gaussian_filter(rgb, sigma=(2.0, 2.0, 0.0), mode='nearest'))
        foreground_sum += np.sum(rgb[mask], axis=0, dtype=np.float64)
        foreground_count += int(np.sum(mask))
        yy, xx = np.nonzero(mask)
        us = (max(0.0, float(xx.min()) - 1.0),
              min(width - 1.0, float(xx.max()) + 1.0))
        vs = (max(0.0, float(yy.min()) - 1.0),
              min(height - 1.0, float(yy.max()) + 1.0))
        corners = []
        k = intrinsics[i]
        rotation = cameras[i, :3, :3]
        origin = cameras[i, :3, 3]
        for u in us:
            for v in vs:
                ray = np.array(((u - k[0, 2]) / k[0, 0],
                                -(v - k[1, 2]) / k[1, 1], -1.0))
                direction = rotation @ ray
                for depth in (2.0, 6.0):
                    corners.append(origin + depth * direction)
        corners = np.asarray(corners)
        lower = np.maximum(lower, corners.min(axis=0))
        upper = np.minimum(upper, corners.max(axis=0))
    fallback = foreground_sum / max(foreground_count, 1)
    if np.any(upper <= lower):
        raise ValueError('The supplied silhouette frusta have disjoint bounds.')

    # A single fixed-resolution intersection of all silhouette cones.
    resolution = 96
    axes = [np.linspace(lower[j], upper[j], resolution) for j in range(3)]
    step = (upper - lower) / (resolution - 1)
    lattice = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1, 3)
    alive = np.arange(len(lattice))
    for i in range(views):
        p = lattice[alive]
        u, v, depth = _project(p, cameras[i], intrinsics[i])
        ix = np.floor(u + 0.5).astype(np.int64)
        iy = np.floor(v + 0.5).astype(np.int64)
        valid = ((depth >= 2.0) & (depth <= 6.0)
                 & (ix >= 0) & (ix < width) & (iy >= 0) & (iy < height))
        valid &= masks[i][np.clip(iy, 0, height - 1), np.clip(ix, 0, width - 1)]
        alive = alive[valid]
        if len(alive) == 0:
            raise ValueError('The silhouette intersection is empty.')
    occupied = np.zeros(resolution ** 3, dtype=bool)
    occupied[alive] = True
    occupied = occupied.reshape((resolution, resolution, resolution))
    labels, _ = ndi.label(occupied)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    occupied = labels == np.argmax(sizes)
    cloud = lattice[occupied.ravel()]
    if len(cloud) < 32:
        raise ValueError('Insufficient silhouette volume.')

    cloud_low, cloud_high = cloud.min(axis=0), cloud.max(axis=0)
    xmin, ymin = cloud_low[:2] - 0.5 * step[:2]
    xmax, ymax = cloud_high[:2] + 0.5 * step[:2]
    cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
    rx, ry = 0.5 * (xmax - xmin), 0.5 * (ymax - ymin)
    z0 = cloud_low[2] - 0.5 * step[2]
    top_indices = np.where(occupied, np.arange(resolution)[None, None, :], -1).max(axis=2)
    xx, yy = np.meshgrid(axes[0], axes[1], indexing='ij')
    central = (((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 < 0.45)
    usable = central & (top_indices >= 0)
    if not np.any(usable):
        usable = top_indices >= 0
    cap_heights = axes[2][top_indices[usable]] + 0.5 * step[2]
    ztop = float(np.quantile(cap_heights, 0.65))
    span = ztop - z0
    if span <= 4.0 * step[2]:
        raise ValueError('Degenerate vertical extent.')

    # Cross-section secants determine plane directions; support maxima determine
    # offsets. There is no parameter regression or candidate-model scoring.
    zl, zu = z0 + 0.14 * span, z0 + 0.80 * span
    low_slice = cloud[np.abs(cloud[:, 2] - zl) <= 1.5 * step[2]]
    high_slice = cloud[np.abs(cloud[:, 2] - zu) <= 1.5 * step[2]]
    if len(low_slice) == 0 or len(high_slice) == 0:
        raise ValueError('Missing cross-section samples.')
    separation = float(high_slice[:, 2].mean() - low_slice[:, 2].mean())
    normals, offsets = [], []
    for j in range(32):
        angle = 2.0 * np.pi * j / 32.0
        horizontal = np.array((np.cos(angle), np.sin(angle)))
        a = np.max(low_slice[:, :2] @ horizontal)
        b = np.max(high_slice[:, :2] @ horizontal)
        slope = float(np.clip((b - a) / separation, -0.8, 0.8))
        normal = np.array((horizontal[0], horizontal[1], -slope))
        normal /= np.sqrt(np.sum(normal * normal))
        offset = np.max(cloud @ normal) + 0.35 * np.sum(np.abs(normal) * step)
        normals.append(normal)
        offsets.append(offset)
    normals.extend((np.array((0.0, 0.0, 1.0)), np.array((0.0, 0.0, -1.0))))
    offsets.extend((ztop, -z0))
    normals = np.asarray(normals)
    offsets = np.asarray(offsets)

    def sample_colors(points, surface_normals):
        total = np.zeros((len(points), 3), np.float64)
        mass = np.zeros(len(points), np.float64)
        for i in range(views):
            toward_camera = cameras[i, :3, 3] - points
            length = np.sqrt(np.sum(toward_camera * toward_camera, axis=1))
            facing = np.sum(toward_camera * surface_normals, axis=1) / np.maximum(length, 1.0e-9)
            u, v, depth = _project(points, cameras[i], intrinsics[i])
            good = ((facing > 0.12) & (depth > 0.0)
                    & (u >= 0.0) & (u <= width - 1.0)
                    & (v >= 0.0) & (v <= height - 1.0))
            indices = np.flatnonzero(good)
            if len(indices) == 0:
                continue
            interior = _bilinear(distances[i], u[indices], v[indices])
            keep = interior > 2.0
            indices, interior = indices[keep], interior[keep]
            if len(indices) == 0:
                continue
            weight = facing[indices] ** 6 * np.minimum(interior / 7.0, 1.0)
            observed = _bilinear(blurred[i], u[indices], v[indices])
            total[indices] += weight[:, None] * observed
            mass[indices] += weight
        good = mass > 1.0e-12
        result = np.empty_like(total)
        result[...] = fallback
        result[good] = total[good] / mass[good, None]
        return np.clip(result, 0.0, 1.0), good

    # Extract a dark upper band, if present, from a direct circumferential color
    # profile. This only places texture-strip boundaries; it does not fit geometry.
    profile_z = np.linspace(z0 + 0.05 * span, ztop - 0.05 * span, 48)
    angles = np.arange(32) * (2.0 * np.pi / 32.0)
    directions = np.stack((np.cos(angles), np.sin(angles)), axis=1)
    radial_dot = directions @ normals[:, :2].T
    pp, nn = [], []
    for z in profile_z:
        remaining = offsets - normals[:, 0] * cx - normals[:, 1] * cy - normals[:, 2] * z
        radial_bounds = np.full_like(radial_dot, np.inf)
        np.divide(remaining[None, :], radial_dot, out=radial_bounds,
                  where=radial_dot > 1.0e-9)
        active_plane = np.argmin(radial_bounds, axis=1)
        radius = radial_bounds[np.arange(32), active_plane]
        p = np.empty((32, 3), np.float64)
        p[:, :2] = np.array((cx, cy))[None, :] + radius[:, None] * directions
        p[:, 2] = z
        pp.append(p)
        nn.append(normals[active_plane])
    profile_colors, profile_valid = sample_colors(np.concatenate(pp), np.concatenate(nn))
    brightness = profile_colors[:, :2].mean(axis=1).reshape(48, 32)
    profile_valid = profile_valid.reshape(48, 32)
    profile = np.empty(48)
    for j in range(48):
        values = brightness[j, profile_valid[j]]
        profile[j] = np.median(values) if len(values) else np.mean(fallback[:2])
    profile = ndi.median_filter(profile, size=3, mode='nearest')
    dark_level, light_level = np.quantile(profile, (0.15, 0.80))
    threshold = dark_level + 0.45 * (light_level - dark_level)
    dark_rows = np.flatnonzero((profile < threshold) & (np.arange(48) >= 19))
    if (len(dark_rows) and light_level - dark_level > 0.10
            and np.median(profile[-6:]) < threshold):
        j = int(dark_rows[0])
        band_bottom = 0.5 * (profile_z[max(0, j - 1)] + profile_z[j])
        band_bottom = float(np.clip(band_bottom, z0 + 0.40 * span, z0 + 0.90 * span))
        zedges = np.concatenate((np.linspace(z0, band_bottom, 4),
                                 np.array((0.5 * (band_bottom + ztop), ztop))))
    else:
        zedges = np.linspace(z0, ztop, 6)

    # The top has 20 strips and 56 horizontal knots. Four side charts each have
    # five strips. Charts exist only during construction; all samples are compiled
    # into the required affine weights below.
    nx, top_rows = 56, 20
    xgrid = np.linspace(xmin, xmax, nx)
    ygrid = np.linspace(ymin, ymax, top_rows + 1)
    hx, hy = xgrid[1] - xgrid[0], ygrid[1] - ygrid[0]
    ycenters = 0.5 * (ygrid[:-1] + ygrid[1:])
    tx, ty = np.meshgrid(xgrid, ycenters, indexing='xy')
    initial = np.stack((tx, ty, np.zeros_like(tx)), axis=-1).reshape(-1, 3)
    top_points, top_normals, top_valid = _surface(initial, 2, 1, normals, offsets)
    top_valid &= np.abs(top_points[:, 2] - ztop) < max(1.0e-7, 0.1 * step[2])
    top_colors, seen = sample_colors(top_points, top_normals)
    top_colors = _fill_colors(top_colors.reshape(top_rows, nx, 3),
                              (top_valid & seen).reshape(top_rows, nx), fallback)

    side_colors = []
    fractions = np.array((1.0 / 6.0, 0.5, 5.0 / 6.0))
    zsamples = zedges[:-1, None] + np.diff(zedges)[:, None] * fractions[None, :]
    surface_order = ((0, 1), (1, 1), (0, -1), (1, -1))
    for axis, sign in surface_order:
        horizontal_axis = 1 if axis == 0 else 0
        grid = ygrid if axis == 0 else xgrid
        p = np.zeros((5, 3, len(grid), 3), np.float64)
        p[..., horizontal_axis] = grid[None, None, :]
        p[..., 2] = zsamples[:, :, None]
        p, n, good = _surface(p.reshape(-1, 3), axis, sign, normals, offsets)
        colors, seen = sample_colors(p, n)
        good = (good & seen).reshape(5, 3, len(grid))
        colors = colors.reshape(5, 3, len(grid), 3)
        counts = good.sum(axis=1)
        colors = (colors * good[..., None]).sum(axis=1) / np.maximum(counts[..., None], 1)
        side_colors.append(_fill_colors(colors, counts > 0, fallback))

    def logits(colors):
        colors = np.clip(colors, 0.006, 0.994)
        return np.log(colors) - np.log1p(-colors)

    top_values = logits(top_colors)
    side_values = [logits(colors) for colors in side_colors]
    out = _empty_weights()
    w0, b0 = out['pts_linears.0.weight'], out['pts_linears.0.bias']
    w1, b1 = out['pts_linears.1.weight'], out['pts_linears.1.bias']
    w2, b2 = out['pts_linears.2.weight'], out['pts_linears.2.bias']
    w3, b3 = out['pts_linears.3.weight'], out['pts_linears.3.bias']
    cursor = 0

    def first_plane(normal, bias):
        nonlocal cursor
        index = cursor
        cursor += 1
        if cursor > 128:
            raise ValueError('Analytic construction exceeded the first-layer width.')
        # The network receives XYZ / 10; this restores the supplied world units.
        w0[index, :3] = 10.0 * np.asarray(normal)
        b0[index] = bias
        return index

    coordinate_ids = []
    for axis in range(3):
        e = np.zeros(3)
        e[axis] = 1.0
        coordinate_ids.append((first_plane(e, 0.0), first_plane(-e, 0.0)))
    x_ids = [first_plane((1.0 / hx, 0.0, 0.0), -x / hx) for x in xgrid]
    y_ids = [first_plane((0.0, 1.0 / hy, 0.0), -y / hy) for y in ygrid]
    z_ids = [first_plane((0.0, 0.0, 1.0 / span), -z / span) for z in zedges[1:-1]]
    top_start = ztop - 0.022 * span
    top_width = 0.002 * span
    top_ids = [first_plane((0.0, 0.0, 1.0 / span), -z / span)
               for z in (top_start, top_start + top_width)]
    sector_width = 0.008
    sector_ids = []
    for normal, bias in (
        ((1.0 / rx, -1.0 / ry, 0.0), -cx / rx + cy / ry),
        ((1.0 / rx, 1.0 / ry, 0.0), -cx / rx - cy / ry),
    ):
        sector_ids.append((first_plane(normal, bias + 0.5 * sector_width),
                           first_plane(normal, bias - 0.5 * sector_width)))
    geometry_ids = [first_plane(n, -b) for n, b in zip(normals, offsets)]

    shift = 6.0
    top_steepness, side_steepness = 128.0, 1024.0

    def compile_chart(values, start, knot_ids, vertical_axis, boundaries, steepness, unit):
        positive, negative = coordinate_ids[vertical_axis]
        for row in range(len(values)):
            samples = values[row] if row == 0 else values[row] - values[row - 1]
            intercept, coefficients = _spline(samples)
            for channel in range(3):
                neuron = start + 3 * row + channel
                w1[neuron, knot_ids] = coefficients[:, channel]
                b1[neuron] = intercept[channel]
                if row == 0:
                    b1[neuron] += shift
                else:
                    w1[neuron, positive] += steepness / unit
                    w1[neuron, negative] -= steepness / unit
                    b1[neuron] -= steepness * boundaries[row - 1] / unit

    compile_chart(top_values, 0, x_ids, 1, ygrid[1:-1], top_steepness, hy)
    for face, ((axis, sign), values) in enumerate(zip(surface_order, side_values)):
        compile_chart(values, 60 + 15 * face, y_ids if axis == 0 else x_ids,
                      2, zedges[1:-1], side_steepness, span)

    # For a row difference a(x), the identity
    # ReLU(a(x) + M*t) - M*ReLU(t)
    # is zero below a narrow transition and equals a(x) above it. Summing adjacent
    # row differences implements a fixed telescoping interpolant, not correction
    # against predictions or residuals of a fitted model.
    top_cancel, side_cancel, density_id = 120, 121, 122
    w1[top_cancel, y_ids[1:-1]] = top_steepness
    w1[side_cancel, z_ids] = side_steepness
    density = 320.0 / span
    skin = 0.0015 * span
    w1[density_id, geometry_ids] = -density / skin
    b1[density_id] = density
    sector_combinations = ((1.0, 1.0, -1.0), (-1.0, 1.0, 0.0),
                           (-1.0, -1.0, 1.0), (1.0, -1.0, 0.0))
    for face, (a, b, bias) in enumerate(sector_combinations):
        neuron = 123 + face
        for coefficient, pair in zip((a, b), sector_ids):
            w1[neuron, pair[0]] += coefficient / sector_width
            w1[neuron, pair[1]] -= coefficient / sector_width
        b1[neuron] = bias
    w1[127, top_ids[0]] = span / top_width
    w1[127, top_ids[1]] = -span / top_width

    for face in range(4):
        for channel in range(3):
            neuron = 3 * face + channel
            for row in range(5):
                w2[neuron, 60 + 15 * face + 3 * row + channel] = 1.0
            w2[neuron, side_cancel] = -1.0
            w2[neuron, 123 + face] = 2.0 * shift
            b2[neuron] = -2.0 * shift
    for channel in range(3):
        for row in range(top_rows):
            w2[12 + channel, 3 * row + channel] = 1.0
        w2[12 + channel, top_cancel] = -1.0
    w2[15, density_id] = 1.0
    w2[16, 127] = 1.0

    for channel in range(3):
        for face in range(4):
            w3[channel, 3 * face + channel] = 1.0
        w3[3 + channel, 12 + channel] = 1.0
    w3[6, 15] = 1.0
    w3[7, 16] = 1.0
    out['alpha_linear.weight'][0, 6] = 1.0
    out['feature_linear.weight'][:] = np.eye(128)
    view_weights = out['views_linears.0.weight']
    view_bias = out['views_linears.0.bias']
    for channel in range(3):
        view_weights[channel, channel] = 1.0
        view_weights[channel, 7] = -2.0 * shift
        view_weights[3 + channel, 3 + channel] = 1.0
        view_weights[3 + channel, 7] = 2.0 * shift
        view_bias[3 + channel] = -2.0 * shift
        out['rgb_linear.weight'][channel, channel] = 1.0
        out['rgb_linear.weight'][channel, 3 + channel] = 1.0
    out['rgb_linear.bias'][:] = -shift
    # Direction features and unused position-frequency channels have zero weights.
    # No images, geometry arrays or auxiliary representation are returned.
    return {name: value.astype(np.float32) for name, value in out.items()}
