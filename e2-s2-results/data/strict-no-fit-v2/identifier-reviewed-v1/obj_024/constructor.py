import numpy as np
import scipy.ndimage as ndi
from scipy.spatial import cKDTree


def _empty_state():
    state = {}
    for i, n in enumerate((63, 128, 128, 128)):
        state['pts_linears.%d.weight' % i] = np.zeros((128, n), np.float32)
        state['pts_linears.%d.bias' % i] = np.zeros(128, np.float32)
    for name, shape in (
        ('alpha_linear', (1, 128)),
        ('feature_linear', (128, 128)),
        ('views_linears.0', (64, 155)),
        ('rgb_linear', (3, 64)),
    ):
        state[name + '.weight'] = np.zeros(shape, np.float32)
        state[name + '.bias'] = np.zeros(shape[0], np.float32)
    return state


def _project(points, camera, intrinsic):
    # Row-vector form of the supplied rigid world-to-camera transform.
    p = (points - camera[:3, 3]) @ camera[:3, :3]
    depth = -p[:, 2]
    denominator = np.where(np.abs(depth) > 1.e-12, depth, 1.e-12)
    u = intrinsic[0, 0] * p[:, 0] / denominator + intrinsic[0, 2]
    v = intrinsic[1, 2] - intrinsic[1, 1] * p[:, 1] / denominator
    return u, v, depth


def _carve(axes, cameras, intrinsics, distances):
    nx, ny, nz = [len(a) for a in axes]
    occupied = np.zeros((nx, ny, nz), dtype=bool)
    # These are geometric membership tests, not candidate model evaluations.
    for start in range(0, nz, 8):
        stop = min(start + 8, nz)
        xx, yy, zz = np.meshgrid(
            axes[0], axes[1], axes[2][start:stop], indexing='ij')
        points = np.column_stack((xx.ravel(), yy.ravel(), zz.ravel()))
        keep = np.ones(len(points), dtype=bool)
        for camera, intrinsic, sdf in zip(cameras, intrinsics, distances):
            ids = np.flatnonzero(keep)
            if ids.size == 0:
                break
            u, v, depth = _project(points[ids], camera, intrinsic)
            signed = ndi.map_coordinates(
                sdf, np.vstack((v, u)), order=1,
                mode='constant', cval=-1000.0, prefilter=False)
            valid = (depth >= 2.0) & (depth <= 6.0) & (signed >= -0.35)
            keep[ids[~valid]] = False
        occupied[:, :, start:stop] = keep.reshape(nx, ny, stop - start)
    return occupied


def _bilinear_rgb(image, u, v):
    height, width = image.shape[:2]
    u = np.clip(u, 0.0, width - 1.0)
    v = np.clip(v, 0.0, height - 1.0)
    x0 = np.floor(u).astype(np.int64)
    y0 = np.floor(v).astype(np.int64)
    x1 = np.minimum(x0 + 1, width - 1)
    y1 = np.minimum(y0 + 1, height - 1)
    a = (u - x0)[:, None]
    b = (v - y0)[:, None]
    return (
        image[y0, x0].astype(np.float64) * (1.0-a) * (1.0-b)
        + image[y0, x1].astype(np.float64) * a * (1.0-b)
        + image[y1, x0].astype(np.float64) * (1.0-a) * b
        + image[y1, x1].astype(np.float64) * a * b
    ) / 255.0


def _surface_colors(points, normals, images, cameras, intrinsics,
                    distances, spacing, fallback):
    count = len(points)
    total = np.zeros((count, 3), np.float64)
    weight = np.zeros(count, np.float64)
    height, width = images.shape[1:3]
    tolerance = 2.5 * float(np.max(spacing))
    for image, camera, intrinsic, sdf in zip(
            images, cameras, intrinsics, distances):
        u, v, depth = _project(points, camera, intrinsic)
        inside = ((u >= 0.0) & (u <= width-1.0)
                  & (v >= 0.0) & (v <= height-1.0)
                  & (depth >= 2.0) & (depth <= 6.0))
        ids = np.flatnonzero(inside)
        if not ids.size:
            continue
        # A projected boundary-point depth buffer supplies geometric visibility.
        ix = np.rint(u[ids]).astype(np.int64)
        iy = np.rint(v[ids]).astype(np.int64)
        buffer = np.full(height * width, np.inf, np.float64)
        np.minimum.at(buffer, iy * width + ix, depth[ids])
        buffer = ndi.minimum_filter(
            buffer.reshape(height, width), size=3,
            mode='constant', cval=np.inf)
        to_camera = camera[:3, 3] - points[ids]
        lengths = np.sqrt(np.sum(to_camera * to_camera, axis=1))
        facing = np.sum(normals[ids] * to_camera, axis=1) / np.maximum(lengths, 1.e-12)
        signed = ndi.map_coordinates(
            sdf, np.vstack((v[ids], u[ids])), order=1,
            mode='constant', cval=-1000.0, prefilter=False)
        visible = ((depth[ids] <= buffer[iy, ix] + tolerance)
                   & (facing > 0.05) & (signed >= 0.6))
        selected = ids[visible]
        if not selected.size:
            continue
        w = np.clip(facing[visible], 0.0, 1.0) ** 6
        rgb = _bilinear_rgb(image, u[selected], v[selected])
        total[selected] += w[:, None] * rgb
        weight[selected] += w
    observed = weight > 1.e-12
    colors = np.empty((count, 3), np.float64)
    if np.any(observed):
        colors[observed] = total[observed] / weight[observed, None]
        missing = ~observed
        if np.any(missing):
            nearest = cKDTree(points[observed]).query(points[missing], k=1)[1]
            colors[missing] = colors[observed][nearest]
    else:
        colors[:] = fallback
    return np.clip(colors, 0.0, 1.0)


def build(images, cameras, intrinsics):
    images = np.asarray(images)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    state = _empty_state()
    if images.ndim != 4 or images.shape[-1] != 3:
        raise ValueError('Expected images with shape (V,H,W,3).')
    views, height, width, _ = images.shape
    if cameras.shape != (views, 4, 4) or intrinsics.shape != (views, 3, 3):
        raise ValueError('Camera array shapes do not match images.')

    distances = []
    lower = np.full(3, -np.inf, np.float64)
    upper = np.full(3, np.inf, np.float64)
    foreground_sum = np.zeros(3, np.float64)
    foreground_count = 0
    for image, camera, intrinsic in zip(images, cameras, intrinsics):
        mask = ndi.binary_fill_holes(np.min(image, axis=2) < 235)
        yy, xx = np.nonzero(mask)
        if xx.size == 0:
            return state
        foreground_sum += image[mask].sum(axis=0, dtype=np.float64) / 255.0
        foreground_count += int(xx.size)
        sdf = (ndi.distance_transform_edt(mask)
               - ndi.distance_transform_edt(~mask))
        distances.append(sdf.astype(np.float32))
        u0 = max(0.0, float(xx.min()) - 2.0)
        u1 = min(width - 1.0, float(xx.max()) + 2.0)
        v0 = max(0.0, float(yy.min()) - 2.0)
        v1 = min(height - 1.0, float(yy.max()) + 2.0)
        corners = []
        for depth in (2.0, 6.0):
            for u in (u0, u1):
                for v in (v0, v1):
                    local = np.array([
                        depth * (u - intrinsic[0, 2]) / intrinsic[0, 0],
                        -depth * (v - intrinsic[1, 2]) / intrinsic[1, 1],
                        -depth], dtype=np.float64)
                    corners.append(camera[:3, :3] @ local + camera[:3, 3])
        corners = np.asarray(corners)
        lower = np.maximum(lower, corners.min(axis=0))
        upper = np.minimum(upper, corners.max(axis=0))
    fallback = foreground_sum / max(foreground_count, 1)
    if np.any(upper <= lower):
        return state

    # Two predetermined resolutions; neither pass compares candidate networks.
    coarse_axes = [np.linspace(lower[k], upper[k], n)
                   for k, n in enumerate((65, 65, 145))]
    coarse = _carve(coarse_axes, cameras, intrinsics, distances)
    if np.any(coarse):
        coarse_ids = np.nonzero(coarse)
        for k in range(3):
            step = coarse_axes[k][1] - coarse_axes[k][0]
            lower[k] = max(lower[k], coarse_axes[k][coarse_ids[k].min()] - 2.0*step)
            upper[k] = min(upper[k], coarse_axes[k][coarse_ids[k].max()] + 2.0*step)
    del coarse
    axes = [np.linspace(lower[k], upper[k], n)
            for k, n in enumerate((161, 161, 257))]
    occupied = _carve(axes, cameras, intrinsics, distances)
    if not np.any(occupied):
        return state
    spacing = np.array([a[1] - a[0] for a in axes])
    limits = []
    for k in range(3):
        other = tuple(j for j in range(3) if j != k)
        ids = np.flatnonzero(np.any(occupied, axis=other))
        limits.append((int(ids[0]), int(ids[-1])))
    zlo = axes[2][limits[2][0]] - 0.5*spacing[2]
    zhi = axes[2][limits[2][1]] + 0.5*spacing[2]
    delta = 0.55 * max(spacing[0], spacing[1]) + 1.e-4

    # Support numbers describe each horizontal section in original coordinates.
    nplanes = 16
    angles = np.arange(nplanes, dtype=np.float64) * (2.0*np.pi/nplanes)
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    valid_z = []
    supports = []
    cell_margin = 0.35 * (np.abs(directions[:, 0])*spacing[0]
                          + np.abs(directions[:, 1])*spacing[1])
    for iz in range(len(axes[2])):
        ix, iy = np.nonzero(occupied[:, :, iz])
        if ix.size:
            xy = np.column_stack((axes[0][ix], axes[1][iy]))
            supports.append(np.max(xy @ directions.T, axis=0) + cell_margin)
            valid_z.append(axes[2][iz])
    valid_z = np.asarray(valid_z)
    supports = np.asarray(supports)
    supports = ndi.gaussian_filter1d(supports, 0.65, axis=0, mode='nearest')
    nk = 73
    zknots = np.linspace(zlo, zhi, nk)
    hknots = np.column_stack([
        np.interp(zknots, valid_z, supports[:, j]) for j in range(nplanes)])
    slopes = np.diff(hknots, axis=0) / np.diff(zknots)[:, None]

    # Obtain boundary samples from the same silhouette intersection.
    structure = ndi.generate_binary_structure(3, 1)
    shell = occupied & ~ndi.binary_erosion(occupied, structure=structure, border_value=0)
    surface_indices = np.column_stack(np.nonzero(shell))
    stride = max(1, (len(surface_indices) + 149999) // 150000)
    surface_indices = surface_indices[::stride]
    points = np.column_stack([
        axes[k][surface_indices[:, k]] for k in range(3)])
    del shell, occupied

    # Normals of the explicit section facets; no neural derivatives are used.
    intervals = np.clip(np.searchsorted(zknots, points[:, 2], side='right') - 1, 0, nk-2)
    local_slopes = slopes[intervals]
    local_h = (hknots[intervals]
               + (points[:, 2] - zknots[intervals])[:, None] * local_slopes)
    facet_lengths = np.sqrt(1.0 + local_slopes*local_slopes)
    separation = (local_h - points[:, :2] @ directions.T) / facet_lengths
    facets = np.argmin(separation, axis=1)
    rows = np.arange(len(points))
    normals = np.column_stack((directions[facets, 0], directions[facets, 1],
                               -local_slopes[rows, facets]))
    normals /= np.sqrt(np.sum(normals*normals, axis=1))[:, None]
    bottom_distance = points[:, 2] - zlo
    top_distance = zhi - points[:, 2]
    cap = np.minimum(bottom_distance, top_distance) < separation[rows, facets]
    normals[cap] = 0.0
    normals[cap, 2] = np.where(bottom_distance[cap] <= top_distance[cap], -1.0, 1.0)
    colors = _surface_colors(points, normals, images, cameras, intrinsics,
                             distances, spacing, fallback)

    # Fixed chart nodes receive direct cell means, followed by nearest-cell fill.
    nxchart, nzchart = 6, 17
    xlo = axes[0][limits[0][0]] - 0.5*spacing[0] - delta
    xhi = axes[0][limits[0][1]] + 0.5*spacing[0] + delta
    ycenter = 0.5 * (axes[1][limits[1][0]] + axes[1][limits[1][1]])
    dxchart = (xhi - xlo) / (nxchart-1)
    dzchart = (zhi - zlo) / (nzchart-1)
    ix = np.clip(np.floor((points[:, 0]-xlo)/dxchart + 0.5).astype(np.int64), 0, nxchart-1)
    iz = np.clip(np.floor((points[:, 2]-zlo)/dzchart + 0.5).astype(np.int64), 0, nzchart-1)
    side = (points[:, 1] >= ycenter).astype(np.int64)
    node_count = nxchart*nzchart
    cell = side*node_count + iz*nxchart + ix
    sums = np.zeros((2*node_count, 3), np.float64)
    np.add.at(sums, cell, colors)
    counts = np.bincount(cell, minlength=2*node_count).astype(np.float64)
    chart = np.zeros_like(sums)
    populated = counts > 0
    chart[populated] = sums[populated] / counts[populated, None]
    node_coordinates = np.array([
        (xlo+i*dxchart, zlo+j*dzchart)
        for j in range(nzchart) for i in range(nxchart)], dtype=np.float64)
    for b in range(2):
        offset = b*node_count
        good = np.flatnonzero(populated[offset:offset+node_count])
        missing = np.flatnonzero(~populated[offset:offset+node_count])
        if good.size and missing.size:
            nearest = cKDTree(node_coordinates[good]).query(node_coordinates[missing], k=1)[1]
            chart[offset+missing] = chart[offset+good[nearest]]
        elif not good.size:
            chart[offset:offset+node_count] = colors.mean(axis=0)
    chart = np.clip(chart.reshape(2, node_count, 3), 0.004, 0.996)
    chart_logits = np.log(chart / (1.0-chart))
    base_color = np.clip(colors.mean(axis=0), 0.004, 0.996)
    base_logits = np.log(base_color / (1.0-base_color))
    contrast = chart_logits - base_logits[None, None, :]
    gate_bound = float(np.max(np.abs(contrast)) + 0.5)

    w0 = state['pts_linears.0.weight']
    b0 = state['pts_linears.0.bias']
    w1 = state['pts_linears.1.weight']
    b1 = state['pts_linears.1.bias']
    w2 = state['pts_linears.2.weight']
    b2 = state['pts_linears.2.bias']
    w3 = state['pts_linears.3.weight']
    cursor = 0

    def first(coefficients, bias):
        nonlocal cursor
        if cursor >= 128:
            raise ValueError('Analytic construction exceeded first-layer width.')
        index = cursor
        cursor += 1
        # The first three position channels are XYZ/10.
        w0[index, :3] = 10.0*np.asarray(coefficients, dtype=np.float64)
        b0[index] = bias
        return index

    shift = float(max(8.0, np.max(np.abs(np.r_[lower, upper])) + 2.0))
    rawx = first((1.0, 0.0, 0.0), shift)
    rawy = first((0.0, 1.0, 0.0), shift)
    first((0.0, 0.0, 1.0), shift)
    geometry_hinges = [first((0.0, 0.0, 1.0), -z) for z in zknots]
    bottom_hinge = first((0.0, 0.0, -1.0), zlo)
    xhinges = [first((1.0/dxchart, 0.0, 0.0), -xlo/dxchart-i)
               for i in range(nxchart)]
    zhinges = [first((0.0, 0.0, 1.0/dzchart), -zlo/dzchart-j)
               for j in range(nzchart)]
    diagonal = {}
    for k in range(-(nzchart-1), nxchart):
        diagonal[k] = first((1.0/dxchart, 0.0, -1.0/dzchart),
                            -xlo/dxchart + zlo/dzchart - k)
    transition = max(1.5*spacing[1], 1.e-3)
    gate_a = first((0.0, 1.0/transition, 0.0), -ycenter/transition + 0.5)
    gate_b = first((0.0, 1.0/transition, 0.0), -ycenter/transition - 0.5)

    # Constant extrapolation plus the exact hinge expansion of linear interpolation.
    for j in range(nplanes):
        coefficients = np.empty(nk, np.float64)
        coefficients[0] = slopes[0, j]
        coefficients[1:-1] = slopes[1:, j] - slopes[:-1, j]
        coefficients[-1] = -slopes[-1, j]
        w1[j, rawx] = directions[j, 0]
        w1[j, rawy] = directions[j, 1]
        w1[j, geometry_hinges] = -coefficients
        b1[j] = -hknots[0, j] - shift*np.sum(directions[j])
    w1[nplanes, bottom_hinge] = 1.0
    w1[nplanes+1, geometry_hinges[-1]] = 1.0
    hats_start = nplanes+2
    # A triangular-grid nodal hat is ReLU(1+a-ReLU(a)-ReLU(b)-ReLU(a-b)).
    # These hats partition unity inside the chart rectangle.
    for j in range(nzchart):
        for i in range(nxchart):
            row = hats_start + j*nxchart + i
            w1[row, rawx] = 1.0/dxchart
            w1[row, xhinges[i]] = -1.0
            w1[row, zhinges[j]] = -1.0
            w1[row, diagonal[i-j]] = -1.0
            b1[row] = 1.0 - (xlo+shift)/dxchart - i
    gate_row = hats_start+node_count
    w1[gate_row, gate_a] = 1.0
    w1[gate_row, gate_b] = -1.0

    # Compact support: all half-space violations are nonnegative.
    w2[0, :nplanes+2] = -1.0
    b2[0] = delta
    hats = slice(hats_start, hats_start+node_count)
    for side_index in range(2):
        for channel in range(3):
            positive = 1 + side_index*6 + channel*2
            negative = positive+1
            w2[positive, hats] = contrast[side_index, :, channel]
            w2[negative, hats] = -contrast[side_index, :, channel]
            if side_index == 0:
                w2[positive, gate_row] = -gate_bound
                w2[negative, gate_row] = -gate_bound
            else:
                w2[positive, gate_row] = gate_bound
                w2[negative, gate_row] = gate_bound
                b2[positive] = -gate_bound
                b2[negative] = -gate_bound
    for j in range(13):
        w3[j, j] = 1.0
    state['alpha_linear.weight'][0, 0] = 260.0/delta

    # Carry signed color contrasts through nonnegative channels to the final logits.
    feature = state['feature_linear.weight']
    feature_bias = state['feature_linear.bias']
    feature_bias[:3] = base_logits+16.0
    for channel in range(3):
        for side_index in range(2):
            positive = 1 + side_index*6 + channel*2
            feature[channel, positive] = 1.0
            feature[channel, positive+1] = -1.0
        state['views_linears.0.weight'][channel, channel] = 1.0
        state['rgb_linear.weight'][channel, channel] = 1.0
        state['rgb_linear.bias'][channel] = -16.0
    # Direction channels and unused positional frequencies remain zero-weighted.
    assert sum(value.size for value in state.values()) == 84548
    return state
