import numpy as np
from scipy import ndimage as ndi


def _state():
    out = {}
    for i, n in enumerate((63, 128, 128, 128)):
        out['pts_linears.%d.weight' % i] = np.zeros((128, n), np.float32)
        out['pts_linears.%d.bias' % i] = np.zeros(128, np.float32)
    for name, shape in (
        ('alpha_linear', (1, 128)),
        ('feature_linear', (128, 128)),
        ('views_linears.0', (64, 155)),
        ('rgb_linear', (3, 64)),
    ):
        out[name + '.weight'] = np.zeros(shape, np.float32)
        out[name + '.bias'] = np.zeros(shape[0], np.float32)
    return out


def _foreground(images, cameras):
    masks = []
    samples = []
    structure = ndi.generate_binary_structure(2, 1)
    for im, cam in zip(images, cameras):
        border = np.concatenate((im[:3].reshape(-1, 3),
                                 im[-3:].reshape(-1, 3),
                                 im[:, :3].reshape(-1, 3),
                                 im[:, -3:].reshape(-1, 3)))
        bg = np.median(border, axis=0)
        delta = np.max(np.abs(im.astype(np.float32) - bg), axis=2)
        m = ndi.binary_closing(delta > 8.0, structure=structure)
        yy, xx = np.nonzero(m)
        if len(yy) == 0:
            masks.append(m)
            continue
        row_count = m.sum(axis=1)
        broad = np.flatnonzero(row_count > 0.65 * row_count.max())
        broad_top = int(broad[0]) if len(broad) else int(yy.min())
        holes, nh = ndi.label(~m)
        boundary = np.unique(np.concatenate((holes[0], holes[-1],
                                              holes[:, 0], holes[:, -1])))
        sizes = np.bincount(holes.ravel())
        white_background = float(np.mean(bg)) > 200.0
        low_elevation = abs(float(cam[2, 2])) < 0.55
        for label in range(1, nh + 1):
            if np.any(boundary == label):
                continue
            fill = sizes[label] <= 64
            if white_background:
                hy, hx = np.nonzero(holes == label)
                opening = (low_elevation and len(hy) >= 64
                           and float(np.mean(hy)) < broad_top + 2)
                fill = not opening
            if fill:
                m[holes == label] = True
        lab, nc = ndi.label(m)
        counts = np.bincount(lab.ravel())
        keep = counts >= 12
        keep[0] = False
        m = keep[lab]
        pixels = im[m]
        if len(pixels):
            samples.append(pixels[::max(1, len(pixels) // 1024)].astype(np.float64) / 255.0)
        masks.append(m)
    if samples:
        fallback = np.median(np.concatenate(samples), axis=0)
    else:
        fallback = np.median(images.reshape(-1, 3)[::101], axis=0) / 255.0
    return np.asarray(masks, dtype=bool), np.clip(fallback, 0.015, 0.985)


def _project(points, camera, intrinsic):
    # Row-vector equivalent of R.T @ (world_point - translation).
    pc = (points - camera[:3, 3]) @ camera[:3, :3]
    depth = -pc[:, 2]
    divisor = np.maximum(depth, 1.e-10)
    u = intrinsic[0, 0] * pc[:, 0] / divisor + intrinsic[0, 2]
    v = -intrinsic[1, 1] * pc[:, 1] / divisor + intrinsic[1, 2]
    return u, v, depth


def _bounds(masks, cameras, intrinsics):
    lows, highs = [], []
    for mask, cam, k in zip(masks, cameras, intrinsics):
        ys, xs = np.nonzero(mask)
        if not len(xs):
            continue
        corners = []
        for depth in (2.0, 6.0):
            for u in (float(xs.min()) - 2.0, float(xs.max()) + 2.0):
                for v in (float(ys.min()) - 2.0, float(ys.max()) + 2.0):
                    corners.append((depth * (u - k[0, 2]) / k[0, 0],
                                    -depth * (v - k[1, 2]) / k[1, 1],
                                    -depth))
        world = np.asarray(corners) @ cam[:3, :3].T + cam[:3, 3]
        lows.append(world.min(axis=0))
        highs.append(world.max(axis=0))
    if not lows:
        return None
    lo = np.max(lows, axis=0)
    hi = np.min(highs, axis=0)
    if np.any(hi <= lo):
        return None
    return lo, hi


def _carve(masks, cameras, intrinsics, lo, hi, resolution):
    step = (hi - lo) / resolution
    axes = [lo[j] + (np.arange(resolution) + 0.5) * step[j] for j in range(3)]
    points = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1, 3)
    active = np.arange(len(points))
    misses = np.zeros(len(points), np.uint8)
    allowance = 1 if len(masks) >= 24 else 0
    h, w = masks.shape[1:]
    for mask, cam, k in zip(masks, cameras, intrinsics):
        if not len(active):
            break
        u, v, depth = _project(points[active], cam, k)
        ix = np.rint(np.clip(u, -1, w)).astype(np.int32)
        iy = np.rint(np.clip(v, -1, h)).astype(np.int32)
        inside = ((ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
                  & (depth >= 2.0) & (depth <= 6.0))
        accepted = np.zeros(len(active), bool)
        accepted[inside] = mask[iy[inside], ix[inside]]
        misses = misses + (~accepted).astype(np.uint8)
        keep = misses <= allowance
        active = active[keep]
        misses = misses[keep]
    occupied = np.zeros(resolution ** 3, bool)
    occupied[active] = True
    return occupied.reshape((resolution,) * 3), axes, step


def _observations(occupied, axes, step, images, masks, cameras, intrinsics, fallback):
    shell = occupied & ~ndi.binary_erosion(occupied)
    index = np.argwhere(shell)
    points = np.column_stack([axes[j][index[:, j]] for j in range(3)])
    smooth = ndi.gaussian_filter(occupied.astype(np.float32), 1.0)
    gradient = np.gradient(smooth, float(step[0]), float(step[1]), float(step[2]))
    normals = -np.column_stack([g[tuple(index.T)] for g in gradient]).astype(np.float64)
    normals /= np.maximum(np.sqrt(np.sum(normals * normals, axis=1, keepdims=True)), 1.e-12)
    total = np.zeros((len(points), 3), np.float64)
    weight = np.zeros(len(points), np.float64)
    h, w = images.shape[1:3]
    tolerance = 2.25 * float(np.max(step))
    for im, mask, cam, k in zip(images, masks, cameras, intrinsics):
        u, v, depth = _project(points, cam, k)
        ix = np.rint(np.clip(u, -1, w)).astype(np.int32)
        iy = np.rint(np.clip(v, -1, h)).astype(np.int32)
        inside = ((ix >= 1) & (ix < w - 1) & (iy >= 1) & (iy < h - 1)
                  & (depth > 0.0))
        ids = np.flatnonzero(inside)
        if not len(ids):
            continue
        depth_buffer = np.full(h * w, np.inf, np.float64)
        np.minimum.at(depth_buffer, iy[ids] * w + ix[ids], depth[ids])
        depth_buffer = ndi.minimum_filter(depth_buffer.reshape(h, w), size=3,
                                          mode='constant', cval=np.inf)
        toward_camera = cam[:3, 3] - points[ids]
        toward_camera /= np.maximum(np.sqrt(np.sum(toward_camera ** 2, axis=1, keepdims=True)), 1.e-12)
        facing = np.sum(normals[ids] * toward_camera, axis=1)
        interior = ndi.binary_erosion(mask)
        visible = ((depth[ids] <= depth_buffer[iy[ids], ix[ids]] + tolerance)
                   & (facing > 0.12) & interior[iy[ids], ix[ids]])
        face = facing[visible]
        ids = ids[visible]
        if not len(ids):
            continue
        x0 = np.floor(u[ids]).astype(np.int32)
        y0 = np.floor(v[ids]).astype(np.int32)
        x0 = np.clip(x0, 0, w - 2)
        y0 = np.clip(y0, 0, h - 2)
        a = np.clip(u[ids] - x0, 0.0, 1.0)[:, None]
        b = np.clip(v[ids] - y0, 0.0, 1.0)[:, None]
        color = ((1-a)*(1-b)*im[y0, x0].astype(np.float64)
                 + a*(1-b)*im[y0, x0+1].astype(np.float64)
                 + (1-a)*b*im[y0+1, x0].astype(np.float64)
                 + a*b*im[y0+1, x0+1].astype(np.float64)) / 255.0
        usable = np.min(color, axis=1) < 0.985
        ids, color, face = ids[usable], color[usable], face[usable]
        ww = face * face
        total[ids] += ww[:, None] * color
        weight[ids] += ww
    colors = np.tile(fallback, (len(points), 1))
    seen = weight > 1.e-8
    colors[seen] = total[seen] / weight[seen, None]
    return index, points, colors, seen


def _sections(occupied, axes, step, start, stop, count, upper,
              surface_index, surface_points, colors, seen, fallback):
    result = []
    if stop <= start + 0.1 * step[2]:
        return result
    boundaries = np.linspace(start, stop, count + 1)
    for lo, hi in zip(boundaries[:-1], boundaries[1:]):
        zs = np.flatnonzero((axes[2] >= lo) & (axes[2] < hi))
        if not len(zs):
            continue
        footprint = np.any(occupied[:, :, zs], axis=2)
        labels, number = ndi.label(footprint, structure=np.ones((3, 3), bool))
        sizes = np.bincount(labels.ravel())
        order = np.argsort(-sizes[1:], kind='stable')[:3] + 1
        for label in order:
            if sizes[label] < 3:
                continue
            component = labels == label
            ij = np.argwhere(component)
            x0 = axes[0][ij[:, 0].min()] - 0.5 * step[0]
            x1 = axes[0][ij[:, 0].max()] + 0.5 * step[0]
            y0 = axes[1][ij[:, 1].min()] - 0.5 * step[1]
            y1 = axes[1][ij[:, 1].max()] + 0.5 * step[1]
            rx, ry = 0.5 * (x1-x0), 0.5 * (y1-y0)
            area = float(sizes[label]) * step[0] * step[1]
            expansion = np.clip(np.sqrt(area / max(np.pi*rx*ry, 1.e-12)), 0.92, 1.12)
            rx, ry = rx * expansion, ry * expansion
            present = np.any(occupied[:, :, zs] & component[:, :, None], axis=(0, 1))
            zz = zs[present]
            if not len(zz):
                continue
            z0 = max(lo, axes[2][zz[0]] - 0.5*step[2])
            z1 = min(hi, axes[2][zz[-1]] + 0.5*step[2])
            members = (seen & (surface_points[:, 2] >= z0-step[2]*0.25)
                       & (surface_points[:, 2] <= z1+step[2]*0.25)
                       & component[surface_index[:, 0], surface_index[:, 1]])
            col = np.median(colors[members], axis=0) if np.any(members) else fallback
            result.append((0.5*(x0+x1), 0.5*(y0+y1), rx, ry, z0, z1, upper, col))
    return result


def _color_edges(index, points, colors, seen, theta_index, axes,
                 center, aspect, nodes, radius, bulk_lo, bulk_hi, scene_lo):
    nz, na = len(axes[2]), 16
    rr = ((points[:, 0]-center[0])/aspect[0])**2 + ((points[:, 1]-center[1])/aspect[1])**2
    local_radius = np.interp(points[:, 2], nodes, radius)
    lateral = seen & (rr > (0.70*local_radius)**2)
    address = index[lateral, 2]*na + theta_index[lateral]
    counts = np.bincount(address, minlength=nz*na).reshape(nz, na)
    traces = np.zeros((nz, na, 3), np.float64)
    for c in range(3):
        sums = np.bincount(address, weights=colors[lateral, c], minlength=nz*na).reshape(nz, na)
        for a in range(na):
            rows = np.flatnonzero(counts[:, a] > 0)
            if len(rows):
                values = sums[rows, a] / counts[rows, a]
                traces[:, a, c] = np.interp(np.arange(nz), rows, values)
            else:
                traces[:, a, c] = np.median(colors[seen, c]) if np.any(seen) else 0.5
    traces = ndi.gaussian_filter1d(traces, 0.7, axis=0, mode='nearest')
    change = np.mean(np.abs(np.diff(traces, axis=0)), axis=(1, 2))
    mid = 0.5*(axes[2][:-1]+axes[2][1:])
    height = bulk_hi-bulk_lo
    allowed = ((mid > bulk_lo+0.035*height) & (mid < bulk_hi-0.015*height))
    peaks = np.flatnonzero(allowed & (change > 1.e-5)
                           & (change >= ndi.maximum_filter1d(change, 3, mode='nearest')))
    if len(peaks) >= 4:
        selected = peaks[np.argsort(-change[peaks], kind='stable')[:4]]
        internal = np.sort(mid[selected])
    else:
        internal = np.linspace(bulk_lo, bulk_hi, 6)[1:-1]
    return np.concatenate(([scene_lo], internal, [bulk_hi]))


def _logit(color):
    p = np.clip(color, 0.015, 0.985)
    return np.log(p) - np.log1p(-p)


def build(images, cameras, intrinsics):
    images = np.asarray(images)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    if images.ndim != 4 or images.shape[-1] != 3 or len(images) == 0:
        raise ValueError('Expected nonempty V,H,W,3 images')
    if cameras.shape != (len(images), 4, 4) or intrinsics.shape != (len(images), 3, 3):
        raise ValueError('Camera or intrinsic shape mismatch')
    out = _state()
    masks, fallback = _foreground(images, cameras)
    bounds = _bounds(masks, cameras, intrinsics)
    if bounds is None:
        return out
    original_lo, original_hi = bounds
    carving_masks = np.asarray([ndi.binary_dilation(m) for m in masks])
    coarse, coarse_axes, coarse_step = _carve(carving_masks, cameras, intrinsics,
                                              original_lo, original_hi, 48)
    ci = np.argwhere(coarse)
    if not len(ci):
        return out
    lo = np.maximum(original_lo, [coarse_axes[j][ci[:, j].min()]-2*coarse_step[j] for j in range(3)])
    hi = np.minimum(original_hi, [coarse_axes[j][ci[:, j].max()]+2*coarse_step[j] for j in range(3)])
    occupied, axes, step = _carve(carving_masks, cameras, intrinsics, lo, hi, 144)
    lab, number = ndi.label(occupied, structure=np.ones((3, 3, 3), bool))
    sizes = np.bincount(lab.ravel())
    keep = sizes >= 8
    keep[0] = False
    occupied = keep[lab]
    oi = np.argwhere(occupied)
    if not len(oi):
        return out
    index, points, colors, seen = _observations(occupied, axes, step, images, masks,
                                               cameras, intrinsics, fallback)
    area = occupied.sum(axis=(0, 1)).astype(np.float64)*step[0]*step[1]
    peak = int(np.argmax(area))
    first, last = peak, peak
    while first > 0 and area[first-1] >= 0.08*area[peak]:
        first -= 1
    while last+1 < len(area) and area[last+1] >= 0.20*area[peak]:
        last += 1
    bulk_lo = float(axes[2][first]-0.5*step[2])
    bulk_hi = float(axes[2][last]+0.5*step[2])
    scene_lo = float(axes[2][oi[:, 2].min()]-0.5*step[2])
    scene_hi = float(axes[2][oi[:, 2].max()]+0.5*step[2])
    core = np.flatnonzero((area >= 0.70*area[peak])
                          & (np.arange(len(area)) >= first) & (np.arange(len(area)) <= last))
    xy_weight = occupied[:, :, core].sum(axis=2).astype(np.float64)
    wx, wy = xy_weight.sum(axis=1), xy_weight.sum(axis=0)
    mass = float(xy_weight.sum())
    cx = float(np.sum(wx*axes[0])/mass)
    cy = float(np.sum(wy*axes[1])/mass)
    vx = float(np.sum(wx*(axes[0]-cx)**2)/mass)
    vy = float(np.sum(wy*(axes[1]-cy)**2)/mass)
    sx = float(np.clip((max(vx, 1.e-10)/max(vy, 1.e-10))**0.25, 0.65, 1.55))
    sy = 1.0/sx
    nodes = np.linspace(bulk_lo, bulk_hi, 12)
    smooth_area = ndi.gaussian_filter1d(area[first:last+1], 0.7, mode='nearest')
    radius = np.sqrt(np.maximum(np.interp(nodes, axes[2][first:last+1], smooth_area), 1.e-10)/np.pi)
    base_members = seen & (points[:, 2] <= bulk_hi)
    base_color = np.median(colors[base_members], axis=0) if np.any(base_members) else fallback
    upper_fallback_members = seen & (points[:, 2] > bulk_hi)
    upper_fallback = np.median(colors[upper_fallback_members], axis=0) if np.any(upper_fallback_members) else base_color
    sections = _sections(occupied, axes, step, bulk_hi, scene_hi, 6, True,
                         index, points, colors, seen, upper_fallback)
    sections += _sections(occupied, axes, step, scene_lo, bulk_lo, 1, False,
                          index, points, colors, seen, base_color)
    theta = np.arctan2(points[:, 1]-cy, points[:, 0]-cx)
    theta_index = np.clip(np.floor((theta+np.pi)*(16.0/(2*np.pi))).astype(np.int32), 0, 15)
    edges = _color_edges(index, points, colors, seen, theta_index, axes,
                        (cx, cy), (sx, sy), nodes, radius, bulk_lo, bulk_hi, scene_lo)
    row_index = np.searchsorted(edges, points[:, 2], side='right')-1
    body_observed = seen & (row_index >= 0) & (row_index < 5)
    cell_colors = np.zeros((5, 16, 3), np.float64)
    for a in range(16):
        angular = body_observed & (theta_index == a)
        angular_color = np.median(colors[angular], axis=0) if np.any(angular) else base_color
        for z in range(5):
            members = angular & (row_index == z)
            if np.any(members):
                cell_colors[z, a] = 0.7*np.median(colors[members], axis=0) + 0.3*np.mean(colors[members], axis=0)
            else:
                cell_colors[z, a] = angular_color

    w0, b0 = out['pts_linears.0.weight'], out['pts_linears.0.bias']
    w1, b1 = out['pts_linears.1.weight'], out['pts_linears.1.bias']
    w2, b2 = out['pts_linears.2.weight'], out['pts_linears.2.bias']
    w3, b3 = out['pts_linears.3.weight'], out['pts_linears.3.bias']
    first_cursor = 0

    def first_unit(coefficients, bias):
        nonlocal first_cursor
        j = first_cursor
        first_cursor += 1
        if first_cursor > 128:
            raise ValueError('Analytic construction exceeds first-layer width')
        w0[j] = coefficients
        b0[j] = bias
        return j

    def linear_world(vector, bias):
        coefficients = np.zeros(63, np.float64)
        coefficients[:3] = 10.0*np.asarray(vector)
        return first_unit(coefficients, bias)

    def radial(x, y, ax, ay):
        # Frequency 8 in q=XYZ/10 is physical frequency 0.8.
        coefficients = np.zeros(63, np.float64)
        coefficients[21] = -ax*np.sin(0.8*x)
        coefficients[22] = -ay*np.sin(0.8*y)
        coefficients[24] = -ax*np.cos(0.8*x)
        coefficients[25] = -ay*np.cos(0.8*y)
        return first_unit(coefficients, ax+ay)

    geo_epsilon = max(0.18*float(step[2]), 0.0015*float(np.max(hi-lo)))
    body_radial = radial(cx, cy, 1.0/(sx*sx), 1.0/(sy*sy))
    angles = np.arange(32)*(2*np.pi/32)
    levels = np.mean((1-np.cos(0.8*radius[:, None]*sx*np.cos(angles)))/(sx*sx)
                     + (1-np.cos(0.8*radius[:, None]*sy*np.sin(angles)))/(sy*sy), axis=1)
    reference = max(float(np.max(levels)), 1.e-6)
    slopes = np.diff(levels)/np.diff(nodes)
    w1[0, body_radial] = -1.0/reference
    b1[0] = levels[0]/reference
    for j in range(len(nodes)-1):
        hinge = linear_world((0, 0, 1), -nodes[j])
        coefficient = slopes[j] if j == 0 else slopes[j]-slopes[j-1]
        w1[0, hinge] = coefficient/reference
    lower = linear_world((0, 0, -1), bulk_lo)
    upper = linear_world((0, 0, 1), -bulk_hi)
    w1[0, lower] = -1.0/geo_epsilon
    w1[0, upper] = -1.0/geo_epsilon
    geometry = [0]
    upper_colors = []
    second_cursor = 1
    for x, y, rx, ry, z0, z1, is_upper, color in sections:
        ax = 1.0/max(1-np.cos(0.8*rx), 1.e-8)
        ay = 1.0/max(1-np.cos(0.8*ry), 1.e-8)
        r = radial(x, y, ax, ay)
        low = linear_world((0, 0, -1), z0)
        high = linear_world((0, 0, 1), -z1)
        g = second_cursor
        second_cursor += 1
        w1[g, r] = -1.0
        w1[g, low] = -1.0/geo_epsilon
        w1[g, high] = -1.0/geo_epsilon
        b1[g] = 1.0
        geometry.append(g)
        if is_upper:
            upper_colors.append((g, color))

    angular_epsilon = max(0.0025*float(np.max(radius)), 1.e-5)
    vertical_epsilon = max(0.0025*(bulk_hi-bulk_lo), 1.e-5)
    positive, negative = [], []
    for a in range(16):
        angle = -np.pi+a*(2*np.pi/16)
        nx, ny = -np.sin(angle), np.cos(angle)
        offset = nx*cx+ny*cy
        positive.append(linear_world((nx, ny, 0), -offset+0.5*angular_epsilon))
        negative.append(linear_world((-nx, -ny, 0), offset+0.5*angular_epsilon))
    lower_planes, upper_planes = [], []
    for z in edges:
        lower_planes.append(linear_world((0, 0, -1), z+0.5*vertical_epsilon))
        upper_planes.append(linear_world((0, 0, 1), -z+0.5*vertical_epsilon))
    cells = []
    for z in range(5):
        for a in range(16):
            cell = second_cursor
            second_cursor += 1
            w1[cell, negative[a]] = -1.0/angular_epsilon
            w1[cell, positive[(a+1) % 16]] = -1.0/angular_epsilon
            w1[cell, lower_planes[z]] = -1.0/vertical_epsilon
            w1[cell, upper_planes[z+1]] = -1.0/vertical_epsilon
            b1[cell] = 1.0
            cells.append((cell, cell_colors[z, a]))
    if second_cursor > 128:
        raise ValueError('Analytic construction exceeds second-layer width')

    w2[0, geometry] = 1.0
    base_logit = _logit(base_color)
    color_offset = 32.0
    b2[1:4] = color_offset+base_logit
    for cell, color in cells:
        w2[1:4, cell] = _logit(color)-base_logit
    w3[0, 0] = 1.0
    for channel in range(3):
        w3[1+channel, 1+channel] = 1.0
    cursor = 4
    for g, color in upper_colors:
        # ReLU(128*g)-ReLU(128*g-1) is a bounded interior gate.
        a, b = cursor, cursor+1
        cursor += 2
        w2[a, g] = 128.0
        w2[b, g] = 128.0
        b2[b] = -1.0
        correction = _logit(color)-base_logit
        w3[1:4, a] = correction
        w3[1:4, b] = -correction
    out['alpha_linear.weight'][0, 0] = 9000.0
    for channel in range(3):
        out['feature_linear.weight'][channel, channel+1] = 1.0
        out['views_linears.0.weight'][channel, channel] = 1.0
        out['rgb_linear.weight'][channel, channel] = 1.0
    out['rgb_linear.bias'][:] = -color_offset
    return out
