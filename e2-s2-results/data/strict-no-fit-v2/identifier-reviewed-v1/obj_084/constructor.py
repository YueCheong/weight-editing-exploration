import numpy as np
from scipy import ndimage as ndi
import math


def _empty_weights():
    out = {}
    for i, ni in enumerate((63, 128, 128, 128)):
        out['pts_linears.%d.weight' % i] = np.zeros((128, ni), np.float32)
        out['pts_linears.%d.bias' % i] = np.zeros(128, np.float32)
    for name, no, ni in (('alpha_linear', 1, 128),
                         ('feature_linear', 128, 128),
                         ('views_linears.0', 64, 155),
                         ('rgb_linear', 3, 64)):
        out[name + '.weight'] = np.zeros((no, ni), np.float32)
        out[name + '.bias'] = np.zeros(no, np.float32)
    return out


def _logit(x):
    x = np.clip(np.asarray(x, np.float64), 0.025, 0.975)
    return np.log(x / (1.0 - x))


def _project(p, camera, intrinsic):
    # Row-vector equivalent of R.T @ (point - translation).
    pc = (p - camera[:3, 3]) @ camera[:3, :3]
    depth = -pc[:, 2]
    den = np.maximum(depth, 1.e-9)
    u = intrinsic[0, 0] * pc[:, 0] / den + intrinsic[0, 2]
    v = intrinsic[1, 2] - intrinsic[1, 1] * pc[:, 1] / den
    return u, v, depth


def _bilinear(im, u, v):
    h, w = im.shape[:2]
    u = np.clip(u, 0, w - 1.000001)
    v = np.clip(v, 0, h - 1.000001)
    x = np.floor(u).astype(np.int64)
    y = np.floor(v).astype(np.int64)
    a = (u - x)[:, None]
    b = (v - y)[:, None]
    return ((1-a)*(1-b)*im[y, x].astype(np.float64)
            + a*(1-b)*im[y, x+1].astype(np.float64)
            + (1-a)*b*im[y+1, x].astype(np.float64)
            + a*b*im[y+1, x+1].astype(np.float64)) / 255.0


def _silhouettes(images):
    result = []
    for im in images:
        corners = np.concatenate((im[:8, :8].reshape(-1, 3),
                                  im[:8, -8:].reshape(-1, 3),
                                  im[-8:, :8].reshape(-1, 3),
                                  im[-8:, -8:].reshape(-1, 3)), axis=0)
        background = np.median(corners, axis=0)
        mask = np.max(np.abs(im.astype(np.float32) - background), axis=2) > 12
        mask = ndi.binary_closing(mask, structure=np.ones((3, 3), bool))
        labels, number = ndi.label(mask)
        if number:
            counts = np.bincount(labels.ravel())
            counts[0] = 0
            mask = labels == int(np.argmax(counts))
            mask = ndi.binary_fill_holes(mask)
        result.append(mask)
    return np.asarray(result, bool)


def _camera_bounds(masks, cameras, intrinsics):
    lo = np.full(3, -np.inf)
    hi = np.full(3, np.inf)
    for mask, camera, intrinsic in zip(masks, cameras, intrinsics):
        yy, xx = np.nonzero(mask)
        if not len(xx):
            continue
        corners = []
        for depth in (2.0, 6.0):
            for u in (float(xx.min()-2), float(xx.max()+2)):
                for v in (float(yy.min()-2), float(yy.max()+2)):
                    direction = np.array([(u-intrinsic[0, 2])/intrinsic[0, 0],
                                          -(v-intrinsic[1, 2])/intrinsic[1, 1],
                                          -1.0])
                    corners.append(camera[:3, 3] + depth * (camera[:3, :3] @ direction))
        corners = np.asarray(corners)
        lo = np.maximum(lo, corners.min(axis=0))
        hi = np.minimum(hi, corners.max(axis=0))
    return lo, hi


def _hull(lo, hi, n, masks, cameras, intrinsics):
    axes = tuple(np.linspace(lo[k], hi[k], n) for k in range(3))
    active = np.arange(n*n*n, dtype=np.int32)
    misses = np.zeros(len(active), np.uint8)
    allowed_misses = 1 if len(masks) >= 64 else 0
    for mask, camera, intrinsic in zip(masks, cameras, intrinsics):
        if not np.any(mask):
            continue
        expanded = ndi.maximum_filter(mask.astype(np.uint8), size=3) > 0
        good = np.zeros(len(active), bool)
        for start in range(0, len(active), 65536):
            end = min(start + 65536, len(active))
            ids = active[start:end]
            p = np.column_stack((axes[0][ids // (n*n)],
                                 axes[1][(ids // n) % n],
                                 axes[2][ids % n]))
            u, v, depth = _project(p, camera, intrinsic)
            x = np.rint(u).astype(np.int64)
            y = np.rint(v).astype(np.int64)
            valid = ((depth >= 2.0) & (depth <= 6.0) &
                     (x >= 0) & (x < mask.shape[1]) &
                     (y >= 0) & (y < mask.shape[0]))
            selected = np.flatnonzero(valid)
            good[start + selected] = expanded[y[selected], x[selected]]
        misses += (~good).astype(np.uint8)
        keep = misses <= allowed_misses
        active = active[keep]
        misses = misses[keep]
        if not len(active):
            break
    occupied = np.zeros(n*n*n, bool)
    occupied[active] = True
    return occupied.reshape(n, n, n), axes


def _geometry(occupied, axes):
    xs, ys, zs = axes
    dx, dy, dz = (a[1] - a[0] for a in axes)
    area = occupied.sum(axis=(0, 1)).astype(np.float64)
    peak = int(np.argmax(area))
    broad = area >= 0.45 * area[peak]
    labels, _ = ndi.label(broad)
    levels = np.flatnonzero(labels == labels[peak])
    zbase = float(zs[levels[0]] - 0.5*dz)
    footprint = occupied[:, :, peak]
    ix, iy = np.nonzero(footprint)
    cx = 0.5 * (xs[ix.min()] + xs[ix.max()])
    cy = 0.5 * (ys[iy.min()] + ys[iy.max()])
    rx = max(0.5*(xs[ix.max()] - xs[ix.min()] + dx), 3*dx)
    ry = max(0.5*(ys[iy.max()] - ys[iy.min()] + dy), 3*dy)
    xx, yy = np.meshgrid(xs, ys, indexing='ij')
    radial = ((xx-cx)/rx)**2 + ((yy-cy)/ry)**2
    valid = occupied.any(axis=2)
    last = len(zs)-1-np.argmax(occupied[:, :, ::-1], axis=2)
    upper = zs[last] + 0.5*dz
    inner = valid & (radial < 0.15)
    ring = valid & (radial > 0.62) & (radial < 0.80)
    if np.any(inner) and np.any(ring):
        s0 = float(np.median(radial[inner]))
        s1 = float(np.median(radial[ring]))
        h0 = float(np.median(upper[inner]))
        h1 = float(np.median(upper[ring]))
        # Fixed interpolation between two measured envelope statistics.
        dome = float(np.clip((h0-h1)/max(s1-s0, 0.1), 0.0, 0.12*min(rx, ry)))
        ztop = h0 + dome*s0
    else:
        dome = 0.0
        ztop = float(zs[levels[-1]] + 0.5*dz)
    ztop = max(ztop, zbase + 4*dz)
    thickness = ztop-zbase
    k = int(np.clip(np.rint((zbase+0.12*thickness-zs[0])/dz), 0, len(zs)-1))
    base_ratio = float(np.clip(np.mean(area[max(0, k-1):min(len(zs), k+2)]) / area[peak], 0.70, 1.0))
    taper = (1.0-base_ratio) / max(0.60*thickness, dz)
    oz = np.flatnonzero(area > 0)
    zfoot = float(zs[oz[0]] - 0.5*dz)
    leg_height = max(zbase-zfoot, 6*dz)
    slab = (zs >= zfoot+0.28*leg_height) & (zs <= zfoot+0.40*leg_height)
    if not np.any(slab):
        slab[np.argmin(np.abs(zs-(zfoot+0.34*leg_height)))] = True
    seed_mask = occupied[:, :, slab].any(axis=2)
    lab, count = ndi.label(seed_mask, structure=np.ones((3, 3), bool))
    components = []
    for ident in range(1, count+1):
        ii, jj = np.nonzero(lab == ident)
        if len(ii):
            components.append((len(ii), np.array([xs[ii].mean(), ys[jj].mean()])))
    components.sort(key=lambda pair: -pair[0])
    seeds = [pair[1] for pair in components[:4]]
    seeds.sort(key=lambda p: math.atan2(p[1]-cy, p[0]-cx))
    legs = []
    if seeds:
        inds = np.nonzero(occupied & (zs[None, None, :] < zbase-0.12*leg_height))
        points = np.column_stack((xs[inds[0]], ys[inds[1]], zs[inds[2]]))
        seeds = np.asarray(seeds)
        distances = ((points[:, None, :2]-seeds[None, :, :])**2).sum(axis=2)
        assignment = np.argmin(distances, axis=1)
        for ident in range(len(seeds)):
            p = points[assignment == ident]
            if len(p) < 8:
                continue
            statistics = []
            for fraction in (0.20, 0.67):
                q = p[np.abs(p[:, 2]-(zfoot+fraction*leg_height)) <= 0.075*leg_height]
                if len(q) < 4:
                    threshold = np.quantile(p[:, 2], 0.5)
                    q = p[p[:, 2] <= threshold] if fraction < 0.5 else p[p[:, 2] >= threshold]
                center = q[:, :2].mean(axis=0)
                height = float(q[:, 2].mean())
                slices = max(1, len(np.unique(q[:, 2])))
                radius = math.sqrt(len(q)*dx*dy/(slices*math.pi))
                radius = float(np.clip(radius-0.2*max(dx, dy), 1.5*max(dx, dy), 0.30*min(rx, ry)))
                statistics.append((center, height, radius))
            c0, h0, r0 = statistics[0]
            c1, h1, r1 = statistics[1]
            dh = max(h1-h0, dz)
            slope = (c1-c0)/dh
            intercept = c0-slope*h0
            radius_slope = (r1-r0)/dh
            radius_intercept = r0-radius_slope*h0
            legs.append((intercept, slope, radius_intercept, radius_slope))
    return dict(cx=float(cx), cy=float(cy), rx=float(rx), ry=float(ry),
                zbase=zbase, ztop=float(ztop), dome=dome, base_ratio=base_ratio,
                taper=taper, zfoot=zfoot, leg_height=leg_height, legs=legs,
                epsilon=0.65*max(dx, dy, dz), dz=float(dz))


def _visible(points, camera, occupied, axes, scale):
    direction = camera[:3, 3]-points
    length = np.sqrt((direction*direction).sum(axis=1))
    direction /= np.maximum(length[:, None], 1.e-9)
    steps = np.linspace(0.07*scale, 2.8*scale, 34)
    travel = np.minimum(steps[None, :], np.maximum(length[:, None]-0.02*scale, 0))
    probes = points[:, None, :] + direction[:, None, :]*travel[:, :, None]
    lower = np.array([a[0] for a in axes])
    spacing = np.array([a[1]-a[0] for a in axes])
    index = np.rint((probes-lower)/spacing).astype(np.int64)
    shape = np.array(occupied.shape)
    inside = np.all((index >= 0) & (index < shape), axis=2)
    hit = np.zeros(inside.shape, bool)
    ii, jj = np.nonzero(inside)
    selected = index[ii, jj]
    hit[ii, jj] = occupied[selected[:, 0], selected[:, 1], selected[:, 2]]
    return ~hit.any(axis=1)


def _sample_colors(points, normals, views, images, masks, cameras, intrinsics,
                   occupied, axes, scale, fallback):
    normals = normals / np.maximum(np.sqrt((normals*normals).sum(axis=1))[:, None], 1.e-9)
    samples = np.full((len(views), len(points), 3), np.nan, np.float64)
    for row, view in enumerate(views):
        camera = cameras[view]
        direction = camera[:3, 3]-points
        direction /= np.maximum(np.sqrt((direction*direction).sum(axis=1))[:, None], 1.e-9)
        facing = (direction*normals).sum(axis=1) > 0.55
        u, v, depth = _project(points, camera, intrinsics[view])
        x = np.rint(u).astype(np.int64)
        y = np.rint(v).astype(np.int64)
        valid = facing & (depth > 0) & (u >= 1) & (u < images.shape[2]-2) & (v >= 1) & (v < images.shape[1]-2)
        selected = np.flatnonzero(valid)
        if not len(selected):
            continue
        selected = selected[masks[view, y[selected], x[selected]]]
        if not len(selected):
            continue
        selected = selected[_visible(points[selected], camera, occupied, axes, scale)]
        if len(selected):
            samples[row, selected] = _bilinear(images[view], u[selected], v[selected])
    result = np.empty((len(points), 3), np.float64)
    present = np.zeros(len(points), bool)
    for j in range(len(points)):
        values = samples[:, j]
        values = values[np.isfinite(values).all(axis=1)]
        if len(values):
            result[j] = np.quantile(values, 0.40, axis=0)
            present[j] = True
        else:
            result[j] = fallback
    good = np.flatnonzero(present)
    if len(good):
        for j in np.flatnonzero(~present):
            nearest = good[np.argmin(((points[good]-points[j])**2).sum(axis=1))]
            result[j] = result[nearest]
    return np.clip(result, 0.025, 0.975)


def build(images, cameras, intrinsics):
    images = np.asarray(images, dtype=np.uint8)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    weights = _empty_weights()
    masks = _silhouettes(images)
    foreground = images[:, ::4, ::4][masks[:, ::4, ::4]]
    if not len(foreground):
        return weights
    fallback = np.median(foreground, axis=0)/255.0
    lo, hi = _camera_bounds(masks, cameras, intrinsics)
    if not np.all(np.isfinite(lo)) or not np.all(hi > lo):
        return weights
    # Two fixed rasterization scales; neither stage scores rendered candidates.
    coarse, ca = _hull(lo, hi, 72, masks, cameras, intrinsics)
    ci = np.nonzero(coarse)
    if not len(ci[0]):
        return weights
    refined_lo = np.array([ca[k][ci[k].min()]-2*(ca[k][1]-ca[k][0]) for k in range(3)])
    refined_hi = np.array([ca[k][ci[k].max()]+2*(ca[k][1]-ca[k][0]) for k in range(3)])
    occupied, axes = _hull(np.maximum(lo, refined_lo), np.minimum(hi, refined_hi),
                           144, masks, cameras, intrinsics)
    if not np.any(occupied):
        return weights
    g = _geometry(occupied, axes)
    cx, cy, rx, ry = g['cx'], g['cy'], g['rx'], g['ry']
    radius = 0.5*(rx+ry)
    hx, hy = rx/8.0, ry/8.0
    nodes = [(a, b) for a in range(-8, 9) for b in range(-8, 9)
             if a*a+b*b <= 8.1*8.1]
    sample_points = []
    sample_normals = []
    offsets = ((0., 0.), (0.18, 0.), (-0.18, 0.), (0., 0.18), (0., -0.18))
    for a, b in nodes:
        for ox, oy in offsets:
            x = cx+(a+ox)*hx
            y = cy+(b+oy)*hy
            s = ((x-cx)/rx)**2+((y-cy)/ry)**2
            if s > 0.95:
                factor = math.sqrt(0.95/s)
                x = cx+(x-cx)*factor
                y = cy+(y-cy)*factor
                s = 0.95
            z = g['ztop']-g['dome']*s
            sample_points.append((x, y, z))
            sample_normals.append((2*g['dome']*(x-cx)/(rx*rx),
                                   2*g['dome']*(y-cy)/(ry*ry), 1.0))
    all_views = list(range(len(images)))
    top_colors = _sample_colors(np.asarray(sample_points), np.asarray(sample_normals),
                                all_views, images, masks, cameras, intrinsics,
                                occupied, axes, radius, fallback)
    top_colors = top_colors.reshape(len(nodes), len(offsets), 3).mean(axis=1)
    boundary = np.array([a*a+b*b >= 6.8*6.8 for a, b in nodes])
    top_base = _logit(np.median(top_colors[boundary], axis=0))
    coefficients = _logit(top_colors)-top_base
    low_views = [i for i in all_views if cameras[i, 2, 2] < 0.55]
    if not low_views:
        low_views = all_views
    zside = g['zbase']+0.43*(g['ztop']-g['zbase'])
    rsq = min(1.0, g['base_ratio']+g['taper']*(zside-g['zbase']))
    side_scale = math.sqrt(max(rsq, 0.1))
    side_points, side_normals = [], []
    for k in range(24):
        angle = 2*math.pi*k/24
        co, si = math.cos(angle), math.sin(angle)
        side_points.append((cx+rx*side_scale*co, cy+ry*side_scale*si, zside))
        side_normals.append((2*side_scale*co/rx, 2*side_scale*si/ry,
                             -g['taper'] if rsq < 1.0 else 0.0))
    side_samples = _sample_colors(np.asarray(side_points), np.asarray(side_normals),
                                  low_views, images, masks, cameras, intrinsics,
                                  occupied, axes, radius, fallback)
    side_logit = _logit(np.median(side_samples, axis=0))
    wood_colors = []
    for fraction in (0.20, 0.67):
        points, normals = [], []
        z = g['zfoot']+fraction*g['leg_height']
        for intercept, slope, ri, rs in g['legs']:
            center = intercept+slope*z
            rr = max(ri+rs*z, 0.01*radius)
            for k in range(16):
                angle = 2*math.pi*k/16
                normal = np.array([math.cos(angle), math.sin(angle)])
                p = center+rr*normal
                points.append((p[0], p[1], z))
                normals.append((normal[0], normal[1], -float(normal @ slope)-rs))
        if points:
            colors = _sample_colors(np.asarray(points), np.asarray(normals), low_views,
                                     images, masks, cameras, intrinsics, occupied, axes,
                                     radius, fallback)
            wood_colors.append(_logit(np.median(colors, axis=0)))
        else:
            wood_colors.append(_logit(fallback))
    # Compile explicit geometric and interpolation circuits into the fixed MLP.
    W = [weights['pts_linears.%d.weight' % i] for i in range(4)]
    B = [weights['pts_linears.%d.bias' % i] for i in range(4)]
    cursor = 0
    def first(vector, bias):
        nonlocal cursor
        index = cursor
        cursor += 1
        if cursor > 128:
            raise ValueError('Analytic first-layer circuit exceeds its width')
        W[0][index] = vector
        B[0][index] = bias
        return index
    def plane(normal, bias):
        vector = np.zeros(63, np.float64)
        vector[:3] = 10.0*np.asarray(normal)
        return first(vector, bias)
    xhinges, yhinges, dhinges = {}, {}, {}
    for a in range(-8, 9):
        xhinges[a] = plane((1/hx, 0, 0), -cx/hx-a)
    for b in range(-8, 9):
        yhinges[b] = plane((0, 1/hy, 0), -cy/hy-b)
    for d in range(-16, 17):
        dhinges[d] = plane((1/hx, -1/hy, 0), -cx/hx+cy/hy-d)
    up = plane((1/hx, 0, 0), -cx/hx)
    un = plane((-1/hx, 0, 0), cx/hx)
    hinge_count = cursor
    # Low-frequency cosine differences approximate squared physical distances.
    omega = 0.4
    ax = 2.0/(omega*omega*rx*rx)
    ay = 2.0/(omega*omega*ry*ry)
    sw = np.zeros(63, np.float64)
    sw[15] = -ax*math.sin(omega*cx)
    sw[18] = -ax*math.cos(omega*cx)
    sw[16] = -ay*math.sin(omega*cy)
    sw[19] = -ay*math.cos(omega*cy)
    sb = ax+ay
    seat = []
    seat.append(first(0.5*radius*sw, 0.5*radius*(sb-1.0)))
    vector = 0.5*radius*sw.copy()
    vector[2] -= 5.0*radius*g['taper']
    seat.append(first(vector, 0.5*radius*(sb-g['base_ratio']+g['taper']*g['zbase'])))
    vector = g['dome']*sw.copy()
    vector[2] += 10.0
    seat.append(first(vector, g['dome']*sb-g['ztop']))
    seat.append(plane((0, 0, -1), g['zbase']))
    support_faces = []
    sides = 12
    apothem_factor = math.sqrt(math.pi/(sides*math.tan(math.pi/sides)))
    for intercept, slope, ri, rs in g['legs']:
        faces = []
        for k in range(sides):
            angle = 2*math.pi*k/sides
            normal = np.array([math.cos(angle), math.sin(angle)])
            faces.append(plane((normal[0], normal[1],
                                 -float(normal @ slope)-apothem_factor*rs),
                                -float(normal @ intercept)-apothem_factor*ri))
        support_faces.append(faces)
    lower_cap = plane((0, 0, -1), g['zfoot'])
    upper_cap = plane((0, 0, 1), -(g['zbase']+0.04*(g['ztop']-g['zbase'])))
    vector = -g['dome']*sw.copy()
    vector[2] -= 10.0
    texture_depth = max(0.045*radius, 2*g['dz'])
    top_gap = first(vector, g['ztop']-g['dome']*sb-texture_depth)
    wood_gap = plane((0, 0, 1), -(g['zbase']-1.5*g['epsilon']))
    zp = plane((0, 0, 1), 0.0)
    zn = plane((0, 0, -1), 0.0)
    shared = list(range(hinge_count))+[top_gap, wood_gap, zp, zn]
    shared_count = len(shared)
    for j, source in enumerate(shared):
        W[1][j, source] = 1.0
        W[2][j, j] = 1.0
    primitives = [seat]+[faces+[lower_cap, upper_cap] for faces in support_faces]
    density_indices = []
    for j, faces in enumerate(primitives):
        row = shared_count+j
        W[1][row, faces] = -1.0/max(g['epsilon'], 1.e-5)
        B[1][row] = 1.0
        density_indices.append(row)
    start_a = shared_count+len(primitives)
    count_a = min(len(nodes), 128-start_a)
    density_row = shared_count
    accumulator_rows = [shared_count+1, shared_count+2, shared_count+3]
    start_b = shared_count+4
    count_b = min(len(nodes)-count_a, 128-start_b)
    count_c = len(nodes)-count_a-count_b
    if 8+count_c > 128:
        raise ValueError('Analytic interpolation circuit exceeds its width')
    def tent(layer, row, node):
        a, b = node
        W[layer][row, up] += 1.0
        W[layer][row, un] -= 1.0
        W[layer][row, xhinges[a]] -= 1.0
        W[layer][row, yhinges[b]] -= 1.0
        W[layer][row, dhinges[a-b]] -= 1.0
        B[layer][row] = 1.0-a
    # h = ReLU(1+u-ReLU(u)-ReLU(v)-ReLU(u-v)).
    # These are cardinal hats on a fixed triangulated square lattice.
    for j in range(count_a):
        tent(1, start_a+j, nodes[j])
    W[2][density_row, density_indices] = 110.0
    offset = 16.0
    for channel, row in enumerate(accumulator_rows):
        B[2][row] = offset
        W[2][row, start_a:start_a+count_a] = coefficients[:count_a, channel]
    for j in range(count_b):
        tent(2, start_b+j, nodes[count_a+j])
    W[3][0, density_row] = 1.0
    for j in range(4):
        W[3][1+j, hinge_count+j] = 1.0
    for channel in range(3):
        W[3][5+channel, accumulator_rows[channel]] = 1.0
        W[3][5+channel, start_b:start_b+count_b] = coefficients[count_a:count_a+count_b, channel]
    for j in range(count_c):
        tent(3, 8+j, nodes[count_a+count_b+j])
    weights['alpha_linear.weight'][0, 0] = 1.0
    feature_w = weights['feature_linear.weight']
    feature_b = weights['feature_linear.bias']
    for channel in range(3):
        feature_w[channel, 5+channel] = 1.0
        feature_w[channel, 8:8+count_c] = coefficients[count_a+count_b:, channel]
        feature_b[channel] = top_base[channel]-side_logit[channel]-offset
    wood_slope = (wood_colors[1]-wood_colors[0])/max(g['leg_height'], 1.e-5)
    wood_intercept = wood_colors[0]-wood_slope*g['zfoot']-side_logit
    for channel in range(3):
        feature_w[3+channel, 3] = wood_slope[channel]
        feature_w[3+channel, 4] = -wood_slope[channel]
        feature_b[3+channel] = wood_intercept[channel]
    feature_w[6, 1] = 1.0
    feature_w[7, 2] = 1.0
    view_w = weights['views_linears.0.weight']
    rgb_w = weights['rgb_linear.weight']
    gate = 200.0/max(radius, 1.e-4)
    for channel in range(3):
        for material, gap_feature in ((0, 6), (1, 7)):
            row = material*6+channel*2
            feature = material*3+channel
            view_w[row, feature] = 1.0
            view_w[row+1, feature] = -1.0
            view_w[row, gap_feature] = -gate
            view_w[row+1, gap_feature] = -gate
            rgb_w[channel, row] = 1.0
            rgb_w[channel, row+1] = -1.0
    weights['rgb_linear.bias'][:] = side_logit
    # Direction channels are deliberately zero: observed highlights are rejected
    # by color quantiles rather than baked into a view-dependent approximation.
    assert sum(value.size for value in weights.values()) == 84548
    assert all(value.dtype == np.float32 and np.isfinite(value).all() for value in weights.values())
    return weights
