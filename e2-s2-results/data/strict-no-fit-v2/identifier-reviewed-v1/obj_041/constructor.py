import numpy as np
from scipy import ndimage


def _sample(a, u, v):
    h, w = a.shape[:2]
    u = np.clip(u, 0.0, w - 1.000001)
    v = np.clip(v, 0.0, h - 1.000001)
    x = np.floor(u).astype(np.int64)
    y = np.floor(v).astype(np.int64)
    du, dv = u - x, v - y
    if a.ndim == 3:
        du, dv = du[:, None], dv[:, None]
    return ((1.0-du)*(1.0-dv)*a[y, x]
            + du*(1.0-dv)*a[y, x+1]
            + (1.0-du)*dv*a[y+1, x]
            + du*dv*a[y+1, x+1])


def _project(p, camera, intrinsic):
    c = (p - camera[:3, 3]) @ camera[:3, :3]
    depth = -c[:, 2]
    denominator = np.where(depth > 1e-9, depth, 1.0)
    u = intrinsic[0, 0]*c[:, 0]/denominator + intrinsic[0, 2]
    v = intrinsic[1, 2] - intrinsic[1, 1]*c[:, 1]/denominator
    return u, v, depth


def _hull2(points):
    p = np.unique(np.asarray(points, dtype=np.float64), axis=0)
    p = p[np.lexsort((p[:, 1], p[:, 0]))]
    if len(p) < 3:
        raise ValueError('Insufficient silhouette intersection.')
    def turn(a, b, c):
        return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])
    lower = []
    for x in p:
        while len(lower) >= 2 and turn(lower[-2], lower[-1], x) <= 1e-12:
            lower.pop()
        lower.append(x)
    upper = []
    for x in p[::-1]:
        while len(upper) >= 2 and turn(upper[-2], upper[-1], x) <= 1e-12:
            upper.pop()
        upper.append(x)
    return np.asarray(lower[:-1] + upper[:-1])


def _profile_sites(nodes, polygon):
    a = polygon
    edges = np.roll(a, -1, axis=0) - a
    lengths2 = np.sum(edges*edges, axis=1)
    normals = np.column_stack((edges[:, 1], -edges[:, 0]))
    normals /= np.sqrt(lengths2)[:, None]
    sites = np.empty_like(nodes)
    ns = np.empty_like(nodes)
    signed = np.empty(len(nodes))
    for i, p in enumerate(nodes):
        rel = p - a
        t = np.clip(np.sum(rel*edges, axis=1)/lengths2, 0.0, 1.0)
        feet = a + t[:, None]*edges
        dist2 = np.sum((feet-p)**2, axis=1)
        k = int(np.argmin(dist2))
        n = normals[k].copy()
        if t[k] < 1e-7:
            n += normals[(k-1) % len(a)]
        elif t[k] > 1.0-1e-7:
            n += normals[(k+1) % len(a)]
        n /= np.sqrt(np.sum(n*n))
        inside = np.all(edges[:, 0]*rel[:, 1] - edges[:, 1]*rel[:, 0] >= -1e-10)
        sites[i], ns[i] = feet[k], n
        signed[i] = np.sqrt(dist2[k])*(1.0 if inside else -1.0)
    return sites, ns, signed


def _observed_colors(groups, normals, images, cameras, intrinsics, distances):
    count, samples = groups.shape[:2]
    p = groups.reshape(-1, 3)
    n = np.broadcast_to(normals[:, None, :], groups.shape).reshape(-1, 3)
    values, weights = [], []
    height, width = images.shape[1:3]
    for i in range(len(images)):
        u, v, depth = _project(p, cameras[i], intrinsics[i])
        toward = cameras[i, :3, 3] - p
        facing = np.sum(toward*n, axis=1)/np.maximum(np.sqrt(np.sum(toward*toward, axis=1)), 1e-12)
        margin = _sample(distances[i], u, v)
        valid = ((u >= 0.0) & (u <= width-1) & (v >= 0.0) & (v <= height-1)
                 & (depth >= 2.0) & (depth <= 6.0) & (facing > 0.15) & (margin > 1.0))
        w = np.clip(facing, 0.0, 1.0)**6
        w *= valid*np.clip((margin-1.0)/3.0, 0.0, 1.0)
        values.append((_sample(images[i], u, v)/255.0).reshape(count, samples, 3))
        weights.append(w.reshape(count, samples))
    colors = np.stack(values).transpose(1, 0, 2, 3).reshape(count, -1, 3)
    ws = np.stack(weights).transpose(1, 0, 2).reshape(count, -1)
    result = np.full((count, 3), np.nan)
    for i in range(count):
        valid = ws[i] > 1e-12
        if not np.any(valid):
            continue
        w = ws[i, valid]
        c = colors[i, valid]
        halfway = 0.5*np.sum(w)
        for channel in range(3):
            order = np.argsort(c[:, channel], kind='mergesort')
            k = int(np.searchsorted(np.cumsum(w[order]), halfway, side='left'))
            result[i, channel] = c[order[min(k, len(order)-1)], channel]
    return result


def _complete_colors(colors, sites, fallback):
    colors = colors.copy()
    good = np.flatnonzero(np.all(np.isfinite(colors), axis=1))
    if len(good) == 0:
        colors[:] = fallback
        return colors
    for i in np.flatnonzero(~np.all(np.isfinite(colors), axis=1)):
        j = good[np.argmin(np.sum((sites[good]-sites[i])**2, axis=1))]
        colors[i] = colors[j]
    return colors


def _empty_weights():
    result = {}
    for i, width in enumerate((63, 128, 128, 128)):
        result['pts_linears.%d.weight' % i] = np.zeros((128, width), dtype=np.float32)
        result['pts_linears.%d.bias' % i] = np.zeros(128, dtype=np.float32)
    for name, out_size, in_size in (('alpha_linear', 1, 128),
                                    ('feature_linear', 128, 128),
                                    ('views_linears.0', 64, 155),
                                    ('rgb_linear', 3, 64)):
        result[name+'.weight'] = np.zeros((out_size, in_size), dtype=np.float32)
        result[name+'.bias'] = np.zeros(out_size, dtype=np.float32)
    return result


def build(images, cameras, intrinsics):
    images = np.asarray(images)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    view_count, height, width, channels = images.shape
    if channels != 3 or view_count != len(cameras) or view_count != len(intrinsics):
        raise ValueError('Inconsistent input shapes.')

    # Silhouettes and a world-space bound from the supplied near/far frusta.
    masks, distances, fallback_pixels = [], [], []
    lower = np.full(3, -np.inf)
    upper = np.full(3, np.inf)
    for i in range(view_count):
        mask = ndimage.binary_fill_holes(np.min(images[i], axis=2) < 245)
        yy, xx = np.nonzero(mask)
        if len(xx) == 0:
            raise ValueError('An input silhouette is empty.')
        masks.append(mask)
        distances.append((ndimage.distance_transform_edt(mask)
                          - ndimage.distance_transform_edt(~mask)).astype(np.float32))
        small = images[i, ::8, ::8]
        fallback_pixels.append(small[mask[::8, ::8]])
        us = (float(xx.min())-1.0, float(xx.max())+1.0)
        vs = (float(yy.min())-1.0, float(yy.max())+1.0)
        k = intrinsics[i]
        corners = []
        for depth in (2.0, 6.0):
            for u in us:
                for v in vs:
                    ray = np.array([(u-k[0, 2])/k[0, 0], -(v-k[1, 2])/k[1, 1], -1.0])
                    corners.append(cameras[i, :3, 3] + cameras[i, :3, :3] @ (depth*ray))
        corners = np.asarray(corners)
        lower = np.maximum(lower, corners.min(axis=0))
        upper = np.minimum(upper, corners.max(axis=0))
    if np.any(upper <= lower):
        raise ValueError('The silhouette frusta have no common bounding box.')
    fallback = np.median(np.concatenate(fallback_pixels, axis=0), axis=0)/255.0

    # One fixed grid; each voxel center undergoes only silhouette membership tests.
    spacing = float(np.max(upper-lower)/320.0)
    counts = np.maximum(np.ceil((upper-lower)/spacing).astype(np.int64), 1)
    total = int(np.prod(counts))
    surviving = []
    yz = int(counts[1]*counts[2])
    for start in range(0, total, 65536):
        indices = np.arange(start, min(start+65536, total), dtype=np.int64)
        ix = indices // yz
        iy = (indices // counts[2]) % counts[1]
        iz = indices % counts[2]
        p = lower + (np.column_stack((ix, iy, iz))+0.5)*spacing
        for i in range(view_count):
            if len(p) == 0:
                break
            u, v, depth = _project(p, cameras[i], intrinsics[i])
            valid = ((u >= 0.0) & (u <= width-1) & (v >= 0.0) & (v <= height-1)
                     & (depth >= 2.0) & (depth <= 6.0))
            valid &= _sample(distances[i], u, v) >= 0.0
            p = p[valid]
        if len(p):
            surviving.append(p)
    if not surviving:
        raise ValueError('No occupied grid cells were found.')
    points = np.concatenate(surviving, axis=0)
    del surviving
    world_lo = points.min(axis=0)-0.5*spacing
    world_hi = points.max(axis=0)+0.5*spacing
    extent = world_hi-world_lo
    axial = int(np.argmax(extent))
    cross = [a for a in range(3) if a != axial]

    # Fixed normal directions: transverse supports, end supports, and end bevels.
    normals = []
    for j in range(32):
        angle = 2.0*np.pi*j/32.0
        n = np.zeros(3)
        n[cross] = (np.cos(angle), np.sin(angle))
        normals.append(n)
    for sign in (-1.0, 1.0):
        n = np.zeros(3)
        n[axial] = sign
        normals.append(n)
    for tilt in (np.pi/6.0, np.pi/3.0):
        for sign in (-1.0, 1.0):
            for j in range(12):
                angle = 2.0*np.pi*j/12.0
                n = np.zeros(3)
                n[cross] = np.sin(tilt)*np.array([np.cos(angle), np.sin(angle)])
                n[axial] = sign*np.cos(tilt)
                normals.append(n)
    normals = np.asarray(normals)
    supports = np.full(len(normals), -np.inf)
    for start in range(0, len(points), 32768):
        supports = np.maximum(supports, np.max(points[start:start+32768] @ normals.T, axis=0))
    supports += 0.5*spacing*np.sum(np.abs(normals), axis=1)

    # Cross-section geometry, using only the middle half of the occupied volume.
    middle = ((points[:, axial] >= world_lo[axial]+0.25*extent[axial])
              & (points[:, axial] <= world_hi[axial]-0.25*extent[axial]))
    section = points[middle][:, cross] if np.any(middle) else points[:, cross]
    polygon = _hull2(section)
    offsets = 0.5*spacing*np.array([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]])
    polygon = _hull2((polygon[:, None, :]+offsets[None, :, :]).reshape(-1, 2))
    del points, section

    nx, nz = 9, 11
    table_lo = world_lo[cross]-2.0*spacing
    table_hi = world_hi[cross]+2.0*spacing
    step = (table_hi-table_lo)/np.array([nx-1, nz-1])
    nodes = np.asarray([[table_lo[0]+i*step[0], table_lo[1]+j*step[1]]
                        for i in range(nx) for j in range(nz)])
    sites, surface_normals, signed = _profile_sites(nodes, polygon)
    node_count = len(nodes)
    body = np.zeros((node_count, 5, 3))
    body[:, :, cross[0]] = (sites[:, 0]-0.55*spacing*surface_normals[:, 0])[:, None]
    body[:, :, cross[1]] = (sites[:, 1]-0.55*spacing*surface_normals[:, 1])[:, None]
    body[:, :, axial] = world_lo[axial] + extent[axial]*np.array([0.20, 0.35, 0.50, 0.65, 0.80])[None, :]
    body_normals = np.zeros((node_count, 3))
    body_normals[:, cross] = surface_normals
    body_colors = _observed_colors(body, body_normals, images, cameras, intrinsics, distances)
    body_colors = _complete_colors(body_colors, sites, fallback)

    inset = max(1.5*spacing, 0.025*float(np.min(extent[cross])))
    cap_sites = nodes.copy()
    near_edge = signed < inset
    cap_sites[near_edge] = sites[near_edge]-inset*surface_normals[near_edge]
    tables = [body_colors]
    for sign in (1.0, -1.0):
        cap = np.zeros((node_count, 1, 3))
        cap[:, 0, cross] = cap_sites
        cap[:, 0, axial] = (world_hi[axial]-0.65*spacing if sign > 0
                            else world_lo[axial]+0.65*spacing)
        cap_normals = np.zeros((node_count, 3))
        cap_normals[:, axial] = sign
        colors = _observed_colors(cap, cap_normals, images, cameras, intrinsics, distances)
        tables.append(_complete_colors(colors, cap_sites, fallback))
    colors = np.clip(np.stack(tables), 0.006, 0.994)
    logits = np.log(colors)-np.log1p(-colors)
    logit_lo = logits.min(axis=(0, 1))-0.05
    logit_hi = logits.max(axis=(0, 1))+0.05
    logit_span = logit_hi-logit_lo
    normalized = (logits-logit_lo)/logit_span
    clearance = np.minimum(signed, 0.20*extent[axial])

    result = _empty_weights()
    w0, w1, w2, w3 = [result['pts_linears.%d.weight' % i] for i in range(4)]
    b0, b1, b2, b3 = [result['pts_linears.%d.bias' % i] for i in range(4)]

    # Geometry uses the raw q channels, accounting explicitly for q = XYZ/10.
    plane_count = len(normals)
    shell = max(0.5*spacing, 1e-5)
    w0[:plane_count, :3] = 10.0*normals/shell
    b0[:plane_count] = -supports/shell
    x_start = plane_count
    z_start = x_start+nx
    difference_start = z_start+nz
    difference_min = -(nz-1)
    difference_count = nx+nz-1
    u_positive = difference_start+difference_count
    u_negative = u_positive+1
    y_positive = u_positive+2
    y_negative = u_positive+3
    for i in range(nx):
        w0[x_start+i, cross[0]] = 10.0/step[0]
        b0[x_start+i] = -table_lo[0]/step[0]-i
    for j in range(nz):
        w0[z_start+j, cross[1]] = 10.0/step[1]
        b0[z_start+j] = -table_lo[1]/step[1]-j
    for k in range(difference_count):
        row = difference_start+k
        w0[row, cross[0]] = 10.0/step[0]
        w0[row, cross[1]] = -10.0/step[1]
        b0[row] = -table_lo[0]/step[0]+table_lo[1]/step[1]-(difference_min+k)
    w0[u_positive, cross[0]] = 10.0/step[0]
    b0[u_positive] = -table_lo[0]/step[0]
    w0[u_negative] = -w0[u_positive]
    b0[u_negative] = -b0[u_positive]
    w0[y_positive, axial] = 10.0
    w0[y_negative, axial] = -10.0

    # Exact nodal hats for a fixed diagonally triangulated rectangular lattice.
    # H_ij = ReLU(1+u-i-ReLU(u-i)-ReLU(v-j)-ReLU(u-v-i+j)).
    for i in range(nx):
        for j in range(nz):
            row = i*nz+j
            w1[row, u_positive] = 1.0
            w1[row, u_negative] = -1.0
            w1[row, x_start+i] = -1.0
            w1[row, z_start+j] = -1.0
            w1[row, difference_start+(i-j)-difference_min] = -1.0
            b1[row] = 1.0-i
    density_slot = node_count
    yp_slot, yn_slot = node_count+1, node_count+2
    w1[density_slot, :plane_count] = -1.0
    b1[density_slot] = 1.0
    w1[yp_slot, y_positive] = 1.0
    w1[yn_slot, y_negative] = 1.0

    # Interpolated colors and a nearest-surface transition between sides and caps.
    for table in range(3):
        for channel in range(3):
            w2[3*table+channel, :node_count] = normalized[table, :, channel]
    transition = max(2.0*spacing, 0.025*float(np.min(extent[cross])))
    for row, sign, threshold, shift in ((9, 1.0, world_hi[axial], 0.5),
                                         (10, 1.0, world_hi[axial], -0.5),
                                         (11, -1.0, -world_lo[axial], 0.5),
                                         (12, -1.0, -world_lo[axial], -0.5)):
        w2[row, :node_count] = clearance/transition
        w2[row, yp_slot] = sign/transition
        w2[row, yn_slot] = -sign/transition
        b2[row] = shift-threshold/transition
    w2[13, density_slot] = 1.0
    for j in range(9):
        w3[j, j] = 1.0
    w3[9, 9], w3[9, 10] = 1.0, -1.0
    w3[10, 11], w3[10, 12] = 1.0, -1.0
    w3[11, 13] = 1.0
    result['alpha_linear.weight'][0, 11] = 180.0
    for j in range(11):
        result['feature_linear.weight'][j, j] = 1.0

    # Fixed square interpolation implements cap-color products.
    # For D in [-1,1], g in [0,1], use (S(D+g)-S(D-g))/4.
    # S interpolates t^2 at spacing 1/2; products are exact at g=0 and g=1.
    vw = result['views_linears.0.weight']
    vb = result['views_linears.0.bias']
    rw = result['rgb_linear.weight']
    rb = result['rgb_linear.bias']
    rb[:] = logit_lo
    for channel in range(3):
        vw[channel, 3+channel] = 0.5
        vw[channel, 6+channel] = 0.5
        vw[channel, 9] = -1.25
        vw[channel, 10] = -1.25
        vb[channel] = 1.25
        rw[channel, channel] = logit_span[channel]
    unit = 3
    for cap_table, gate in ((1, 9), (2, 10)):
        for channel in range(3):
            for k in range(1, 6):
                vw[unit, 3*cap_table+channel] = 1.0
                vw[unit, channel] = -1.0
                vw[unit, gate] = 1.0
                vb[unit] = -(-1.0+0.5*k)
                rw[channel, unit] = 0.25*logit_span[channel]
                unit += 1
            for k in range(1, 6):
                vw[unit, 3*cap_table+channel] = 1.0
                vw[unit, channel] = -1.0
                vw[unit, gate] = -1.0
                vb[unit] = -(-2.0+0.5*k)
                rw[channel, unit] = -0.25*logit_span[channel]
                unit += 1
    # Unused positional frequencies and direction channels retain zero weights.
    if sum(a.size for a in result.values()) != 84548:
        raise ValueError('Incorrect parameter count.')
    if not all(np.all(np.isfinite(a)) for a in result.values()):
        raise ValueError('Nonfinite constructed weights.')
    return result
