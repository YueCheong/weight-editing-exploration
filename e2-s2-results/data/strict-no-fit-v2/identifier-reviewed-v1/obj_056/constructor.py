import numpy as np
from scipy import ndimage


def _bilinear(a, u, v):
    h, w = a.shape[:2]
    u = np.clip(u, 0.0, w - 1.000001)
    v = np.clip(v, 0.0, h - 1.000001)
    x = np.floor(u).astype(np.int64)
    y = np.floor(v).astype(np.int64)
    du = u - x
    dv = v - y
    if a.ndim == 3:
        du = du[:, None]
        dv = dv[:, None]
    return ((1.0-du)*(1.0-dv)*a[y, x].astype(np.float64)
            + du*(1.0-dv)*a[y, x+1].astype(np.float64)
            + (1.0-du)*dv*a[y+1, x].astype(np.float64)
            + du*dv*a[y+1, x+1].astype(np.float64))


def _project(p, camera, k):
    c = (p - camera[:3, 3]) @ camera[:3, :3]
    depth = -c[:, 2]
    den = np.maximum(depth, 1.e-12)
    u = k[0, 0]*c[:, 0]/den + k[0, 2]
    v = k[1, 2] - k[1, 1]*c[:, 1]/den
    return u, v, depth


def _silhouettes(images):
    masks = []
    distances = []
    for im in images:
        m = np.any(im < 250, axis=2)
        m = ndimage.binary_closing(m, structure=np.ones((3, 3), dtype=bool))
        m = ndimage.binary_fill_holes(m)
        if not np.any(m):
            raise ValueError('An input view has no detectable foreground.')
        masks.append(m)
        d = ndimage.distance_transform_edt(m) - ndimage.distance_transform_edt(~m)
        distances.append(d.astype(np.float32))
    return masks, distances


def _grid(lo, hi, shape):
    axes = [np.linspace(lo[j], hi[j], shape[j]) for j in range(3)]
    points = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1, 3)
    return points, axes


def _hull_ids(points, cameras, intrinsics, distances, order):
    ids = np.arange(len(points), dtype=np.int64)
    for vi in order:
        if not len(ids):
            break
        u, v, dep = _project(points[ids], cameras[vi], intrinsics[vi])
        h, w = distances[vi].shape
        ok = ((dep >= 2.0) & (dep <= 6.0) & (u >= 0.0)
              & (u < w-1.0) & (v >= 0.0) & (v < h-1.0))
        ids = ids[ok]
        if not len(ids):
            break
        inside = _bilinear(distances[vi], u[ok], v[ok]) >= -0.35
        ids = ids[inside]
    return ids


def _shape(masks, distances, cameras, intrinsics):
    lo = np.full(3, -np.inf)
    hi = np.full(3, np.inf)
    for m, cam, k in zip(masks, cameras, intrinsics):
        yy, xx = np.nonzero(m)
        us = (max(0.0, float(xx.min())-0.75),
              min(float(m.shape[1]-1), float(xx.max())+0.75))
        vs = (max(0.0, float(yy.min())-0.75),
              min(float(m.shape[0]-1), float(yy.max())+0.75))
        corners = []
        for dep in (2.0, 6.0):
            for u in us:
                for v in vs:
                    c = np.array([(u-k[0, 2])/k[0, 0],
                                  -(v-k[1, 2])/k[1, 1], -1.0])*dep
                    corners.append(cam[:3, :3] @ c + cam[:3, 3])
        corners = np.asarray(corners)
        lo = np.maximum(lo, corners.min(axis=0))
        hi = np.minimum(hi, corners.max(axis=0))
    if np.any(hi <= lo):
        raise ValueError('Foreground frustum bounds do not intersect.')
    origins = cameras[:, :3, 3]
    elevation = origins[:, 2] / np.maximum(np.sqrt(np.sum(origins*origins, axis=1)), 1.e-12)
    order = np.argsort(elevation, kind='mergesort')
    coarse_shape = (65, 65, 129)
    p, axes = _grid(lo, hi, coarse_shape)
    ids = _hull_ids(p, cameras, intrinsics, distances, order)
    if not len(ids):
        raise ValueError('The sampled silhouette intersection is empty.')
    occupied = p[ids]
    step = np.array([a[1]-a[0] for a in axes])
    fine_lo = occupied.min(axis=0) - 1.5*step
    fine_hi = occupied.max(axis=0) + 1.5*step
    del p, occupied, ids
    fine_shape = (89, 89, 257)
    p, axes = _grid(fine_lo, fine_hi, fine_shape)
    ids = _hull_ids(p, cameras, intrinsics, distances, order)
    if not len(ids):
        raise ValueError('The refined silhouette intersection is empty.')
    nz = fine_shape[2]
    zi = ids % nz
    occupied = p[ids]
    count = np.bincount(zi, minlength=nz).astype(np.float64)
    sx = np.bincount(zi, weights=occupied[:, 0], minlength=nz)
    sy = np.bincount(zi, weights=occupied[:, 1], minlength=nz)
    good = np.flatnonzero(count > 0)
    zall = axes[2]
    dz = zall[1] - zall[0]
    zlo = zall[good[0]] - 0.5*dz
    zhi = zall[good[-1]] + 0.5*dz
    height = zhi-zlo
    middle = good[(zall[good] > zlo+0.15*height) & (zall[good] < zlo+0.68*height)]
    if not len(middle):
        middle = good
    center = np.array([np.median(sx[middle]/count[middle]),
                       np.median(sy[middle]/count[middle])])
    area_element = (axes[0][1]-axes[0][0])*(axes[1][1]-axes[1][0])
    radii = np.sqrt(count[good]*area_element/np.pi)
    z = zall[good]
    radii = ndimage.median_filter(radii, size=3, mode='nearest')
    radii = ndimage.gaussian_filter1d(radii, 0.55, mode='nearest')
    return center, z, radii, zlo, zhi, dz


def _surface_colors(points, normals, images, cameras, intrinsics, distances,
                    center, profile_z, profile_r, height):
    total = np.zeros((len(points), 3), dtype=np.float64)
    weight = np.zeros(len(points), dtype=np.float64)
    ray_steps = height*np.geomspace(0.004, 1.4, 24)
    inset = 0.0015*height
    for vi in range(len(images)):
        toward = cameras[vi, :3, 3][None, :] - points
        length = np.sqrt(np.sum(toward*toward, axis=1))
        toward /= np.maximum(length[:, None], 1.e-12)
        facing = np.sum(normals*toward, axis=1)
        u, v, dep = _project(points, cameras[vi], intrinsics[vi])
        h, w = images[vi].shape[:2]
        ok = ((facing > 0.12) & (dep > 2.0) & (dep < 6.0)
              & (u >= 1.0) & (u < w-2.0) & (v >= 1.0) & (v < h-2.0))
        ix = np.flatnonzero(ok)
        if not len(ix):
            continue
        border = _bilinear(distances[vi], u[ix], v[ix])
        keep = border > 1.25
        ix = ix[keep]
        border = border[keep]
        if not len(ix):
            continue
        # Fixed geometric occlusion tests; no image rendering or model scoring.
        pp = points[ix]
        vv = toward[ix]
        blocked = np.zeros(len(ix), dtype=bool)
        for step in ray_steps:
            probe = pp + step*vv
            rr = np.interp(probe[:, 2], profile_z, profile_r, left=0.0, right=0.0)
            rr = np.maximum(rr-inset, 0.0)
            dx = probe[:, 0]-center[0]
            dy = probe[:, 1]-center[1]
            blocked |= dx*dx+dy*dy < rr*rr
        keep = ~blocked
        ix = ix[keep]
        border = border[keep]
        if not len(ix):
            continue
        ww = facing[ix]**8 * np.minimum(border/4.0, 1.0)
        rgb = _bilinear(images[vi], u[ix], v[ix])/255.0
        total[ix] += ww[:, None]*rgb
        weight[ix] += ww
    out = total/np.maximum(weight[:, None], 1.e-15)
    return out, weight


def _fill_texture(texture, valid, fallback):
    if not np.any(valid):
        return np.broadcast_to(fallback, texture.shape).copy()
    wide_valid = np.tile(valid, (1, 3))
    wide_tex = np.tile(texture, (1, 3, 1))
    nearest = ndimage.distance_transform_edt(~wide_valid, return_distances=False,
                                           return_indices=True)
    filled = wide_tex[nearest[0], nearest[1]]
    n = texture.shape[1]
    return filled[:, n:2*n]


def _split_anchors(anchors, n):
    a = np.unique(np.asarray(anchors, dtype=np.float64))
    spans = np.diff(a)
    extra = n-len(spans)
    if extra < 0:
        raise ValueError('Too many partition anchors.')
    quotas = extra*spans/np.sum(spans)
    counts = 1+np.floor(quotas).astype(np.int64)
    remainder = n-int(np.sum(counts))
    order = np.argsort(-(quotas-np.floor(quotas)), kind='mergesort')
    counts[order[:remainder]] += 1
    result = [a[0]]
    for j, count in enumerate(counts):
        result.extend(np.linspace(a[j], a[j+1], int(count)+1)[1:].tolist())
    return np.asarray(result)


def _edge_partition(signal, positions, n, lo, hi, maximum, periodic):
    # Edge detection and fixed interval subdivision, not a fitted partition.
    mode = 'wrap' if periodic else 'nearest'
    e = ndimage.gaussian_filter1d(np.asarray(signal, dtype=np.float64), 1.0, mode=mode)
    if periodic:
        peaks = (e >= np.roll(e, 1)) & (e >= np.roll(e, -1))
    else:
        peaks = np.ones(len(e), dtype=bool)
        peaks[1:] &= e[1:] >= e[:-1]
        peaks[:-1] &= e[:-1] >= e[1:]
    indices = np.flatnonzero(peaks)
    indices = indices[np.argsort(-e[indices], kind='mergesort')]
    anchors = [float(lo), float(hi)]
    spacing = (hi-lo)/(3.0*n)
    threshold = max(1.e-6, 0.08*float(np.max(e)))
    added = 0
    for k in indices:
        if added >= maximum or e[k] < threshold:
            break
        p = float(positions[k])
        if periodic:
            p = lo+(p-lo) % (hi-lo)
        if not lo < p < hi:
            continue
        ds = np.abs(np.asarray(anchors)-p)
        if periodic:
            ds = np.minimum(ds, (hi-lo)-ds)
        if np.min(ds) < spacing:
            continue
        anchors.append(p)
        added += 1
    return _split_anchors(anchors, n)


def _logit(x):
    x = np.clip(x, 0.015, 0.985)
    return np.log(x)-np.log1p(-x)


def build(images, cameras, intrinsics):
    images = np.asarray(images, dtype=np.uint8)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    if images.ndim != 4 or images.shape[-1] != 3:
        raise ValueError('Expected V,H,W,3 RGB images.')
    if cameras.shape != (len(images), 4, 4) or intrinsics.shape != (len(images), 3, 3):
        raise ValueError('Camera array shapes do not match the images.')
    masks, distances = _silhouettes(images)
    center, pz, pr, zlo, zhi, dz = _shape(masks, distances, cameras, intrinsics)
    height = float(zhi-zlo)

    # Fixed interpolation nodes, spaced by the measured profile's arc length.
    arc = np.r_[0.0, np.cumsum(np.diff(pz)+0.55*np.abs(np.diff(pr)))]
    core = np.interp(np.linspace(0.0, arc[-1], 51), arc, pz)
    knots = np.unique(np.r_[zlo, zlo+0.25*dz, core, zhi-0.25*dz, zhi])
    kr = np.interp(knots, pz, pr)
    kr += 0.001*height
    kr[0] = 0.0
    kr[-1] = 0.0
    omega = 0.8
    radial_values = kr*kr-(omega*omega/16.0)*kr**4
    slopes = np.diff(radial_values)/np.diff(knots)
    hinge_coefficients = np.r_[slopes[0], np.diff(slopes)]
    # The final negative slope continues beyond the upper endpoint.

    nt_fine, nz_fine = 192, 256
    theta = (np.arange(nt_fine)+0.5)*(2.0*np.pi/nt_fine)
    zz = zlo+(np.arange(nz_fine)+0.5)*height/nz_fine
    rr = np.interp(zz, pz, pr)
    dr = np.gradient(rr, zz)
    cs = np.cos(theta)
    sn = np.sin(theta)
    xx = center[0]+rr[:, None]*cs[None, :]
    yy = center[1]+rr[:, None]*sn[None, :]
    zgrid = np.broadcast_to(zz[:, None], xx.shape)
    points = np.stack((xx, yy, zgrid), axis=-1).reshape(-1, 3)
    nx = np.broadcast_to(cs[None, :], xx.shape)
    ny = np.broadcast_to(sn[None, :], xx.shape)
    nz = np.broadcast_to(-dr[:, None], xx.shape)
    normals = np.stack((nx, ny, nz), axis=-1).reshape(-1, 3).copy()
    normals /= np.sqrt(np.sum(normals*normals, axis=1))[:, None]
    colors, confidence = _surface_colors(points, normals, images, cameras, intrinsics,
                                          distances, center, pz, pr, height)
    sparse_pixels = images[:, ::4, ::4, :].reshape(-1, 3)
    foreground_pixels = sparse_pixels[np.any(sparse_pixels < 248, axis=1)]
    fallback = np.median(foreground_pixels.astype(np.float64), axis=0)/255.0
    tex = colors.reshape(nz_fine, nt_fine, 3)
    valid = confidence.reshape(nz_fine, nt_fine) > 1.e-12
    tex = _fill_texture(tex, valid, fallback)

    # Obtain the cap's horizontal-face color directly from interior disk samples.
    disk_z = zhi-0.7*dz
    disk_radius = float(np.interp(zhi-1.5*dz, pz, pr))
    disk = [[center[0], center[1], disk_z]]
    for fraction in (0.25, 0.5, 0.72):
        for a in np.arange(16)*(2.0*np.pi/16):
            disk.append([center[0]+fraction*disk_radius*np.cos(a),
                         center[1]+fraction*disk_radius*np.sin(a), disk_z])
    disk = np.asarray(disk)
    disk_normals = np.zeros_like(disk)
    disk_normals[:, 2] = 1.0
    disk_rgb, disk_weight = _surface_colors(disk, disk_normals, images, cameras,
                                            intrinsics, distances, center, pz, pr, height)
    dg = disk_weight > 1.e-12
    top_rgb = np.mean(disk_rgb[dg], axis=0) if np.any(dg) else np.mean(tex[-3:], axis=(0, 1))

    na, nh = 18, 17
    green = ((tex[:, :, 1] > 1.35*tex[:, :, 0])
             & (tex[:, :, 1] > 1.2*tex[:, :, 2])
             & (tex[:, :, 1] > 0.14)).astype(np.float64)
    angular_jump = np.mean(np.abs(np.roll(tex, -1, axis=1)-tex), axis=(0, 2))
    angular_jump += 0.12*np.mean(np.abs(np.roll(green, -1, axis=1)-green), axis=0)
    angular_positions = (np.arange(nt_fine)+1)*(2.0*np.pi/nt_fine)
    ae = _edge_partition(angular_jump, angular_positions, na,
                         0.0, 2.0*np.pi, 6, True)
    height_jump = np.mean(np.abs(np.diff(tex, axis=0)), axis=(1, 2))
    height_jump += 0.12*np.mean(np.abs(np.diff(green, axis=0)), axis=1)
    height_positions = 0.5*(zz[:-1]+zz[1:])
    top_cut = zhi-0.008*height
    he = _edge_partition(height_jump, height_positions, nh-1,
                         zlo, top_cut, 7, False)
    he = np.r_[he, zhi]

    cells = []
    cell_rgb = []
    for j in range(nh-1):
        zi = np.flatnonzero((zz >= he[j]) & (zz < he[j+1]))
        if not len(zi):
            zi = np.array([int(np.argmin(np.abs(zz-0.5*(he[j]+he[j+1]))))])
        for i in range(na):
            ti = np.flatnonzero((theta >= ae[i]) & (theta < ae[i+1]))
            if not len(ti):
                ti = np.array([int(np.argmin(np.abs(theta-0.5*(ae[i]+ae[i+1]))))])
            cells.append((i, j))
            cell_rgb.append(np.mean(tex[np.ix_(zi, ti)], axis=(0, 1)))
    # A single height gate gives the entire top disk its sampled color.
    cells.append((-1, nh-1))
    cell_rgb.append(top_rgb)
    cell_rgb = np.asarray(cell_rgb)
    base_logit = _logit(np.median(tex.reshape(-1, 3), axis=0))
    delta = _logit(cell_rgb)-base_logit[None, :]

    out = {}
    def layer(name, rows, cols):
        out[name+'.weight'] = np.zeros((rows, cols), dtype=np.float64)
        out[name+'.bias'] = np.zeros(rows, dtype=np.float64)
        return out[name+'.weight'], out[name+'.bias']
    w0, b0 = layer('pts_linears.0', 128, 63)
    w1, b1 = layer('pts_linears.1', 128, 128)
    w2, b2 = layer('pts_linears.2', 128, 128)
    w3, b3 = layer('pts_linears.3', 128, 128)
    wa, ba = layer('alpha_linear', 1, 128)
    wf, bf = layer('feature_linear', 128, 128)
    wv, bv = layer('views_linears.0', 64, 155)
    wc, bc = layer('rgb_linear', 3, 64)

    # First layer: profile hinges, radial distance, and cell boundary violations.
    gcount = len(knots)-1
    for j, z in enumerate(knots[:-1]):
        w0[j, 2] = 10.0
        b0[j] = -z
    radial_index = gcount
    factor = 2.0/(omega*omega)
    b0[radial_index] = 2.0*factor
    # Frequency 8 occupies sin channels 21:24 and cos channels 24:27.
    for axis in range(2):
        w0[radial_index, 21+axis] = -factor*np.sin(omega*center[axis])
        w0[radial_index, 24+axis] = -factor*np.cos(omega*center[axis])
    start_angle = radial_index+1
    start_height = start_angle+2*na
    assert start_height+2*(nh+1) <= 128
    fade = 0.0025*height
    angle_plus = []
    angle_minus = []
    for i in range(na):
        normal = np.array([-np.sin(ae[i]), np.cos(ae[i])])
        p = start_angle+2*i
        m = p+1
        angle_plus.append(p)
        angle_minus.append(m)
        w0[p, :2] = 10.0*normal/fade
        b0[p] = 0.5-np.dot(normal, center)/fade
        w0[m, :2] = -10.0*normal/fade
        b0[m] = 0.5+np.dot(normal, center)/fade
    height_plus = []
    height_minus = []
    for j, z in enumerate(he):
        p = start_height+2*j
        m = p+1
        height_plus.append(p)
        height_minus.append(m)
        w0[p, 2] = 10.0/fade
        b0[p] = 0.5-z/fade
        w0[m, 2] = -10.0/fade
        b0[m] = 0.5+z/fade

    n_a = 128-na-nh-1
    n_b = 128-na-nh-6-2
    n_c = len(cells)-n_a-n_b
    assert 0 < n_c <= 121
    a1 = n_a
    h1 = a1+na
    raw1 = h1+nh
    for k in range(n_a):
        i, j = cells[k]
        b1[k] = 1.0
        w1[k, height_minus[j]] -= 1.0
        w1[k, height_plus[j+1]] -= 1.0
        if i >= 0:
            w1[k, angle_minus[i]] -= 1.0
            w1[k, angle_plus[(i+1) % na]] -= 1.0
    for i in range(na):
        w1[a1+i, angle_minus[i]] = 1.0
        w1[a1+i, angle_plus[(i+1) % na]] = 1.0
    for j in range(nh):
        w1[h1+j, height_minus[j]] = 1.0
        w1[h1+j, height_plus[j+1]] = 1.0
    density_scale = 1.6e6/(height**3)
    density_cap = 800.0/height
    w1[raw1, :gcount] = density_scale*hinge_coefficients
    w1[raw1, radial_index] = -density_scale

    acc2 = n_b
    a2 = acc2+6
    h2 = a2+na
    raw2 = h2+nh
    clip2 = raw2+1
    assert clip2 == 127
    for k in range(n_b):
        i, j = cells[n_a+k]
        b2[k] = 1.0
        w2[k, h1+j] = -1.0
        if i >= 0:
            w2[k, a1+i] = -1.0
    for c in range(3):
        w2[acc2+2*c, :n_a] = delta[:n_a, c]
        w2[acc2+2*c+1, :n_a] = -delta[:n_a, c]
    for i in range(na):
        w2[a2+i, a1+i] = 1.0
    for j in range(nh):
        w2[h2+j, h1+j] = 1.0
    w2[raw2, raw1] = 1.0
    w2[clip2, raw1] = 1.0
    b2[clip2] = -density_cap

    acc3 = n_c
    density3 = acc3+6
    for k in range(n_c):
        i, j = cells[n_a+n_b+k]
        b3[k] = 1.0
        w3[k, h2+j] = -1.0
        if i >= 0:
            w3[k, a2+i] = -1.0
    for c in range(3):
        p = acc3+2*c
        m = p+1
        w3[p, :n_b] = delta[n_a:n_a+n_b, c]
        w3[p, acc2+2*c] = 1.0
        w3[p, acc2+2*c+1] = -1.0
        w3[m] = -w3[p]
    w3[density3, raw2] = 1.0
    w3[density3, clip2] = -1.0
    wa[0, density3] = 1.0

    # Signed accumulators preserve arbitrary RGB logits through ReLU layers.
    for c in range(3):
        wf[c, :n_c] = delta[n_a+n_b:, c]
        wf[c, acc3+2*c] = 1.0
        wf[c, acc3+2*c+1] = -1.0
        bf[c] = base_logit[c]
        wv[c, c] = 1.0
        wv[c+3, c] = -1.0
        wc[c, c] = 1.0
        wc[c, c+3] = -1.0
    # Direction inputs remain zero: observed illumination is stored spatially.
    result = {name: value.astype(np.float32) for name, value in out.items()}
    assert sum(value.size for value in result.values()) == 84548
    assert all(np.all(np.isfinite(value)) for value in result.values())
    return result
