import numpy as np
import scipy.ndimage as ndi


def _allocate():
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


def _foreground(images):
    masks = np.min(images, axis=3) < 250
    for i in range(len(masks)):
        m = ndi.binary_fill_holes(masks[i])
        labels, count = ndi.label(m)
        if count:
            sizes = np.bincount(labels.ravel())
            sizes[0] = 0
            m = labels == np.argmax(sizes)
        masks[i] = m
    return masks


def _carve(masks, cameras, intrinsics):
    lower = np.full(3, -np.inf)
    upper = np.full(3, np.inf)
    height, width = masks.shape[1:]
    for i, m in enumerate(masks):
        yy, xx = np.nonzero(m)
        if len(xx) == 0:
            raise ValueError('An input silhouette is empty.')
        k = intrinsics[i]
        corners = []
        for u in (float(xx.min()) - 0.5, float(xx.max()) + 0.5):
            for v in (float(yy.min()) - 0.5, float(yy.max()) + 0.5):
                corners.append([(u-k[0, 2])/k[0, 0],
                                -(v-k[1, 2])/k[1, 1], -1.0])
        rays = np.asarray(corners) @ cameras[i, :3, :3].T
        t = cameras[i, :3, 3]
        ends = np.concatenate((t + 2.0*rays, t + 6.0*rays), axis=0)
        lower = np.maximum(lower, ends.min(axis=0))
        upper = np.minimum(upper, ends.max(axis=0))
    if np.any(upper <= lower):
        raise ValueError('The camera frustum bounds do not intersect.')
    resolution = np.array([144, 144, 256], dtype=np.int64)
    spacing = (upper-lower)/resolution
    axes = [lower[j] + (np.arange(resolution[j])+0.5)*spacing[j]
            for j in range(3)]
    retained = []
    for start in range(0, len(axes[2]), 8):
        mesh = np.meshgrid(axes[0], axes[1], axes[2][start:start+8],
                           indexing='ij')
        p = np.stack(mesh, axis=-1).reshape(-1, 3)
        for i in range(len(cameras)):
            if len(p) == 0:
                break
            # Row-vector form of R transpose applied to world coordinates.
            pc = (p-cameras[i, :3, 3]) @ cameras[i, :3, :3]
            depth = -pc[:, 2]
            safe_depth = np.maximum(depth, 1.e-12)
            k = intrinsics[i]
            u = np.floor(k[0, 0]*pc[:, 0]/safe_depth + k[0, 2] + 0.5).astype(np.int64)
            v = np.floor(k[1, 2] - k[1, 1]*pc[:, 1]/safe_depth + 0.5).astype(np.int64)
            valid = ((depth >= 2.0) & (depth <= 6.0) &
                     (u >= 0) & (u < width) & (v >= 0) & (v < height))
            valid &= masks[i, np.clip(v, 0, height-1), np.clip(u, 0, width-1)]
            p = p[valid]
        if len(p):
            retained.append(p)
    if not retained:
        raise ValueError('The sampled visual hull is empty.')
    return np.concatenate(retained, axis=0), axes, spacing


def _geometry(points, axes, spacing):
    zlo = points[:, 2].min() - 0.5*spacing[2]
    zhi = points[:, 2].max() + 0.5*spacing[2]
    height = zhi-zlo
    top = points[points[:, 2] >= zlo + 0.78*height, :2]
    centered = top-top.mean(axis=0)
    aa = np.mean(centered[:, 0]**2)
    bb = np.mean(centered[:, 0]*centered[:, 1])
    cc = np.mean(centered[:, 1]**2)
    angle = 0.5*np.arctan2(2.0*bb, aa-cc)
    wide = np.array([np.cos(angle), np.sin(angle), 0.0])
    thin = np.array([wide[1], -wide[0], 0.0])
    if thin[0] < 0.0:
        thin = -thin
    wide = np.array([-thin[1], thin[0], 0.0])
    ex = points @ thin
    fy = points @ wide
    iz = np.rint((points[:, 2]-axes[2][0])/spacing[2]).astype(np.int64)
    count = len(axes[2])
    emin = np.full(count, np.inf)
    emax = np.full(count, -np.inf)
    fmin = np.full(count, np.inf)
    fmax = np.full(count, -np.inf)
    np.minimum.at(emin, iz, ex)
    np.maximum.at(emax, iz, ex)
    np.minimum.at(fmin, iz, fy)
    np.maximum.at(fmax, iz, fy)
    valid = np.isfinite(emin)
    profile_z = axes[2][valid]
    center_e = ndi.median_filter(0.5*(emin[valid]+emax[valid]), size=5, mode='nearest')
    center_f = ndi.median_filter(0.5*(fmin[valid]+fmax[valid]), size=5, mode='nearest')
    half_f_cell = 0.5*np.sum(np.abs(wide)*spacing)
    width = 0.5*(fmax[valid]-fmin[valid]) + half_f_cell
    width = ndi.median_filter(width, size=3, mode='nearest')
    ra = max(0.5*(ex.max()-ex.min()), spacing.min())
    rb = max(0.5*(fy.max()-fy.min()), spacing.min())
    rz = 0.5*height
    normals = []
    for slopes, angular_count in (
        ((-0.60, -0.22, 0.0, 0.22, 0.60), 16),
        ((-2.0, 2.0), 8),
        ((-8.0, 8.0), 4),
    ):
        for slope in slopes:
            for j in range(angular_count):
                theta = 2.0*np.pi*j/angular_count
                n = (np.cos(theta)/ra)*thin + (np.sin(theta)/rb)*wide
                n[2] += slope/rz
                n /= np.sqrt(np.sum(n*n))
                normals.append(n)
    normals.extend((np.array([0.0, 0.0, 1.0]),
                    np.array([0.0, 0.0, -1.0])))
    normals = np.asarray(normals)
    offsets = np.full(len(normals), -np.inf)
    for start in range(0, len(points), 16384):
        support = points[start:start+16384] @ normals.T
        offsets = np.maximum(offsets, support.max(axis=0))
    offsets += 0.5*(np.abs(normals) @ spacing)
    chart_halfwidth = max(fy.max()-center_f.min(), center_f.max()-fy.min()) + half_f_cell
    return (normals, offsets, thin, wide, profile_z, center_e,
            center_f, width, zlo, zhi, chart_halfwidth)


def _surface_samples(z, lateral, geometry, spacing):
    normals, offsets, thin, wide, pz, ce, cf, widths, zlo, zhi, _ = geometry
    z = np.asarray(z, dtype=np.float64)
    zc = np.clip(z, zlo+0.6*spacing[2], zhi-0.6*spacing[2])
    ec = np.interp(zc, pz, ce)
    fc = np.interp(zc, pz, cf)
    w = np.interp(zc, pz, widths)
    lateral = np.clip(np.asarray(lateral), -0.96*w, 0.96*w)
    base = ec[:, None]*thin + (fc+lateral)[:, None]*wide
    base[:, 2] = zc
    denominator = normals @ thin
    positive = denominator > 1.e-10
    negative = denominator < -1.e-10

    def intervals(origin):
        remainder = offsets[None, :] - origin @ normals.T
        upper = np.full(remainder.shape, np.inf)
        lower = np.full(remainder.shape, -np.inf)
        upper[:, positive] = remainder[:, positive]/denominator[positive]
        lower[:, negative] = remainder[:, negative]/denominator[negative]
        iu = np.argmin(upper, axis=1)
        il = np.argmax(lower, axis=1)
        rows = np.arange(len(origin))
        return upper[rows, iu], lower[rows, il], iu, il

    hi, lo, ih, il = intervals(base)
    invalid = hi < lo
    if np.any(invalid):
        # A boundary chart node may lie beyond its cross-section.
        # Give that node the color at the section center instead.
        base[invalid] = ec[invalid, None]*thin + fc[invalid, None]*wide
        base[invalid, 2] = zc[invalid]
        hi, lo, ih, il = intervals(base)
    inset = np.minimum(0.35*spacing.min(), 0.08*np.maximum(hi-lo, 0.0))
    front = base + (hi-inset)[:, None]*thin
    back = base + (lo+inset)[:, None]*thin
    positions = np.concatenate((front, back), axis=0)
    directions = np.concatenate((normals[ih], normals[il]), axis=0)
    return positions, directions


def _pixel_colors(points, normals, images, cores, cameras, intrinsics, fallback, sigma):
    n = len(points)
    accumulated = np.zeros((n, 3), dtype=np.float64)
    total_weight = np.zeros(n, dtype=np.float64)
    oy, ox = np.meshgrid(np.arange(-3, 4), np.arange(-3, 4), indexing='ij')
    ox = ox.ravel()
    oy = oy.ravel()
    height, width = images.shape[1:3]
    for i in range(len(images)):
        to_camera = cameras[i, :3, 3]-points
        distance = np.sqrt(np.sum(to_camera*to_camera, axis=1))
        facing = np.maximum(np.sum(normals*to_camera, axis=1)/np.maximum(distance, 1.e-12), 0.0)
        pc = (points-cameras[i, :3, 3]) @ cameras[i, :3, :3]
        depth = -pc[:, 2]
        k = intrinsics[i]
        u = k[0, 0]*pc[:, 0]/np.maximum(depth, 1.e-12) + k[0, 2]
        v = k[1, 2] - k[1, 1]*pc[:, 1]/np.maximum(depth, 1.e-12)
        ix = np.floor(u).astype(np.int64)[:, None] + ox[None, :]
        iy = np.floor(v).astype(np.int64)[:, None] + oy[None, :]
        in_image = (ix >= 0) & (ix < width) & (iy >= 0) & (iy < height)
        sx = np.clip(ix, 0, width-1)
        sy = np.clip(iy, 0, height-1)
        spatial = np.exp(-((ix-u[:, None])**2 + (iy-v[:, None])**2)/(2.0*sigma*sigma))
        valid = in_image & cores[i, sy, sx]
        patch_weight = spatial*valid
        patch_sum = patch_weight.sum(axis=1)
        confidence = patch_sum/np.maximum(spatial.sum(axis=1), 1.e-12)
        pixels = images[i, sy, sx].astype(np.float64)/255.0
        color = np.sum(pixels*patch_weight[:, :, None], axis=1)/np.maximum(patch_sum[:, None], 1.e-12)
        weight = facing**4 * confidence**2
        weight *= (confidence > 0.18) & (depth > 0.0)
        accumulated += weight[:, None]*color
        total_weight += weight
    result = np.tile(fallback, (n, 1))
    observed = total_weight > 1.e-12
    result[observed] = accumulated[observed]/total_weight[observed, None]
    return np.clip(result, 0.003, 0.997)


def _interpolation_hinges(knots, values):
    # Explicit slopes of the interpolating segments, with constant tails.
    slopes = np.diff(values)/np.diff(knots)
    changes = np.empty(len(knots), dtype=np.float64)
    changes[0] = slopes[0]
    changes[1:-1] = slopes[1:]-slopes[:-1]
    changes[-1] = -slopes[-1]
    return float(values[0]), changes


def _logit(rgb):
    rgb = np.clip(rgb, 0.003, 0.997)
    return np.log(rgb)-np.log1p(-rgb)


def build(images, cameras, intrinsics):
    images = np.asarray(images)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    if images.ndim != 4 or images.shape[1:] != (400, 400, 3):
        raise ValueError('Expected images with shape (V,400,400,3).')
    if cameras.shape != (len(images), 4, 4) or intrinsics.shape != (len(images), 3, 3):
        raise ValueError('Camera and intrinsic array shapes are inconsistent.')
    masks = _foreground(images)
    points, axes, spacing = _carve(masks, cameras, intrinsics)
    geometry = _geometry(points, axes, spacing)
    normals, offsets, thin, wide, pz, ce, cf, widths, zlo, zhi, chart_halfwidth = geometry
    del points
    cores = np.empty_like(masks)
    samples = []
    for i in range(len(images)):
        cores[i] = ndi.binary_erosion(masks[i], iterations=1)
        values = images[i][cores[i]]
        if len(values):
            samples.append(values[::29])
    fallback = np.median(np.concatenate(samples, axis=0), axis=0)/255.0

    # Choose interpolation heights by a fixed mixture of spatial length
    # and observed color variation. No model is rendered or scored.
    profile_z = np.linspace(zlo, zhi, 129)
    pp, nn = _surface_samples(profile_z, np.zeros(129), geometry, spacing)
    profile_rgb = _pixel_colors(pp, nn, images, cores, cameras, intrinsics,
                                fallback, 1.4).reshape(2, 129, 3)
    differences = np.diff(profile_rgb, axis=1)
    variation = np.mean(np.sqrt(np.sum(differences*differences, axis=2)), axis=0)
    variation = ndi.gaussian_filter1d(variation, 1.2, mode='nearest')
    variation += 1.e-6
    mass = 0.65/128.0 + 0.35*variation/variation.sum()
    cumulative = np.concatenate(([0.0], np.cumsum(mass)))
    cumulative /= cumulative[-1]
    nx, nz = 7, 17
    knots = np.interp(np.linspace(0.0, 1.0, nz), cumulative, profile_z)
    lateral = np.tile(np.linspace(-chart_halfwidth, chart_halfwidth, nx), nz)
    heights = np.repeat(knots, nx)
    pp, nn = _surface_samples(heights, lateral, geometry, spacing)
    texture = _pixel_colors(pp, nn, images, cores, cameras, intrinsics,
                            fallback, 2.0).reshape(2, nz, nx, 3)
    side_rgb = 0.25*(texture[0, :, 0] + texture[0, :, -1] +
                     texture[1, :, 0] + texture[1, :, -1])
    baseline = np.repeat(_logit(side_rgb), nx, axis=0)
    front_logits = _logit(texture[0].reshape(-1, 3))
    back_logits = _logit(texture[1].reshape(-1, 3))

    state = _allocate()
    w0 = state['pts_linears.0.weight']
    b0 = state['pts_linears.0.bias']
    w1 = state['pts_linears.1.weight']
    b1 = state['pts_linears.1.bias']
    w2 = state['pts_linears.2.weight']
    b2 = state['pts_linears.2.bias']
    w3 = state['pts_linears.3.weight']
    b3 = state['pts_linears.3.bias']
    plane_count = len(normals)
    assert plane_count == 106

    # Only the raw XYZ/10 channels are needed. Factors of ten preserve
    # the supplied world coordinates exactly in these affine expressions.
    w0[:plane_count, :3] = 10.0*normals
    b0[:plane_count] = -offsets
    ep, em, fp, fm = range(plane_count, plane_count+4)
    w0[ep, :3] = 10.0*thin
    w0[em, :3] = -10.0*thin
    w0[fp, :3] = 10.0*wide
    w0[fm, :3] = -10.0*wide
    zslots = np.arange(plane_count+4, plane_count+4+nz)
    w0[zslots, 2] = 10.0
    b0[zslots] = -knots

    ce0, ced = _interpolation_hinges(knots, np.interp(knots, pz, ce))
    cf0, cfd = _interpolation_hinges(knots, np.interp(knots, pz, cf))
    v0, vd = _interpolation_hinges(knots, np.arange(nz, dtype=np.float64))
    lateral_step = 2.0*chart_halfwidth/(nx-1)
    uw = np.zeros(128, dtype=np.float64)
    uw[fp], uw[fm] = 1.0/lateral_step, -1.0/lateral_step
    uw[zslots] = -cfd/lateral_step
    ub = 0.5*(nx-1)-cf0/lateral_step
    vw = np.zeros(128, dtype=np.float64)
    vw[zslots] = vd
    vb = v0
    centered_e = np.zeros(128, dtype=np.float64)
    centered_e[ep], centered_e[em] = 1.0, -1.0
    centered_e[zslots] = -ced

    # Shared absolute-value hinges for a regular triangular lattice in
    # the two analytic chart coordinates u and v.
    u_indices = []
    v_indices = []
    diagonal_indices = {}
    cursor = 0
    for i in range(nx):
        u_indices.append((cursor, cursor+1))
        w1[cursor], b1[cursor] = uw, ub-i
        w1[cursor+1], b1[cursor+1] = -uw, i-ub
        cursor += 2
    for j in range(nz):
        v_indices.append((cursor, cursor+1))
        w1[cursor], b1[cursor] = vw, vb-j
        w1[cursor+1], b1[cursor+1] = -vw, j-vb
        cursor += 2
    for diagonal in range(-(nz-1), nx):
        diagonal_indices[diagonal] = (cursor, cursor+1)
        w1[cursor], b1[cursor] = uw-vw, ub-vb-diagonal
        w1[cursor+1], b1[cursor+1] = vw-uw, diagonal-ub+vb
        cursor += 2
    density_1, gate_front_1, gate_back_1 = cursor, cursor+1, cursor+2
    scene_height = zhi-zlo
    sigma = 400.0/scene_height
    edge = max(0.30*spacing.min(), 1.e-5*scene_height)
    w1[density_1, :plane_count] = -sigma/edge
    b1[density_1] = sigma
    gate_gain = 12.0/max(0.001*scene_height, 1.e-8)
    w1[gate_front_1] = gate_gain*centered_e
    b1[gate_front_1] = -gate_gain*ce0
    w1[gate_back_1] = -gate_gain*centered_e
    b1[gate_back_1] = gate_gain*ce0

    # This hexagonal hat is exactly the nodal basis of a triangulated
    # square lattice: relu(1-(|du|+|dv|+|du-dv|)/2).
    node_count = nx*nz
    for j in range(nz):
        for i in range(nx):
            node = j*nx+i
            indices = u_indices[i] + v_indices[j] + diagonal_indices[i-j]
            w2[node, list(indices)] = -0.5
            b2[node] = 1.0
    density_2 = node_count
    gate_front_2, gate_back_2 = node_count+1, node_count+2
    w2[density_2, density_1] = 1.0
    w2[gate_front_2, gate_front_1] = 1.0
    w2[gate_back_2, gate_back_1] = 1.0

    # Carry positive and negative parts of interpolated color residuals.
    for side, logits in enumerate((front_logits, back_logits)):
        residual = logits-baseline
        for channel in range(3):
            index = side*6+2*channel
            w3[index, :node_count] = residual[:, channel]
            w3[index+1, :node_count] = -residual[:, channel]
    for channel in range(3):
        index = 12+2*channel
        w3[index, :node_count] = baseline[:, channel]
        w3[index+1, :node_count] = -baseline[:, channel]
    w3[18, gate_front_2] = 1.0
    w3[19, gate_back_2] = 1.0
    w3[20, density_2] = 1.0
    state['alpha_linear.weight'][0, 20] = 1.0
    state['feature_linear.weight'][:] = np.eye(128, dtype=np.float32)

    # Gate each signed residual by its spatial side using
    # clip(r,-a,a) = r - relu(r_positive-a) + relu(r_negative-a).
    # Direction channels are zero, giving a view-independent radiance field.
    view = state['views_linears.0.weight']
    rgb = state['rgb_linear.weight']
    for index in range(12):
        view[index, index] = 1.0
        view[12+index, index] = 1.0
        view[12+index, 18 if index < 6 else 19] = -1.0
    for index in range(6):
        view[24+index, 12+index] = 1.0
    for channel in range(3):
        rgb[channel, 24+2*channel] = 1.0
        rgb[channel, 25+2*channel] = -1.0
        for side in range(2):
            index = side*6+2*channel
            rgb[channel, index] = 1.0
            rgb[channel, index+1] = -1.0
            rgb[channel, 12+index] = -1.0
            rgb[channel, 13+index] = 1.0
    return state
