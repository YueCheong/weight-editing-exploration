import numpy as np
from scipy import ndimage as ndi


def _bilinear(im, u, v):
    h, w = im.shape[:2]
    u = np.clip(u, 0.0, w - 1.000001)
    v = np.clip(v, 0.0, h - 1.000001)
    x = np.floor(u).astype(np.int64)
    y = np.floor(v).astype(np.int64)
    a = (u - x)[:, None]
    b = (v - y)[:, None]
    return ((1-a)*(1-b)*im[y, x].astype(np.float64)
            + a*(1-b)*im[y, x+1].astype(np.float64)
            + (1-a)*b*im[y+1, x].astype(np.float64)
            + a*b*im[y+1, x+1].astype(np.float64)) / 255.0


def _project(p, camera, intrinsic):
    c = (p - camera[:3, 3]) @ camera[:3, :3]
    depth = -c[:, 2]
    den = np.maximum(depth, 1e-10)
    u = intrinsic[0, 2] + intrinsic[0, 0]*c[:, 0]/den
    v = intrinsic[1, 2] - intrinsic[1, 1]*c[:, 1]/den
    return u, v, depth


def _carve(axes, cameras, intrinsics, distances):
    nx, ny, nz = [len(a) for a in axes]
    active = np.arange(nx*ny*nz, dtype=np.int64)
    for camera, intrinsic, distance in zip(cameras, intrinsics, distances):
        if not len(active):
            break
        ix = active // (ny*nz)
        iy = (active // nz) % ny
        iz = active % nz
        p = np.column_stack((axes[0][ix], axes[1][iy], axes[2][iz]))
        u, v, depth = _project(p, camera, intrinsic)
        margin = ndi.map_coordinates(distance, [v, u], order=1,
                                     mode='constant', cval=-1000.0,
                                     prefilter=False)
        keep = (margin >= -0.25) & (depth >= 2.0) & (depth <= 6.0)
        active = active[keep]
    occupied = np.zeros(nx*ny*nz, dtype=bool)
    occupied[active] = True
    return occupied.reshape(nx, ny, nz)


def _surface_colors(points, normals, images, cameras, intrinsics,
                    distances, fallback, selected=None):
    total = np.zeros((len(points), 3), dtype=np.float64)
    weight = np.zeros(len(points), dtype=np.float64)
    if selected is None:
        selected = range(len(images))
    for i in selected:
        toward = cameras[i, :3, 3] - points
        toward /= np.maximum(np.sqrt(np.sum(toward*toward, axis=1)), 1e-12)[:, None]
        facing = np.sum(toward*normals, axis=1)
        u, v, depth = _project(points, cameras[i], intrinsics[i])
        margin = ndi.map_coordinates(distances[i], [v, u], order=1,
                                     mode='constant', cval=-1000.0,
                                     prefilter=False)
        valid = (facing > 0.35) & (margin > 0.8) & (depth >= 2) & (depth <= 6)
        wt = np.where(valid, np.maximum(facing, 0.0)**8, 0.0)
        total += wt[:, None] * _bilinear(images[i], u, v)
        weight += wt
    result = total / np.maximum(weight[:, None], 1e-20)
    result[weight < 1e-15] = fallback
    return result


def _logit(c):
    c = np.clip(c, 0.015, 0.985)
    return np.log(c) - np.log1p(-c)


def build(images, cameras, intrinsics):
    images = np.asarray(images)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    if images.ndim != 4 or images.shape[1:] != (400, 400, 3):
        raise ValueError('Expected images with shape (V,400,400,3).')
    if len(images) != len(cameras) or len(images) != len(intrinsics):
        raise ValueError('Input view counts differ.')

    distances = []
    lower = np.full(3, -np.inf)
    upper = np.full(3, np.inf)
    fallback_samples = []
    for im, camera, intrinsic in zip(images, cameras, intrinsics):
        border = np.concatenate((im[:4].reshape(-1, 3), im[-4:].reshape(-1, 3),
                                 im[:, :4].reshape(-1, 3), im[:, -4:].reshape(-1, 3)))
        background = np.median(border, axis=0)
        foreground = np.max(np.abs(im.astype(np.float32)-background), axis=2) > 10.0
        labels, count = ndi.label(foreground)
        if count == 0:
            raise ValueError('No foreground silhouette found.')
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        mask = labels == np.argmax(sizes)
        mask = ndi.binary_fill_holes(ndi.binary_closing(mask, iterations=1))
        distance = ndi.distance_transform_edt(mask) - ndi.distance_transform_edt(~mask)
        distances.append(distance.astype(np.float32))
        yy, xx = np.nonzero(mask)
        pixels = im[mask]
        fallback_samples.append(np.median(pixels[::max(1, len(pixels)//1024)], axis=0)/255.0)
        corners = []
        for u in (xx.min()-0.5, xx.max()+0.5):
            for v in (yy.min()-0.5, yy.max()+0.5):
                ray = np.array([(u-intrinsic[0, 2])/intrinsic[0, 0],
                                -(v-intrinsic[1, 2])/intrinsic[1, 1], -1.0])
                ray = camera[:3, :3] @ ray
                for depth in (2.0, 6.0):
                    corners.append(camera[:3, 3] + depth*ray)
        corners = np.asarray(corners)
        lower = np.maximum(lower, corners.min(axis=0))
        upper = np.minimum(upper, corners.max(axis=0))
    fallback = np.median(fallback_samples, axis=0)
    if np.any(upper <= lower):
        raise ValueError('The calibrated silhouette bounds do not intersect.')

    coarse_axes = [np.linspace(lower[j], upper[j], n)
                   for j, n in enumerate((40, 40, 96))]
    coarse = _carve(coarse_axes, cameras, intrinsics, distances)
    ijk = np.nonzero(coarse)
    if not len(ijk[0]):
        raise ValueError('Empty silhouette intersection.')
    refined_lower = []
    refined_upper = []
    for j in range(3):
        step = coarse_axes[j][1] - coarse_axes[j][0]
        refined_lower.append(max(lower[j], coarse_axes[j][ijk[j].min()] - 2*step))
        refined_upper.append(min(upper[j], coarse_axes[j][ijk[j].max()] + 2*step))
    axes = []
    steps = []
    for j, n in enumerate((112, 112, 256)):
        step = (refined_upper[j]-refined_lower[j])/n
        axes.append(refined_lower[j] + (np.arange(n)+0.5)*step)
        steps.append(step)
    occupied = _carve(axes, cameras, intrinsics, distances)
    counts = occupied.sum(axis=(0, 1)).astype(np.float64)
    if counts.max() == 0:
        raise ValueError('Empty refined silhouette intersection.')
    substantial = np.flatnonzero(counts > 0.008*counts.max())
    zlo = axes[2][substantial[0]] - steps[2]/2
    zhi = axes[2][substantial[-1]] + steps[2]/2
    height0 = zhi-zlo
    middle = (axes[2] > zlo+0.18*height0) & (axes[2] < zlo+0.70*height0)
    xy_mass = occupied[:, :, middle].sum(axis=2).astype(np.float64)
    mass = xy_mass.sum()
    center = np.array([np.sum(xy_mass.sum(axis=1)*axes[0])/mass,
                       np.sum(xy_mass.sum(axis=0)*axes[1])/mass])
    radii = np.sqrt(counts*steps[0]*steps[1]/np.pi)
    radii = ndi.median_filter(radii, size=3, mode='nearest')
    upper_band = (axes[2] > zlo+0.84*height0) & (axes[2] < zlo+0.94*height0)
    upper_radius = np.median(radii[upper_band])
    # Remove the unsupported apex of the silhouette hull above the visible rim.
    rim_slices = np.flatnonzero((axes[2] > zlo+0.75*height0) &
                               (radii >= 0.90*upper_radius))
    if len(rim_slices):
        zhi = min(zhi, axes[2][rim_slices[-1]] + steps[2]/2)
    height = zhi-zlo
    if height <= 0 or upper_radius <= 0:
        raise ValueError('Degenerate geometric bounds.')

    angles = np.arange(16)*(2*np.pi/16)
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    fractions = np.linspace(0.04, 0.98, 96)
    heights = zlo + height*fractions
    ring_radii = np.interp(heights, axes[2], radii)
    points = np.empty((len(heights), 16, 3))
    points[:, :, :2] = center[None, None, :] + ring_radii[:, None, None]*directions[None, :, :]
    points[:, :, 2] = heights[:, None]
    normals = np.zeros_like(points)
    normals[:, :, :2] = directions[None, :, :]
    texture = _surface_colors(points.reshape(-1, 3), normals.reshape(-1, 3),
                              images, cameras, intrinsics, distances, fallback).reshape(-1, 16, 3)

    # Material transition from a threshold on measured row chromaticity.
    chroma = np.median(texture[:, :, 1] - 0.5*(texture[:, :, 0]+texture[:, :, 2]), axis=1)
    chroma = ndi.median_filter(chroma, size=3, mode='nearest')
    low_ref = np.median(chroma[(fractions > 0.25) & (fractions < 0.60)])
    high_ref = np.median(chroma[(fractions > 0.91) & (fractions < 0.97)])
    if abs(high_ref-low_ref) < 0.007:
        chroma = np.median(texture.mean(axis=2), axis=1)
        chroma = ndi.median_filter(chroma, size=3, mode='nearest')
        low_ref = np.median(chroma[(fractions > 0.25) & (fractions < 0.60)])
        high_ref = np.median(chroma[(fractions > 0.91) & (fractions < 0.97)])
    threshold = 0.5*(low_ref+high_ref)
    cap_like = chroma > threshold if high_ref >= low_ref else chroma < threshold
    boundary_index = None
    for j in range(1, len(heights)-3):
        if 0.63 < fractions[j] < 0.96 and np.all(cap_like[j:j+3]):
            boundary_index = j
            break
    if boundary_index is None:
        eligible = np.flatnonzero((fractions[:-1] > 0.63) & (fractions[:-1] < 0.96))
        boundary_index = int(eligible[np.argmax(np.abs(np.diff(chroma))[eligible])]+1)
    zcap = 0.5*(heights[boundary_index-1]+heights[boundary_index])

    body_rows = (heights > zlo+0.18*height) & (heights < zcap-0.16*height)
    if not np.any(body_rows):
        body_rows = (fractions > 0.20) & (fractions < 0.60)
    body_rgb = np.median(texture[body_rows], axis=0)
    body_radius = np.median(ring_radii[body_rows])
    cap_rows = (heights > zcap+0.015*height) & (heights < zhi-0.06*height)
    if not np.any(cap_rows):
        cap_rows[np.argmin(np.abs(heights-0.5*(zcap+zhi)))] = True
    cap_rgb = np.median(texture[cap_rows], axis=0)
    cap_radius = np.median(ring_radii[cap_rows])

    # Locate a possible label band by thresholding direct surface-color contrast.
    label_candidates = np.flatnonzero((heights > zcap-0.18*height) &
                                      (heights < zcap-0.025*height))
    label_rgb = body_rgb.copy()
    label_lo, label_hi = zcap-0.10*height, zcap-0.035*height
    if len(label_candidates):
        contrast = np.quantile(np.mean(np.abs(texture-body_rgb[None]), axis=2), 0.80, axis=1)
        local = contrast[label_candidates]
        base_contrast = np.median(local)
        peak = int(np.argmax(local))
        cutoff = base_contrast + max(0.008, 0.40*(local[peak]-base_contrast))
        if local[peak] > cutoff:
            a = peak
            b = peak
            while a > 0 and local[a-1] > cutoff:
                a -= 1
            while b+1 < len(local) and local[b+1] > cutoff:
                b += 1
            rows = label_candidates[a:b+1]
            spacing = heights[1]-heights[0]
            label_lo = heights[rows[0]]-0.5*spacing
            label_hi = heights[rows[-1]]+0.5*spacing
            label_rgb = np.median(texture[rows], axis=0)
    label_radius = np.interp(0.5*(label_lo+label_hi), axes[2], radii)

    # Overhead polar image measurements reveal the circular recess boundary.
    overhead = np.argsort(cameras[:, 2, 2])[-min(6, len(cameras)):]
    polar_angles = np.arange(64)*(2*np.pi/64)
    polar_directions = np.column_stack((np.cos(polar_angles), np.sin(polar_angles)))
    radial_samples = np.linspace(0, 0.94*cap_radius, 65)
    p = np.empty((65, 64, 3))
    p[:, :, :2] = center[None, None, :] + radial_samples[:, None, None]*polar_directions[None]
    p[:, :, 2] = zhi-0.002*height
    n = np.zeros_like(p)
    n[:, :, 2] = 1
    polar_rgb = _surface_colors(p.reshape(-1, 3), n.reshape(-1, 3), images,
                               cameras, intrinsics, distances, fallback, overhead).reshape(65, 64, 3)
    radial_rgb = ndi.gaussian_filter1d(polar_rgb.mean(axis=1), 1.0, axis=0, mode='nearest')
    radial_midpoints = 0.5*(radial_samples[:-1]+radial_samples[1:])
    brightness_edge = np.diff(radial_rgb.mean(axis=1))
    eligible = np.flatnonzero((radial_midpoints > 0.25*cap_radius) &
                             (radial_midpoints < 0.72*cap_radius))
    edge_index = int(eligible[np.argmax(brightness_edge[eligible])])
    hole_radius = radial_midpoints[edge_index] if brightness_edge[edge_index] > 0.0015 else 0.52*cap_radius
    hole_radius = np.clip(hole_radius, 0.30*cap_radius, 0.70*cap_radius)
    recess_depth = min(0.50*hole_radius, 0.65*(zhi-zcap))
    zfloor = zhi-recess_depth
    ptop = np.column_stack((center[None]+0.79*cap_radius*directions,
                           np.full(16, zhi-0.002*height)))
    ntop = np.zeros_like(ptop)
    ntop[:, 2] = 1
    top_rgb = _surface_colors(ptop, ntop, images, cameras, intrinsics,
                             distances, fallback, overhead)

    # Fixed piecewise-linear interpolation knots, without coefficient fitting.
    profile_knots = np.unique(np.concatenate((
        np.linspace(zlo, zhi, 33),
        zlo+height*np.array([0.003, 0.007, 0.015, 0.025, 0.04, 0.06,
                             0.94, 0.96, 0.975, 0.985, 0.993, 0.997]),
        np.clip(zcap+height*np.array([-0.015, -0.005, 0.005, 0.015]), zlo, zhi))))
    profile_values = np.interp(profile_knots, axes[2], radii)
    slopes = np.diff(profile_values)/np.diff(profile_knots)
    slope_changes = np.concatenate(([slopes[0]], np.diff(slopes), [-slopes[-1]]))
    radial_knots = np.unique(np.concatenate((np.linspace(0, cap_radius, 10),
                                             hole_radius*np.array([0.8, 1.0, 1.12]))))
    radial_node_rgb = np.column_stack([np.interp(radial_knots, radial_samples, radial_rgb[:, c])
                                      for c in range(3)])

    result = {}
    for j, width in enumerate((63, 128, 128, 128)):
        result['pts_linears.%d.weight' % j] = np.zeros((128, width), dtype=np.float32)
        result['pts_linears.%d.bias' % j] = np.zeros(128, dtype=np.float32)
    for name, shape in [('alpha_linear', (1, 128)), ('feature_linear', (128, 128)),
                        ('views_linears.0', (64, 155)), ('rgb_linear', (3, 64))]:
        result[name+'.weight'] = np.zeros(shape, dtype=np.float32)
        result[name+'.bias'] = np.zeros(shape[0], dtype=np.float32)
    A = result['pts_linears.0.weight']
    ab = result['pts_linears.0.bias']
    B = result['pts_linears.1.weight']
    bb = result['pts_linears.1.bias']
    C = result['pts_linears.2.weight']
    cb = result['pts_linears.2.bias']
    D = result['pts_linears.3.weight']
    db = result['pts_linears.3.bias']

    # The first three encoded channels are XYZ/10. All sinusoidal weights stay zero.
    count = 32
    theta = np.arange(count)*(2*np.pi/count)
    unit = np.column_stack((np.cos(theta), np.sin(theta)))
    A[:count, :2] = 10*unit
    ab[:count] = -(unit @ center)
    zp, zm = 32, 33
    A[zp, 2] = 10
    A[zm, 2] = -10
    profile_start = 34
    for j, knot in enumerate(profile_knots):
        A[profile_start+j, 2] = 10
        ab[profile_start+j] = -knot
    radial_scale = np.pi/count
    epsilon = height/700.0
    B[0, :count] = radial_scale
    B[0, profile_start:profile_start+len(profile_knots)] = -slope_changes
    bb[0] = -profile_values[0]+0.5*epsilon
    B[1, zp], B[1, zm] = -1, 1
    bb[1] = zlo+0.5*epsilon
    B[2, zp], B[2, zm] = 1, -1
    bb[2] = -zhi+0.5*epsilon
    hole_slope = 0.15*hole_radius/max(recess_depth, 1e-8)
    B[3, :count] = -radial_scale
    B[3, zp], B[3, zm] = hole_slope, -hole_slope
    bb[3] = hole_radius-hole_slope*zhi
    B[4, zp], B[4, zm] = 1, -1
    bb[4] = -zfloor

    reference_radius = max(float(radii.max()), 1e-6)
    cotangent = 1/np.tan(2*np.pi/16)
    angular_start = 5
    for j in range(16):
        row = angular_start+j
        forward = 2*j
        tangent = (forward+8) % count
        B[row, forward] += 1/reference_radius
        B[row, (forward+16) % count] -= 1/reference_radius
        B[row, tangent] -= cotangent/reference_radius
        B[row, (tangent+16) % count] -= cotangent/reference_radius
    boundaries = [label_lo, label_hi, zcap, zfloor-0.012*height]
    widths = height*np.array([0.008, 0.008, 0.004, 0.006])
    gate_start = 21
    for j, (boundary, width) in enumerate(zip(boundaries, widths)):
        B[gate_start+j, zp] = -1/width
        B[gate_start+j, zm] = 1/width
        bb[gate_start+j] = (boundary+0.5*width)/width
    radial_start = 25
    for j, knot in enumerate(radial_knots):
        B[radial_start+j, :count] = radial_scale
        bb[radial_start+j] = -knot

    # min(hole radial penetration, height above floor) is h-ReLU(h-v).
    for j in range(5):
        C[j, j] = 1
    C[5, 3], C[5, 4] = 1, -1
    D[0, :4] = -1/epsilon
    D[0, 5] = 1/epsilon
    db[0] = 1
    result['alpha_linear.weight'][0, 0] = 260/height

    ring_logits = [_logit(v) for v in (body_rgb, label_rgb, cap_rgb, top_rgb)]
    ring_means = [v.mean(axis=0) for v in ring_logits]
    ring_sizes = [body_radius, label_radius, cap_radius, cap_radius]
    angular_coefficients = [(v-m)*reference_radius/max(r, 1e-8)
                            for v, m, r in zip(ring_logits, ring_means, ring_sizes)]
    next_row = 6
    for j in range(16):
        C[next_row, angular_start+j] = 1
        D[1:4, next_row] = angular_coefficients[0][j]
        next_row += 1
    for transition, (old, new) in enumerate(((0, 1), (1, 0), (0, 2), (2, 3))):
        for j in range(16):
            C[next_row, angular_start+j] = 1
            C[next_row, gate_start+transition] = -1
            D[1:4, next_row] = angular_coefficients[new][j]-angular_coefficients[old][j]
            next_row += 1
        C[next_row, gate_start+transition] = -1
        cb[next_row] = 1
        D[1:4, next_row] = ring_means[new]-ring_means[old]
        next_row += 1

    radial_delta = _logit(radial_node_rgb)-ring_means[3]
    radial_delta[radial_knots >= 0.88*cap_radius] = 0
    for j in range(len(radial_knots)):
        row = next_row
        if j == 0:
            width = radial_knots[1]-radial_knots[0]
            cb[row] = 1
            C[row, radial_start] = -1/width
            C[row, radial_start+1] = 1/width
        elif j == len(radial_knots)-1:
            width = radial_knots[j]-radial_knots[j-1]
            C[row, radial_start+j-1] = 1/width
            C[row, radial_start+j] = -1/width
        else:
            left = radial_knots[j]-radial_knots[j-1]
            right = radial_knots[j+1]-radial_knots[j]
            C[row, radial_start+j-1] = 1/left
            C[row, radial_start+j] = -1/left-1/right
            C[row, radial_start+j+1] = 1/right
        C[row, gate_start+3] -= 1
        D[1:4, row] = radial_delta[j]
        next_row += 1
    if next_row > 128 or profile_start+len(profile_knots) > 128:
        raise ValueError('Analytic circuit exceeds the prescribed width.')

    # Positive offsets carry signed RGB logits through the remaining ReLUs.
    offset = 12.0
    db[1:4] = offset+ring_means[0]
    for c in range(3):
        result['feature_linear.weight'][c, c+1] = 1
        result['views_linears.0.weight'][c, c] = 1
        result['rgb_linear.weight'][c, c] = 1
        result['rgb_linear.bias'][c] = -offset
    return result
