import numpy as np
import scipy.ndimage as ndi


def _largest(mask):
    labels, count = ndi.label(mask)
    if count == 0:
        return mask
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return labels == int(np.argmax(sizes))


def _project(points, camera, intrinsic):
    p = (points - camera[:3, 3]) @ camera[:3, :3]
    depth = -p[:, 2]
    denominator = np.where(np.abs(depth) > 1e-12, depth, 1e-12)
    u = intrinsic[0, 0] * p[:, 0] / denominator + intrinsic[0, 2]
    v = intrinsic[1, 2] - intrinsic[1, 1] * p[:, 1] / denominator
    return u, v, depth


def _carve(axes, masks, cameras, intrinsics):
    shape = tuple(len(a) for a in axes)
    grid = np.meshgrid(*axes, indexing='ij')
    points = np.stack(grid, axis=-1).reshape(-1, 3)
    del grid
    active = np.arange(len(points))
    height, width = masks.shape[1:]
    for i in range(len(cameras)):
        if active.size == 0:
            break
        u, v, depth = _project(points[active], cameras[i], intrinsics[i])
        valid = ((depth >= 2.0) & (depth <= 6.0) &
                 (u >= 0.0) & (u <= width - 1.0) &
                 (v >= 0.0) & (v <= height - 1.0))
        keep = np.zeros(active.size, dtype=bool)
        indices = np.flatnonzero(valid)
        ui = np.rint(u[indices]).astype(np.int64)
        vi = np.rint(v[indices]).astype(np.int64)
        keep[indices] = masks[i, vi, ui]
        active = active[keep]
    occupied = np.zeros(len(points), dtype=bool)
    occupied[active] = True
    return occupied.reshape(shape)


def _visual_hull(masks, cameras, intrinsics):
    wide = np.stack([ndi.binary_dilation(m, iterations=1) for m in masks])
    lower = np.full(3, -np.inf)
    upper = np.full(3, np.inf)
    for i in range(len(cameras)):
        yy, xx = np.nonzero(wide[i])
        if xx.size == 0:
            raise ValueError('An input view has no foreground.')
        k = intrinsics[i]
        corners = []
        for depth in (2.0, 6.0):
            for u in (float(xx.min()) - 0.5, float(xx.max()) + 0.5):
                for v in (float(yy.min()) - 0.5, float(yy.max()) + 0.5):
                    local = np.array([(u-k[0, 2])/k[0, 0],
                                      -(v-k[1, 2])/k[1, 1], -1.0]) * depth
                    corners.append(cameras[i, :3, :3] @ local + cameras[i, :3, 3])
        corners = np.asarray(corners)
        lower = np.maximum(lower, corners.min(axis=0))
        upper = np.minimum(upper, corners.max(axis=0))
    if np.any(upper <= lower):
        raise ValueError('The supplied silhouette frusta have inconsistent bounds.')
    coarse = tuple(np.linspace(lower[a], upper[a], 45) for a in range(3))
    occupied = _carve(coarse, wide, cameras, intrinsics)
    locations = np.argwhere(occupied)
    if locations.size == 0:
        raise ValueError('The silhouette intersection is empty.')
    fine_lower = np.empty(3)
    fine_upper = np.empty(3)
    for a in range(3):
        spacing = coarse[a][1] - coarse[a][0]
        fine_lower[a] = max(lower[a], coarse[a][locations[:, a].min()] - 2.0*spacing)
        fine_upper[a] = min(upper[a], coarse[a][locations[:, a].max()] + 2.0*spacing)
    resolutions = (128, 128, 96)
    axes = tuple(np.linspace(fine_lower[a], fine_upper[a], resolutions[a]) for a in range(3))
    occupied = _largest(_carve(axes, wide, cameras, intrinsics))
    if not occupied.any():
        raise ValueError('The fine silhouette intersection is empty.')
    return axes, occupied


def _radial(x, y, center, radii):
    k = 0.2
    return (2.0*(1.0-np.cos(k*(x-center[0])))/(k*k*radii[0]**2) +
            2.0*(1.0-np.cos(k*(y-center[1])))/(k*k*radii[1]**2))


def _spline_coefficients(nodes, values):
    slopes = np.diff(values) / np.diff(nodes)
    coefficients = np.empty(len(nodes), dtype=np.float64)
    coefficients[0] = slopes[0]
    coefficients[1:-1] = slopes[1:] - slopes[:-1]
    coefficients[-1] = -slopes[-1]
    return coefficients


def _bilinear(image, u, v):
    height, width = image.shape[:2]
    u = np.clip(u, 0.0, width-1.0)
    v = np.clip(v, 0.0, height-1.0)
    x0 = np.floor(u).astype(np.int64)
    y0 = np.floor(v).astype(np.int64)
    x1 = np.minimum(x0+1, width-1)
    y1 = np.minimum(y0+1, height-1)
    a = (u-x0)[:, None]
    b = (v-y0)[:, None]
    return ((1-a)*(1-b)*image[y0, x0] + a*(1-b)*image[y0, x1] +
            (1-a)*b*image[y1, x0] + a*b*image[y1, x1])


def _reference_image(image, mask, blur):
    rgb = image.astype(np.float64)/255.0
    interior = ndi.binary_erosion(mask, iterations=5)
    ink = ((rgb[..., 0]-rgb[..., 2] > 0.055) &
           (rgb[..., 0]-rgb[..., 1] > 0.025) &
           (rgb[..., 1]-rgb[..., 2] > 0.010) &
           (rgb[..., 0] < 0.90) & interior)
    fraction = ndi.gaussian_filter(ink.astype(np.float64), blur, mode='nearest')
    base = ndi.gaussian_filter(rgb, (blur, blur, 0), mode='nearest')
    ink_sum = ndi.gaussian_filter(rgb*ink[..., None], (blur, blur, 0), mode='nearest')
    ink_mean = ink_sum/np.maximum(fraction[..., None], 1e-8)
    target = np.minimum(0.85, 1.4*np.power(fraction, 0.65))
    mixing = np.clip((target-fraction)/np.maximum(1.0-fraction, 1e-6), 0.0, 1.0)
    processed = np.clip(base + mixing[..., None]*(ink_mean-base), 0.0, 1.0)
    valid = ndi.binary_erosion(mask, iterations=3)
    if not valid.any():
        valid = mask
    nearest = ndi.distance_transform_edt(~valid, return_distances=False, return_indices=True)
    return processed, valid, nearest


def _outer_color(point, normal, images, masks, cameras, intrinsics, fallback):
    toward = cameras[:, :3, 3] - point
    toward /= np.maximum(np.sqrt(np.sum(toward*toward, axis=1))[:, None], 1e-12)
    normal = normal/max(float(np.sqrt(np.sum(normal*normal))), 1e-12)
    scores = toward @ normal
    candidates = np.argsort(-scores, kind='stable')[:min(8, len(cameras))]
    colors = []
    weights = []
    height, width = images.shape[1:3]
    for i in candidates:
        if scores[i] <= 0.02:
            continue
        u, v, depth = _project(point[None, :], cameras[i], intrinsics[i])
        if depth[0] <= 0.0:
            continue
        x, y = int(np.rint(u[0])), int(np.rint(v[0]))
        if not (2 <= x < width-2 and 2 <= y < height-2):
            continue
        if not masks[i, y-1:y+2, x-1:x+2].all():
            continue
        colors.append(images[i, y-1:y+2, x-1:x+2].mean(axis=(0, 1))/255.0)
        weights.append(float(scores[i])**4)
        if len(colors) == 3:
            break
    if not colors:
        return fallback.copy()
    weights = np.asarray(weights)
    return np.sum(np.asarray(colors)*weights[:, None], axis=0)/weights.sum()


def build(images, cameras, intrinsics):
    images = np.asarray(images)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    masks = []
    for image in images:
        mask = np.min(image, axis=2) < 247
        mask = ndi.binary_fill_holes(ndi.binary_closing(mask, iterations=1))
        opened = ndi.binary_opening(mask, structure=np.ones((3, 3), dtype=bool))
        mask = _largest(opened if opened.any() else mask)
        masks.append(ndi.binary_fill_holes(mask))
    masks = np.stack(masks)
    axes, occupied = _visual_hull(masks, cameras, intrinsics)
    xs, ys, zs = axes
    dx, dy, dz = xs[1]-xs[0], ys[1]-ys[0], zs[1]-zs[0]
    footprint = occupied.any(axis=2)
    ix, iy = np.nonzero(footprint)
    footprint_points = np.column_stack((xs[ix], ys[iy]))
    center = footprint_points.mean(axis=0)
    radii = np.maximum(np.max(np.abs(footprint_points-center), axis=0) +
                       np.array([dx, dy])*0.5, 1e-3)
    diameter = 2.0*np.sqrt(radii[0]*radii[1])
    bottom_indices = np.argmax(occupied, axis=2)
    bottom = zs[bottom_indices[ix, iy]] - 0.5*dz
    radial_values = _radial(footprint_points[:, 0], footprint_points[:, 1], center, radii)
    radial_nodes = np.linspace(0.0, max(1.0, float(radial_values.max()))+0.03, 12)
    heights = np.full(12, np.nan)
    half_bin = 0.55*(radial_nodes[1]-radial_nodes[0])
    for j, node in enumerate(radial_nodes):
        chosen = np.abs(radial_values-node) <= half_bin
        if chosen.any():
            heights[j] = np.median(bottom[chosen])
    available = np.flatnonzero(np.isfinite(heights))
    if available.size == 0:
        heights[:] = np.median(bottom)
    else:
        heights = np.interp(radial_nodes, radial_nodes[available], heights[available])
        if available.size >= 2:
            j0, j1 = available[-2:]
            slope = (heights[j1]-heights[j0])/(radial_nodes[j1]-radial_nodes[j0])
            tail = np.arange(12) > j1
            heights[tail] = heights[j1] + slope*(radial_nodes[tail]-radial_nodes[j1])
    heights = np.maximum.accumulate(ndi.median_filter(heights, size=3, mode='nearest'))
    height_coefficients = _spline_coefficients(radial_nodes, heights)
    angles = np.arange(24)*(2.0*np.pi/24.0)
    normals = np.column_stack((np.cos(angles), np.sin(angles)))
    supports = ((footprint_points-center) @ normals.T).max(axis=0)
    supports += 0.5*(np.abs(normals[:, 0])*dx + np.abs(normals[:, 1])*dy)
    thickness = 0.032*diameter
    rim_width = 0.018*diameter

    # Direct sampling of the most nearly overhead observation.
    nx, ny = 32, 28
    xnodes = np.linspace(center[0]-1.04*radii[0], center[0]+1.04*radii[0], nx)
    yedges = np.linspace(center[1]-1.04*radii[1], center[1]+1.04*radii[1], ny+1)
    ycenters = 0.5*(yedges[:-1]+yedges[1:])
    xx, yy = np.meshgrid(xnodes, ycenters)
    ss = _radial(xx, yy, center, radii)
    zz = np.interp(ss.ravel(), radial_nodes, heights).reshape(ss.shape) + 0.84*thickness
    sampling_points = np.column_stack((xx.ravel(), yy.ravel(), zz.ravel()))
    reference_index = int(np.argmax(cameras[:, 2, 2]))
    reference_depth = float(_project(np.array([[center[0], center[1], np.median(heights)]]),
                                      cameras[reference_index], intrinsics[reference_index])[2][0])
    pixel_scale = intrinsics[reference_index, 0, 0]/max(reference_depth, 1e-3)
    blur = max(0.75, 0.27*min(xnodes[1]-xnodes[0], yedges[1]-yedges[0])*pixel_scale)
    reference, valid_reference, nearest = _reference_image(images[reference_index], masks[reference_index], blur)
    u, v, depth = _project(sampling_points, cameras[reference_index], intrinsics[reference_index])
    image_height, image_width = images.shape[1:3]
    ui = np.rint(np.clip(u, 0, image_width-1)).astype(np.int64)
    vi = np.rint(np.clip(v, 0, image_height-1)).astype(np.int64)
    valid = ((u >= 0) & (u <= image_width-1) & (v >= 0) & (v <= image_height-1) &
             (depth > 0) & valid_reference[vi, ui])
    u = np.where(valid, u, nearest[1, vi, ui])
    v = np.where(valid, v, nearest[0, vi, ui])
    nodal_colors = np.clip(_bilinear(reference, u, v).reshape(ny, nx, 3), 0.015, 0.985)
    nodal_logits = np.log(nodal_colors/(1.0-nodal_colors))

    # Observed exterior colors at fixed radial/cardinal sample locations.
    fallback_samples = []
    for i in np.argsort(cameras[:, 2, 2], kind='stable')[:min(8, len(cameras))]:
        rows = np.nonzero(masks[i])[0]
        cutoff = np.quantile(rows, 0.60)
        selected = masks[i] & (np.arange(image_height)[:, None] >= cutoff)
        fallback_samples.append(images[i][selected][::11].astype(np.float64)/255.0)
    fallback = np.median(np.concatenate(fallback_samples, axis=0), axis=0)
    radial_samples = (0.58, 0.86)
    cardinal = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])
    outside_colors = np.empty((2, 4, 3))
    outside_heights = np.empty((2, 4))
    profile_slopes = np.diff(heights)/np.diff(radial_nodes)
    for ring, rho in enumerate(radial_samples):
        for j, direction in enumerate(cardinal):
            xy = center + rho*radii*direction
            s = float(_radial(xy[0], xy[1], center, radii))
            z = float(np.interp(s, radial_nodes, heights)) + 0.08*thickness
            segment = int(np.clip(np.searchsorted(radial_nodes, s, side='right')-1, 0, 10))
            slope = profile_slopes[segment]
            gradient = slope*2.0*np.sin(0.2*(xy-center))/(0.2*radii*radii)
            normal = np.array([gradient[0], gradient[1], -1.0])
            point = np.array([xy[0], xy[1], z])
            outside_colors[ring, j] = _outer_color(point, normal, images, masks, cameras, intrinsics, fallback)
            outside_heights[ring, j] = z
    outside_colors = np.clip(outside_colors, 0.015, 0.985)
    outside_logits = np.log(outside_colors/(1.0-outside_colors))
    gx = np.mean([(outside_logits[r, 0]-outside_logits[r, 2])/(2.0*rho*radii[0])
                  for r, rho in enumerate(radial_samples)], axis=0)
    gy = np.mean([(outside_logits[r, 1]-outside_logits[r, 3])/(2.0*rho*radii[1])
                  for r, rho in enumerate(radial_samples)], axis=0)
    means = outside_logits.mean(axis=1)
    mean_z = outside_heights.mean(axis=1)
    if abs(mean_z[1]-mean_z[0]) > 0.01*diameter:
        gz = (means[1]-means[0])/(mean_z[1]-mean_z[0])
        gz = np.clip(gz, -3.0/diameter, 3.0/diameter)
    else:
        gz = np.zeros(3)
    outside_mean = means.mean(axis=0)
    z_reference = float(mean_z.mean())
    raw_reference = images[reference_index].astype(np.float64)/255.0
    band = (ndi.binary_erosion(masks[reference_index], iterations=1) &
            ~ndi.binary_erosion(masks[reference_index], iterations=4))
    warm = band & (raw_reference[..., 0]-raw_reference[..., 2] > 0.025)
    rim_pixels = raw_reference[warm if np.count_nonzero(warm) >= 16 else band]
    rim_color = np.clip(np.median(rim_pixels, axis=0) if rim_pixels.size else fallback, 0.015, 0.985)
    rim_logits = np.log(rim_color/(1.0-rim_color))

    # Allocate exactly the requested architecture.
    weights = {}
    for layer in range(4):
        weights['pts_linears.%d.weight' % layer] = np.zeros((128, 63 if layer == 0 else 128), dtype=np.float32)
        weights['pts_linears.%d.bias' % layer] = np.zeros(128, dtype=np.float32)
    for name, shape in [('alpha_linear.weight', (1, 128)), ('alpha_linear.bias', (1,)),
                        ('feature_linear.weight', (128, 128)), ('feature_linear.bias', (128,)),
                        ('views_linears.0.weight', (64, 155)), ('views_linears.0.bias', (64,)),
                        ('rgb_linear.weight', (3, 64)), ('rgb_linear.bias', (3,))]:
        weights[name] = np.zeros(shape, dtype=np.float32)
    W = [weights['pts_linears.%d.weight' % i] for i in range(4)]
    B = [weights['pts_linears.%d.bias' % i] for i in range(4)]
    cursor = 0
    x_units = np.arange(cursor, cursor+nx)
    for unit, knot in zip(x_units, xnodes):
        W[0][unit, 0] = 10.0
        B[0][unit] = -knot
    cursor += nx
    row_units = []
    for j in range(ny):
        low, high = cursor, cursor+1
        W[0][low, 1], B[0][low] = -10.0, yedges[j]
        W[0][high, 1], B[0][high] = 10.0, -yedges[j+1]
        row_units.append((low, high))
        cursor += 2
    height_units = np.arange(cursor, cursor+len(radial_nodes))
    ax = 2.0/(0.2**2*radii[0]**2)
    ay = 2.0/(0.2**2*radii[1]**2)
    for unit, knot in zip(height_units, radial_nodes):
        # Encoding frequency 2 has sin channels 9:12 and cos channels 12:15.
        W[0][unit, 9] = -ax*np.sin(0.2*center[0])
        W[0][unit, 12] = -ax*np.cos(0.2*center[0])
        W[0][unit, 10] = -ay*np.sin(0.2*center[1])
        W[0][unit, 13] = -ay*np.cos(0.2*center[1])
        B[0][unit] = ax+ay-knot
    cursor += len(radial_nodes)
    plane_units = np.arange(cursor, cursor+24)
    for unit, normal, support in zip(plane_units, normals, supports):
        W[0][unit, :2] = 10.0*normal
        B[0][unit] = -np.dot(normal, center)-support+rim_width
    cursor += 24
    raw_units = np.arange(cursor, cursor+3)
    coordinate_shift = 16.0
    for axis, unit in enumerate(raw_units):
        W[0][unit, axis] = 10.0
        B[0][unit] = coordinate_shift
    cursor += 3
    assert cursor <= 128

    color_shift = 5.0
    row_gate = 10.0/(2e-5*diameter)
    for j in range(ny):
        for channel in range(3):
            unit = 3*j+channel
            W[1][unit, x_units] = _spline_coefficients(xnodes, nodal_logits[j, :, channel])
            W[1][unit, list(row_units[j])] = -row_gate
            B[1][unit] = nodal_logits[j, 0, channel]+color_shift
    copied = np.arange(3*ny, 3*ny+3)
    for destination, source in zip(copied, raw_units):
        W[1][destination, source] = 1.0
    positive, negative = 3*ny+3, 3*ny+4
    boundary, rim_sum = 3*ny+5, 3*ny+6
    W[1][positive, raw_units[2]] = 1.0
    W[1][positive, height_units] = -height_coefficients
    B[1][positive] = -coordinate_shift-heights[0]-0.5*thickness
    W[1][negative] = -W[1][positive]
    B[1][negative] = -B[1][positive]
    W[1][boundary, plane_units] = 1.0
    B[1][boundary] = -rim_width
    W[1][rim_sum, plane_units] = 1.0

    half_thickness = 0.5*thickness
    W[2][0, positive] = -1.0/half_thickness
    W[2][0, negative] = -1.0/half_thickness
    W[2][0, boundary] = -12.0/half_thickness
    B[2][0] = 1.0
    cap = 9.5
    for channel in range(3):
        color_rows = np.arange(ny)*3+channel
        W[2][1+channel, color_rows] = 1.0
        W[2][14+channel, color_rows] = 1.0
        B[2][14+channel] = -cap
        linear = np.array([gx[channel], gy[channel], gz[channel]])
        constant = (color_shift+outside_mean[channel] -
                    gx[channel]*(coordinate_shift+center[0]) -
                    gy[channel]*(coordinate_shift+center[1]) -
                    gz[channel]*(coordinate_shift+z_reference))
        W[2][4+channel, copied] = linear
        B[2][4+channel] = constant
        W[2][11+channel, copied] = linear
        B[2][11+channel] = constant-cap
    W[2][7, positive] = 1.0
    W[2][8, negative] = 1.0
    W[2][9, rim_sum] = 1.0
    B[2][9] = -0.35*rim_width
    W[2][10, rim_sum] = -1.0
    B[2][10] = 0.35*rim_width

    W[3][0, 0] = 1.0
    material_gate = 10.0/(0.03*thickness)
    rim_gate = 10.0/(0.0001*diameter)
    for channel in range(3):
        inner, outer, lip = 1+channel, 4+channel, 7+channel
        W[3][inner, 1+channel] = 1.0
        W[3][inner, 14+channel] = -1.0
        W[3][inner, 8] = -material_gate
        W[3][inner, 9] = -rim_gate
        W[3][outer, 4+channel] = 1.0
        W[3][outer, 11+channel] = -1.0
        W[3][outer, 7] = -material_gate
        W[3][outer, 9] = -rim_gate
        W[3][lip, 10] = -rim_gate
        B[3][lip] = color_shift+rim_logits[channel]
        weights['feature_linear.weight'][channel, [inner, outer, lip]] = 1.0
        weights['views_linears.0.weight'][channel, channel] = 1.0
        weights['rgb_linear.weight'][channel, channel] = 1.0
        weights['rgb_linear.bias'][channel] = -color_shift
    weights['alpha_linear.weight'][0, 0] = 24.0/thickness
    assert sum(value.size for value in weights.values()) == 84548
    for value in weights.values():
        if not np.isfinite(value).all():
            raise ValueError('Non-finite analytic parameter.')
    return weights
