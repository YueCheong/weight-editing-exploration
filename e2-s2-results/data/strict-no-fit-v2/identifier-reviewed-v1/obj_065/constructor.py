import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, minimum_filter, binary_erosion
from scipy.spatial import cKDTree


def _empty_state():
    p = {}
    for i, nin in enumerate((63, 128, 128, 128)):
        p['pts_linears.%d.weight' % i] = np.zeros((128, nin), dtype=np.float32)
        p['pts_linears.%d.bias' % i] = np.zeros(128, dtype=np.float32)
    for name, nout, nin in (
        ('alpha_linear', 1, 128),
        ('feature_linear', 128, 128),
        ('views_linears.0', 64, 155),
        ('rgb_linear', 3, 64),
    ):
        p[name + '.weight'] = np.zeros((nout, nin), dtype=np.float32)
        p[name + '.bias'] = np.zeros(nout, dtype=np.float32)
    return p


def _bilinear(a, u, v):
    height, width = a.shape[:2]
    x = np.clip(u, 0.0, width - 1.0)
    y = np.clip(v, 0.0, height - 1.0)
    x0 = np.floor(x).astype(np.intp)
    y0 = np.floor(y).astype(np.intp)
    x1 = np.minimum(x0 + 1, width - 1)
    y1 = np.minimum(y0 + 1, height - 1)
    tx = x - x0
    ty = y - y0
    if a.ndim == 3:
        tx = tx[:, None]
        ty = ty[:, None]
    return ((1.0 - ty) * ((1.0 - tx) * a[y0, x0] + tx * a[y0, x1])
            + ty * ((1.0 - tx) * a[y1, x0] + tx * a[y1, x1]))


def _project(points, camera, intrinsic):
    # Row-vector equivalent of R.T @ (X - t); no matrix inverse.
    pc = (points - camera[:3, 3]) @ camera[:3, :3]
    depth = -pc[:, 2]
    denominator = np.maximum(depth, 1.0e-12)
    u = intrinsic[0, 0] * pc[:, 0] / denominator + intrinsic[0, 2]
    v = -intrinsic[1, 1] * pc[:, 1] / denominator + intrinsic[1, 2]
    return u, v, depth


def _carve(lo, hi, n, signed_masks, cameras, intrinsics):
    axes = [np.linspace(lo[j], hi[j], n) for j in range(3)]
    points = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1, 3)
    active = np.arange(len(points), dtype=np.intp)
    height, width = signed_masks.shape[1:]
    for view in range(len(cameras)):
        pieces = []
        for begin in range(0, len(active), 131072):
            ids = active[begin:begin + 131072]
            u, v, depth = _project(points[ids], cameras[view], intrinsics[view])
            valid = ((depth >= 2.0) & (depth <= 6.0)
                     & (u >= 0.0) & (u <= width - 1.0)
                     & (v >= 0.0) & (v <= height - 1.0))
            valid &= _bilinear(signed_masks[view], u, v) >= -0.6
            pieces.append(ids[valid])
        active = np.concatenate(pieces) if pieces else np.empty(0, dtype=np.intp)
        if len(active) == 0:
            break
    occupied = np.zeros(n * n * n, dtype=bool)
    occupied[active] = True
    return occupied.reshape(n, n, n), axes


def _surface_colors(occupied, lo, step, images, cameras, intrinsics,
                    signed_masks, view_weights, fallback):
    shell = occupied & ~binary_erosion(occupied)
    ijk = np.argwhere(shell)
    surface = lo[None, :] + ijk * step[None, :]
    smooth = gaussian_filter(occupied.astype(np.float32), 0.9)
    gradients = np.gradient(smooth, *step)
    index = tuple(ijk.T)
    normals = -np.column_stack([g[index] for g in gradients]).astype(np.float64)
    normals /= np.maximum(np.sqrt(np.sum(normals * normals, axis=1)), 1.0e-12)[:, None]
    del smooth, gradients
    surface += 0.25 * float(np.min(step)) * normals
    sums = np.zeros((len(surface), 3), dtype=np.float64)
    mass = np.zeros(len(surface), dtype=np.float64)
    height, width = images.shape[1:3]
    tolerance = 2.2 * float(np.max(step))
    for view in range(len(images)):
        u, v, depth = _project(surface, cameras[view], intrinsics[view])
        valid = ((depth > 0.0) & (u >= 0.0) & (u <= width - 1.0)
                 & (v >= 0.0) & (v <= height - 1.0))
        iu = np.clip(np.rint(u), 0, width - 1).astype(np.intp)
        iv = np.clip(np.rint(v), 0, height - 1).astype(np.intp)
        flat_pixel = iv * width + iu
        zbuffer = np.full(height * width, np.inf, dtype=np.float64)
        np.minimum.at(zbuffer, flat_pixel[valid], depth[valid])
        front = minimum_filter(zbuffer.reshape(height, width), size=3,
                               mode='constant', cval=np.inf)
        to_camera = cameras[view, :3, 3] - surface
        length = np.sqrt(np.sum(to_camera * to_camera, axis=1))
        facing = np.sum(normals * to_camera, axis=1) / np.maximum(length, 1.0e-12)
        visible = (valid & (depth <= front[iv, iu] + tolerance)
                   & (_bilinear(signed_masks[view], u, v) > 1.5)
                   & (facing > 0.0))
        weight = view_weights[view] * np.maximum(facing, 0.0) ** 2 * visible
        picture = gaussian_filter(images[view].astype(np.float32) / 255.0,
                                  sigma=(0.65, 0.65, 0.0), mode='nearest')
        samples = _bilinear(picture, u, v)
        sums += weight[:, None] * samples
        mass += weight
    colors = np.broadcast_to(fallback, (len(surface), 3)).copy()
    known = np.flatnonzero(mass > 1.0e-10)
    if len(known):
        colors[known] = sums[known] / mass[known, None]
        missing = np.flatnonzero(mass <= 1.0e-10)
        if len(missing):
            nearest = cKDTree(surface[known]).query(surface[missing], k=1)[1]
            colors[missing] = colors[known[nearest]]
    return surface, np.clip(colors, 0.004, 0.996)


def build(images, cameras, intrinsics):
    images = np.asarray(images)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    p = _empty_state()
    count = len(images)
    if count == 0:
        return p
    masks = np.min(images, axis=-1) < 250
    if np.any(np.sum(masks, axis=(1, 2)) == 0):
        return p
    signed_masks = np.empty(masks.shape, dtype=np.float32)
    image_means = np.empty((count, 3), dtype=np.float64)
    for view in range(count):
        inside = distance_transform_edt(masks[view])
        outside = distance_transform_edt(~masks[view])
        signed_masks[view] = inside - outside
        interior = inside > 2.0
        if not np.any(interior):
            interior = masks[view]
        image_means[view] = np.mean(images[view][interior], axis=0) / 255.0
    directions = cameras[:, :3, 2].copy()
    directions /= np.sqrt(np.sum(directions * directions, axis=1))[:, None]
    angular_dot = np.clip(directions @ directions.T, -1.0, 1.0)
    view_weights = 1.0 / np.sum(np.exp((angular_dot - 1.0) / 0.045), axis=1)
    fallback = np.sum(view_weights[:, None] * image_means, axis=0) / np.sum(view_weights)
    fallback = np.clip(fallback, 0.004, 0.996)

    # Each truncated silhouette bounding rectangle supplies a conservative
    # world-axis bounding box. Intersect these boxes without solving systems.
    lo = np.full(3, -np.inf)
    hi = np.full(3, np.inf)
    for view in range(count):
        yy, xx = np.nonzero(masks[view])
        us = (float(xx.min()) - 1.0, float(xx.max()) + 1.0)
        vs = (float(yy.min()) - 1.0, float(yy.max()) + 1.0)
        k = intrinsics[view]
        rays = np.array([[(u - k[0, 2]) / k[0, 0],
                          -(v - k[1, 2]) / k[1, 1], -1.0]
                         for u in us for v in vs], dtype=np.float64)
        corners_camera = (np.array([2.0, 6.0])[:, None, None] * rays[None, :, :]).reshape(-1, 3)
        corners = corners_camera @ cameras[view, :3, :3].T + cameras[view, :3, 3]
        lo = np.maximum(lo, np.min(corners, axis=0))
        hi = np.minimum(hi, np.max(corners, axis=0))
    if not np.all(np.isfinite(lo)) or not np.all(hi > lo):
        return p

    coarse, coarse_axes = _carve(lo, hi, 64, signed_masks, cameras, intrinsics)
    coarse_indices = np.argwhere(coarse)
    if len(coarse_indices) == 0:
        return p
    coarse_step = (hi - lo) / 63.0
    fine_lo = np.maximum(lo, lo + coarse_indices.min(axis=0) * coarse_step - 2.0 * coarse_step)
    fine_hi = np.minimum(hi, lo + coarse_indices.max(axis=0) * coarse_step + 2.0 * coarse_step)
    del coarse, coarse_indices, coarse_axes
    occupied, axes = _carve(fine_lo, fine_hi, 128, signed_masks, cameras, intrinsics)
    occupied_indices = np.argwhere(occupied)
    if len(occupied_indices) == 0:
        return p
    step = (fine_hi - fine_lo) / 127.0
    object_lo = fine_lo + (occupied_indices.min(axis=0) - 0.5) * step
    object_hi = fine_lo + (occupied_indices.max(axis=0) + 0.5) * step
    del occupied_indices

    # A fixed 5-by-5-by-4 partition: the shortest extent receives four cells.
    dims = np.full(3, 5, dtype=np.intp)
    dims[int(np.argmin(object_hi - object_lo))] = 4
    cell_edges = [np.linspace(object_lo[a], object_hi[a], int(dims[a]) + 1)
                  for a in range(3)]
    distance = distance_transform_edt(occupied, sampling=tuple(step))
    centers = np.zeros((100, 3), dtype=np.float64)
    radii = np.zeros(100, dtype=np.float64)
    for slot, cell in enumerate(np.ndindex(tuple(dims))):
        starts = []
        stops = []
        for a in range(3):
            starts.append(int(np.searchsorted(axes[a], cell_edges[a][cell[a]], side='left')))
            stops.append(int(np.searchsorted(axes[a], cell_edges[a][cell[a] + 1], side='left')))
        if any(stops[a] <= starts[a] for a in range(3)):
            continue
        block = distance[tuple(slice(starts[a], stops[a]) for a in range(3))]
        maximum_index = int(np.argmax(block))
        clearance = float(block.flat[maximum_index])
        if clearance <= 0.0:
            continue
        ijk = np.array(np.unravel_index(maximum_index, block.shape)) + np.array(starts)
        centers[slot] = fine_lo + ijk * step
        radii[slot] = 1.02 * max(clearance - 0.3 * float(np.min(step)),
                                 0.7 * float(np.min(step)))
    del distance

    color_lo = object_lo - 1.5 * step
    color_hi = object_hi + 1.5 * step
    color_axes = [np.linspace(color_lo[a], color_hi[a], int(dims[a])) for a in range(3)]
    color_step = (color_hi - color_lo) / (dims - 1)
    nodes = np.stack(np.meshgrid(*color_axes, indexing='ij'), axis=-1).reshape(-1, 3)
    surface, surface_colors = _surface_colors(
        occupied, fine_lo, step, images, cameras, intrinsics,
        signed_masks, view_weights, fallback)
    neighbors = min(48, len(surface))
    distances, indices = cKDTree(surface).query(nodes, k=neighbors)
    if neighbors == 1:
        distances = distances[:, None]
        indices = indices[:, None]
    interpolation_weights = 1.0 / (distances * distances + (1.5 * float(np.max(step))) ** 2)
    node_colors = np.sum(interpolation_weights[:, :, None] * surface_colors[indices], axis=1)
    node_colors /= np.sum(interpolation_weights, axis=1)[:, None]
    node_colors = np.clip(node_colors, 0.004, 0.996)

    w0 = p['pts_linears.0.weight']
    b0 = p['pts_linears.0.bias']
    w1 = p['pts_linears.1.weight']
    b1 = p['pts_linears.1.bias']
    w2 = p['pts_linears.2.weight']
    b2 = p['pts_linears.2.bias']
    w3 = p['pts_linears.3.weight']
    b3 = p['pts_linears.3.bias']

    # Encoding channels 15:18 and 18:21 are sin(4*q), cos(4*q).
    # With q=X/10 this gives the bounded quadratic approximation
    # r^2 - 12.5 * sum_a(1 - cos(0.4*(X_a-center_a))).
    maximum_density_sum = 0.0
    for slot in range(100):
        radius = radii[slot]
        if radius <= 0.0:
            continue
        angle = 0.4 * centers[slot]
        w0[slot, 15:18] = 12.5 * np.sin(angle)
        w0[slot, 18:21] = 12.5 * np.cos(angle)
        b0[slot] = radius * radius - 37.5
        w1[0, slot] = 8000.0 / (radius ** 3)
        maximum_density_sum += 8000.0 / radius

    # The other 28 first-layer units are signed coordinate hinges.
    hinges = {}
    channel = 100
    for a in range(3):
        for j, coordinate in enumerate(color_axes[a]):
            hinges[(a, j)] = (channel, channel + 1)
            w0[channel, a] = 10.0 / color_step[a]
            b0[channel] = -coordinate / color_step[a]
            w0[channel + 1, a] = -10.0 / color_step[a]
            b0[channel + 1] = coordinate / color_step[a]
            channel += 2

    # Remove remote periodic copies using the same endpoint hinges.
    for a in range(3):
        lower_outside = hinges[(a, 0)][1]
        upper_outside = hinges[(a, int(dims[a]) - 1)][0]
        w1[0, lower_outside] = -2.0 * maximum_density_sum
        w1[0, upper_outside] = -2.0 * maximum_density_sum

    # Overlapping compact pyramids for direct, normalized color interpolation.
    for slot, cell in enumerate(np.ndindex(tuple(dims))):
        row = slot + 1
        b1[row] = 1.0
        for a in range(3):
            positive, negative = hinges[(a, cell[a])]
            w1[row, positive] = -0.5
            w1[row, negative] = -0.5

    w2[0, 0] = 1.0
    epsilon = 0.002
    for c in range(3):
        numerator = 1 + 2 * c
        complement = numerator + 1
        w2[numerator, 1:101] = node_colors[:, c]
        w2[complement, 1:101] = 1.0 - node_colors[:, c]
        b2[numerator] = epsilon * fallback[c]
        b2[complement] = epsilon * (1.0 - fallback[c])

    # Fixed interpolation of the known logarithm function, not data fitting.
    # sigmoid(log(A)-log(B)) = A/(A+B).
    knots = np.geomspace(0.001, 6.0, 21)
    slopes = np.diff(np.log(knots)) / np.diff(knots)
    coefficients = np.concatenate(([slopes[0]], np.diff(slopes), [-slopes[-1]]))
    w3[0, 0] = 1.0
    feature_weight = p['feature_linear.weight']
    for c in range(3):
        for side in range(2):
            argument = 1 + 2 * c + side
            first = 1 + (2 * c + side) * 21
            for j in range(21):
                row = first + j
                w3[row, argument] = 1.0
                b3[row] = -knots[j]
                feature_weight[c, row] = coefficients[j] * (1.0 if side == 0 else -1.0)
    p['alpha_linear.weight'][0, 0] = 1.0

    # Preserve signed RGB logits through the required view-layer ReLU.
    # Direction channels are intentionally unused for this diffuse field.
    for c in range(3):
        p['views_linears.0.weight'][c, c] = 1.0
        p['views_linears.0.weight'][c + 3, c] = -1.0
        p['rgb_linear.weight'][c, c] = 1.0
        p['rgb_linear.weight'][c, c + 3] = -1.0
    return p
