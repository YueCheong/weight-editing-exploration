import numpy as np
from scipy import ndimage
import math


def _project(p, camera, intrinsic):
    c = (p - camera[:3, 3]) @ camera[:3, :3]
    depth = -c[:, 2]
    safe = np.maximum(depth, 1.0e-9)
    u = intrinsic[0, 0] * c[:, 0] / safe + intrinsic[0, 2]
    v = intrinsic[1, 2] - intrinsic[1, 1] * c[:, 1] / safe
    return u, v, depth


def _points(indices, axes):
    return np.column_stack([axes[j][indices[:, j]] for j in range(3)])


def _carve(lo, hi, resolution, masks, cameras, intrinsics):
    step = float(np.max(hi - lo)) / float(resolution)
    sizes = np.maximum(1, np.ceil((hi - lo) / step).astype(int))
    axes = [lo[j] + step * (np.arange(sizes[j]) + 0.5) for j in range(3)]
    mesh = np.meshgrid(*axes, indexing='ij')
    p = np.stack(mesh, axis=-1).reshape(-1, 3)
    alive = np.arange(len(p))
    height, width = masks.shape[1:]
    for k in range(len(cameras)):
        kept = []
        for start in range(0, len(alive), 100000):
            ids = alive[start:start + 100000]
            u, v, z = _project(p[ids], cameras[k], intrinsics[k])
            ui = np.rint(u).astype(np.int64)
            vi = np.rint(v).astype(np.int64)
            good = (z >= 2.0) & (z <= 6.0)
            good &= (ui >= 0) & (ui < width) & (vi >= 0) & (vi < height)
            local = np.flatnonzero(good)
            if len(local):
                local = local[masks[k, vi[local], ui[local]]]
                kept.append(ids[local])
        alive = np.concatenate(kept) if kept else np.empty(0, dtype=np.int64)
        if not len(alive):
            break
    occupied = np.zeros(len(p), dtype=bool)
    occupied[alive] = True
    return occupied.reshape(tuple(sizes)), axes, step


def _atlases(images, cameras, intrinsics, masks, occupied, axes, step):
    specifications = [(1, 1), (1, -1), (0, 1), (0, -1), (2, 1)]
    faces = {}
    point_sets = []
    normal_sets = []
    cursor = 0
    for axis, sign in specifications:
        tangents = [j for j in range(3) if j != axis]
        valid = occupied.any(axis=axis)
        if sign > 0:
            first = occupied.shape[axis] - 1 - np.argmax(np.flip(occupied, axis=axis), axis=axis)
        else:
            first = np.argmax(occupied, axis=axis)
        full = np.zeros(valid.shape + (3,), dtype=np.float64)
        full[..., axis] = axes[axis][first] + sign * 0.5 * step
        full[..., tangents[0]] = axes[tangents[0]][:, None]
        full[..., tangents[1]] = axes[tangents[1]][None, :]
        p = full[valid]
        normal = np.zeros_like(p)
        normal[:, axis] = sign
        faces[(axis, sign)] = {
            'axis': axis, 'sign': sign, 'tangents': tangents,
            'u': axes[tangents[0]], 'v': axes[tangents[1]],
            'valid': valid, 'surface': full[..., axis],
            'start': cursor, 'end': cursor + len(p)
        }
        cursor += len(p)
        point_sets.append(p)
        normal_sets.append(normal)
    p = np.concatenate(point_sets)
    normals = np.concatenate(normal_sets)
    boundary = occupied & ~ndimage.binary_erosion(occupied, structure=np.ones((3, 3, 3), dtype=bool))
    cloud = _points(np.argwhere(boundary), axes)
    sums = np.zeros((len(p), 3), dtype=np.float64)
    weights = np.zeros(len(p), dtype=np.float64)
    backup_sums = np.zeros_like(sums)
    backup_weights = np.zeros_like(weights)
    height, width = images.shape[1:3]
    for k in range(len(images)):
        su, sv, sz = _project(cloud, cameras[k], intrinsics[k])
        sx = np.rint(su).astype(np.int64)
        sy = np.rint(sv).astype(np.int64)
        ok = (sz > 0) & (sx >= 0) & (sx < width) & (sy >= 0) & (sy < height)
        depth = np.full(height * width, np.inf, dtype=np.float64)
        np.minimum.at(depth, sy[ok] * width + sx[ok], sz[ok])
        depth = ndimage.minimum_filter(depth.reshape(height, width), size=5, mode='constant', cval=np.inf)
        u, v, z = _project(p, cameras[k], intrinsics[k])
        ui = np.rint(u).astype(np.int64)
        vi = np.rint(v).astype(np.int64)
        inside = (z > 0) & (ui >= 0) & (ui < width) & (vi >= 0) & (vi < height)
        uc = np.clip(ui, 0, width - 1)
        vc = np.clip(vi, 0, height - 1)
        inside &= masks[k, vc, uc]
        toward = cameras[k, :3, 3] - p
        length = np.sqrt(np.sum(toward * toward, axis=1))
        cosine = np.sum(toward * normals, axis=1) / np.maximum(length, 1.0e-9)
        w = np.maximum(cosine, 0.0) ** 10
        w *= inside
        rgb = np.column_stack([
            ndimage.map_coordinates(images[k, :, :, c].astype(np.float64) / 255.0,
                                    [v, u], order=1, mode='constant', cval=1.0,
                                    prefilter=False)
            for c in range(3)
        ])
        w *= np.min(rgb, axis=1) < 0.985
        backup_sums += w[:, None] * rgb
        backup_weights += w
        visible = z <= depth[vc, uc] + 3.5 * step
        w = w * visible
        sums += w[:, None] * rgb
        weights += w
    missing = weights < 1.0e-12
    sums[missing] = backup_sums[missing]
    weights[missing] = backup_weights[missing]
    rgb = sums / np.maximum(weights[:, None], 1.0e-12)
    rgb[weights < 1.0e-12] = 0.5
    for f in faces.values():
        texture = np.full(f['valid'].shape + (3,), 0.5, dtype=np.float64)
        texture[f['valid']] = rgb[f['start']:f['end']]
        f['rgb'] = np.clip(texture, 0.0, 1.0)
    return faces


def _regions(face, mask, step, close=False):
    mask = np.asarray(mask, dtype=bool) & face['valid']
    if close:
        mask = ndimage.binary_closing(mask, structure=np.ones((3, 3), dtype=bool))
    mask = ndimage.binary_fill_holes(mask) & face['valid']
    labels, count = ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))
    result = []
    for label in range(1, count + 1):
        ii, jj = np.nonzero(labels == label)
        if len(ii) < 4:
            continue
        bounds = np.array([
            [face['u'][ii].min() - step * 0.5, face['u'][ii].max() + step * 0.5],
            [face['v'][jj].min() - step * 0.5, face['v'][jj].max() + step * 0.5]
        ])
        result.append({'bounds': bounds, 'ii': ii, 'jj': jj, 'size': len(ii),
                       'color': np.median(face['rgb'][ii, jj], axis=0)})
    result.sort(key=lambda r: (-r['size'], r['bounds'][0, 0], r['bounds'][1, 0]))
    return result


def _stat(values, fallback):
    if len(values):
        return np.median(values, axis=0)
    return np.asarray(fallback, dtype=np.float64)


def _box_color(face, bounds, fallback):
    select = face['valid'].copy()
    select &= (face['u'][:, None] >= bounds[0, 0]) & (face['u'][:, None] <= bounds[0, 1])
    select &= (face['v'][None, :] >= bounds[1, 0]) & (face['v'][None, :] <= bounds[1, 1])
    values = face['rgb'][select]
    return np.mean(values, axis=0) if len(values) else np.asarray(fallback)


def _logit(color):
    color = np.clip(np.asarray(color, dtype=np.float64), 0.025, 0.975)
    return np.log(color) - np.log1p(-color)


def build(images, cameras, intrinsics):
    images = np.asarray(images)
    cameras = np.asarray(cameras, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    if images.ndim != 4 or images.shape[-1] != 3 or len(images) != len(cameras):
        raise ValueError('Expected ordered RGB images and matching cameras.')
    masks = []
    lo = np.full(3, -np.inf)
    hi = np.full(3, np.inf)
    for k in range(len(images)):
        mask = np.min(images[k], axis=2) < 248
        mask = ndimage.binary_fill_holes(mask)
        mask = ndimage.binary_closing(mask, structure=np.ones((3, 3), dtype=bool))
        mask = ndimage.binary_dilation(mask, iterations=1)
        yy, xx = np.nonzero(mask)
        if not len(xx):
            raise ValueError('An input view has no nonwhite foreground.')
        masks.append(mask)
        pixels = np.array([[xx.min(), yy.min()], [xx.min(), yy.max()],
                           [xx.max(), yy.min()], [xx.max(), yy.max()]], dtype=np.float64)
        rays = np.column_stack([
            (pixels[:, 0] - intrinsics[k, 0, 2]) / intrinsics[k, 0, 0],
            -(pixels[:, 1] - intrinsics[k, 1, 2]) / intrinsics[k, 1, 1],
            -np.ones(4)
        ])
        directions = rays @ cameras[k, :3, :3].T
        corners = np.concatenate([cameras[k, :3, 3] + 2.0 * directions,
                                  cameras[k, :3, 3] + 6.0 * directions])
        lo = np.maximum(lo, corners.min(axis=0))
        hi = np.minimum(hi, corners.max(axis=0))
    masks = np.asarray(masks)
    if np.any(hi <= lo):
        raise ValueError('Foreground camera frusta have inconsistent bounds.')
    coarse, ca, coarse_step = _carve(lo, hi, 64, masks, cameras, intrinsics)
    cp = _points(np.argwhere(coarse), ca)
    if not len(cp):
        raise ValueError('The silhouette intersection is empty.')
    lo = cp.min(axis=0) - 1.75 * coarse_step
    hi = cp.max(axis=0) + 1.75 * coarse_step
    occupied, axes, step = _carve(lo, hi, 160, masks, cameras, intrinsics)
    occupied = ndimage.binary_fill_holes(occupied)
    p = _points(np.argwhere(occupied), axes)
    if not len(p):
        raise ValueError('The refined silhouette intersection is empty.')
    lower = p.min(axis=0) - step * 0.5
    upper = p.max(axis=0) + step * 0.5
    extent = upper - lower
    center = (lower + upper) * 0.5
    area = occupied.sum(axis=(0, 1))
    peak = float(area.max())
    floor = axes[2][np.flatnonzero(area >= 0.62 * peak)[0]] - 0.5 * step
    roofline = axes[2][np.flatnonzero(area >= 0.72 * peak)[-1]] + 0.5 * step
    body_height = max(roofline - floor, 8.0 * step)
    opened = ndimage.binary_opening(occupied, structure=np.ones((3, 3, 3), dtype=bool))
    op = _points(np.argwhere(opened), axes)
    body_source = op if len(op) else p
    body = body_source[(body_source[:, 2] >= floor) & (body_source[:, 2] <= roofline)]
    if not len(body):
        body = p
    roof = p[p[:, 2] >= roofline - step]
    low_mask = occupied & (axes[2][None, None, :] < floor - 1.3 * step)
    low_labels, low_count = ndimage.label(low_mask)
    low_sizes = np.bincount(low_labels.ravel())
    low_ids = sorted(range(1, low_count + 1), key=lambda j: (-low_sizes[j], j))
    lower_parts = []
    for label in low_ids:
        if low_sizes[label] < max(5, int(len(p) * 0.00002)):
            continue
        part = _points(np.argwhere(low_labels == label), axes)
        top = part.copy()
        top[:, 2] = floor + 0.5 * step
        lower_parts.append(np.concatenate([part, top]))
        if len(lower_parts) == 6:
            break
    faces = _atlases(images, cameras, intrinsics, masks, occupied, axes, step)
    side_keys = [(1, 1), (1, -1)]
    end_keys = [(0, 1), (0, -1)]
    vertical_keys = side_keys + end_keys
    windows = {}
    window_bottoms = []
    window_tops = []
    for key in vertical_keys:
        f = faces[key]
        lum = f['rgb'].mean(axis=2)
        chroma = np.ptp(f['rgb'], axis=2)
        z = f['v'][None, :]
        mask = (lum < 0.30) & (chroma < 0.19)
        mask &= (z > floor + 0.38 * body_height) & (z < roofline + step)
        candidates = _regions(f, mask, step, close=True)
        valid = []
        for r in candidates:
            span = r['bounds'][:, 1] - r['bounds'][:, 0]
            if span[0] > 0.10 * extent[f['tangents'][0]] and span[1] > 0.13 * body_height:
                valid.append(r)
        valid = valid[:(3 if key[0] == 1 else 1)]
        windows[key] = valid
        for r in valid:
            window_bottoms.append(r['bounds'][1, 0])
            window_tops.append(r['bounds'][1, 1])
    gray_start = (float(np.median(window_bottoms)) if window_bottoms else floor + 0.52 * body_height)
    gray_start -= 0.018 * body_height
    gray_start = float(np.clip(gray_start, floor + 0.25 * body_height, roofline - 0.18 * body_height))
    white_start = (float(np.median(window_tops)) if window_tops else roofline - 0.07 * body_height)
    white_start += 0.02 * body_height
    white_start = float(np.clip(white_start, gray_start + 0.12 * body_height, upper[2]))
    face_colors = {}
    gray_values = []
    for key in vertical_keys:
        f = faces[key]
        rgb = f['rgb']
        lum = rgb.mean(axis=2)
        chroma = np.ptp(rgb, axis=2)
        z = f['v'][None, :]
        select = f['valid'] & (z > floor + 0.08 * body_height) & (z < gray_start - step)
        colorful = select & (chroma > 0.08) & (lum > 0.12)
        fallback = _stat(rgb[select & (lum > 0.18)], np.array([0.4, 0.5, 0.55]))
        face_colors[key] = _stat(rgb[colorful], fallback)
        select_gray = f['valid'] & (z > gray_start) & (z < white_start)
        select_gray &= (lum > 0.36) & (chroma < 0.23)
        gray_values.append(rgb[select_gray])
    body_color = np.median(np.stack(list(face_colors.values())), axis=0)
    top_face = faces[(2, 1)]
    top_select = top_face['valid'] & (top_face['surface'] >= roofline - step)
    roof_color = _stat(top_face['rgb'][top_select], body_color)
    gray_color = _stat(np.concatenate(gray_values), roof_color * 0.85)

    parameters = {}
    widths = [63, 128, 128, 128]
    for j, width in enumerate(widths):
        parameters['pts_linears.%d.weight' % j] = np.zeros((128, width), dtype=np.float64)
        parameters['pts_linears.%d.bias' % j] = np.zeros(128, dtype=np.float64)
    parameters['alpha_linear.weight'] = np.zeros((1, 128), dtype=np.float64)
    parameters['alpha_linear.bias'] = np.zeros(1, dtype=np.float64)
    parameters['feature_linear.weight'] = np.zeros((128, 128), dtype=np.float64)
    parameters['feature_linear.bias'] = np.zeros(128, dtype=np.float64)
    parameters['views_linears.0.weight'] = np.zeros((64, 155), dtype=np.float64)
    parameters['views_linears.0.bias'] = np.zeros(64, dtype=np.float64)
    parameters['rgb_linear.weight'] = np.zeros((3, 64), dtype=np.float64)
    parameters['rgb_linear.bias'] = _logit(body_color)
    counts = [0, 0, 0]
    color_records = []

    def node(layer, entries, bias=0.0):
        index = counts[layer]
        if index >= 128:
            raise ValueError('Analytic construction exceeded a hidden-layer width.')
        counts[layer] += 1
        weight = parameters['pts_linears.%d.weight' % layer]
        for column, value in entries.items():
            weight[index, int(column)] += float(value)
        parameters['pts_linears.%d.bias' % layer][index] = float(bias)
        return index

    offset = 1.0 - lower
    coordinates = [node(0, {j: 10.0}, offset[j]) for j in range(3)]

    def affine_first(normal, bias):
        return node(0, {j: 10.0 * normal[j] for j in range(3)}, bias)

    def affine_second(normal, bias):
        return node(1, {coordinates[j]: normal[j] for j in range(3)},
                    bias - float(np.dot(normal, offset)))

    def polytope(points, normals):
        violations = []
        for normal in normals:
            normal = np.asarray(normal, dtype=np.float64)
            normal = normal / math.sqrt(float(np.sum(normal * normal)))
            support = float(np.max(points @ normal)) + 0.45 * step * float(np.sum(np.abs(normal)))
            violations.append(affine_first(normal, -support))
        feather = max(0.45 * step, 0.005)
        return node(1, {j: -1.0 / feather for j in violations}, 1.0)

    normals26 = []
    normals18 = []
    for x in (-1, 0, 1):
        for y in (-1, 0, 1):
            for z in (-1, 0, 1):
                nonzero = int(x != 0) + int(y != 0) + int(z != 0)
                if nonzero:
                    normals26.append((x, y, z))
                    if nonzero <= 2:
                        normals18.append((x, y, z))
    geometry_nodes = [polytope(body, normals26)]
    if len(roof):
        geometry_nodes.append(polytope(roof, normals18))
    lower_normals = [(math.cos(j * math.pi / 4.0), 0.0, math.sin(j * math.pi / 4.0)) for j in range(8)]
    lower_normals += [(0.0, 1.0, 0.0), (0.0, -1.0, 0.0)]
    for part in lower_parts:
        geometry_nodes.append(polytope(part, lower_normals))
    density_node = node(2, {j: 1.0 for j in geometry_nodes})
    gate0 = {}
    gate1 = {}
    for key in vertical_keys:
        axis, sign = key
        normal = np.zeros(3)
        normal[axis] = -sign
        threshold = sign * center[axis] + 0.18 * extent[axis]
        gate0[key] = affine_first(normal, threshold)
        gate1[key] = node(1, {gate0[key]: 1.0})

    def record(index, color, base):
        if len(color_records) >= 64:
            raise ValueError('Analytic construction exceeded the color-head width.')
        color_records.append((index, _logit(color) - _logit(base)))

    def band(start, width):
        normal = np.array([0.0, 0.0, 1.0 / width])
        a = affine_second(normal, -start / width)
        b = affine_second(normal, -start / width - 1.0)
        return node(2, {a: 1.0, b: -1.0}), a

    gray_band, gray_ramp = band(gray_start, max(1.5 * step, 0.025 * body_height))
    record(gray_band, gray_color, body_color)
    white_band, unused = band(white_start, max(2.0 * step, 0.045 * body_height))
    record(white_band, roof_color, gray_color)
    for key in vertical_keys:
        transition = max(step, 0.05 * extent[key[0]])
        idx = node(2, {gate1[key]: -1.0 / transition, gray_ramp: -1.0}, 1.0)
        record(idx, face_colors[key], body_color)

    def rectangle(key, bounds, color, base, feather=None, frame=None):
        number = 2 if frame is not None else 1
        if counts[1] + 4 > 128 or counts[2] + number > 128 or len(color_records) + number > 64:
            return None
        if feather is None:
            feather = max(step * 0.7, 0.005)
        tangents = faces[key]['tangents']
        edges = []
        for j, axis in enumerate(tangents):
            normal = np.zeros(3)
            normal[axis] = -1.0
            edges.append(affine_second(normal, bounds[j, 0]))
            normal = np.zeros(3)
            normal[axis] = 1.0
            edges.append(affine_second(normal, -bounds[j, 1]))
        def mask(width):
            terms = {j: -1.0 / width for j in edges}
            terms[gate1[key]] = -1.0 / width
            return node(2, terms, 1.0)
        if frame is not None:
            outer = mask(max(2.0 * step, feather * 2.5))
            record(outer, frame, base)
            inner = mask(feather)
            record(inner, color, frame)
            return inner
        inner = mask(feather)
        record(inner, color, base)
        return inner

    def ellipse(key, middle, radii, color, base, edge=0.20):
        if counts[0] + 1 > 128 or counts[1] + 2 > 128 or counts[2] + 1 > 128 or len(color_records) >= 64:
            return None
        entries = {}
        bias = 0.5 + 1.0 / edge
        frequency = 16.0 / 10.0
        for axis, location, radius in zip(faces[key]['tangents'], middle, radii):
            radius = max(float(radius), 0.65 * step)
            amplitude = 2.0 / (frequency * frequency * radius * radius * edge)
            entries[27 + axis] = amplitude * math.sin(frequency * location)
            entries[30 + axis] = amplitude * math.cos(frequency * location)
            bias -= amplitude
        radial = node(0, entries, bias)
        terms = {radial: 1.0, gate0[key]: -200.0 / max(extent[key[0]], step)}
        a = node(1, terms)
        b = node(1, terms, -1.0)
        idx = node(2, {a: 1.0, b: -1.0})
        record(idx, color, base)
        return idx

    for key in vertical_keys:
        f = faces[key]
        for r in windows[key]:
            component = np.zeros_like(f['valid'])
            component[r['ii'], r['jj']] = True
            ring = ndimage.binary_dilation(component, iterations=2) & ~component & f['valid']
            values = f['rgb'][ring]
            if len(values):
                values = values[values.mean(axis=1) > 0.30]
            frame_color = np.quantile(values, 0.65, axis=0) if len(values) else gray_color
            dark_color = np.quantile(f['rgb'][r['ii'], r['jj']], 0.40, axis=0)
            bounds = r['bounds'].copy()
            bounds[:, 0] += 0.35 * step
            bounds[:, 1] -= 0.35 * step
            rectangle(key, bounds, dark_color, gray_color, feather=0.7 * step, frame=frame_color)

    for key in side_keys:
        f = faces[key]
        lum = f['rgb'].mean(axis=2)
        chroma = np.ptp(f['rgb'], axis=2)
        mask = (lum < 0.29) & ((chroma < 0.12) | (lum < 0.13))
        mask &= f['v'][None, :] < floor + 0.40 * body_height
        candidates = _regions(f, mask, step, close=True)
        wheels = []
        for r in candidates:
            b = r['bounds']
            span = b[:, 1] - b[:, 0]
            middle = b.mean(axis=1)
            ratio = span[0] / max(span[1], step)
            interior = lower[0] + 0.08 * extent[0] < middle[0] < upper[0] - 0.08 * extent[0]
            if interior and 0.52 < ratio < 1.75 and span[0] > 0.055 * extent[0] and span[1] > 0.08 * body_height:
                wheels.append(r)
        for r in wheels[:2]:
            b = r['bounds']
            middle = b.mean(axis=1)
            radii = (b[:, 1] - b[:, 0]) * 0.5
            du = (f['u'][:, None] - middle[0]) / max(radii[0], step)
            dv = (f['v'][None, :] - middle[1]) / max(radii[1], step)
            radius2 = du * du + dv * dv
            tire_region = f['valid'] & (radius2 > 0.40) & (radius2 < 1.0)
            hub_region = f['valid'] & (radius2 < 0.30)
            tire_color = _stat(f['rgb'][tire_region], r['color'])
            hub_color = np.mean(f['rgb'][hub_region], axis=0) if np.any(hub_region) else tire_color
            ellipse(key, middle, radii, tire_color, face_colors[key])
            ellipse(key, middle, radii * 0.55, hub_color, tire_color)

    front_key = (0, 1)
    f = faces[front_key]
    lum = f['rgb'].mean(axis=2)
    chroma = np.ptp(f['rgb'], axis=2)
    z = f['v'][None, :]
    pupil_mask = (lum < 0.24) & (chroma < 0.16)
    pupil_mask &= (z > floor + 0.20 * body_height) & (z < gray_start - step)
    pupil_candidates = _regions(f, pupil_mask, step)
    pupils = []
    for r in pupil_candidates:
        span = r['bounds'][:, 1] - r['bounds'][:, 0]
        ratio = span[0] / max(span[1], step)
        if 0.45 < ratio < 2.0 and span[0] < 0.23 * extent[1] and span[1] < 0.24 * body_height:
            pupils.append(r)
    pupils = sorted(pupils[:2], key=lambda r: r['bounds'][0].mean())
    mouth = None
    if len(pupils) == 2:
        eye_centers = np.stack([r['bounds'].mean(axis=1) for r in pupils])
        separation = float(eye_centers[1, 0] - eye_centers[0, 0])
        if separation > 4.0 * step:
            for r, middle in zip(pupils, eye_centers):
                outer_radii = np.array([0.23 * separation, 0.24 * separation])
                du = (f['u'][:, None] - middle[0]) / outer_radii[0]
                dv = (f['v'][None, :] - middle[1]) / outer_radii[1]
                rr = du * du + dv * dv
                annulus = f['valid'] & (rr > 0.25) & (rr < 0.90)
                pale = _stat(f['rgb'][annulus], face_colors[front_key])
                ellipse(front_key, middle, outer_radii, pale, face_colors[front_key])
                pupil_radii = (r['bounds'][:, 1] - r['bounds'][:, 0]) * 0.48
                ellipse(front_key, middle, pupil_radii, r['color'], pale)
            mouth_middle = eye_centers.mean(axis=0) + np.array([0.0, -0.55 * separation])
            mouth_radii = np.array([0.29 * separation, 0.145 * separation])
            bounds = np.column_stack([mouth_middle - mouth_radii, mouth_middle + mouth_radii])
            select = f['valid'].copy()
            select &= (f['u'][:, None] >= bounds[0, 0]) & (f['u'][:, None] <= bounds[0, 1])
            select &= (f['v'][None, :] >= bounds[1, 0]) & (f['v'][None, :] <= bounds[1, 1])
            rgb = f['rgb']
            neutral = select & (rgb[:, :, 0] > 0.84 * rgb[:, :, 1]) & (rgb[:, :, 0] > 0.84 * rgb[:, :, 2])
            mouth_color = _stat(rgb[neutral], gray_color)
            ellipse(front_key, mouth_middle, mouth_radii, mouth_color, face_colors[front_key])
            mouth = (mouth_middle, mouth_radii, mouth_color)

    rear_key = (0, -1)
    f = faces[rear_key]
    rgb = f['rgb']
    red = (rgb[:, :, 0] > 1.22 * rgb[:, :, 1]) & (rgb[:, :, 0] > 1.15 * rgb[:, :, 2])
    red &= (rgb[:, :, 0] > 0.16) & (f['v'][None, :] < gray_start)
    lights = _regions(f, red, step)
    lights = [r for r in lights if np.all(r['bounds'][:, 1] - r['bounds'][:, 0] < 0.20 * body_height)]
    for r in lights[:4]:
        ellipse(rear_key, r['bounds'].mean(axis=1),
                (r['bounds'][:, 1] - r['bounds'][:, 0]) * 0.5,
                r['color'], face_colors[rear_key])

    for key in end_keys:
        f = faces[key]
        lum = f['rgb'].mean(axis=2)
        chroma = np.ptp(f['rgb'], axis=2)
        mask = (lum < 0.30) & (chroma < 0.19) & (f['v'][None, :] < floor + 0.17 * body_height)
        candidates = _regions(f, mask, step, close=True)
        candidates = [r for r in candidates if r['bounds'][0, 1] - r['bounds'][0, 0] > 0.45 * extent[1]]
        if candidates:
            r = candidates[0]
            rectangle(key, r['bounds'], r['color'], face_colors[key])

    if mouth is not None:
        middle, radii, mouth_color = mouth
        for fraction in (-0.5, 0.0, 0.5):
            half_width = 0.80 * radii[0] * math.sqrt(1.0 - fraction * fraction)
            height = middle[1] + fraction * radii[1]
            bounds = np.array([[middle[0] - half_width, middle[0] + half_width],
                               [height - 0.10 * radii[1], height + 0.10 * radii[1]]])
            rectangle(front_key, bounds, face_colors[front_key], mouth_color, feather=0.35 * step)

    for key in side_keys:
        ordered = sorted(windows[key], key=lambda r: r['bounds'][0].mean())
        if not ordered:
            continue
        middle_window = ordered[len(ordered) // 2]
        for location in middle_window['bounds'][0]:
            bounds = np.array([[location - 0.35 * step, location + 0.35 * step],
                               [floor + 0.08 * body_height, gray_start - 0.03 * body_height]])
            color = _box_color(faces[key], bounds, face_colors[key])
            rectangle(key, bounds, color, face_colors[key], feather=0.35 * step)
    for key in side_keys:
        if not windows[key]:
            continue
        driver = max(windows[key], key=lambda r: r['bounds'][0].mean())
        b = driver['bounds']
        location = b[0, 0] + 0.25 * (b[0, 1] - b[0, 0])
        height = gray_start - 0.095 * body_height
        bounds = np.array([[location - 0.022 * extent[0], location + 0.022 * extent[0]],
                           [height - 0.012 * body_height, height + 0.012 * body_height]])
        color = _box_color(faces[key], bounds, face_colors[key])
        rectangle(key, bounds, color, face_colors[key], feather=0.35 * step)

    for j in range(counts[2]):
        parameters['pts_linears.3.weight'][j, j] = 1.0
    parameters['alpha_linear.weight'][0, density_node] = 120.0
    for channel, (index, coefficient) in enumerate(color_records):
        parameters['feature_linear.weight'][channel, index] = 1.0
        parameters['views_linears.0.weight'][channel, channel] = 1.0
        parameters['rgb_linear.weight'][:, channel] = coefficient
    result = {name: np.asarray(value, dtype=np.float32) for name, value in parameters.items()}
    if sum(value.size for value in result.values()) != 84548:
        raise ValueError('Unexpected parameter count.')
    if not all(np.isfinite(value).all() for value in result.values()):
        raise ValueError('Nonfinite analytic coefficient.')
    return result
