"""Independent matrix, mesh-intersection and depth-buffer checks."""
import numpy as np


def project(vertices, k, world_to_cv):
    cv = np.asarray(vertices) @ world_to_cv[:3, :3].T + world_to_cv[:3, 3]
    pixels = cv @ k.T
    return pixels[:, :2] / pixels[:, 2:], cv[:, 2]


def triangle_intersections(origins, directions, triangles):
    """Möller–Trumbore in double precision. Rays need not be normalized."""
    v0, v1, v2 = np.moveaxis(np.asarray(triangles, dtype='d'), 1, 0)
    edge1, edge2 = v1 - v0, v2 - v0
    dirs = np.asarray(directions, dtype='d')[:, None, :]
    offset = np.asarray(origins, dtype='d').reshape(-1, 1, 3) - v0
    cross1 = np.cross(dirs, edge2)
    determinant = np.einsum('rti,ti->rt', cross1, edge1)
    with np.errstate(divide='ignore', invalid='ignore'):
        u = np.sum(offset * cross1, axis=-1) / determinant
        cross2 = np.cross(offset, edge1)
        v = np.sum(dirs * cross2, axis=-1) / determinant
        t = np.einsum('rti,ti->rt', np.broadcast_to(cross2, cross1.shape), edge2) / determinant
        valid = (abs(determinant) > 1e-10) & (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9) & (t > 0)
    return np.where(valid, t, np.inf)


def verify_geometry(k, w2c, blender_c2w, vertices, faces, triangle_ids, ids, depth, centers,
                    seed, center_projector=None):
    errors = []
    r = w2c[:3, :3]
    rotation_ok = np.allclose(r @ r.T, np.eye(3), atol=2e-6) and np.isclose(np.linalg.det(r), 1.)
    c2w = np.linalg.inv(w2c)
    convention_ok = np.allclose(c2w, blender_c2w @ np.diag([1., -1., -1., 1.]), atol=2e-6)
    if not (rotation_ok and convention_ok):
        errors.append('camera_convention')
    width, height = ids.shape[1], ids.shape[0]
    rng = np.random.default_rng(seed)
    yy, xx = np.unravel_index(rng.choice(ids.size, min(144, ids.size), replace=False), ids.shape)
    positions = [(yy, xx)]
    for obj in centers:
        y, x = np.where(ids == obj['id'])
        if y.size:
            sample = rng.choice(y.size, min(12, y.size), replace=False)
            positions.append((y[sample], x[sample]))
    ys = np.concatenate([p[0] for p in positions])
    xs = np.concatenate([p[1] for p in positions])
    pixels = np.column_stack([xs + .5, ys + .5, np.ones(len(xs))])
    dirs = pixels @ np.linalg.inv(k).T @ c2w[:3, :3].T
    origin = c2w[:3, 3]
    expected_t, expected_ids = [], []
    for start in range(0, len(xs), 32):
        intersections = triangle_intersections(origin, dirs[start:start + 32], vertices[faces])
        best = np.argmin(intersections, axis=1)
        ranges = intersections[np.arange(len(best)), best]
        expected_t.extend(ranges)
        expected_ids.extend(np.where(np.isfinite(ranges), triangle_ids[best], 0))
    expected_t = np.array(expected_t)
    expected_ids = np.array(expected_ids)
    actual = depth[ys, xs]
    finite = np.isfinite(actual) & np.isfinite(expected_t)
    mask_diff = int(np.count_nonzero(ids[ys, xs] != expected_ids))
    missing_diff = int(np.count_nonzero(np.isfinite(actual) != np.isfinite(expected_t)))
    metric = float(np.max(np.abs(actual[finite] - expected_t[finite]))) if np.any(finite) else 0.
    if mask_diff:
        errors.append('ray_instance')
    if missing_diff or metric > .001:
        errors.append('ray_metric_depth')
    if set(np.unique(ids)) - ({0} | {o['id'] for o in centers}):
        errors.append('unknown_instance')
    if np.any((~np.isfinite(depth)) & (ids != 0)) or np.any(depth[np.isfinite(depth)] <= 0):
        errors.append('invalid_depth')
    projection_error = 0.
    for obj in centers:
        center = np.array(obj['world_center'])
        pixel, z = project(center[None, :], k, w2c)
        cv = w2c @ np.r_[center, 1.]
        if (not np.allclose(cv[:3], obj['camera_center'], atol=2e-6)
            or abs(z[0] - obj['axial_center_depth']) > .00001
            or abs(np.linalg.norm(center - origin) - obj['camera_distance']) > .00001):
            errors.append('object_center')
        measured = np.array(center_projector(center) if center_projector else obj['projected_center'])
        projection_error = max(projection_error, float(abs(pixel[0] - measured).max()))
        if not obj['visible_pixels']:
            continue
        y, x = np.where(ids == obj['id'])
        if not x.size:
            errors.append('mask_projection_bounds')
            continue
        actual_box = [int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1]
        xmin, ymin, xmax, ymax = obj['projected_bbox']
        within = (x.min() + .51 >= xmin and y.min() + .51 >= ymin
                  and x.max() + .49 <= xmax and y.max() + .49 <= ymax)
        if actual_box != obj['visible_bbox'] or not within or len(x) != obj['visible_pixels']:
            errors.append('mask_projection_bounds')
    if projection_error > .025:
        errors.append('camera_projection')
    return dict(errors=sorted(set(errors)), rays=len(xs), mask_mismatches=mask_diff,
                depth_missing_mismatches=missing_diff, max_depth_error_m=metric,
                max_projection_error_px=projection_error, image_size=[width, height])
