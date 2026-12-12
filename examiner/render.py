"""Headless Blender CPU renderer and independent geometric checks."""
import math
from pathlib import Path
import resource
from time import perf_counter

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from examiner.geometry import verify_geometry
from examiner.mesh import material, mesh_arrays, primitive, target_mesh, weld_arrays


def camera_setup(scene, recipe, size):
    camera = recipe['camera']
    aim = Vector((0, .05, recipe['support']['top'] + .27))
    yaw, elevation, distance = (camera[x] for x in ('yaw', 'elevation', 'distance'))
    eye = aim + distance * Vector((math.sin(yaw) * math.cos(elevation),
                                   -math.cos(yaw) * math.cos(elevation), math.sin(elevation)))
    cam_data = bpy.data.cameras.new('calibrated camera')
    cam_data.lens = 43.
    cam_data.sensor_fit = 'HORIZONTAL'
    cam_data.sensor_width = 36.
    cam_data.clip_end = 100.
    cam = bpy.data.objects.new('calibrated camera', cam_data)
    scene.collection.objects.link(cam)
    cam.location = eye
    cam.rotation_euler = (aim - eye).to_track_quat('-Z', 'Y').to_euler()
    scene.camera = cam
    bpy.context.view_layer.update()
    b2w = np.array(cam.matrix_world, dtype='d')
    world_to_cv = np.diag([1., -1., -1., 1.]) @ np.linalg.inv(b2w)
    focal = size * cam_data.lens / cam_data.sensor_width
    k = np.array([[focal, 0., size / 2], [0., focal, size / 2], [0., 0., 1.]])
    return cam, k, world_to_cv, b2w


def area_light(scene, position, lumens, scale, target):
    light = bpy.data.lights.new('area', 'AREA')
    light.energy = lumens
    light.shape = 'DISK'
    light.size = scale
    lamp = bpy.data.objects.new('area', light)
    scene.collection.objects.link(lamp)
    lamp.location = position
    lamp.rotation_euler = (Vector(target) - Vector(position)).to_track_quat('-Z', 'Y').to_euler()


def supports(recipe):
    top = recipe['support']['top']
    size = recipe['support']['size']
    colors = {'A': (.29, .32, .36), 'B': (.34, .36, .40), 'C': (.34, .26, .18)}
    objects = []

    def add(pos, dims, rgb):
        obj = primitive('cube', pos, dims)
        obj.data.materials.append(material('environment', rgb))
        objects.append(obj)

    add((0, 0, top - size[2] / 2), size, colors[recipe['tier']])
    if recipe['tier'] == 'C':
        add((0, 0, -.11), (18., 18., .22), (.31, .33, .36))
        for x in (-2.55, 2.55):
            for y in (-1.8, 1.8):
                add((x, y, .29), (.19, .19, .58), (.16, .14, .12))
        add((0, 3.46, 1.45), (10., .16, 2.90), (.31, .37, .43))
        zone = recipe['domain']
        if zone in {'home study', 'workstation'}:
            add((0, 3.32, 1.42), (4.5, .23, .13), (.42, .49, .53))
        if zone in {'shared desk', 'kitchen island'}:
            for x in (-2., 0., 2.):
                add((x, 3.30, 1.15), (1.52, .20, .75), (.36, .44, .49))
    return objects


def render_buffers(vertices, triangles, triangle_ids, obj_arrays, k, w2c, size):
    camera_to_world = np.linalg.inv(w2c)
    origin = Vector(camera_to_world[:3, 3])
    x, y = np.meshgrid(np.arange(size) + .5, np.arange(size) + .5)
    pixels = np.stack([x, y, np.ones_like(x)], axis=-1)
    ray = pixels @ np.linalg.inv(k).T @ camera_to_world[:3, :3].T
    norms = np.linalg.norm(ray, axis=-1)
    ray /= norms[..., None]
    directions = [Vector(direction) for direction in ray.reshape(-1, 3)]
    bvh = BVHTree.FromPolygons(vertices.tolist(), triangles.tolist(), all_triangles=True)
    ids = np.zeros(size * size, dtype='uint16')
    depth = np.full(size * size, np.nan, dtype='float32')
    radii = norms.ravel()
    for p, d in enumerate(directions):
        _, _, face, distance = bvh.ray_cast(origin, d, 100.)
        if face is not None:
            ids[p] = triangle_ids[face]
            depth[p] = distance / radii[p]
    ids, depth = ids.reshape(size, size), depth.reshape(size, size)
    amodal = {}
    for instance, (v, f, bounds) in obj_arrays.items():
        x0, y0, x1, y1 = bounds
        solo = BVHTree.FromPolygons(v.tolist(), f.tolist(), all_triangles=True)
        xs = range(max(0, math.floor(x0)), min(size, math.ceil(x1)))
        ys = range(max(0, math.floor(y0)), min(size, math.ceil(y1)))
        mask = np.zeros((size, size), dtype=bool)
        for row in ys:
            for col in xs:
                mask[row, col] = solo.ray_cast(origin, directions[row * size + col], 100.)[2] is not None
        amodal[instance] = mask
    return ids, depth, amodal


def setup_passes(scene, folder):
    layer = scene.view_layers[0]
    layer.use_pass_z = True
    layer.use_pass_object_index = True
    scene.use_nodes = True
    tree = scene.node_tree
    tree.nodes.clear()
    render = tree.nodes.new('CompositorNodeRLayers')
    output = tree.nodes.new('CompositorNodeOutputFile')
    output.base_path = str(folder)
    output.format.file_format = 'OPEN_EXR'
    output.format.color_depth = '32'
    output.format.color_mode = 'RGB'
    output.file_slots[0].path = 'z'
    output.file_slots.new('id')
    tree.links.new(render.outputs['Depth'], output.inputs[0])
    tree.links.new(render.outputs['IndexOB'], output.inputs[1])
    composite = tree.nodes.new('CompositorNodeComposite')
    tree.links.new(render.outputs['Image'], composite.inputs[0])


def load_exr(path, size):
    image = bpy.data.images.load(str(path))
    result = np.empty(len(image.pixels), dtype='float32')
    image.pixels.foreach_get(result)
    bpy.data.images.remove(image)
    return result.reshape(size, size, 4)[::-1, :, 0].copy()


def verify_cycles_passes(folder, ids, depth, k):
    size = ids.shape[0]
    zpath, ipath = [next(folder.glob(f'{prefix}*.exr')) for prefix in ('z', 'id')]
    native_z = load_exr(zpath, size)
    native_id = load_exr(ipath, size)
    zpath.unlink()
    ipath.unlink()
    # Use only interiors: Cycles samples finite pixel footprints and its
    # unfiltered passes may sample a different subpixel from the BVH center.
    interior = (ids[1:-1, 1:-1] == ids[1:-1, :-2]) & (ids[1:-1, 1:-1] == ids[1:-1, 2:])
    interior &= (ids[1:-1, 1:-1] == ids[:-2, 1:-1]) & (ids[1:-1, 1:-1] == ids[2:, 1:-1])
    interior &= ids[1:-1, 1:-1] > 0
    inside = np.pad(interior, 1)
    matched = inside & (native_id == ids)
    y, x = np.indices(ids.shape)
    euclidean = depth * np.sqrt(1 + ((x + .5 - k[0, 2]) / k[0, 0])**2 +
                                ((y + .5 - k[1, 2]) / k[1, 1])**2)
    errors_axial = np.abs(native_z[matched] - depth[matched])
    errors_ray = np.abs(native_z[matched] - euclidean[matched])
    return dict(interior_pixels=int(inside.sum()), matching_ids=int(matched.sum()),
                z_p95_vs_axial_m=float(np.quantile(errors_axial, .95)) if errors_axial.size else None,
                z_p95_vs_ray_m=float(np.quantile(errors_ray, .95)) if errors_ray.size else None)


def render_view(recipe, folder, assets, config, threads):
    start = perf_counter()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    size = config['resolution']
    scene.unit_settings.system = 'METRIC'
    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'CPU'
    scene.cycles.samples = config['samples']
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 3
    scene.cycles.diffuse_bounces = 1
    scene.cycles.glossy_bounces = 1
    scene.cycles.seed = recipe['generation_seed'] % (2**31 - 1)
    scene.render.threads_mode = 'FIXED'
    scene.render.threads = threads
    scene.render.resolution_x = scene.render.resolution_y = size
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGB'
    scene.render.image_settings.color_depth = '8'
    scene.render.filepath = str(folder / 'rgb.png')
    scene.view_settings.view_transform = 'Standard'
    scene.world = bpy.data.worlds.new('diffuse environment')
    scene.world.use_nodes = True
    scene.world.node_tree.nodes['Background'].inputs[0].default_value = (.32, .37, .44, 1)
    scene.world.node_tree.nodes['Background'].inputs[1].default_value = .40
    setup_passes(scene, folder)
    top = recipe['support']['top']
    cam, k, w2c, b2w = camera_setup(scene, recipe, size)
    area_light(scene, recipe['light'][:3], recipe['light'][3], 5., (0, 0, top))
    area_light(scene, (3.5, -2.5, 5.), 480., 4., (0, 0, top))
    background = supports(recipe)
    objects = [target_mesh(spec, top, assets) for spec in recipe['objects']]
    bpy.context.view_layer.update()
    arrays = [mesh_arrays(obj) for obj in background]
    triangle_ids = [np.zeros(len(f), dtype='uint16') for _, f in arrays]
    masks_input = {}

    def project_point(world):
        ndc = world_to_camera_view(scene, cam, Vector(world))
        return [size * ndc.x, size * (1 - ndc.y)]

    records = []
    for obj, record in objects:
        v, f = mesh_arrays(obj)
        arrays.append((v, f))
        triangle_ids.append(np.full(len(f), record['id'], dtype='uint16'))
        mins, maxs = v.min(0), v.max(0)
        center = (mins + maxs) / 2
        camera_center = w2c[:3, :3] @ center + w2c[:3, 3]
        projected = np.asarray([project_point(world) for world in v])
        bounds = [*projected.min(0).tolist(), *projected.max(0).tolist()]
        record.update(
            matrix_world=np.array(obj.matrix_world).tolist(), world_bbox=[mins.tolist(), maxs.tolist()],
            world_center=center.tolist(), camera_center=camera_center.tolist(),
            axial_center_depth=float(camera_center[2]), camera_distance=float(np.linalg.norm(center - b2w[:3, 3])),
            projected_center=project_point(center), projected_bbox=bounds,
        )
        masks_input[record['id']] = (v, f, bounds)
        records.append(record)

    v, faces = weld_arrays(arrays)
    triangle_ids = np.concatenate(triangle_ids)
    ids, depth, amodal = render_buffers(v, faces, triangle_ids, masks_input, k, w2c, size)
    diagnostics = []
    for index, record in enumerate(records):
        instance = record['id']
        visible = ids == instance
        y, x = np.where(visible)
        values = depth[visible]
        bbox = record['projected_bbox']
        cropped = bbox[0] < 0 or bbox[1] < 0 or bbox[2] > size or bbox[3] > size
        amodal_count = int(amodal[instance].sum())
        record.update(
            visible_pixels=int(visible.sum()), amodal_pixels=amodal_count,
            visible_fraction=float(visible.sum() / amodal_count) if amodal_count else 0.,
            truncated=cropped, truncation_fraction=None if cropped else 0.,
            visible_bbox=[int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1] if x.size else None,
            nearest_visible_depth=float(values.min()) if values.size else None,
            median_visible_depth=float(np.median(values)) if values.size else None,
            depth_quantiles=np.quantile(values, [.1, .5, .9]).tolist() if values.size else None,
            occluded_by={str(int(other)): int(np.count_nonzero(amodal[instance] & (ids == other)))
                         for other in np.unique(ids[amodal[instance]]) if other not in (0, instance)},
        )
        mins, maxs = np.array(record['world_bbox'])
        if abs(mins[2] - top) > .005:
            diagnostics.append(['support_contact', instance])
        if recipe['tier'] == 'C' and (np.any(abs(mins[:2]) > np.array(recipe['support']['size'][:2]) / 2)
                                     or np.any(abs(maxs[:2]) > np.array(recipe['support']['size'][:2]) / 2)):
            diagnostics.append(['support_extent', instance])
        if record['camera_center'][2] <= 0 or np.all((b2w[:3, 3] >= mins) & (b2w[:3, 3] <= maxs)):
            diagnostics.append(['invalid_camera', instance])
        if cropped or not x.size:
            diagnostics.append(['cropped' if cropped else 'invisible', instance])
        for other in records[:index]:
            lo, hi = np.array(other['world_bbox'])
            if np.all(np.minimum(maxs, hi) - np.maximum(mins, lo) > .001):
                diagnostics.append(['overlapping_world_bounds', other['id'], instance])
    check = verify_geometry(k, w2c, b2w, v, faces, triangle_ids, ids, depth, records,
                            recipe['generation_seed'], project_point)
    before_cycles = perf_counter()
    bpy.ops.render.render(write_still=True)
    cycles_seconds = perf_counter() - before_cycles
    native = verify_cycles_passes(folder, ids, depth, k)
    if (not native['interior_pixels'] or native['matching_ids'] / native['interior_pixels'] < .995
        or native['z_p95_vs_axial_m'] is None
        or native['z_p95_vs_axial_m'] > .035):
        check['errors'].append('cycles_pass_registration')
    np.savez_compressed(folder / 'buffers.npz', instance=ids, depth=depth,
                        amodal=np.stack([amodal[o['id']] for o in records]))
    np.savez_compressed(folder / 'mesh.npz', vertices=v, triangles=faces, triangle_ids=triangle_ids)
    distances = {f"{a['id']},{b['id']}": float(np.linalg.norm(
        np.array(a['world_center']) - np.array(b['world_center'])))
        for i, a in enumerate(records) for b in records[i+1:]}
    return dict(
        recipe=recipe, objects=records, diagnostics=diagnostics, verification=check, cycles_pass=native,
        camera=dict(k=k.tolist(), world_to_cv=w2c.tolist(), blender_camera_to_world=b2w.tolist()),
        pair_distances=distances,
        render=dict(renderer='Blender Cycles CPU', version=bpy.app.version_string,
                    samples=scene.cycles.samples, seed=scene.cycles.seed, size=size,
                    cycles_seconds=cycles_seconds, seconds=perf_counter() - start,
                    peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
    )
