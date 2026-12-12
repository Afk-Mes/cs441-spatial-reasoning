"""Mesh creation and transformations within Blender."""
import math
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix

from examiner.world import PALETTE


def mesh_arrays(obj):
    mesh = obj.data
    mesh.calc_loop_triangles()
    v = np.empty(len(mesh.vertices) * 3, 'f')
    mesh.vertices.foreach_get('co', v)
    faces = np.empty(len(mesh.loop_triangles) * 3, 'i')
    mesh.loop_triangles.foreach_get('vertices', faces)
    matrix = np.array(obj.matrix_world)
    return v.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3], faces.reshape(-1, 3)


def primitive(kind, loc, dims):
    if kind == 'cube':
        bpy.ops.mesh.primitive_cube_add(size=1, location=loc)
        scale = dims
    elif kind == 'sphere':
        bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=12, radius=.5, location=loc)
        scale = dims
    elif kind in {'cylinder', 'cone'}:
        bpy.ops.mesh.primitive_cone_add(
            vertices=32, radius1=.5, radius2=.5 if kind == 'cylinder' else .05, depth=1, location=loc)
        scale = dims
    else:
        raise ValueError(kind)
    obj = bpy.context.object
    obj.scale = scale
    if kind != 'cube':
        for polygon in obj.data.polygons:
            polygon.use_smooth = len(polygon.vertices) <= 4
    return obj


def synthetic(category):
    parts = {
        'cup': [('cylinder', (0, 0, .34), (.63, .63, .66)),
                ('sphere', (.39, 0, .39), (.30, .13, .32))],
        'lamp': [('cylinder', (0, 0, .06), (.49, .49, .12)),
                 ('cylinder', (0, 0, .44), (.13, .13, .72)),
                 ('cone', (0, 0, .84), (.77, .77, .31))],
        'plant': [('cone', (0, 0, .21), (.54, .54, .42)),
                  ('sphere', (-.16, 0, .60), (.31, .34, .68)),
                  ('sphere', (.19, .06, .64), (.30, .32, .71)),
                  ('sphere', (0, -.13, .75), (.29, .31, .57))],
        'box': [('cube', (0, 0, .27), (.86, .62, .54)),
                ('cube', (0, 0, .58), (.93, .69, .13))],
        'monitor': [('cube', (0, .03, .69), (1., .13, .61)),
                    ('cube', (0, 0, .29), (.12, .13, .55)),
                    ('cube', (0, -.03, .05), (.57, .40, .10))],
        'chair': [('cube', (0, 0, .48), (.62, .56, .10)),
                  ('cube', (0, .25, .75), (.62, .10, .52)),
                  *[('cube', (x, y, .23), (.085, .085, .46))
                    for x in (-.25, .25) for y in (-.22, .22)]],
    }
    if category == 'cup':
        # A lathed open shell and ring handle have identifiable negative space.
        lathe = [(0., 0.), (.29, 0.), (.33, .07), (.35, .66), (.29, .66), (.27, .11), (0., .11)]
        vertices = [(r * math.cos(i * math.tau / 32), r * math.sin(i * math.tau / 32), z)
                    for r, z in lathe for i in range(32)]
        faces = [(j * 32 + i, j * 32 + (i + 1) % 32, (j + 1) * 32 + (i + 1) % 32, (j + 1) * 32 + i)
                 for j in range(len(lathe) - 1) for i in range(32)]
        shell = make_mesh('cup shell', vertices, faces)
        bpy.ops.mesh.primitive_torus_add(major_segments=20, minor_segments=8,
                                        major_radius=.15, minor_radius=.035,
                                        location=(.39, 0, .36), rotation=(math.pi / 2, 0, 0))
        return [shell, bpy.context.object]
    if category in parts:
        return [primitive(*params) for params in parts[category]]
    return [primitive(category, (0, 0, .5), (1., 1., 1.))]


def make_mesh(name, vertices, triangles):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices, [], triangles)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def asset_table(cache):
    assets = {}
    for asset in ('binder_notebook', 'bleach_bottle'):
        with np.load(cache / asset / 'prepared.npz') as raw:
            assets[asset] = {key: raw[key] for key in raw.files}
    return assets


def prepare_asset(cache, asset):
    path = Path(cache) / asset
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(path / f'{asset}.gltf'))
    source_objs = [obj for obj in bpy.context.scene.objects if obj.type == 'MESH']
    bpy.context.view_layer.update()
    all_vertices = np.concatenate([mesh_arrays(obj)[0] for obj in source_objs])
    original = np.stack([all_vertices.min(0), all_vertices.max(0)])
    original_count = sum(len(mesh_arrays(obj)[1]) for obj in source_objs)
    arrays = []
    for obj in source_objs:
        modifier = obj.modifiers.new('Triangle budget', 'DECIMATE')
        modifier.ratio = min(1., 650. / original_count)
        evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        arrays.append(mesh_arrays(evaluated))
    v, f = weld_arrays(arrays)
    bounds = np.stack([v.min(0), v.max(0)])
    center = (bounds[0] + bounds[1]) / 2
    center[2] = bounds[0, 2]
    scale = 1. / np.max(np.diff(bounds, axis=0))
    v = (v - center) * scale
    np.savez_compressed(path / 'prepared.npz', vertices=v, faces=f, native_bounds=original,
                        normalized_bounds=np.stack([v.min(0), v.max(0)]),
                        scale=np.array(scale), original_triangles=np.array(original_count))


def weld_arrays(arrays):
    vertices, faces = [], []
    offset = 0
    for v, f in arrays:
        vertices.append(v)
        faces.append(f + offset)
        offset += len(v)
    return np.concatenate(vertices), np.concatenate(faces)


def material(name, color, roughness=.66):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*color, 1.)
    mat.use_nodes = True
    shader = mat.node_tree.nodes.get('Principled BSDF')
    shader.inputs['Base Color'].default_value = (*color, 1.)
    shader.inputs['Roughness'].default_value = roughness
    return mat


def target_mesh(spec, top, assets):
    key = spec['asset_id']
    if key in assets:
        raw = assets[key]
        v, f = raw['vertices'], raw['faces']
        native = raw['native_bounds'].tolist()
    else:
        parts = synthetic(spec['category'])
        bpy.context.view_layer.update()
        v, f = weld_arrays(mesh_arrays(obj) for obj in parts)
        for obj in parts:
            bpy.data.objects.remove(obj, do_unlink=True)
        origin = (v.min(0) + v.max(0)) * .5
        origin[2] = v[:, 2].min()
        v -= origin
        native = np.stack([v.min(0), v.max(0)]).tolist()
    obj = make_mesh(f"instance-{spec['id']}", v.tolist(), f.tolist())
    obj.location = (*spec['xy'], top)
    obj.scale = (spec['size'],) * 3
    obj.rotation_euler.z = spec['yaw']
    obj.pass_index = spec['id']
    obj.data.materials.append(material(spec['color'], PALETTE[spec['color']], spec['roughness']))
    return obj, dict(
        **spec, native_bounds=native,
        geometry_mesh_hash=__import__('hashlib').sha256(
            np.round(v, 7).astype('<f8').tobytes() + f.astype('<i4').tobytes()).hexdigest(),
        local_bounds=np.stack([v.min(0), v.max(0)]).tolist(),
        triangles=len(f),
    )
