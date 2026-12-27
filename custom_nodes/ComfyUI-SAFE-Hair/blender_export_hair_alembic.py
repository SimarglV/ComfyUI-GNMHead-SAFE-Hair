"""Headless Blender helper: write hair strand points as an Alembic Curves cache."""

import sys

import bpy
import numpy as np

data_path, out_path, name = sys.argv[sys.argv.index("--") + 1:][:3]
data = np.load(data_path)
points = np.ascontiguousarray(data["points"], dtype=np.float32)
radii = np.ascontiguousarray(data["radii"], dtype=np.float32)
if points.ndim != 3 or points.shape[2] != 3:
    raise ValueError("points must have shape (strands, points, 3)")
strand_count, point_count, _ = points.shape
if radii.shape != (strand_count, point_count):
    raise ValueError("radii must match points shape")

bpy.ops.wm.read_factory_settings(use_empty=True)
curves = bpy.data.hair_curves.new(name)
curves.add_curves([point_count] * strand_count)
curves.position_data.foreach_set("vector", points.reshape(-1))
radius = curves.attributes.new("radius", "FLOAT", "POINT")
radius.data.foreach_set("value", radii.reshape(-1))

obj = bpy.data.objects.new(name, curves)
scene = bpy.context.scene
scene.collection.objects.link(obj)
scene.frame_start = 1
scene.frame_end = 1
scene.frame_set(1)
bpy.context.view_layer.objects.active = obj
obj.select_set(True)

result = bpy.ops.wm.alembic_export(
    filepath=out_path,
    export_hair=True,
    curves_as_mesh=False,
    selected=False,
    uvs=False,
    normals=False,
    vcolors=False,
    flatten=False,
    init_scene_frame_range=True,
    as_background_job=False,
)
if "FINISHED" not in result:
    raise RuntimeError(f"Alembic export failed: {result}")
