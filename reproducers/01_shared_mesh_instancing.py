"""Minimal reproducer #1: Shared mesh instancing disappears on Cycles CUDA sm_121 (nvcc 13.0).

Expected: 9 Suzanne instances render identically on CPU, CUDA, and OptiX.
Observed on GB10 (sm_121, Blender 5.3.0 / 5.3.1, CUDA 13.0):
  - CUDA:  alpha_cpu=0.2411, alpha_gpu=0.0000 (all 9 instances disappear), PSNR=12.8 dB
  - OptiX: alpha_cpu=0.2411, alpha_gpu=0.2411 (PASS), PSNR=84.5 dB

Usage:
  blender -b --factory-startup --python reproducers/01_shared_mesh_instancing.py -- CUDA ./out-01
  blender -b --factory-startup --python reproducers/01_shared_mesh_instancing.py -- OPTIX ./out-01
"""

import math
import os
import sys

import addon_utils
import bpy
import numpy as np

args = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
backend = (args[0] if len(args) > 0 else "CUDA").upper()
out_dir = args[1] if len(args) > 1 else "./out-01-shared-mesh"
os.makedirs(out_dir, exist_ok=True)

bpy.ops.wm.read_factory_settings(use_empty=True)
addon_utils.enable("cycles")
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = backend
prefs.get_devices()
for dev in prefs.devices:
    dev.use = dev.type == backend
assert any(d.use for d in prefs.devices) and prefs.has_active_device(), f"No active {backend} GPU"

scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.samples = 32
scene.cycles.use_denoising = False
scene.cycles.seed = 0
scene.render.resolution_x = scene.render.resolution_y = 360
scene.render.film_transparent = True
scene.render.image_settings.color_mode = "RGBA"

cam = bpy.data.objects.new("Cam", bpy.data.cameras.new("Cam"))
scene.collection.objects.link(cam)
cam.location = (0.0, -9.0, 4.0)
cam.rotation_euler = (math.radians(66.0), 0.0, 0.0)
scene.camera = cam

sun = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN"))
sun.data.energy = 3.0
sun.rotation_euler = (0.6, 0.3, 0.0)
scene.collection.objects.link(sun)
scene.world = bpy.data.worlds.new("World")

mat = bpy.data.materials.new("Red")
mat.use_nodes = True
mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.8, 0.2, 0.1, 1.0)

bpy.ops.mesh.primitive_monkey_add(size=1.4)
base = bpy.context.object
base.data.materials.append(mat)
for i in range(9):
    obj = base.copy()
    obj.data = base.data  # Shared Mesh data-block triggers sm_121 CUDA disappearance
    obj.location = (-2.6 + 2.6 * (i % 3), 0.0, -1.6 + 1.7 * (i // 3))
    obj.scale = (1.0, 1.0, 1.0 if i % 2 else 0.8)
    scene.collection.objects.link(obj)
bpy.data.objects.remove(base)

imgs = {}
for dev in ("CPU", "GPU"):
    scene.cycles.device = dev
    path = os.path.join(out_dir, f"shared_mesh_{backend}_{dev}.png")
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)
    im = bpy.data.images.load(path)
    imgs[dev] = np.array(im.pixels[:], dtype=np.float32).reshape(-1, 4)
    bpy.data.images.remove(im)

alpha_cpu = float(imgs["CPU"][:, 3].mean())
alpha_gpu = float(imgs["GPU"][:, 3].mean())
mse = float(((imgs["CPU"][:, :3] * imgs["CPU"][:, 3:] - imgs["GPU"][:, :3] * imgs["GPU"][:, 3:]) ** 2).mean())
psnr = 10.0 * math.log10(1.0 / mse) if mse > 0.0 else 99.0
print(f"[{backend}] shared_mesh_instancing: alpha_cpu={alpha_cpu:.4f} alpha_gpu={alpha_gpu:.4f} psnr={psnr:.1f} dB")
