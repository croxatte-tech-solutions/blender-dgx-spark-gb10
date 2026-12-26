"""Cycles sm_121 (NVIDIA GB10) GPU vs CPU test suite.

Compares 4 reproducible Cycles CUDA bugs on sm_121 (nvcc 13.0) plus 2 positive
controls against CPU rendering on the exact same Blender binary:
  1. separate_meshes        (control: 9 separate Mesh data-blocks)
  2. shared_mesh_instancing (bug on CUDA: 9 objects sharing 1 Mesh data-block)
  3. object_motion_blur     (bug on CUDA: animated object transform + motion blur)
  4. shape_key_motion_blur  (control: animated shape-key deformation + motion blur)
  5. scalar_displacement    (bug on CUDA: ShaderNodeDisplacement)
  6. vector_displacement    (bug on CUDA: ShaderNodeVectorDisplacement)

Usage:
  blender --background --factory-startup --disable-autoexec --python-exit-code 1 \
    --python reproducers/run_sm121_suite.py -- ./out-cuda CUDA

  blender --background --factory-startup --disable-autoexec --python-exit-code 1 \
    --python reproducers/run_sm121_suite.py -- ./out-optix OPTIX
"""

import json
import math
import os
import sys
import time

import addon_utils
import bpy
import numpy as np


def parse_args():
    if "--" not in sys.argv:
        raise SystemExit("Usage: blender -b --factory-startup --python run_sm121_suite.py -- <out_dir> <CUDA|OPTIX>")
    args = sys.argv[sys.argv.index("--") + 1 :]
    if len(args) < 2:
        raise SystemExit("Expected two arguments after '--': <out_dir> <CUDA|OPTIX>")
    out_dir, backend = args[0], args[1].upper()
    if backend not in ("CUDA", "OPTIX"):
        raise SystemExit(f"Unsupported backend '{backend}'; expected CUDA or OPTIX.")
    return out_dir, backend


def enable_gpu_backend(backend: str):
    """Re-enable Cycles and select GPU devices after read_factory_settings().

    Important: read_factory_settings() resets addon preferences; without calling
    this helper on every scene, Cycles silently falls back to CPU even when
    scene.cycles.device == 'GPU'.
    """
    addon_utils.enable("cycles")
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = backend
    prefs.get_devices()
    for dev in prefs.devices:
        dev.use = dev.type == backend
    if not (prefs.compute_device_type == backend and any(d.use for d in prefs.devices) and prefs.has_active_device()):
        raise RuntimeError(f"No active {backend} GPU device found in Cycles preferences.")


def list_devices():
    addon_utils.enable("cycles")
    prefs = bpy.context.preferences.addons["cycles"].preferences
    found = {}
    for backend in ("CUDA", "OPTIX"):
        try:
            prefs.compute_device_type = backend
            prefs.get_devices()
            found[backend] = [d.name for d in prefs.devices if d.type == backend]
        except Exception as exc:
            found[backend] = f"unavailable: {str(exc)[:100]}"
    return found


def make_base_scene(name: str, backend: str):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    enable_gpu_backend(backend)
    scene = bpy.context.scene
    scene.name = name
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 32
    scene.cycles.use_denoising = False
    scene.cycles.seed = 0
    scene.render.resolution_x = 360
    scene.render.resolution_y = 360
    scene.render.film_transparent = True
    scene.render.image_settings.color_mode = "RGBA"

    cam = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
    scene.collection.objects.link(cam)
    cam.location = (0.0, -9.0, 4.0)
    cam.rotation_euler = (math.radians(66.0), 0.0, 0.0)
    scene.camera = cam

    sun = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN"))
    sun.data.energy = 3.0
    sun.rotation_euler = (0.6, 0.3, 0.0)
    scene.collection.objects.link(sun)

    scene.world = bpy.data.worlds.new("World")
    return scene


def make_material(rgb):
    mat = bpy.data.materials.new("Mat")
    mat.use_nodes = True
    mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (*rgb, 1.0)
    return mat


def case_instancing(shared: bool, backend: str):
    scene = make_base_scene("instancing", backend)
    bpy.ops.mesh.primitive_monkey_add(size=1.4)
    base = bpy.context.object
    base.data.materials.append(make_material((0.8, 0.2, 0.1)))
    for i in range(9):
        obj = base.copy()
        obj.data = base.data if shared else base.data.copy()
        obj.location = (-2.6 + 2.6 * (i % 3), 0.0, -1.6 + 1.7 * (i // 3))
        obj.scale = (1.0, 1.0, 1.0 if i % 2 else 0.8)
        scene.collection.objects.link(obj)
    bpy.data.objects.remove(base)
    return scene


def case_motion_blur(deform_shape_key: bool, backend: str):
    scene = make_base_scene("motion_blur", backend)
    scene.render.use_motion_blur = True
    scene.render.motion_blur_shutter = 0.5
    bpy.ops.mesh.primitive_monkey_add(size=2.0)
    obj = bpy.context.object
    obj.data.materials.append(make_material((0.1, 0.4, 0.8)))
    if deform_shape_key:
        obj.shape_key_add(name="Basis")
        key = obj.shape_key_add(name="Stretch")
        for vert in key.data:
            vert.co.x *= 1.8
        key.value = 0.0
        key.keyframe_insert("value", frame=1)
        key.value = 1.0
        key.keyframe_insert("value", frame=3)
    else:
        obj.location.x = -1.0
        obj.keyframe_insert("location", frame=1)
        obj.location.x = 1.0
        obj.rotation_euler.z = 0.6
        obj.keyframe_insert("location", frame=3)

    # Static reference cube to confirm static geometry still renders
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, -1.7))
    bpy.context.object.data.materials.append(make_material((0.7, 0.7, 0.1)))
    scene.frame_set(2)
    return scene


def case_displacement(vector_mode: bool, backend: str):
    scene = make_base_scene("displacement", backend)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=128, ring_count=64, radius=1.5)
    obj = bpy.context.object
    mat = make_material((0.2, 0.7, 0.3))
    obj.data.materials.append(mat)
    mat.displacement_method = "DISPLACEMENT"

    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 2.5
    out_node = nodes["Material Output"]
    if vector_mode:
        disp = nodes.new("ShaderNodeVectorDisplacement")
        links.new(noise.outputs["Color"], disp.inputs["Vector"])
        disp.inputs["Scale"].default_value = 0.8
    else:
        disp = nodes.new("ShaderNodeDisplacement")
        links.new(noise.outputs[0], disp.inputs["Height"])
        disp.inputs["Scale"].default_value = 0.8
    links.new(disp.outputs[0], out_node.inputs["Displacement"])
    return scene


def load_rgba(path: str):
    img = bpy.data.images.load(path)
    arr = np.array(img.pixels[:], dtype=np.float32).reshape(-1, 4)
    bpy.data.images.remove(img)
    return arr


def main():
    out_dir, backend = parse_args()
    os.makedirs(out_dir, exist_ok=True)
    devices = list_devices()
    print("DEVICES", json.dumps(devices), flush=True)

    cases = (
        ("separate_meshes", lambda: case_instancing(False, backend)),
        ("shared_mesh_instancing", lambda: case_instancing(True, backend)),
        ("object_motion_blur", lambda: case_motion_blur(False, backend)),
        ("shape_key_motion_blur", lambda: case_motion_blur(True, backend)),
        ("scalar_displacement", lambda: case_displacement(False, backend)),
        ("vector_displacement", lambda: case_displacement(True, backend)),
    )

    results = {}
    for name, builder in cases:
        scene = builder()
        rec = {}
        for dev in ("CPU", "GPU"):
            scene.cycles.device = dev
            scene.render.filepath = os.path.join(out_dir, f"{name}_{dev}.png")
            t0 = time.time()
            bpy.ops.render.render(write_still=True)
            rec[f"{dev.lower()}_sec"] = round(time.time() - t0, 2)

        cpu_px = load_rgba(os.path.join(out_dir, f"{name}_CPU.png"))
        gpu_px = load_rgba(os.path.join(out_dir, f"{name}_GPU.png"))
        rec["alpha_cpu"] = round(float(cpu_px[:, 3].mean()), 4)
        rec["alpha_gpu"] = round(float(gpu_px[:, 3].mean()), 4)
        mse = float(((cpu_px[:, :3] * cpu_px[:, 3:] - gpu_px[:, :3] * gpu_px[:, 3:]) ** 2).mean())
        rec["psnr_db"] = round(10.0 * math.log10(1.0 / mse), 1) if mse > 0.0 else 99.0
        rec["pass"] = abs(rec["alpha_cpu"] - rec["alpha_gpu"]) < 0.01 and rec["psnr_db"] > 30.0 and rec["alpha_cpu"] > 0.02
        results[name] = rec
        print("CASE", name, json.dumps(rec), flush=True)

    summary = {
        "blender_version": bpy.app.version_string,
        "build_hash": bpy.app.build_hash.decode("utf-8", errors="replace"),
        "backend": backend,
        "devices": devices,
        "results": results,
        "all_pass": all(v["pass"] for v in results.values()),
    }
    with open(os.path.join(out_dir, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print("SUITE_ALL_PASS", summary["all_pass"], flush=True)


if __name__ == "__main__":
    main()
