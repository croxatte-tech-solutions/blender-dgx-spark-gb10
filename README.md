# Blender 5.3.1 (OptiX 9.0 + CUDA + GPU OIDN) on NVIDIA DGX Spark (GB10 / Linux ARM64)

> **Reproducible build guide, real-world Cycles benchmarks, 4 minimal `sm_121` CUDA bug reproducers, and creative AI stack notes for NVIDIA DGX Spark (Blackwell GB10, Linux `aarch64`).**  
> Maintained by **Croxatte Tech Solutions, LLC (CTS)**.

---

## Why This Repository Exists

As of December 2026, the Blender Foundation does not distribute official Linux ARM64 (`aarch64`) binaries with hardware-accelerated **CUDA / OptiX** support. On **NVIDIA DGX Spark (GB10, `sm_121`)**, default builds leave major performance on the table—especially when OpenImageDenoise (OIDN) falls back to CPU and when Cycles runs on CUDA instead of OptiX.

This repository shares our **measured, reproducible production findings** from building and operating Blender 5.3.1 alongside open-weight generative video, 3D, audio, and LLM workloads on Linux ARM64 DGX Spark workstations:

- **1.79×–1.87× faster real-world Cycles renders** (`25.88 s → 13.83–14.46 s/frame` at `1080×1920`, `64 samples`) via **OptiX 9.0.0 (ABI 105) + OIDN 2.5.0 GPU**.
- **4 minimal `.py` reproducers** of `sm_121` Cycles CUDA bugs (`nvcc 13.0`) where geometry disappears on CUDA but **passes cleanly under OptiX 9.0** (`PSNR 70.4–94.7 dB` vs CPU).
- A clean, parameterized **build script** (`scripts/build-blender-531-optix-gb10.sh`) that builds GPU-accelerated OIDN 2.5.0 and Blender 5.3.1 OptiX on `aarch64` without redistributing any proprietary NVIDIA headers.

---

## Real-World Cycles Benchmarks (DGX Spark GB10, `sm_121`)

**Workload:** Production animated 3D scene (`1080×1920`, `64 samples`, adaptive threshold `0.02`, `AgX`, single `2048` tile, `CUDA 13.0`, `gcc 14.2.0`, NVIDIA R580 driver, `OIDN 2.5.0`).  
Measured across 4 representative keyframes (`f40, f160, f300, f410`) and a 24-frame consecutive sequence (`f150–f173`).

| Build / Backend | Denoiser | 4-Frame Mean (s/frame) | 24-Frame Sequence (s/frame) | Speedup vs 5.3.0 Baseline |
|---|---|---:|---:|---:|
| Blender 5.3.0 (CUDA) | OIDN CPU (`2.46 s`) | `25.88 s` | — | `1.00×` (baseline) |
| Blender 5.3.1 (CUDA) | OIDN CPU (`2.46 s`) | `25.54 s` | — | `1.01×` (−1.3%) |
| Blender 5.3.1 (CUDA) | **OIDN 2.5.0 GPU (`0.19 s`)** | **`23.18 s`** | `21.85 s` | **`1.12×` (−10.4%)** |
| **Blender 5.3.1 (OptiX 9.0, ABI 105)** | **OIDN 2.5.0 GPU (`0.19 s`)** | **`14.46 s`** *(runs 2–3)* | **`13.83 s`** | **`1.79×–1.87×` (−38% vs CUDA GPU)** |

See [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md) for full stage breakdowns, compiler flag comparisons (`-march=armv8.2-a+dotprod+fp16+lse` vs `-mcpu=cortex-x4`), multi-state scaling (`2x`/`4x`/`8x`), and CUDA vs OptiX pixel-parity analysis.

### Key Practical Takeaways
1. **OIDN 2.5.0 must be compiled with `-DOIDN_DEVICE_CUDA=ON`**—and your render script must set `scene.cycles.denoising_use_gpu = True`. That alone cuts denoising time by **~13×** (`2.46 s → 0.19 s`).
2. **Expect first-frame OptiX JIT warmup (~95–102 s per machine):** Once kernels cache on disk, subsequent frames and new Blender processes immediately hit `~13.8–14.5 s/frame`.
3. **CPU flags on GB10 ARM64:** `-march=armv8.2-a+dotprod+fp16+lse` (without `-ffast-math`) beat `-mcpu=cortex-x4` (`23.18 s` vs `25.10 s` on identical GPU renders).
4. **Do not mix OptiX and CUDA frames inside the same shot:** Overall image parity is high (`PSNR 47.6–49.6 dB`, `SSIM 0.9973–0.9980`), but isolated near-coplanar metallic geometry (`< 1 mm` separation) can diverge between backends. Keep one backend consistent per sequence.
5. **Do not share a GPU with active LLM inference:** Running Cycles concurrently with a production `vLLM` instance degraded frame times from `~14 s` to `~55 s`. Isolate GPU jobs serially per workstation.

---

## 4 Reproducible Cycles CUDA Bugs on `sm_121` That Pass Under OptiX

Across both **Blender 5.3.0** and **Blender 5.3.1** built with `nvcc 13.0` targeting `sm_121` (`NVIDIA GB10`), four standard Cycles features caused geometry to **disappear on CUDA** while matching CPU (`PSNR 70.4–94.7 dB`) under **OptiX 9.0.0 (ABI 105)** using the exact same binary:

| Test Case | Script | CUDA (`sm_121`) Coverage (CPU → GPU) | CUDA PSNR | OptiX 9.0 Coverage (CPU → GPU) | OptiX PSNR | Status |
|---|---|---:|---:|---:|---:|---|
| Instanced / shared mesh (9 copies) | [`01_shared_mesh_instancing.py`](reproducers/01_shared_mesh_instancing.py) | `0.2411 → 0.0000` | `12.8 dB` | `0.2411 → 0.2411` | **`84.5 dB`** | CUDA **FAIL** / OptiX **PASS** |
| Animated object motion blur | [`02_object_motion_blur.py`](reproducers/02_object_motion_blur.py) | `0.0790 → 0.0251` *(moving mesh gone)* | `18.7 dB` | `0.0790 → 0.0790` | **`70.4 dB`** | CUDA **FAIL** / OptiX **PASS** |
| Scalar Displacement | [`03_scalar_displacement.py`](reproducers/03_scalar_displacement.py) | `0.1481 → 0.0000` | `14.1 dB` | `0.1481 → 0.1481` | **`94.7 dB`** | CUDA **FAIL** / OptiX **PASS** |
| Vector Displacement | [`04_vector_displacement.py`](reproducers/04_vector_displacement.py) | `0.2678 → 0.0000` | `11.2 dB` | `0.2678 → 0.2678` | **`78.3 dB`** | CUDA **FAIL** / OptiX **PASS** |
| *Control:* 9 separate meshes | `run_sm121_suite.py` | `0.2411 → 0.2411` | `85.8 dB` | `0.2411 → 0.2411` | `84.5 dB` | **PASS** on both |
| *Control:* Shape-key deformation blur | `run_sm121_suite.py` | `0.1013 → 0.1013` | `76.7 dB` | `0.1013 → 0.1013` | `76.7 dB` | **PASS** on both |

### Quick Reproduction

Run the full 6-case suite (4 bugs + 2 controls) on your GB10 build:

```bash
# Test CUDA backend
blender --background --factory-startup --disable-autoexec --python-exit-code 1 \
  --python reproducers/run_sm121_suite.py -- ./out-cuda CUDA

# Test OptiX backend
blender --background --factory-startup --disable-autoexec --python-exit-code 1 \
  --python reproducers/run_sm121_suite.py -- ./out-optix OPTIX
```

Or run any single minimal reproducer (ideal for bug reports):

```bash
blender --background --factory-startup --python reproducers/01_shared_mesh_instancing.py -- CUDA ./out-01
blender --background --factory-startup --python reproducers/01_shared_mesh_instancing.py -- OPTIX ./out-01
```

> **Testing note:** Calling `bpy.ops.wm.read_factory_settings()` resets Cycles device preferences and causes `cycles.device = 'GPU'` to fall back silently to CPU unless you re-enable the `cycles` addon and re-select `CUDA`/`OPTIX` devices afterward. Every script in `reproducers/` asserts that an actual GPU device is active before rendering.

---

## Reproducible Build Guide (DGX OS / Ubuntu ARM64)

### Tested Environment
- **Hardware:** NVIDIA DGX Spark (Blackwell GB10, Linux `aarch64`, 128 GB Unified Memory)
- **Compiler & Toolkit:** `gcc-14` (`14.2.0`), `CUDA 13.0` (`/usr/local/cuda-13.0`), `Ninja`, `CMake`, `patchelf`
- **NVIDIA Driver:** R580 series (`580.173.02` and `580.178.04`, `optixInit` ABI 105 verified)
- **Blender Source:** `https://projects.blender.org/blender/blender.git`, tag `v5.3.1` (`6dba84d904e6d8ed72ba6c96396bd0417bf821b5`)
- **OpenImageDenoise:** `v2.5.0` compiled with CPU + CUDA support
- **OptiX Headers:** `https://github.com/NVIDIA/optix-dev`, tag `v9.0.0` (`fff65c2a7c592f1ea5f1661ad7d2381cf965f9bd`) — fetched directly by the builder **after reviewing and accepting NVIDIA's license terms**.

### Build Steps

1. Prepare Blender `v5.3.1` source and `linux_arm64` prebuilt/harvested dependency libraries (`LIBDIR`).
2. Review NVIDIA's OptiX SDK license (`https://github.com/NVIDIA/optix-dev/blob/v9.0.0/LICENSE.txt`). If you accept the terms, fetch `optix-dev` v9.0.0:
   ```bash
   OPTIX_ACCEPT_EULA=1 ./scripts/build-blender-531-optix-gb10.sh fetch-optix
   ```
3. Build and install GPU-accelerated OIDN 2.5.0 into your Blender dependency tree:
   ```bash
   ./scripts/build-blender-531-optix-gb10.sh oidn
   ./scripts/build-blender-531-optix-gb10.sh oidn-install
   ```
4. Configure and build headless Blender 5.3.1 with CUDA (`sm_121`) + OptiX 9.0:
   ```bash
   OPTIX_ROOT_DIR="$WORK_DIR/sources/optix-9.0.0" \
     ./scripts/build-blender-531-optix-gb10.sh configure
   OPTIX_ROOT_DIR="$WORK_DIR/sources/optix-9.0.0" \
     ./scripts/build-blender-531-optix-gb10.sh build
   ```
5. Verify OptiX + GPU denoising + the 6-case `sm_121` test suite:
   ```bash
   OPTIX_ROOT_DIR="$WORK_DIR/sources/optix-9.0.0" \
     ./scripts/build-blender-531-optix-gb10.sh verify
   ```

*(Peak observed memory during compilation: `~22.5 GB`; ensure `>= 80 GB` free disk space before starting.)*

---

## Creative & AI Production Stack Tested Together on DGX Spark

We run Blender 5.3.1 OptiX inside a **100% local, open-weight 3D + generative video + audio production pipeline** taking advantage of DGX Spark's 128 GB Unified Memory:

- **3D & Look-Dev:** Blender 5.3.1 (Cycles OptiX 9.0 + GPU OIDN 2.5.0 + native Gaussian Splats + Geometry Nodes)
- **Generative Video & Camera Control:** ComfyUI with **LTX-2.5 22B** (`INT8` / `NVFP4`) + **Layout-to-Render IC-LoRA** (driven by Blender 3D playblasts for exact camera choreography) + **Wan 2.2**
- **Video Upscaling:** **SeedVR2 7B** (preferred over 3B for crisp textures without hallucinated micro-artifacts)
- **3D Asset Generation:** **TRELLIS.2** (image-to-3D meshes imported into Blender)
- **Audio, Music & Voice:** **ACE-Step 1.5** (BPM-locked stems) + **Foley-V2A LoRA** + **Kokoro / Qwen3-TTS** + **Whisper large-v3-turbo**
- **Local LLMs:** **vLLM** / **Ollama** (scheduled separately from Cycles/ComfyUI via node-level job locking)

### DGX OS Stability Tips
- Check `CmaTotal` when running large unified-memory workloads (`kernel 6.17` vs `7.0` with `cma=128M kho=off` per NVIDIA forum guidance).
- Keep at least `20 GB+` memory headroom before launching large Cycles or ComfyUI runs.
- Run heavy GPU workloads serially per node for predictable frame times.

---

## Licensing & Redistribution Notice

- Scripts, benchmarks, and reproducers in this repository are licensed under **GNU GPL-3.0-or-later** (see [`LICENSE`](LICENSE)) to remain fully compatible with Blender.
- **No NVIDIA OptiX headers or proprietary CUDA libraries are distributed in this repository.** Every user fetches `NVIDIA/optix-dev` directly from NVIDIA after agreeing to NVIDIA's license terms.
- See [`THIRD-PARTY-NOTICES.md`](THIRD-PARTY-NOTICES.md) for upstream component licenses.

---

## Contributing

Benchmarks on newer CUDA 13.x toolkits, newer R580+/R590 drivers, or upcoming Blender 5.4+ commits on DGX Spark (GB10) are very welcome—please open an Issue or Pull Request with your `bugs.json` output and driver/CUDA versions.
