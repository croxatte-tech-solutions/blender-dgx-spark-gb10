# Measured Cycles Benchmarks & `sm_121` Test Results (DGX Spark GB10)

All measurements below were recorded on **NVIDIA DGX Spark (Blackwell GB10, Linux `aarch64`, 128 GB Unified Memory)** running DGX OS (Ubuntu ARM64), `gcc-14` (`14.2.0`), `CUDA 13.0`, and NVIDIA R580 drivers (`580.173.02` / `580.178.04`, `optixInit` ABI 105).

---

## 1. Production Scene Render Performance (`1080×1920`, `64 samples`, `AgX`)

- **Test scene:** Production animated 3D scene (`1080×1920`, `64 samples`, adaptive threshold `0.02`, single `2048` tile).
- **4-frame set:** Keyframes `40, 160, 300, 410`.
- **24-frame sequence:** Consecutive frames `150–173`.

### 1.1 CUDA & OIDN Configurations

| Configuration | Runs (s/frame) | Mean (s/frame) | `.blend` Load (1×) | Scene Prep | Path Tracing | Denoise | Compositor + Write | Delta vs 5.3.0 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Blender 5.3.0 CUDA (OIDN CPU) | `25.82 / 25.95` | `25.88` | `0.74` | `5.0` | `17.6` | `2.46` (CPU) | `0.82` | baseline |
| Blender 5.3.1 CUDA (OIDN CPU) | `25.52 / 25.55` | `25.54` | `0.74` | `5.0` | `17.3` | `2.46` (CPU) | `0.83` | `−1.3%` |
| **Blender 5.3.1 CUDA + OIDN 2.5.0 GPU** | `23.17 / 23.17 / 23.21` | **`23.18`** | `0.74` | `5.0` | `17.2` | **`0.19` (GPU)** | `0.75` | **`−10.4%`** |
| Same, concurrent path states `×2` | `22.90 / 23.01` | `22.96` | `0.73` | `5.0` | `17.0` | `0.19` | `0.76` | `~−1%` extra (minor) |
| Same, concurrent path states `×4` | `23.11 / 23.20` | `23.16` | `0.75` | `5.1` | `17.1` | `0.19` | `0.76` | no gain |
| Same, concurrent path states `×8` | `23.20 / 23.30` | `23.25` | `0.73` | `5.2` | `17.1` | `0.19` | `0.80` | no gain |
| Same, CPU `-mcpu=cortex-x4` | `25.08 / 25.12` | `25.10` | `0.73` | `5.0` | `19.2` | `0.19` | `0.76` | **slower (rejected)** |

**Notes:**
- GPU denoising requires building `OIDN 2.5.0` with `-DOIDN_DEVICE_CUDA=ON` **and** explicitly setting `scene.cycles.denoising_use_gpu = True` in Blender.
- Peak observed host memory during compilation: `21.6–22.5 GB`. Peak memory during `1080×1920` render: `9.0–10.2 GB` (`10.9 GB` at `×4`, `12.9 GB` at `×8`).

### 1.2 OptiX 9.0.0 (ABI 105) vs CUDA + OIDN GPU

| Workload / Node | 5.3.1 CUDA + GPU OIDN | 5.3.1 OptiX 9.0 + GPU OIDN | Speedup / Time Saved |
|---|---:|---:|---:|
| Node A, 4 keyframes (runs 2–3 mean) | `23.18 s/f` | **`14.46 s/f`** | **`1.60×` (`−38%`)** |
| Node A, 24 consecutive frames (`150–173`) | `21.85 s/f` | **`13.83 s/f`** | **`1.58×` (`−37%`)** |
| Node B, 3 keyframes (`160, 300, 410`) | `23.17 s/f` | **`14.13 s/f`** | **`1.64×` (`−39%`)** |
| Node C *(invalidated: shared GPU with live `vLLM`)* | `64.79 s/f` | `54.98 s/f` | **Do not co-locate heavy LLM + Cycles** |

- **Speedup vs Blender 5.3.0 baseline (`25.88 s/f`):** **`1.79×`** on the 4-frame set (`14.46 s/f`) and **`1.87×`** on the 24-frame sequence (`13.83 s/f`).
- **OptiX first-frame JIT warmup:** Measured `95 s`, `98 s`, and `102 s` on the first ever OptiX frame per node (included in run 1, excluded from steady-state runs 2–3). Subsequent frames and fresh processes reuse cached kernels immediately.

---

## 2. Numerical Image Parity & Temporal Stability

- **5.3.1 CUDA (CPU OIDN) vs 5.3.0 reference:** `PSNR 92.0–93.1 dB`, `SSIM 1.0000`, max channel diff `1/255`.
- **5.3.1 CUDA (GPU OIDN) vs 5.3.0 reference:** `PSNR 61.8–62.3 dB`, `SSIM 0.9996`, max channel diff `1/255`.
- **5.3.1 OptiX 9.0 (GPU OIDN) vs 5.3.0 CUDA reference:**
  - `PSNR 47.6–49.6 dB`, `SSIM 0.9973–0.9980`, mean bias `< 0.05/255`.
  - Repeatability of OptiX against itself: max diff `1/255`.
  - Flicker metric over 24 consecutive frames: `3.1250` (baseline) → `3.1223` (`−0.09%`, well within `±2%`).
  - **Caveat (coplanar metallic faces):** At `1024` samples, `~1,100` pixels (`0.05%` of frame) differed by `> 10/255` on near-coplanar metallic geometry (`< 1 mm` face separation; CPU agreed with CUDA on `1,035/1,036` of those pixels on frame 160). Visually indistinguishable in 1:1 crop inspection, but **never mix OptiX and CUDA frames within the same shot**.

---

## 3. Cycles `sm_121` Bug Suite Results (Same Blender 5.3.1 Binary: `6dba84d904e6`)

Executed via `reproducers/run_sm121_suite.py` (`360×360`, `32 samples`, `seed=0`, transparent RGBA, no denoiser, comparing GPU render against CPU render on the exact same binary).

### CUDA Backend (`NVIDIA GB10`, `sm_121`, `nvcc 13.0`)

| Case | CPU Time | GPU Time | CPU Alpha Mean | GPU Alpha Mean | PSNR (dB) | Verdict |
|---|---:|---:|---:|---:|---:|---|
| `separate_meshes` *(control)* | `0.48 s` | `0.47 s` | `0.2411` | `0.2411` | `85.8` | **PASS** |
| `shared_mesh_instancing` | `0.43 s` | `0.44 s` | `0.2411` | **`0.0000`** | **`12.8`** | **FAIL (disappeared)** |
| `object_motion_blur` | `0.41 s` | `0.43 s` | `0.0790` | **`0.0251`** | **`18.7`** | **FAIL (moving mesh gone)** |
| `shape_key_motion_blur` *(control)* | `0.36 s` | `0.46 s` | `0.1013` | `0.1013` | `76.7` | **PASS** |
| `scalar_displacement` | `0.36 s` | `0.45 s` | `0.1481` | **`0.0000`** | **`14.1`** | **FAIL (disappeared)** |
| `vector_displacement` | `0.40 s` | `0.45 s` | `0.2678` | **`0.0000`** | **`11.2`** | **FAIL (disappeared)** |

### OptiX 9.0.0 Backend (`NVIDIA GB10`, ABI 105)

| Case | CPU Time | GPU Time | CPU Alpha Mean | GPU Alpha Mean | PSNR (dB) | Verdict |
|---|---:|---:|---:|---:|---:|---|
| `separate_meshes` *(control)* | `0.57 s` | `1.14 s` | `0.2411` | `0.2411` | `84.5` | **PASS** |
| `shared_mesh_instancing` | `0.47 s` | `0.53 s` | `0.2411` | **`0.2411`** | **`84.5`** | **PASS** |
| `object_motion_blur` | `0.43 s` | `1.04 s` | `0.0790` | **`0.0790`** | **`70.4`** | **PASS** |
| `shape_key_motion_blur` *(control)* | `0.43 s` | `0.53 s` | `0.1013` | `0.1013` | `76.7` | **PASS** |
| `scalar_displacement` | `0.42 s` | `0.51 s` | `0.1481` | **`0.1481`** | **`94.7`** | **PASS** |
| `vector_displacement` | `0.45 s` | `0.53 s` | `0.2678` | **`0.2678`** | **`78.3`** | **PASS** |

---

## 4. Clean-Room Binary Packaging Checklist (For Future GitHub Releases)

Before publishing any prebuilt `.tar.zst` archive publicly:
1. Build inside a clean, neutral directory prefix (e.g., `/opt/blender-gb10-build`) so no user home paths appear in embedded Python `.pyc`, `libpython3.13.a`, `Makefile`, or `.oso` shader files.
2. Verify zero `optix*.h` headers exist inside the archive.
3. Verify with `ldd` that `blender` and `libOpenImageDenoise_device_cuda.so.2.5.0` dynamically link only against system/driver CUDA libraries installed on the user's DGX OS (no proprietary NVIDIA `.so` bundled inside `lib/`).
4. Include `LICENSE` (GPL-3.0), `THIRD-PARTY-NOTICES.md`, exact Blender git commit hash, and `SHA256SUMS`.
