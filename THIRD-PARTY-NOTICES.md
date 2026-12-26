# Third-Party Notices & Licensing

This repository contains build automation, benchmark documentation, and minimal Python bug reproducers for compiling and testing **Blender 5.3.1** on **NVIDIA DGX Spark (GB10 / Linux ARM64)**.

No proprietary NVIDIA headers, SDK binaries, or closed-source libraries are redistributed in this repository.

---

## Upstream Components Referenced by the Build Recipe

### 1. Blender
- **Source:** `https://projects.blender.org/blender/blender`
- **Tested Version:** Tag `v5.3.1` (commit `6dba84d904e6d8ed72ba6c96396bd0417bf821b5`)
- **License:** GNU General Public License v3.0 or later (`GPL-3.0-or-later`)
- **Compliance note:** If you distribute compiled Blender binaries (e.g., via GitHub Releases), you must provide the exact source version/patches, build recipe, and the full GPL-3.0 license text alongside the release.

### 2. Intel OpenImageDenoise (OIDN)
- **Source:** `https://github.com/RenderKit/oidn`
- **Tested Version:** `v2.5.0` (built with CPU + CUDA backend)
- **License:** Apache License 2.0 (`Apache-2.0`)

### 3. NVIDIA OptiX SDK Headers (`optix-dev`)
- **Source:** `https://github.com/NVIDIA/optix-dev`
- **Tested Version:** Tag `v9.0.0` (commit `fff65c2a7c592f1ea5f1661ad7d2381cf965f9bd`)
- **License:** NVIDIA Software License Agreement (`LICENSE.txt` inside `NVIDIA/optix-dev`)
- **Redistribution policy:** **NOT included in this repository.** The build script requires explicit user acknowledgment (`OPTIX_ACCEPT_EULA=1`) before fetching headers directly from NVIDIA's repository, and packaging verification ensures zero `optix*.h` headers are bundled into output archives.

### 4. NVIDIA CUDA Toolkit & GPU Driver
- **Tested Environment:** CUDA Toolkit `13.0`, NVIDIA Linux ARM64 Driver R580 (`580.173.02` / `580.178.04`, OptiX ABI 105)
- **Redistribution policy:** **NOT included.** Users must install the official NVIDIA DGX OS / CUDA Toolkit and GPU driver provided by NVIDIA.
