# Contributing to `blender-dgx-spark-gb10`

We welcome reproducible Cycles benchmarks, compiler flag experiments, and `sm_121` test reports on NVIDIA DGX Spark (GB10 / Linux `aarch64`) and newer CUDA / driver / Blender versions.

## Submitting a Benchmark or `sm_121` Reproducer Report

When opening an Issue or Pull Request, please include:

1. **System versions:**
   - Blender version and git commit hash (`blender --version`)
   - NVIDIA driver version (`nvidia-smi`)
   - CUDA Toolkit version (`nvcc --version`)
   - Compiler version (`gcc --version`) and Linux kernel (`uname -r`)
2. **Exact test command and output:**
   - Attach `results.json` from `reproducers/run_sm121_suite.py` (for both `CUDA` and `OPTIX` if available).
   - Confirm whether `scene.cycles.denoising_use_gpu = True` was enabled.
3. **Privacy & Licensing Hygiene:**
   - **Never** include NVIDIA OptiX SDK header files (`optix*.h`), proprietary NVIDIA shared libraries, personal paths, or internal network addresses in commits or attachments.
   - All contributions to scripts and documentation in this repository are licensed under **GNU GPL-3.0-or-later**.
