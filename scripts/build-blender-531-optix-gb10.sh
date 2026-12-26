#!/usr/bin/env bash
# Reproducible headless build script for Blender 5.3.1 (CUDA sm_121 + OptiX 9.0 + GPU OIDN 2.5.0)
# on NVIDIA DGX Spark (Blackwell GB10 / Linux ARM64).
#
# Usage:
#   OPTIX_ACCEPT_EULA=1 ./scripts/build-blender-531-optix-gb10.sh fetch-optix
#   ./scripts/build-blender-531-optix-gb10.sh oidn
#   ./scripts/build-blender-531-optix-gb10.sh oidn-install
#   OPTIX_ROOT_DIR="$WORK_DIR/sources/optix-9.0.0" ./scripts/build-blender-531-optix-gb10.sh configure
#   OPTIX_ROOT_DIR="$WORK_DIR/sources/optix-9.0.0" ./scripts/build-blender-531-optix-gb10.sh build
#   OPTIX_ROOT_DIR="$WORK_DIR/sources/optix-9.0.0" ./scripts/build-blender-531-optix-gb10.sh verify
#
# Environment overrides:
#   WORK_DIR         Working root (default: /opt/blender-gb10-build or $PWD/work)
#   BLENDER_SRC      Path to Blender v5.3.1 checkout (default: $WORK_DIR/src)
#   BLENDER_LIBDIR   Path to harvested/prebuilt linux_arm64 libs (default: $BLENDER_SRC/lib/linux_arm64)
#   DEPS_RELEASE_DIR Path containing tbb, ispc, python3.13 for OIDN build (default: $BLENDER_LIBDIR)
#   OIDN_SRC         Path to OpenImageDenoise v2.5.0 source (default: $WORK_DIR/sources/oidn-2.5.0)
#   CUDA_ROOT        CUDA Toolkit root (default: /usr/local/cuda-13.0)
#   OPTIX_ROOT_DIR   Path to NVIDIA optix-dev v9.0.0 headers (optional; enables OptiX backend)
#   JOBS             Parallel build jobs (default: 14)

set -euo pipefail

STAGE="${1:-}"
if [ -z "$STAGE" ]; then
  echo "Usage: $0 <fetch-optix|oidn|oidn-install|configure|build|verify>" >&2
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

WORK_DIR="${WORK_DIR:-$PWD/work}"
BLENDER_SRC="${BLENDER_SRC:-$WORK_DIR/src}"
BLENDER_LIBDIR="${BLENDER_LIBDIR:-$BLENDER_SRC/lib/linux_arm64}"
DEPS_RELEASE_DIR="${DEPS_RELEASE_DIR:-$BLENDER_LIBDIR}"
OIDN_SRC="${OIDN_SRC:-$WORK_DIR/sources/oidn-2.5.0}"
CUDA_ROOT="${CUDA_ROOT:-/usr/local/cuda-13.0}"
OPTIX_ROOT_DIR="${OPTIX_ROOT_DIR:-}"
JOBS="${JOBS:-14}"

BLENDER_COMMIT="6dba84d904e6d8ed72ba6c96396bd0417bf821b5"
OPTIX_TAG="v9.0.0"
OPTIX_COMMIT="fff65c2a7c592f1ea5f1661ad7d2381cf965f9bd"

VARIANT="cuda"
if [ -n "$OPTIX_ROOT_DIR" ]; then
  VARIANT="optix"
fi

BUILD_DIR="$WORK_DIR/build-$VARIANT"
INSTALL_DIR="$WORK_DIR/install-$VARIANT"
LOG_DIR="$WORK_DIR/logs"
mkdir -p "$LOG_DIR"

export CC="${CC:-/usr/bin/gcc-14}"
export CXX="${CXX:-/usr/bin/g++-14}"
export CPATH="/usr/include/aarch64-linux-gnu${CPATH:+:$CPATH}"

# Measured on Grace ARM64: outperforms -mcpu=cortex-x4 (23.18 s vs 25.10 s/frame) without -ffast-math.
MARCH_FLAGS="-march=armv8.2-a+dotprod+fp16+lse"

check_arch() {
  if [ "$(uname -m)" != "aarch64" ]; then
    echo "Error: expected aarch64 host, got $(uname -m)" >&2
    exit 2
  fi
}

check_disk() {
  local free_gb
  free_gb=$(df -BG --output=avail "$WORK_DIR" | tail -1 | tr -dc '0-9')
  echo "Available disk space: ${free_gb} GB"
  if [ "${free_gb:-0}" -lt 80 ]; then
    echo "Error: require at least 80 GB free disk space under $WORK_DIR" >&2
    exit 2
  fi
}

check_blender_commit() {
  if [ ! -d "$BLENDER_SRC/.git" ]; then
    echo "Error: Blender git checkout not found at $BLENDER_SRC" >&2
    echo "Clone it first: git clone --branch v5.3.1 https://projects.blender.org/blender/blender.git $BLENDER_SRC" >&2
    exit 2
  fi
  local head_sha
  head_sha=$(git -C "$BLENDER_SRC" rev-parse HEAD)
  if [ "$head_sha" != "$BLENDER_COMMIT" ]; then
    echo "Error: Blender commit mismatch (expected $BLENDER_COMMIT, got $head_sha)" >&2
    exit 2
  fi
}

case "$STAGE" in
  fetch-optix)
    if [ "${OPTIX_ACCEPT_EULA:-0}" != "1" ]; then
      cat >&2 <<'EOF'
NVIDIA OptiX SDK headers are governed by NVIDIA's Software License Agreement:
  https://github.com/NVIDIA/optix-dev/blob/v9.0.0/LICENSE.txt

Downloading or using the headers constitutes acceptance of NVIDIA's license terms.
Review the license first, then re-run with:
  OPTIX_ACCEPT_EULA=1 ./scripts/build-blender-531-optix-gb10.sh fetch-optix
EOF
      exit 1
    fi
    DEST="$WORK_DIR/sources/optix-9.0.0"
    mkdir -p "$(dirname "$DEST")"
    if [ ! -d "$DEST/.git" ]; then
      git clone --depth 1 --branch "$OPTIX_TAG" https://github.com/NVIDIA/optix-dev.git "$DEST"
    fi
    GOT_COMMIT=$(git -C "$DEST" rev-parse HEAD)
    if [ "$GOT_COMMIT" != "$OPTIX_COMMIT" ]; then
      echo "Error: optix-dev commit mismatch (expected $OPTIX_COMMIT, got $GOT_COMMIT)" >&2
      exit 3
    fi
    grep -q "OPTIX_VERSION 90000" "$DEST/include/optix.h"
    echo "OptiX 9.0.0 headers verified at $DEST"
    ;;

  oidn)
    check_arch
    check_disk
    check_blender_commit
    OIDN_BUILD="$WORK_DIR/build-oidn"
    OIDN_INSTALL="$WORK_DIR/deps-custom/openimagedenoise"
    OIDN_PATCH="$BLENDER_SRC/build_files/build_environment/patches/oidn.diff"
    if [ ! -d "$OIDN_SRC" ]; then
      echo "Error: OIDN 2.5.0 source not found at $OIDN_SRC" >&2
      exit 2
    fi
    if [ -f "$OIDN_PATCH" ] && [ ! -e "$OIDN_SRC/.blender-patch-applied" ]; then
      patch -p1 -N -d "$OIDN_SRC" < "$OIDN_PATCH"
      touch "$OIDN_SRC/.blender-patch-applied"
    fi
    cmake -S "$OIDN_SRC" -B "$OIDN_BUILD" -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_C_COMPILER="$CC" \
      -DCMAKE_CXX_COMPILER="$CXX" \
      -DCMAKE_C_FLAGS_RELEASE="-O2 -DNDEBUG -fPIC $MARCH_FLAGS" \
      -DCMAKE_CXX_FLAGS_RELEASE="-O2 -DNDEBUG -std=c++20 -fPIC $MARCH_FLAGS" \
      -DOIDN_APPS=OFF \
      -DOIDN_FILTER_RTLIGHTMAP=OFF \
      -DTBB_ROOT="$DEPS_RELEASE_DIR/tbb" \
      -DISPC_EXECUTABLE="$DEPS_RELEASE_DIR/ispc/bin/ispc" \
      -DPython_EXECUTABLE="$DEPS_RELEASE_DIR/python/bin/python3.13" \
      -DOIDN_DEVICE_CPU=ON \
      -DOIDN_DEVICE_CUDA=ON \
      -DCUDAToolkit_ROOT="$CUDA_ROOT" \
      -DCMAKE_CUDA_HOST_COMPILER="$CXX" \
      "-DISPC_FLAGS_RELEASE:STRING=-O3 --cpu=cortex-a78" \
      -DCMAKE_INSTALL_PREFIX="$OIDN_INSTALL"
    CUDAHOSTCXX="$CXX" nice -n 19 cmake --build "$OIDN_BUILD" --parallel "$JOBS"
    cmake --install "$OIDN_BUILD"
    ls -la "$OIDN_INSTALL/lib/libOpenImageDenoise_device_cuda.so"*
    ;;

  oidn-install)
    OIDN_INSTALL="$WORK_DIR/deps-custom/openimagedenoise"
    DEST_OIDN="$BLENDER_LIBDIR/openimagedenoise"
    BACKUP_OIDN="$WORK_DIR/deps-custom/openimagedenoise-cpu-backup"
    if [ ! -e "$BACKUP_OIDN" ]; then
      cp -a "$DEST_OIDN" "$BACKUP_OIDN"
    fi
    for f in "$OIDN_INSTALL"/lib/*.so.2.5.0; do
      name="$(basename "$f")"
      install -m 644 "$f" "$DEST_OIDN/lib/$name"
      patchelf --set-rpath '$ORIGIN' "$DEST_OIDN/lib/$name"
    done
    cp "$OIDN_INSTALL/include/OpenImageDenoise/"*.h* "$DEST_OIDN/include/OpenImageDenoise/"
    grep -q "OIDN_DEVICE_CUDA" "$DEST_OIDN/include/OpenImageDenoise/config.h"
    sha256sum "$DEST_OIDN"/lib/*.so.2.5.0
    ;;

  configure)
    check_arch
    check_disk
    check_blender_commit
    mkdir -p "$BUILD_DIR"
    OPTIX_ARGS=(-DWITH_CYCLES_DEVICE_OPTIX=OFF)
    if [ -n "$OPTIX_ROOT_DIR" ]; then
      grep -q "OPTIX_VERSION 90000" "$OPTIX_ROOT_DIR/include/optix.h" || {
        echo "Error: expected OptiX 9.0.0 headers in $OPTIX_ROOT_DIR/include/optix.h" >&2
        exit 3
      }
      OPTIX_ARGS=(-DWITH_CYCLES_DEVICE_OPTIX=ON -DOPTIX_ROOT_DIR="$OPTIX_ROOT_DIR")
    fi
    cmake -S "$BLENDER_SRC" -B "$BUILD_DIR" -G Ninja \
      -DLIBDIR="$BLENDER_LIBDIR" \
      -DCMAKE_C_COMPILER="$CC" \
      -DCMAKE_CXX_COMPILER="$CXX" \
      -DCUDA_HOST_COMPILER="$CXX" \
      -DCMAKE_CUDA_HOST_COMPILER="$CXX" \
      -DCMAKE_CXX_STANDARD_LIBRARIES="-ldrm -lnuma" \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX="$INSTALL_DIR" \
      -DWITH_HEADLESS=ON \
      -DWITH_GHOST_X11=OFF \
      -DWITH_GHOST_WAYLAND=OFF \
      -DWITH_XR_OPENXR=OFF \
      -DWITH_CYCLES_DEVICE_CUDA=ON \
      -DWITH_CYCLES_CUDA_BINARIES=ON \
      -DCYCLES_CUDA_BINARIES_ARCH=sm_121 \
      -DCUDA_TOOLKIT_ROOT_DIR="$CUDA_ROOT" \
      -DWITH_CYCLES_DEVICE_HIP=OFF \
      -DWITH_CYCLES_DEVICE_ONEAPI=OFF \
      "${OPTIX_ARGS[@]}" \
      ${EXTRA_CMAKE:-}
    grep -E "^(WITH_CYCLES_DEVICE_|WITH_CYCLES_EMBREE|WITH_EMBREE|WITH_OPENVDB:|WITH_NANOVDB|WITH_OPENIMAGEDENOISE|OPTIX_ROOT_DIR|CYCLES_CUDA_BINARIES_ARCH|WITH_CYCLES_OSL)" "$BUILD_DIR/CMakeCache.txt"
    ;;

  build)
    check_arch
    nice -n 19 ninja -C "$BUILD_DIR" -j "$JOBS" install
    "$INSTALL_DIR/blender" --background --factory-startup --version | head -n 8
    ;;

  verify)
    check_arch
    BLENDER_BIN="$INSTALL_DIR/blender"
    if [ ! -x "$BLENDER_BIN" ]; then
      echo "Error: $BLENDER_BIN not found; run build stage first." >&2
      exit 2
    fi
    BACKEND="CUDA"
    [ "$VARIANT" = "optix" ] && BACKEND="OPTIX"
    OUT_DIR="$WORK_DIR/verify-$BACKEND"
    unset PYTHONPATH PYTHONHOME
    "$BLENDER_BIN" --background --factory-startup --disable-autoexec \
      --log "cycles.*" --log-level 1 --python-exit-code 1 \
      --python "$REPO_ROOT/reproducers/run_sm121_suite.py" -- "$OUT_DIR" "$BACKEND"
    ;;

  *)
    echo "Unknown stage: $STAGE" >&2
    exit 2
    ;;
esac
