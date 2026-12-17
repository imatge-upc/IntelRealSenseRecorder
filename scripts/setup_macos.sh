#!/usr/bin/env bash
# Build and install librealsense2 + pyrealsense2 into a Python virtualenv on macOS.
# Usage:
#   ./scripts/setup_macos.sh [VENV_DIR]
# Environment overrides:
#   LRS_VERSION=v2.59.2   (default: v2.59.2)
#   LRS_DIR=...           (default: <repo_root>/librealsense)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

VENV_DIR="${1:-$HOME/venvs/depth}"
LRS_VERSION="${LRS_VERSION:-v2.59.2}"
LRS_DIR="${LRS_DIR:-$REPO_ROOT/librealsense}"

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "Error: scripts/setup_macos.sh is intended for macOS only." >&2
  exit 1
fi

if ! command -v brew >/dev/null 2>&1; then
  echo "Error: Homebrew is required (https://brew.sh)." >&2
  exit 1
fi

echo "==> Installing Homebrew build prerequisites (cmake, libusb, pkgconf)..."
brew install cmake libusb pkgconf

if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  PYTHON_BIN="${PYTHON_BIN:-$(command -v python3)}"
  echo "==> Creating virtualenv at $VENV_DIR using $PYTHON_BIN..."
  mkdir -p "$(dirname "$VENV_DIR")"
  "$PYTHON_BIN" -m venv "$VENV_DIR"
fi

echo "==> Installing Python packages from requirements.txt..."
"$VENV_DIR/bin/pip" install --upgrade pip
"$VENV_DIR/bin/pip" install -r "$REPO_ROOT/requirements.txt"

if [[ ! -d "$LRS_DIR/.git" ]]; then
  echo "==> Cloning librealsense ($LRS_VERSION) into $LRS_DIR..."
  git clone --branch "$LRS_VERSION" --depth 1 \
    https://github.com/realsenseai/librealsense.git "$LRS_DIR"
fi

PATCH_FILE="$REPO_ROOT/patches/librealsense-tare-param4-ub.patch"
if [[ -f "$PATCH_FILE" ]]; then
  if git -C "$LRS_DIR" apply --reverse --check "$PATCH_FILE" >/dev/null 2>&1; then
    echo "==> Tare param4 patch already applied in $LRS_DIR."
  else
    echo "==> Applying $PATCH_FILE to $LRS_DIR..."
    git -C "$LRS_DIR" apply "$PATCH_FILE"
  fi
fi

SITE_PACKAGES="$("$VENV_DIR/bin/python" -c 'import sysconfig; print(sysconfig.get_path("platlib"))')"
BREW_PREFIX="$(brew --prefix)"
NCPU="$(sysctl -n hw.ncpu)"

echo "==> Configuring CMake (install prefix: $VENV_DIR)..."
cmake -S "$LRS_DIR" \
  -B "$LRS_DIR/build" \
  -DCMAKE_BUILD_TYPE=Release \
  -DFORCE_RSUSB_BACKEND=ON \
  -DBUILD_PYTHON_BINDINGS=ON \
  -DBUILD_EXAMPLES=OFF \
  -DBUILD_TOOLS=ON \
  -DBUILD_GRAPHICAL_EXAMPLES=OFF \
  -DENABLE_STATS=OFF \
  -DPYTHON_EXECUTABLE="$VENV_DIR/bin/python" \
  -DPYTHON_INSTALL_DIR="$SITE_PACKAGES/pyrealsense2" \
  -DCMAKE_INSTALL_PREFIX="$VENV_DIR" \
  -DCMAKE_MACOSX_RPATH=ON \
  -DCMAKE_INSTALL_NAME_DIR="$VENV_DIR/lib" \
  -DCMAKE_INSTALL_RPATH="$VENV_DIR/lib;$BREW_PREFIX/lib"

echo "==> Building librealsense2, tools, and pyrealsense2 (-j $NCPU)..."
cmake --build "$LRS_DIR/build" -j "$NCPU"

echo "==> Installing into $VENV_DIR..."
cmake --install "$LRS_DIR/build"

echo "==> Verifying pyrealsense2 import (without DYLD_LIBRARY_PATH)..."
(
  cd /tmp
  env -u DYLD_LIBRARY_PATH -u DYLD_FALLBACK_LIBRARY_PATH \
    "$VENV_DIR/bin/python" -c \
    "import pyrealsense2 as rs; print('pyrealsense2', rs.__version__, 'OK ->', rs.__file__)"
)

echo ""
echo "Setup complete!"
echo "Next steps on macOS:"
echo "  Terminal 1: $VENV_DIR/bin/rerun"
echo "  Terminal 2: sudo $VENV_DIR/bin/python $REPO_ROOT/d455_recorder.py live --portrait --level-from-imu"
