# Installation & Compilation Guide

Instructions for setting up `pyrealsense2` (`librealsense`), `rerun-sdk`, and the Python dependencies for `d455_recorder.py` and `unpack_bag.py` on **macOS**, **Linux**, and **Windows**.

> **Recording format note:** `librealsense` **v2.59.2** uses ROSBAG2 (`.db3`) by default when recording, whereas prebuilt PyPI wheels (`2.55.x` / `2.56.x`) often use ROS1 (`.bag`). `d455_recorder.py live` defaults to `--format auto`, which automatically selects `.db3` or `.bag` based on your installed `pyrealsense2`, and both `d455_recorder.py play` and `unpack_bag.py` read either format.

---

## 1. macOS (Apple Silicon M1/M2/M3/M4 & Intel)

Prebuilt `pyrealsense2` wheels are not published for Apple Silicon on PyPI, so `librealsense` (`v2.59.2`) is compiled from source into your Python virtualenv.

### Automated Setup (Recommended)

Run [`scripts/setup_macos.sh`](./scripts/setup_macos.sh) from the repo root (defaults to creating/using `~/venvs/depth`):

```bash
chmod +x scripts/setup_macos.sh
./scripts/setup_macos.sh ~/venvs/depth
```

### Manual Steps (macOS)

1. **Install Xcode Command Line Tools and Homebrew dependencies:**

   ```bash
   xcode-select --install || true
   brew install cmake libusb pkgconf python@3.13
   ```

2. **Create a virtualenv and install Python dependencies:**

   ```bash
   python3 -m venv ~/venvs/depth
   source ~/venvs/depth/bin/activate
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

3. **Clone `librealsense` v2.59.2 and apply the Tare calibration patch** *(fixes Clang/LLVM UB that triggers `response -7 = HW not ready`)*:

   ```bash
   git clone --branch v2.59.2 --depth 1 https://github.com/realsenseai/librealsense.git
   git -C librealsense apply ../patches/librealsense-tare-param4-ub.patch
   ```

4. **Configure, build, and install into the virtualenv:**

   ```bash
   SITE_PACKAGES=$(python -c 'import sysconfig; print(sysconfig.get_path("platlib"))')
   BREW_PREFIX=$(brew --prefix)

   cmake -S librealsense -B librealsense/build \
     -DCMAKE_BUILD_TYPE=Release \
     -DFORCE_RSUSB_BACKEND=ON \
     -DBUILD_PYTHON_BINDINGS=ON \
     -DBUILD_EXAMPLES=OFF \
     -DBUILD_TOOLS=ON \
     -DBUILD_GRAPHICAL_EXAMPLES=OFF \
     -DENABLE_STATS=OFF \
     -DPYTHON_EXECUTABLE="$(which python)" \
     -DPYTHON_INSTALL_DIR="$SITE_PACKAGES/pyrealsense2" \
     -DCMAKE_INSTALL_PREFIX="$VIRTUAL_ENV" \
     -DCMAKE_MACOSX_RPATH=ON \
     -DCMAKE_INSTALL_NAME_DIR="$VIRTUAL_ENV/lib" \
     -DCMAKE_INSTALL_RPATH="$VIRTUAL_ENV/lib;$BREW_PREFIX/lib"

   cmake --build librealsense/build -j "$(sysctl -n hw.ncpu)"
   cmake --install librealsense/build
   ```

   **Why these CMake flags?**
   - `-DFORCE_RSUSB_BACKEND=ON`: Required on macOS (`libusb` user-space USB backend).
   - `-DBUILD_EXAMPLES=OFF`: Workaround for `examples/CMakeLists.txt` linking `OpenGL::GL` when graphical examples are off.
   - `-DENABLE_STATS=OFF`: Skips bundled `libcurl` telemetry (which fails to compile if Homebrew has `openssl@4` installed).
   - `-DCMAKE_INSTALL_NAME_DIR="$VIRTUAL_ENV/lib"`: Embeds the absolute dylib path so `sudo` works cleanly despite macOS SIP stripping `DYLD_LIBRARY_PATH`.

5. **macOS USB Privilege Note:**
   On macOS 12+, `libusb` requires `sudo` for live camera capture:
   - Run the Rerun viewer as your normal user in Terminal 1 (`rerun`).
   - Run `d455_recorder.py live` under `sudo` in Terminal 2 (`sudo ~/venvs/depth/bin/python d455_recorder.py live ...`).
   - `play` and `unpack_bag.py` do **not** require `sudo`.

---

## 2. Linux (Ubuntu / Debian — x86_64 & ARM64)

### Option A: Quick Install via `pip` (x86_64)

> **Python version note:** `rerun-sdk>=0.44` requires **Python >= 3.11** (recommended: **Python 3.12**). On headless servers where `--show-rerun` / `--save-rrd` is not used, `rerun-sdk` can be omitted.

1. **Create a Conda environment (recommended on GPU/Slurm clusters) or a virtualenv, and install packages:**

   **Using Conda (Python 3.12):**
   ```bash
   conda create -n depth python=3.12 -y
   conda activate depth
   pip install --upgrade pip
   pip install -r requirements.txt pyrealsense2
   ```

   **Or using `venv` (Python 3.11+):**
   ```bash
   python3.12 -m venv ~/venvs/depth
   source ~/venvs/depth/bin/activate
   pip install --upgrade pip
   pip install -r requirements.txt pyrealsense2
   ```

2. **Install RealSense `udev` rules *(optional — only needed if plugging a physical camera into this machine via USB)*:**

   > Skip this step on remote/Slurm servers without `sudo`—processing recorded `.db3`/`.bag` files (`unpack_bag.py`, `calibrate_floor.py`, `track_heads.py`, `label_heads_sam3.py`) requires no `sudo`.

   ```bash
   curl -fsSL https://raw.githubusercontent.com/realsenseai/librealsense/v2.59.2/config/99-realsense-libusb.rules \
     | sudo tee /etc/udev/rules.d/99-realsense-libusb.rules >/dev/null
   sudo udevadm control --reload-rules && sudo udevadm trigger
   ```

   Unplug and replug the D455f after reloading `udev` rules.

### Option B: Compile from Source (ARM64 / Jetson / `v2.59.2` `.db3` support)

1. **Install build prerequisites:**

   If you have `sudo` access:
   ```bash
   sudo apt-get update
   sudo apt-get install -y \
     git cmake build-essential pkg-config libssl-dev \
     libusb-1.0-0-dev libudev-dev python3-venv python3-dev
   ```

   If you do **not** have `sudo` access (e.g., on a Slurm cluster), install the build tools inside a Conda environment via `conda-forge` (and skip creating the separate `venv` in step 2):
   ```bash
   conda create -n depth python=3.12 -y
   conda activate depth
   conda install -c conda-forge cmake pkg-config libusb openssl cxx-compiler -y
   pip install -r requirements.txt
   ```

2. **Create a virtualenv and install Python dependencies *(if not using Conda above)*:**

   ```bash
   python3 -m venv ~/venvs/depth
   source ~/venvs/depth/bin/activate
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

3. **Clone, patch, build, and install `librealsense` v2.59.2:**

   ```bash
   git clone --branch v2.59.2 --depth 1 https://github.com/realsenseai/librealsense.git
   git -C librealsense apply ../patches/librealsense-tare-param4-ub.patch
   SITE_PACKAGES=$(python -c 'import sysconfig; print(sysconfig.get_path("platlib"))')

   cmake -S librealsense -B librealsense/build \
     -DCMAKE_BUILD_TYPE=Release \
     -DFORCE_RSUSB_BACKEND=ON \
     -DBUILD_PYTHON_BINDINGS=ON \
     -DBUILD_EXAMPLES=OFF \
     -DBUILD_TOOLS=ON \
     -DBUILD_GRAPHICAL_EXAMPLES=OFF \
     -DENABLE_STATS=OFF \
     -DPYTHON_EXECUTABLE="$(which python)" \
     -DPYTHON_INSTALL_DIR="$SITE_PACKAGES/pyrealsense2" \
     -DCMAKE_INSTALL_PREFIX="${VIRTUAL_ENV:-$CONDA_PREFIX}" \
     -DCMAKE_INSTALL_RPATH="${VIRTUAL_ENV:-$CONDA_PREFIX}/lib"

   cmake --build librealsense/build -j "$(nproc)"
   cmake --install librealsense/build
   ```

   *(Note: `-DFORCE_RSUSB_BACKEND=ON` avoids needing kernel-module patches on modern Linux kernels; omit it if you intentionally use patched V4L2 kernel modules.)*

4. **Install `udev` rules *(optional — only needed if attaching a physical camera via USB; skip on servers without `sudo`)*** from `librealsense/config/99-realsense-libusb.rules`:

   ```bash
   sudo cp librealsense/config/99-realsense-libusb.rules /etc/udev/rules.d/
   sudo udevadm control --reload-rules && sudo udevadm trigger
   ```

### Option C: Separate Conda Environment for SAM 3 Cluster Labeling

Official `sam3` (`facebookresearch/sam3`) strictly requires `numpy<2,>=1.26`, which conflicts with `requirements.txt` (`numpy>=2.0`). Keep it in its own Conda environment—`label_heads_sam3.py` has **no `pyrealsense2` or `rerun-sdk` dependency**:

```bash
conda create -n sam3 python=3.12 -y
conda activate sam3
pip install "numpy>=1.26,<2" "opencv-python>=4.10,<4.12" pillow torch torchvision
# Install official sam3 (or ultralytics) inside this env:
# pip install git+https://github.com/facebookresearch/sam3.git
```

*(If you also want to run `unpack_bag.py` inside `sam3`, install `pyrealsense2` while keeping NumPy pinned: `pip install "numpy>=1.26,<2" pyrealsense2`.)*

---

## 3. Windows (10 / 11 — x64)

### Option A: Quick Install via `pip` (Recommended)

Open **PowerShell**:

```powershell
python -m venv $HOME\venvs\depth
& "$HOME\venvs\depth\Scripts\Activate.ps1"
python -m pip install --upgrade pip
pip install -r requirements.txt pyrealsense2
```

No administrator privileges are needed on Windows for standard USB access.

### Option B: Compile from Source (for `v2.59.2` / `.db3` support)

1. **Prerequisites:**
   - [Visual Studio 2022](https://visualstudio.microsoft.com/) with the **Desktop development with C++** workload
   - [CMake](https://cmake.org/download/) (3.16+) and [Git](https://git-scm.com/)
   - Python 3.10–3.13 (64-bit) with development headers

2. **Create a virtualenv and install Python dependencies (PowerShell):**

   ```powershell
   python -m venv $HOME\venvs\depth
   & "$HOME\venvs\depth\Scripts\Activate.ps1"
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

3. **Clone, patch, configure, build, and install `librealsense` v2.59.2:**

   ```powershell
   git clone --branch v2.59.2 --depth 1 https://github.com/realsenseai/librealsense.git
   git -C librealsense apply ..\patches\librealsense-tare-param4-ub.patch
   $SitePackages = python -c "import sysconfig; print(sysconfig.get_path('platlib'))"
   $PythonExe = (Get-Command python).Source

   cmake -S librealsense -B librealsense\build -G "Visual Studio 17 2022" -A x64 `
     -DBUILD_PYTHON_BINDINGS=ON `
     -DBUILD_EXAMPLES=OFF `
     -DBUILD_TOOLS=ON `
     -DBUILD_GRAPHICAL_EXAMPLES=OFF `
     -DENABLE_STATS=OFF `
     -DPYTHON_EXECUTABLE="$PythonExe" `
     -DPYTHON_INSTALL_DIR="$SitePackages\pyrealsense2" `
     -DCMAKE_INSTALL_PREFIX="$env:VIRTUAL_ENV"

   cmake --build librealsense\build --config Release -j $env:NUMBER_OF_PROCESSORS
   cmake --install librealsense\build --config Release
   ```

   Ensure `realsense2.dll` (installed under `%VIRTUAL_ENV%\bin`) is found by Python by adding `%VIRTUAL_ENV%\bin` to `PATH` or copying `realsense2.dll` next to `pyrealsense2.*.pyd` inside `$SitePackages\pyrealsense2\`.

---

## 4. Verification

After installation on any OS, run:

```bash
python -c "import pyrealsense2 as rs, rerun as rr; print('pyrealsense2:', rs.__version__, 'rerun:', rr.__version__); print('devices:', len(rs.context().query_devices()))"
```

- On **macOS**, test camera detection with `sudo ~/venvs/depth/bin/python -c "import pyrealsense2 as rs; print(len(rs.context().query_devices()))"`.
- On **Linux** and **Windows**, run without `sudo` / admin.
