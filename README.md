# Intel RealSense D455f Capture, Visualization & Unpacking Tools

Cross-platform Python tools (**macOS**, **Linux**, and **Windows**) for positioning, recording, visualizing, and unpacking synchronized **RGB**, **16-bit Depth**, and **IMU** streams from an Intel RealSense D455f using `librealsense` (`pyrealsense2`) and Rerun (`rerun-sdk`).

## Repository Contents

- [`d455_recorder.py`](./d455_recorder.py) — Live Rerun viewer for mounting/orientation checks, interactive `.db3`/`.bag` recording, and playback viewer.
- [`unpack_bag.py`](./unpack_bag.py) — Extracts `.db3`/`.bag` recordings into aligned RGB frames, lossless 16-bit depth PNGs, `frames.csv`, `imu.csv`, and `metadata.json`.
- [`INSTALL.md`](./INSTALL.md) — Step-by-step installation & compilation instructions for **macOS**, **Linux**, and **Windows**.
- [`requirements.txt`](./requirements.txt) — Pure-Python dependencies (`numpy`, `pillow`, `rerun-sdk`).
- [`scripts/setup_macos.sh`](./scripts/setup_macos.sh) — Automated macOS build script for `librealsense` `v2.59.2` + `pyrealsense2`.

## Quick Facts

- **Installation:** See [`INSTALL.md`](./INSTALL.md) for setting up your virtualenv (`pyrealsense2` + `requirements.txt`) on macOS, Linux, or Windows.
- **Recording format (`.db3` vs `.bag`):** `librealsense` v2.59.2 writes ROSBAG2 `.db3` files, while older PyPI `pyrealsense2` wheels write ROS1 `.bag` files. By default (`--format auto`), `d455_recorder.py live` automatically chooses `.db3` or `.bag` depending on your installed `pyrealsense2`. Both `play` and `unpack_bag.py` read either format.
- **Raw data preservation:** Display options (`--portrait`, `--rotate`, `--level-from-imu`, `--height`, `--depth-min`, `--depth-max`, `--depth-colormap`, `--preview-fps`, `--align-depth`) only affect the Rerun preview/playback. Recorded `.db3`/`.bag` files always store raw, unrotated native streams at full rate (max resolution at 30 fps for RGB/Depth + max-rate Accel/Gyro).

---

## Recording Procedure (Live Preview + Capture)

### Option A: macOS (2 Terminals — due to `sudo` USB requirement)

On macOS 12+, `libusb` requires `sudo` for USB camera access. Running the Rerun viewer as your normal user and only the capture script under `sudo` avoids macOS root-GUI issues.

1. **Verify camera connection (optional):**

   ```bash
   sudo ~/venvs/depth/bin/rs-enumerate-devices
   ```

2. **Terminal 1 (normal user) — launch the Rerun viewer:**

   ```bash
   ~/venvs/depth/bin/rerun
   ```

   Leave this window open; it listens on `rerun+http://127.0.0.1:9876/proxy` by default.

3. **Terminal 2 (`sudo`) — start live preview & recorder:**

   ```bash
   sudo ~/venvs/depth/bin/python d455_recorder.py live --portrait --level-from-imu --height 1.8
   ```

   *(Omit `--portrait` for horizontal camera mounting.)*

### Option B: Linux & Windows (Single Terminal — no `sudo` needed)

Activate your virtualenv (on Linux with `udev` rules installed, or on Windows) and pass `--spawn`:

```bash
python d455_recorder.py live --spawn --portrait --level-from-imu --height 1.8
```

---

### Positioning & Recording Controls (All Platforms)

On startup, `d455_recorder.py` queries the D455f and selects the highest RGB and Depth resolutions at `30` fps (e.g., `1280x800 @ 30 fps` RGB and `1280x720 @ 30 fps` Depth over USB 3) along with the highest Accel/Gyro rates (`400 Hz`).

The Rerun window displays five panels:

- **RGB:** Live color image (rotated upright when `--portrait` or `--rotate` is used).
- **Depth:** Colorized depth map scaled between `--depth-min` and `--depth-max` meters.
- **3D Coverage:** Live 3D back-projection of the depth stream. With `--level-from-imu`, the point cloud is automatically rotated using the accelerometer gravity vector so the floor appears horizontal and walls appear vertical (`--height` places the floor at `Y = 0`).
- **Tilt Pitch/Roll (deg):** Live camera pitch and roll estimated from the accelerometer.
- **Status:** Recording start/stop notifications and saved file paths.

In the terminal running `d455_recorder.py live`:

- Press **`r`** to start recording to `./recordings/d455f_YYYYMMDD_HHMMSS.db3` (or `.bag`).
- Press **`r`** again to stop and finalize the recording (returns automatically to live preview so you can record multiple clips).
- Press **`q`** (or `Ctrl+C`) to finalize any active recording and exit cleanly.

On macOS/Linux, saved recordings created under `sudo` are automatically `chown`ed back to the invoking user (`SUDO_UID`/`SUDO_GID`).

---

## `d455_recorder.py` Reference

### `live` Subcommand

```bash
python d455_recorder.py live [OPTIONS]
```

| Option | Default | Description |
| --- | --- | --- |
| `--fps` | `30` | Target FPS for max-resolution RGB & Depth selection. |
| `--output-dir` | `./recordings` | Output directory for recorded files. |
| `--prefix` | `d455f` | Filename prefix (`<prefix>_YYYYMMDD_HHMMSS.<ext>`). |
| `--format` | `auto` | Recording container format (`auto`, `db3`, `bag`). |
| `--preview-fps` | `15.0` | Max RGB/Depth preview rate sent to Rerun (recording always runs at full `--fps`). |
| `--connect` | `None` | Custom Rerun gRPC URL (defaults to `rerun+http://127.0.0.1:9876/proxy`). |
| `--spawn` | `False` | Spawn a Rerun viewer directly instead of connecting to an existing one. |
| `--serial` | `None` | RealSense serial number (when multiple cameras are attached). |
| `--align-depth` | `False` | Align depth frames to the color camera viewpoint in Rerun. |
| `--portrait` | `False` | Rotate Rerun preview 90° clockwise for vertical camera mounting. |
| `--rotate` | `0` | Clockwise Rerun display rotation (`0`, `90`, `180`, `270`). |
| `--depth-min` | `0.3` | Minimum depth (meters) for depth colormap scaling. |
| `--depth-max` | `5.0` | Maximum depth (meters) for depth colormap scaling. |
| `--depth-colormap` | `turbo` | Depth colormap (`turbo`, `viridis`, `plasma`, `inferno`, `magma`, `spectral`, `grayscale`). |
| `--level-from-imu` | `False` | Auto-level the 3D Coverage view using the IMU gravity vector. |
| `--height` | `0.0` | Camera height above the floor (meters) when `--level-from-imu` is enabled. |

### `play` Subcommand (Visualize `.db3` / `.bag` Without `sudo`)

```bash
python d455_recorder.py play recordings/<file>.db3 [OPTIONS]
```

Supports all visualization flags above (`--align-depth`, `--portrait`, `--rotate`, `--depth-min`, `--depth-max`, `--depth-colormap`, `--level-from-imu`, `--height`), plus:

| Option | Default | Description |
| --- | --- | --- |
| `--connect` | `None` | Send playback to an already running Rerun viewer instead of spawning a new one. |
| `--save-rrd` | `None` | Export to an `.rrd` file instead of opening a live viewer (open later with `rerun file.rrd`). |
| `--real-time` | `False` | Replay at 1× wall-clock speed instead of loading as fast as possible. |
| `--stride` | `1` | Log every Nth video frameset (useful for long recordings). |
| `--max-frames` | `None` | Optional cap on the number of video framesets to load. |

---

## `unpack_bag.py` Reference

Extracts a recorded `.db3` or `.bag` file into individual image frames, CSVs, and calibration/leveling metadata (no `sudo` required):

```bash
python unpack_bag.py recordings/<file>.db3
```

### CLI Options

| Option | Default | Description |
| --- | --- | --- |
| `-o`, `--output-dir` | `<bag_dir>/<bag_stem>_unpacked` | Destination folder. |
| `--align-to` | `color` | Spatial alignment target (`color`, `depth`, or `none`). |
| `--rgb-format` | `png` | Image format for RGB frames (`png` or `jpg`). |
| `--jpg-quality` | `95` | JPEG quality when `--rgb-format jpg` is used. |
| `--stride` | `1` | Save every Nth video frameset (all IMU samples are still exported). |
| `--max-frames` | `None` | Optional cap on the number of video framesets to export. |
| `--overwrite` | `False` | Allow writing into an existing non-empty output directory. |

### Output Directory Layout

```text
<clip>_unpacked/
├── rgb/
│   ├── 000000.png
│   └── ...
├── depth/
│   ├── 000000.png          # Lossless 16-bit uint16 PNG (aligned to RGB by default)
│   └── ...
├── frames.csv              # frame_idx, rgb_file, depth_file, frame numbers, timestamps, rel_time_s
├── imu.csv                 # sensor (accel|gyro), frame_number, timestamp_ms, rel_time_s, x, y, z
└── metadata.json           # depth_scale, intrinsics, extrinsics, imu_leveling rotation
```

### Leveling Unpacked 3D Point Clouds

`metadata.json` records `depth_scale_meters_per_unit`, aligned camera intrinsics (`intrinsics.depth_aligned`), and an averaged gravity-leveling matrix (`imu_leveling.world_from_camera_rotation`) in RDF coordinates (`+X` right, `+Y` down, `+Z` forward):

```python
import json
import numpy as np
from PIL import Image

meta = json.loads(open("metadata.json").read())
scale = meta["depth_scale_meters_per_unit"]
intr = meta["intrinsics"]["depth_aligned"]
R = np.array(meta["imu_leveling"]["world_from_camera_rotation"])

depth_m = np.array(Image.open("depth/000000.png"), dtype=np.float32) * scale
v, u = np.nonzero(depth_m > 0)
z = depth_m[v, u]
x = (u - intr["ppx"]) * z / intr["fx"]
y = (v - intr["ppy"]) * z / intr["fy"]

pts_cam = np.stack([x, y, z], axis=-1)
pts_world = pts_cam @ R.T  # Leveled: +Y down, +Z horizontal forward
```
