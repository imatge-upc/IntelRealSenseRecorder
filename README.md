# Intel RealSense D455f Capture, Visualization & Unpacking Tools

Cross-platform Python tools (**macOS**, **Linux**, and **Windows**) for positioning, recording, visualizing, and unpacking synchronized **RGB**, **16-bit Depth**, and **IMU** streams from an Intel RealSense D455f using `librealsense` (`pyrealsense2`) and Rerun (`rerun-sdk`).

## Repository Contents

- [`d455_recorder.py`](./d455_recorder.py) — Live Rerun viewer for mounting/orientation checks, interactive `.db3`/`.bag` recording, and playback viewer.
- [`unpack_bag.py`](./unpack_bag.py) — Extracts `.db3`/`.bag` recordings into aligned RGB frames, lossless 16-bit depth PNGs, `frames.csv`, `imu.csv`, and `metadata.json`.
- [`calibrate_floor.py`](./calibrate_floor.py) — Computes exact camera height, floor plane, wall-aligned yaw, background depth map, and world-leveling pose from RGB ArUco markers, temporal-median Depth RANSAC, and IMU gravity.
- [`track_heads.py`](./track_heads.py) & [`head_detectors.py`](./head_detectors.py) — Detects and tracks people's head tops using pluggable 2D detectors (`rgb-pose`, `rgb-yolo`, `depth-yolo`) + depth lifting (or `bev` depth-only), exporting trajectories to CSV and Rerun.
- [`calibrate_d455_onchip.py`](./calibrate_d455_onchip.py) — Runs D455f hardware On-Chip Calibration (OCC) and Tare Calibration to correct stereo depth tilt/scale drift.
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
| `--depth-disparity-alpha` | `0.0` | Inverse-depth Tare correction alpha in 1/m (`Z_new = Z_old / (1 + alpha * Z_old)`) to rescue pre-Tare recordings (logged to `metadata.json` when non-zero). |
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

---

## `calibrate_floor.py` Reference (Camera Height & Floor Pose)

Calibrates the exact vertical optical height (`--height`) and floor-aligned `world_from_camera` transform from a short empty-room recording (`.db3`/`.bag` or an unpacked directory) using **4×4 ArUco markers** (default `267 mm`), **temporal-median depth RANSAC**, and **IMU gravity**:

```bash
python calibrate_floor.py recordings/<empty_floor>.db3 --save-debug-image debug_aruco.png
```

Key options:
- `--aruco-dict` (`4x4_50`, `4x4_100`, `4x4_250`, `4x4_1000`; default `4x4_50`) and `--marker-size-mm` (default `267.0`).
- `--floor-ids` / `--wall-ids`: optional explicit marker IDs (auto-classified from gravity when omitted).
- `--method {auto,aruco,depth,imu}` (default `auto`: uses ArUco floor markers when ≥ 2 are detected so stereo depth tilt bias doesn't skew far objects, else falls back to the depth plane).
- `--portrait` / `--rotate`: rotate the `--show-rerun` preview upright for vertical mounts.
- `--show-rerun`: opens Rerun with the leveled floor grid (`Y = 0`), median depth cloud, and detected ArUco markers.

By default, `calibrate_floor.py` also saves `<calibration_stem>_bg_depth.png` (a 16-bit median background depth map of the empty scene).

---

## `calibrate_d455_onchip.py` Reference (Hardware Stereo Calibration)

If `calibrate_floor.py` shows a large angle or distance gap between RGB ArUco markers and Depth (or people tilt toward the camera in 3D point clouds), recalibrate the D455f's internal stereo table once (requires `sudo` on macOS for live USB access; automatically backs up the previous 512-byte table to `./d455_calib_backup.bin`):

```bash
# 1. On-Chip Calibration (point camera at a textured flat floor/wall, 1-3 m away; --scan 0 intrinsic, 1 extrinsic)
sudo python calibrate_d455_onchip.py occ

# 2. Tare Calibration (point camera perpendicular to a flat wall ~1.0-1.5 m away at tape-measured distance)
sudo python calibrate_d455_onchip.py tare --distance-mm 1200

# Fallback if on-chip 256x144 Tare fails: run host-assisted Tare (1280x720 @ 30 fps)
sudo python calibrate_d455_onchip.py tare --distance-mm 1200 --host-assist

# Restore factory calibration if needed
sudo python calibrate_d455_onchip.py reset
```

Useful `occ` / `tare` options:
- `--host-assist`: Uses `1280×720 @ 30 fps` + `process_calibration_frame` instead of `256×144` on-chip mode.
- `--no-preset`: Keeps the current visual preset instead of switching to High Accuracy.
- `--data-sampling {0,1}`: `0` = polling *(default)*, `1` = interrupt.
- `--hw-reset`: Performs a USB hardware reset before opening the calibration pipeline.
- `--scan {0,1}` *(for `occ`)*: `0` = intrinsic *(default)*, `1` = extrinsic.
- `--backup`, `--apply`, `--serial`: Custom backup `.bin` path, auto-flash without prompt, or target camera serial number.

### Correcting Pre-Tare Recordings (`dump-table` & `compute-alpha`)

Existing `.db3`/`.bag` recordings made before Tare calibration can be corrected during unpacking using the inverse-depth disparity shift between the pre-Tare backup `.bin` and the post-Tare calibration table:

```bash
# 1. Dump the active post-Tare 512-byte calibration table from the camera
sudo python calibrate_d455_onchip.py dump-table -o d455_calib_post_tare.bin

# 2. Compute exact --depth-disparity-alpha from old vs. new tables (or --pre-tare-mm / --target-mm)
python calibrate_d455_onchip.py compute-alpha --old d455_calib_backup.bin --new d455_calib_post_tare.bin

# 3. Unpack old recordings with the reported alpha
python unpack_bag.py recordings/<old_recording>.db3 --depth-disparity-alpha <ALPHA> -o recordings/<old_recording>_corrected
```

---

## `track_heads.py` & `head_detectors.py` Reference (Head-Top Tracking)

Detects 2D heads (using `rgb-pose` today, or your custom depth-only YOLO model via `depth-yolo`), lifts each head into the calibrated floor-level coordinate frame (`floor_calibration.json`), and tracks `(x, z)` trajectories with a 2D Kalman filter + Hungarian assignment:

```bash
# 1. Calibrate on an empty recording (exports calibration JSON + background depth PNG)
python calibrate_floor.py recordings/<empty_floor>.db3 -o recordings/floor_calibration.json

# 2. Track head tops using the RGB YOLO-pose head detector + depth lifting
python track_heads.py recordings/<people>.db3 -c recordings/floor_calibration.json --detector rgb-pose --show-rerun --portrait

# 3. Export upright depth PNGs + auto-labeled YOLO head boxes to help train your depth-only model
python track_heads.py recordings/<people>.db3 -c recordings/floor_calibration.json --portrait --export-yolo-dataset datasets/heads_depth

# 4. Once your depth-only YOLOv26 head model is trained, swap in one flag (no code changes needed):
python track_heads.py recordings/<people>.db3 -c recordings/floor_calibration.json --detector depth-yolo --weights path/to/yolo26_depth_heads.pt --portrait --show-rerun
```

Detector backends (`--detector`):
- `rgb-pose` *(default)*: Runs `yolo26n-pose.pt` on RGB frames and extracts head boxes from facial keypoints/crown.
- `rgb-yolo`: Runs a custom RGB head-box YOLO model (`--weights`).
- `depth-yolo`: Runs your custom depth-only YOLO head-box model (`--weights`, preprocessing in `YoloBoxHeadDetector.preprocess_depth()` inside [`head_detectors.py`](./head_detectors.py)).
- `bev`: Depth-only Bird's-Eye-View local-maxima detector (no neural network).

Outputs `<recording>_tracks.csv` (`frame_idx, timestamp_ms, rel_time_s, track_id, x_m, z_m, height_m, vx_m_s, vz_m_s, confirmed`) and optional Rerun visualization (`--show-rerun` or `--save-rrd`).

---

## SAM 3 Auto-Labeling on a Slurm GPU Cluster (`label_heads_sam3.py`)

Generates tight YOLO head bounding-box labels (`0 cx cy w h`) by running SAM 3 (`"human head"`) on aligned RGB chunks and validating every mask in 3D using the aligned 16-bit depth + `floor_calibration.json` (valid depth coverage `>= 40%`, physical size `0.10–0.42 m`, height above floor `0.65–2.15 m`). The cluster script has **no `pyrealsense2` dependency**.

```bash
# 1. Unpack the recording locally (use --rgb-format jpg to keep cluster transfers small)
python unpack_bag.py recordings/<people>.db3 --rgb-format jpg -o recordings/<people>_unpacked

# 2. Copy unpacked frames, calibration, and scripts to your Slurm cluster
rsync -avP recordings/<people>_unpacked recordings/floor_calibration.json label_heads_sam3.py scripts/run_sam3_slurm.sbatch cluster:~/realsense/

# 3. On the cluster login node (once): install dependencies & pre-download weights
pip install ultralytics opencv-python numpy pillow torch torchvision
huggingface-cli login   # after requesting access to facebook/sam3
hf download facebook/sam3 sam3.pt --local-dir ./weights

# 4. Submit a 4-GPU Slurm array job (chunks split automatically via --slurm-array)
mkdir -p logs
sbatch --export=ALL,UNPACKED_DIR=recordings/<people>_unpacked,CALIB_JSON=recordings/floor_calibration.json,WEIGHTS=weights/sam3.pt,OUT_DIR=datasets/heads_sam3 scripts/run_sam3_slurm.sbatch
```

Single-GPU direct CLI invocation (either `--backend ultralytics` or official `--backend meta`):

```bash
python label_heads_sam3.py recordings/<people>_unpacked \
  -c recordings/floor_calibration.json \
  -o datasets/heads_sam3 \
  --portrait --weights weights/sam3.pt --chunk-size 200 --qa-every 30
```

Outputs `images/` (upright depth PNGs matching `YoloBoxHeadDetector`), `labels/` (YOLO `.txt`), `classes.txt`, `dataset.yaml`, `qa_overlays/` (side-by-side RGB + Turbo depth showing kept green boxes and depth-rejected red boxes), and `stats/worker_*.json`. Inspect `qa_overlays/` before training your depth-only YOLOv26 head model, then plug the trained weights into `track_heads.py --detector depth-yolo --weights <yolo26_heads.pt>`.


