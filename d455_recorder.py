#!/usr/bin/env python3
"""RealSense D455f live Rerun preview, .db3/.bag recorder, and playback viewer.

Workflow:
  macOS:
    1. Launch the Rerun viewer as your normal user (Terminal 1):
         rerun
    2. Run live capture under sudo (Terminal 2):
         sudo /path/to/venv/bin/python d455_recorder.py live --portrait --level-from-imu
  Linux & Windows:
    python d455_recorder.py live --spawn --portrait --level-from-imu

  Controls: press 'r' to start/stop recording, 'q' to quit.
  Playback (no sudo needed):
    python d455_recorder.py play recordings/<file>.db3 --portrait --level-from-imu
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
import math
import os
from pathlib import Path
import signal
import sys
import time

if os.name == "nt":
    import msvcrt
else:
    import select
    import termios
    import tty

import numpy as np
import pyrealsense2 as rs
import rerun as rr
import rerun.blueprint as rrb


@dataclass(frozen=True)
class VideoProfileSpec:
    width: int
    height: int
    fmt: rs.format
    fps: int


@dataclass(frozen=True)
class MotionProfileSpec:
    fmt: rs.format
    fps: int


@dataclass(frozen=True)
class SelectedProfiles:
    color: VideoProfileSpec | None
    depth: VideoProfileSpec | None
    accel: MotionProfileSpec | None
    gyro: MotionProfileSpec | None


class KeyReader:
    """Cross-platform non-blocking single-key reader for interactive terminals."""

    def __init__(self) -> None:
        self._is_tty = sys.stdin.isatty()
        self._fd: int | None = None
        self._old_settings: list | None = None

    def __enter__(self) -> "KeyReader":
        if os.name != "nt" and self._is_tty:
            self._fd = sys.stdin.fileno()
            self._old_settings = termios.tcgetattr(self._fd)
            tty.setcbreak(self._fd)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if os.name != "nt" and self._fd is not None and self._old_settings is not None:
            termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old_settings)

    def read_key(self) -> str | None:
        if os.name == "nt":
            if not self._is_tty or not msvcrt.kbhit():
                return None
            ch = msvcrt.getwch()
            if ch in ("\x00", "\xe0") and msvcrt.kbhit():
                msvcrt.getwch()
                return None
            return ch
        if self._fd is None:
            return None
        ready, _, _ = select.select([sys.stdin], [], [], 0.0)
        if not ready:
            return None
        return sys.stdin.read(1)


def build_blueprint() -> rrb.Blueprint:
    """Create a multi-pane Rerun layout for mounting checks and tilt inspection."""
    top_row = rrb.Horizontal(
        rrb.Spatial2DView(name="RGB", origin="world/camera/rgb"),
        rrb.Spatial2DView(name="Depth", origin="world/camera/depth"),
        rrb.Spatial3DView(name="3D Coverage", origin="world"),
        column_shares=[1.0, 1.0, 1.3],
    )
    bottom_row = rrb.Horizontal(
        rrb.TimeSeriesView(name="Tilt Pitch/Roll (deg)", origin="imu/orientation_deg"),
        rrb.TextLogView(name="Status", origin="status"),
        column_shares=[1.5, 1.0],
    )
    return rrb.Blueprint(
        rrb.Vertical(top_row, bottom_row, row_shares=[2.5, 1.0]),
        collapse_panels=True,
    )


def compute_pitch_roll_deg(ax: float, ay: float, az: float) -> tuple[float, float]:
    """Compute camera pitch and roll (deg) from RealSense IMU acceleration.

    In the RealSense coordinate frame (+X right, +Y down, +Z forward), when the
    camera sits level, gravity reads roughly (0, -9.81, 0) in m/s^2.
      - Pitch > 0: camera tilted upward (+Z points up, gravity shifts toward -Z).
      - Roll  > 0: right side tilted downward.
    """
    pitch = math.degrees(math.atan2(-az, math.sqrt(ax * ax + ay * ay)))
    roll = math.degrees(math.atan2(ax, -ay))
    return pitch, roll


def compute_level_rotation(accel_xyz: np.ndarray) -> np.ndarray | None:
    """Compute row-major 3x3 rotation (world <- camera) in RDF from accelerometer.

    When stationary, the accelerometer measures the upward reaction force g_up.
    We align world +Y (down) with -g_up / ||g_up|| and project camera +Z onto
    the horizontal plane to define world +Z (forward).
    """
    g = np.asarray(accel_xyz, dtype=np.float64)
    norm_g = float(np.linalg.norm(g))
    if norm_g < 1e-3:
        return None

    y_w = -g / norm_g
    forward = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    z_proj = forward - float(np.dot(forward, y_w)) * y_w
    z_norm = float(np.linalg.norm(z_proj))
    if z_norm < 1e-6:
        # Camera pointing nearly straight up/down: fall back to camera -Y or +X.
        fallback = np.array([0.0, -1.0, 0.0], dtype=np.float64)
        z_proj = fallback - float(np.dot(fallback, y_w)) * y_w
        z_norm = float(np.linalg.norm(z_proj))
        if z_norm < 1e-6:
            fallback = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            z_proj = fallback - float(np.dot(fallback, y_w)) * y_w
            z_norm = float(np.linalg.norm(z_proj))
    z_w = z_proj / z_norm
    x_w = np.cross(y_w, z_w)
    x_w /= float(np.linalg.norm(x_w))
    return np.vstack([x_w, y_w, z_w])


def rotate_image(arr: np.ndarray, rotate_deg: int) -> np.ndarray:
    """Rotate an image clockwise by 0, 90, 180, or 270 degrees."""
    if rotate_deg == 0:
        return arr
    if rotate_deg == 90:
        return np.ascontiguousarray(np.rot90(arr, k=-1))
    if rotate_deg == 180:
        return np.ascontiguousarray(np.rot90(arr, k=2))
    if rotate_deg == 270:
        return np.ascontiguousarray(np.rot90(arr, k=1))
    raise ValueError(f"Unsupported rotation angle: {rotate_deg}")


def rotate_intrinsics(
    intr: rs.intrinsics,
    rotate_deg: int,
) -> tuple[int, int, float, float, float, float]:
    """Transform pinhole intrinsics to match a clockwise image rotation."""
    w, h = int(intr.width), int(intr.height)
    fx, fy = float(intr.fx), float(intr.fy)
    ppx, ppy = float(intr.ppx), float(intr.ppy)
    if rotate_deg == 0:
        return w, h, fx, fy, ppx, ppy
    if rotate_deg == 90:
        return h, w, fy, fx, (h - 1.0) - ppy, ppx
    if rotate_deg == 180:
        return w, h, fx, fy, (w - 1.0) - ppx, (h - 1.0) - ppy
    if rotate_deg == 270:
        return h, w, fy, fx, ppy, (w - 1.0) - ppx
    raise ValueError(f"Unsupported rotation angle: {rotate_deg}")


def rotation_matrix_2d_in_3d(rotate_deg: int) -> np.ndarray:
    """Return the 3x3 RDF-frame rotation matching a clockwise 2D image rotation."""
    if rotate_deg == 0:
        return np.eye(3, dtype=np.float64)
    if rotate_deg == 90:
        return np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    if rotate_deg == 180:
        return np.array([[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]])
    if rotate_deg == 270:
        return np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    raise ValueError(f"Unsupported rotation angle: {rotate_deg}")


def _log_pinhole(entity_path: str, intr: rs.intrinsics, rotate_deg: int = 0) -> None:
    w, h, fx, fy, ppx, ppy = rotate_intrinsics(intr, rotate_deg)
    rr.log(
        entity_path,
        rr.Pinhole(
            focal_length=[fx, fy],
            principal_point=[ppx, ppy],
            resolution=[w, h],
            camera_xyz=rr.ViewCoordinates.RDF,
        ),
        static=True,
    )


def init_static_rerun_metadata(
    profile: rs.pipeline_profile,
    align_depth: bool = False,
    rotate_deg: int = 0,
) -> float:
    """Log coordinate system, time-series styling, intrinsics, and extrinsics."""
    rr.log("world", rr.ViewCoordinates.RDF, static=True)

    rr.log(
        "imu/orientation_deg",
        rr.SeriesLines(names=["pitch", "roll"], colors=[[235, 165, 50], [180, 90, 220]]),
        static=True,
    )

    color_stream = None
    depth_stream = None
    for stream_prof in profile.get_streams():
        stype = stream_prof.stream_type()
        if stype == rs.stream.color and color_stream is None:
            color_stream = stream_prof.as_video_stream_profile()
        elif stype == rs.stream.depth and depth_stream is None:
            depth_stream = stream_prof.as_video_stream_profile()

    if color_stream is not None:
        _log_pinhole("world/camera/rgb", color_stream.get_intrinsics(), rotate_deg)

    if depth_stream is not None:
        if align_depth and color_stream is not None:
            _log_pinhole("world/camera/depth", color_stream.get_intrinsics(), rotate_deg)
            rr.log(
                "world/camera/depth",
                rr.Transform3D(translation=[0.0, 0.0, 0.0]),
                static=True,
            )
        else:
            _log_pinhole("world/camera/depth", depth_stream.get_intrinsics(), rotate_deg)
            if color_stream is not None:
                extr = depth_stream.get_extrinsics_to(color_stream)
                # RealSense extrinsics are column-major 3x3; Rerun expects row-major.
                rot = np.asarray(extr.rotation, dtype=np.float64).reshape(3, 3).T
                t = np.asarray(extr.translation, dtype=np.float64)
                r2d = rotation_matrix_2d_in_3d(rotate_deg)
                rot_rotated = r2d @ rot @ r2d.T
                t_rotated = r2d @ t
                rr.log(
                    "world/camera/depth",
                    rr.Transform3D(
                        translation=t_rotated.tolist(),
                        mat3x3=rot_rotated,
                    ),
                    static=True,
                )

    device = profile.get_device()
    depth_scale = 0.001
    try:
        depth_sensor = device.first_depth_sensor()
        depth_scale = float(depth_sensor.get_depth_scale())
    except RuntimeError:
        pass
    return depth_scale


def _pick_best_video(
    profiles: list[rs.stream_profile],
    stream_type: rs.stream,
    preferred_formats: tuple[rs.format, ...],
    target_fps: int,
) -> VideoProfileSpec | None:
    candidates: list[tuple[int, int, int, int, VideoProfileSpec]] = []
    for p in profiles:
        if p.stream_type() != stream_type or not p.is_video_stream_profile():
            continue
        vp = p.as_video_stream_profile()
        fmt = vp.format()
        fps = int(vp.fps())
        if fmt not in preferred_formats:
            continue
        # Rank: exact target_fps first (else highest fps <= target_fps),
        # then largest pixel area, then preferred format order.
        exact_fps_score = 1 if fps == target_fps else 0
        fps_score = fps if fps <= target_fps else -fps
        area = int(vp.width()) * int(vp.height())
        fmt_score = len(preferred_formats) - preferred_formats.index(fmt)
        spec = VideoProfileSpec(int(vp.width()), int(vp.height()), fmt, fps)
        candidates.append((exact_fps_score, fps_score, area, fmt_score, spec))

    if not candidates:
        return None
    candidates.sort(key=lambda item: item[:4], reverse=True)
    return candidates[0][4]


def _pick_best_motion(
    profiles: list[rs.stream_profile],
    stream_type: rs.stream,
) -> MotionProfileSpec | None:
    best: MotionProfileSpec | None = None
    for p in profiles:
        if p.stream_type() != stream_type or not p.is_motion_stream_profile():
            continue
        fps = int(p.fps())
        fmt = p.format()
        if best is None or fps > best.fps:
            best = MotionProfileSpec(fmt=fmt, fps=fps)
    return best


def select_max_profiles(device: rs.device, target_fps: int = 30) -> SelectedProfiles:
    """Query the connected camera and choose max resolution at target_fps + max IMU."""
    all_profiles: list[rs.stream_profile] = []
    for sensor in device.query_sensors():
        all_profiles.extend(sensor.get_stream_profiles())

    color = _pick_best_video(
        all_profiles,
        rs.stream.color,
        (rs.format.rgb8, rs.format.bgr8, rs.format.yuyv),
        target_fps,
    )
    depth = _pick_best_video(
        all_profiles,
        rs.stream.depth,
        (rs.format.z16,),
        target_fps,
    )
    accel = _pick_best_motion(all_profiles, rs.stream.accel)
    gyro = _pick_best_motion(all_profiles, rs.stream.gyro)
    return SelectedProfiles(color=color, depth=depth, accel=accel, gyro=gyro)


def build_config(
    serial: str | None,
    selected: SelectedProfiles,
    bag_path: Path | None = None,
) -> rs.config:
    cfg = rs.config()
    if serial:
        cfg.enable_device(serial)
    if selected.color is not None:
        cfg.enable_stream(
            rs.stream.color,
            selected.color.width,
            selected.color.height,
            selected.color.fmt,
            selected.color.fps,
        )
    if selected.depth is not None:
        cfg.enable_stream(
            rs.stream.depth,
            selected.depth.width,
            selected.depth.height,
            selected.depth.fmt,
            selected.depth.fps,
        )
    if selected.accel is not None:
        cfg.enable_stream(rs.stream.accel, selected.accel.fmt, selected.accel.fps)
    if selected.gyro is not None:
        cfg.enable_stream(rs.stream.gyro, selected.gyro.fmt, selected.gyro.fps)
    if bag_path is not None:
        cfg.enable_record_to_file(str(bag_path))
    return cfg


def chown_to_sudo_user(path: Path) -> None:
    """Restore ownership of files created under sudo to the invoking user."""
    uid_str = os.environ.get("SUDO_UID")
    gid_str = os.environ.get("SUDO_GID")
    if hasattr(os, "chown") and uid_str and gid_str:
        try:
            os.chown(path, int(uid_str), int(gid_str))
        except OSError:
            pass


def _color_frame_to_rgb(color_frame: rs.video_frame) -> np.ndarray:
    arr = np.asanyarray(color_frame.get_data())
    if color_frame.get_profile().format() == rs.format.bgr8:
        return arr[:, :, ::-1]
    return arr


def _set_frame_time(ts_ms: float, t0_ms: float) -> None:
    rel_sec = max(0.0, (ts_ms - t0_ms) / 1000.0)
    rr.set_time("time", duration=rel_sec)


def log_frameset(
    frameset: rs.composite_frame,
    depth_scale: float,
    t0_ms: float | None,
    align: rs.align | None = None,
    log_video: bool = True,
    rotate_deg: int = 0,
    depth_range_m: tuple[float, float] = (0.3, 5.0),
    depth_colormap: str = "turbo",
    level_from_imu: bool = False,
    camera_height_m: float = 0.0,
    accel_ema: np.ndarray | None = None,
) -> tuple[float | None, bool, bool, np.ndarray | None]:
    """Log tilt orientation, optional 3D leveling transform, and RGB + Depth to Rerun."""
    if align is not None and log_video:
        frameset = align.process(frameset)

    logged_imu = False
    r2d = rotation_matrix_2d_in_3d(rotate_deg) if level_from_imu else None
    for frame in frameset:
        if not frame.is_motion_frame():
            continue
        stype = frame.get_profile().stream_type()
        if stype != rs.stream.accel:
            continue
        ts_ms = float(frame.get_timestamp())
        if t0_ms is None:
            t0_ms = ts_ms
        _set_frame_time(ts_ms, t0_ms)
        data = frame.as_motion_frame().get_motion_data()
        pitch, roll = compute_pitch_roll_deg(data.x, data.y, data.z)
        rr.log("imu/orientation_deg", rr.Scalars([pitch, roll]))
        logged_imu = True

        if level_from_imu and r2d is not None:
            sample = np.array([data.x, data.y, data.z], dtype=np.float64)
            accel_ema = sample if accel_ema is None else (0.95 * accel_ema + 0.05 * sample)
            rot_level = compute_level_rotation(r2d @ accel_ema)
            if rot_level is not None:
                rr.log(
                    "world/camera",
                    rr.Transform3D(
                        translation=[0.0, -float(camera_height_m), 0.0],
                        mat3x3=rot_level,
                    ),
                )

    logged_video = False
    if log_video:
        color_frame = frameset.get_color_frame()
        depth_frame = frameset.get_depth_frame()
        if color_frame:
            ts_ms = float(color_frame.get_timestamp())
            if t0_ms is None:
                t0_ms = ts_ms
            _set_frame_time(ts_ms, t0_ms)
            rgb_img = rotate_image(_color_frame_to_rgb(color_frame), rotate_deg)
            rr.log("world/camera/rgb", rr.Image(rgb_img))
            logged_video = True
        if depth_frame:
            ts_ms = float(depth_frame.get_timestamp())
            if t0_ms is None:
                t0_ms = ts_ms
            _set_frame_time(ts_ms, t0_ms)
            depth_u16 = rotate_image(np.asanyarray(depth_frame.get_data()), rotate_deg)
            meter_units = 1.0 / depth_scale if depth_scale > 0 else 1000.0
            # rr.DepthImage depth_range expects native uint16 units (mm when depth_scale=0.001).
            depth_range_units = [
                depth_range_m[0] * meter_units,
                depth_range_m[1] * meter_units,
            ]
            rr.log(
                "world/camera/depth",
                rr.DepthImage(
                    depth_u16,
                    meter=meter_units,
                    colormap=depth_colormap,
                    depth_range=depth_range_units,
                ),
            )
            logged_video = True

    return t0_ms, logged_video, logged_imu, accel_ema


def _init_rerun_live(connect_url: str | None, spawn: bool) -> None:
    bp = build_blueprint()
    rr.init("d455f_live")
    if spawn:
        rr.spawn(default_blueprint=bp)
    else:
        rr.connect_grpc(connect_url, default_blueprint=bp)


def _find_target_device(serial: str | None) -> tuple[rs.device, str]:
    ctx = rs.context()
    devices = ctx.query_devices()
    if len(devices) == 0:
        hint = (
            f"  - On macOS 12+, USB access requires sudo:\n"
            f"      sudo {sys.executable} {Path(__file__).name} live"
            if sys.platform == "darwin"
            else "  - On Linux, verify udev rules are installed (see INSTALL.md) or try sudo."
        )
        print(
            "Error: No RealSense device detected.\n"
            "  - Make sure the D455f is connected over a USB 3 cable.\n"
            f"{hint}",
            file=sys.stderr,
        )
        sys.exit(1)

    for dev in devices:
        dev_serial = dev.get_info(rs.camera_info.serial_number)
        if serial is None or dev_serial == serial:
            return dev, dev_serial

    print(f"Error: RealSense device with serial '{serial}' not found.", file=sys.stderr)
    sys.exit(1)


def _print_selected_profiles(dev: rs.device, serial: str, sel: SelectedProfiles) -> None:
    name = dev.get_info(rs.camera_info.name)
    fw = dev.get_info(rs.camera_info.firmware_version)
    usb = (
        dev.get_info(rs.camera_info.usb_type_descriptor)
        if dev.supports(rs.camera_info.usb_type_descriptor)
        else "unknown"
    )
    print(f"Connected: {name} (S/N: {serial}, FW: {fw}, USB: {usb})")
    if sel.color:
        print(
            f"  Color: {sel.color.width}x{sel.color.height} @ {sel.color.fps} fps ({sel.color.fmt})"
        )
    if sel.depth:
        print(
            f"  Depth: {sel.depth.width}x{sel.depth.height} @ {sel.depth.fps} fps ({sel.depth.fmt})"
        )
    if sel.accel:
        print(f"  Accel: {sel.accel.fps} Hz ({sel.accel.fmt})")
    if sel.gyro:
        print(f"  Gyro : {sel.gyro.fps} Hz ({sel.gyro.fmt})")


def _resolve_rotate_deg(args: argparse.Namespace) -> int:
    if args.portrait and args.rotate == 0:
        return 90
    return int(args.rotate)


def _start_pipeline(
    serial: str,
    selected: SelectedProfiles,
    align_depth: bool,
    rotate_deg: int,
    bag_path: Path | None = None,
) -> tuple[rs.pipeline, float]:
    pipeline = rs.pipeline()
    cfg = build_config(serial, selected, bag_path=bag_path)
    profile = pipeline.start(cfg)
    depth_scale = init_static_rerun_metadata(
        profile, align_depth=align_depth, rotate_deg=rotate_deg
    )
    return pipeline, depth_scale


def _stop_pipeline_safe(pipeline: rs.pipeline | None) -> None:
    if pipeline is None:
        return
    try:
        pipeline.stop()
    except Exception:
        pass


def _start_recording_pipeline(
    serial: str,
    selected: SelectedProfiles,
    align_depth: bool,
    rotate_deg: int,
    output_dir: Path,
    prefix: str,
    fmt_mode: str,
) -> tuple[rs.pipeline, float, Path]:
    """Start recording pipeline, auto-selecting .db3 or .bag when fmt_mode == 'auto'."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    extensions = ["db3", "bag"] if fmt_mode == "auto" else [fmt_mode]
    last_err: Exception | None = None

    for idx, ext in enumerate(extensions):
        candidate_path = output_dir / f"{prefix}_{stamp}.{ext}"
        try:
            pipeline, depth_scale = _start_pipeline(
                serial,
                selected,
                align_depth,
                rotate_deg,
                bag_path=candidate_path,
            )
            return pipeline, depth_scale, candidate_path
        except RuntimeError as exc:
            last_err = exc
            if idx + 1 < len(extensions):
                print(
                    f"[INFO] .{ext} recording unsupported by this pyrealsense2 build; "
                    f"falling back to .{extensions[idx + 1]}."
                )
                continue
            raise

    assert last_err is not None
    raise last_err


def cmd_live(args: argparse.Namespace) -> int:
    device, serial = _find_target_device(args.serial)
    selected = select_max_profiles(device, target_fps=args.fps)
    _print_selected_profiles(device, serial, selected)

    rotate_deg = _resolve_rotate_deg(args)
    depth_range_m = (float(args.depth_min), float(args.depth_max))

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    chown_to_sudo_user(output_dir)

    _init_rerun_live(args.connect, args.spawn)

    stop_requested = False

    def _handle_signal(signum, frame) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, _handle_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_signal)

    align = rs.align(rs.stream.color) if args.align_depth else None
    min_preview_dt = 1.0 / args.preview_fps if args.preview_fps > 0 else 0.0

    pipeline: rs.pipeline | None = None
    recording_path: Path | None = None
    t0_ms: float | None = None
    accel_ema: np.ndarray | None = None
    last_preview_wall = 0.0

    try:
        pipeline, depth_scale = _start_pipeline(
            serial, selected, args.align_depth, rotate_deg
        )
        rr.log("status", rr.TextLog("PREVIEW mode started (press 'r' in terminal to record)"))
        print("\nLive preview active in Rerun.")
        print("Controls: [r] start/stop recording | [q] quit\n")

        with KeyReader() as keys:
            while not stop_requested:
                try:
                    frameset = pipeline.wait_for_frames(timeout_ms=1000)
                except RuntimeError:
                    frameset = None

                if frameset is not None:
                    now = time.monotonic()
                    should_log_video = (now - last_preview_wall) >= min_preview_dt
                    t0_ms, logged_video, _, accel_ema = log_frameset(
                        frameset,
                        depth_scale=depth_scale,
                        t0_ms=t0_ms,
                        align=align,
                        log_video=should_log_video,
                        rotate_deg=rotate_deg,
                        depth_range_m=depth_range_m,
                        depth_colormap=args.depth_colormap,
                        level_from_imu=args.level_from_imu,
                        camera_height_m=args.height,
                        accel_ema=accel_ema,
                    )
                    if logged_video:
                        last_preview_wall = now

                key = keys.read_key()
                if key is None:
                    continue
                key = key.lower()

                if key == "q":
                    stop_requested = True
                    break

                if key == "r":
                    _stop_pipeline_safe(pipeline)
                    pipeline = None

                    if recording_path is None:
                        pipeline, depth_scale, recording_path = _start_recording_pipeline(
                            serial,
                            selected,
                            args.align_depth,
                            rotate_deg,
                            output_dir,
                            args.prefix,
                            args.format,
                        )
                        msg = f"RECORDING started -> {recording_path}"
                        print(f"[REC] {msg}")
                        rr.log("status", rr.TextLog(msg))
                    else:
                        finished_path = recording_path
                        recording_path = None
                        chown_to_sudo_user(finished_path)
                        size_mb = (
                            finished_path.stat().st_size / (1024.0 * 1024.0)
                            if finished_path.exists()
                            else 0.0
                        )
                        msg = f"RECORDING saved: {finished_path} ({size_mb:.1f} MB)"
                        print(f"[SAVED] {msg}")
                        rr.log("status", rr.TextLog(msg))
                        pipeline, depth_scale = _start_pipeline(
                            serial, selected, args.align_depth, rotate_deg
                        )
                        rr.log("status", rr.TextLog("Returned to PREVIEW mode"))
    finally:
        _stop_pipeline_safe(pipeline)
        if recording_path is not None:
            chown_to_sudo_user(recording_path)
            size_mb = (
                recording_path.stat().st_size / (1024.0 * 1024.0)
                if recording_path.exists()
                else 0.0
            )
            print(f"[SAVED] Finalized recording: {recording_path} ({size_mb:.1f} MB)")
        rr.disconnect()

    return 0


def cmd_play(args: argparse.Namespace) -> int:
    bag_path = Path(args.bag_file).expanduser().resolve()
    if not bag_path.is_file():
        print(f"Error: .bag file not found: {bag_path}", file=sys.stderr)
        return 1

    rotate_deg = _resolve_rotate_deg(args)
    depth_range_m = (float(args.depth_min), float(args.depth_max))

    bp = build_blueprint()
    rr.init(f"d455f_play_{bag_path.stem}")
    if args.save_rrd is not None:
        rrd_path = Path(args.save_rrd).expanduser().resolve()
        rrd_path.parent.mkdir(parents=True, exist_ok=True)
        rr.save(str(rrd_path), default_blueprint=bp)
    elif args.connect is not None:
        rr.connect_grpc(args.connect, default_blueprint=bp)
    else:
        rr.spawn(default_blueprint=bp)

    pipeline = rs.pipeline()
    cfg = rs.config()
    cfg.enable_device_from_file(str(bag_path), repeat_playback=False)
    profile = pipeline.start(cfg)

    playback = profile.get_device().as_playback()
    playback.set_real_time(args.real_time)
    depth_scale = init_static_rerun_metadata(
        profile, align_depth=args.align_depth, rotate_deg=rotate_deg
    )
    align = rs.align(rs.stream.color) if args.align_depth else None

    duration_ns = playback.get_duration().total_seconds()
    print(f"Loading {bag_path} (duration: {duration_ns:.2f} s)...")
    rr.log("status", rr.TextLog(f"Playing {bag_path.name} ({duration_ns:.2f} s)"))

    t0_ms: float | None = None
    accel_ema: np.ndarray | None = None
    video_count = 0
    imu_count = 0
    frameset_idx = 0

    try:
        while True:
            if playback.current_status() == rs.playback_status.stopped:
                break
            try:
                frameset = pipeline.wait_for_frames(timeout_ms=2000)
            except RuntimeError:
                break

            log_video = (frameset_idx % max(1, args.stride)) == 0
            t0_ms, logged_video, logged_imu, accel_ema = log_frameset(
                frameset,
                depth_scale=depth_scale,
                t0_ms=t0_ms,
                align=align,
                log_video=log_video,
                rotate_deg=rotate_deg,
                depth_range_m=depth_range_m,
                depth_colormap=args.depth_colormap,
                level_from_imu=args.level_from_imu,
                camera_height_m=args.height,
                accel_ema=accel_ema,
            )
            frameset_idx += 1
            if logged_video:
                video_count += 1
            if logged_imu:
                imu_count += 1

            if args.max_frames is not None and video_count >= args.max_frames:
                break
    finally:
        _stop_pipeline_safe(pipeline)
        rr.disconnect()

    print(
        f"Done: logged {video_count} video framesets and {imu_count} IMU packets from {bag_path.name}."
    )
    return 0


def _add_view_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--align-depth",
        action="store_true",
        help="Align depth frames to the color camera viewpoint.",
    )
    parser.add_argument(
        "--portrait",
        action="store_true",
        help="Rotate Rerun preview/playback 90 degrees clockwise for vertical camera mounting.",
    )
    parser.add_argument(
        "--rotate",
        type=int,
        choices=[0, 90, 180, 270],
        default=0,
        help="Clockwise rotation in degrees for Rerun display only (default: 0).",
    )
    parser.add_argument(
        "--depth-min",
        type=float,
        default=0.3,
        help="Minimum depth in meters for colormap scaling (default: 0.3).",
    )
    parser.add_argument(
        "--depth-max",
        type=float,
        default=5.0,
        help="Maximum depth in meters for colormap scaling (default: 5.0).",
    )
    parser.add_argument(
        "--depth-colormap",
        type=str,
        choices=["turbo", "viridis", "plasma", "inferno", "magma", "spectral", "grayscale"],
        default="turbo",
        help="Colormap for depth visualization (default: turbo).",
    )
    parser.add_argument(
        "--level-from-imu",
        action="store_true",
        help="Auto-level the 3D Coverage point cloud using the IMU gravity vector (does not alter .db3).",
    )
    parser.add_argument(
        "--height",
        type=float,
        default=0.0,
        help="Camera height above the floor in meters when using --level-from-imu (default: 0.0).",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Intel RealSense D455f live preview, .db3 (ROSBAG2) recorder, and playback via Rerun."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_live = sub.add_parser(
        "live",
        help="Live preview in Rerun + interactive .db3 recording (run with sudo on macOS).",
    )
    p_live.add_argument(
        "--fps",
        type=int,
        default=30,
        help="Target video FPS for RGB & Depth max-resolution selection (default: 30).",
    )
    p_live.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./recordings"),
        help="Directory where .db3 recordings are saved (default: ./recordings).",
    )
    p_live.add_argument(
        "--prefix",
        type=str,
        default="d455f",
        help="Filename prefix for recordings (default: d455f).",
    )
    p_live.add_argument(
        "--format",
        choices=["auto", "db3", "bag"],
        default="auto",
        help="Recording container format: 'auto' tries .db3 then .bag (default: auto).",
    )
    p_live.add_argument(
        "--connect",
        type=str,
        default=None,
        help="Optional Rerun gRPC URL (default: rerun+http://127.0.0.1:9876/proxy).",
    )
    p_live.add_argument(
        "--spawn",
        action="store_true",
        help="Spawn a Rerun viewer directly instead of connecting to an existing one.",
    )
    p_live.add_argument(
        "--preview-fps",
        type=float,
        default=15.0,
        help="Max RGB+Depth preview rate sent to Rerun; full FPS is always written to .db3 (default: 15.0).",
    )
    p_live.add_argument(
        "--serial",
        type=str,
        default=None,
        help="Optional RealSense serial number if multiple cameras are attached.",
    )
    _add_view_options(p_live)
    p_live.set_defaults(func=cmd_live)

    p_play = sub.add_parser(
        "play",
        help="Visualize a recorded .db3 or .bag file (RGB, Depth, 3D, IMU) in Rerun (no sudo needed).",
    )
    p_play.add_argument("bag_file", type=Path, help="Path to the .db3 or .bag file.")
    p_play.add_argument(
        "--connect",
        type=str,
        default=None,
        help="Connect to an already running Rerun viewer instead of spawning one.",
    )
    p_play.add_argument(
        "--save-rrd",
        type=Path,
        default=None,
        help="Save to an .rrd file instead of opening a live Rerun viewer.",
    )
    p_play.add_argument(
        "--real-time",
        action="store_true",
        help="Replay the .bag file at 1x wall-clock speed instead of loading as fast as possible.",
    )
    p_play.add_argument(
        "--stride",
        type=int,
        default=1,
        help="Log every Nth video frameset (default: 1).",
    )
    p_play.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional cap on the number of video framesets to load.",
    )
    _add_view_options(p_play)
    p_play.set_defaults(func=cmd_play)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
