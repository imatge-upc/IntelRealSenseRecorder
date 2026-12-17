#!/usr/bin/env python3
"""Unpack a RealSense .db3 (ROSBAG2) or .bag (ROS1) recording into aligned RGB
frames, 16-bit depth PNGs, and an IMU CSV.

Example:
  python unpack_bag.py recordings/d455f_20261126_163000.db3
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
from PIL import Image
import pyrealsense2 as rs


def save_rgb(rgb_arr: np.ndarray, path: Path, fmt: str, jpg_quality: int) -> None:
    """Save an HxWx3 uint8 RGB array to PNG or JPEG."""
    arr = np.ascontiguousarray(rgb_arr, dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    if fmt == "jpg":
        img.save(path, format="JPEG", quality=jpg_quality)
    else:
        img.save(path, format="PNG")


def save_depth_png16(depth_u16: np.ndarray, path: Path) -> None:
    """Save an HxW uint16 depth array losslessly as a 16-bit PNG."""
    arr = np.ascontiguousarray(depth_u16, dtype=np.uint16)
    img = Image.fromarray(arr)
    img.save(path, format="PNG")


def correct_depth_disparity(
    depth_u16: np.ndarray, depth_scale: float, alpha: float
) -> np.ndarray:
    """Apply inverse-depth Tare correction: Z_new = Z_old / (1 + alpha * Z_old)."""
    if alpha == 0.0:
        return depth_u16
    scale = float(depth_scale)
    z_m = depth_u16.astype(np.float32) * scale
    denom = 1.0 + float(alpha) * z_m
    valid = (depth_u16 > 0) & (denom > 1e-4)
    out = np.zeros_like(depth_u16, dtype=np.uint16)
    if np.any(valid):
        z_corr_m = z_m[valid] / denom[valid]
        out[valid] = np.clip(np.rint(z_corr_m / scale), 1.0, 65535.0).astype(np.uint16)
    return out


def intrinsics_to_dict(intr: rs.intrinsics) -> dict[str, Any]:
    return {
        "width": int(intr.width),
        "height": int(intr.height),
        "fx": float(intr.fx),
        "fy": float(intr.fy),
        "ppx": float(intr.ppx),
        "ppy": float(intr.ppy),
        "model": str(intr.model),
        "coeffs": [float(c) for c in intr.coeffs],
    }


def extrinsics_to_dict(extr: rs.extrinsics) -> dict[str, Any]:
    # RealSense stores 3x3 rotation in column-major order; transpose to row-major.
    rot = np.asarray(extr.rotation, dtype=np.float64).reshape(3, 3).T
    return {
        "rotation": rot.tolist(),
        "translation": [float(t) for t in extr.translation],
    }


def compute_pitch_roll_deg(ax: float, ay: float, az: float) -> tuple[float, float]:
    """Compute camera pitch and roll (deg) from RealSense RDF IMU acceleration."""
    pitch = math.degrees(math.atan2(-az, math.sqrt(ax * ax + ay * ay)))
    roll = math.degrees(math.atan2(ax, -ay))
    return pitch, roll


def compute_level_rotation(accel_xyz: np.ndarray) -> np.ndarray | None:
    """Compute row-major 3x3 rotation (world <- camera) in RDF from accelerometer."""
    g = np.asarray(accel_xyz, dtype=np.float64)
    norm_g = float(np.linalg.norm(g))
    if norm_g < 1e-3:
        return None

    y_w = -g / norm_g
    forward = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    z_proj = forward - float(np.dot(forward, y_w)) * y_w
    z_norm = float(np.linalg.norm(z_proj))
    if z_norm < 1e-6:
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


def _color_frame_to_rgb(color_frame: rs.video_frame) -> np.ndarray:
    arr = np.asanyarray(color_frame.get_data())
    if color_frame.get_profile().format() == rs.format.bgr8:
        return arr[:, :, ::-1]
    return arr


def _extract_metadata(
    profile: rs.pipeline_profile,
    align_to: str,
) -> tuple[dict[str, Any], bool, bool]:
    color_stream = None
    depth_stream = None
    motion_streams: dict[str, dict[str, Any]] = {}

    for sp in profile.get_streams():
        stype = sp.stream_type()
        if stype == rs.stream.color and color_stream is None:
            color_stream = sp.as_video_stream_profile()
        elif stype == rs.stream.depth and depth_stream is None:
            depth_stream = sp.as_video_stream_profile()
        elif stype in (rs.stream.accel, rs.stream.gyro):
            name = "accel" if stype == rs.stream.accel else "gyro"
            motion_streams[name] = {
                "fps": int(sp.fps()),
                "format": str(sp.format()),
            }

    device = profile.get_device()
    depth_scale = 0.001
    try:
        depth_scale = float(device.first_depth_sensor().get_depth_scale())
    except RuntimeError:
        pass

    meta: dict[str, Any] = {
        "align_to": align_to,
        "depth_scale_meters_per_unit": depth_scale,
        "intrinsics": {},
        "extrinsics": {},
        "motion_streams": motion_streams,
    }
    if color_stream is not None:
        meta["intrinsics"]["color"] = intrinsics_to_dict(color_stream.get_intrinsics())
    if depth_stream is not None:
        meta["intrinsics"]["depth_raw"] = intrinsics_to_dict(depth_stream.get_intrinsics())
        if align_to == "color" and color_stream is not None:
            meta["intrinsics"]["depth_aligned"] = meta["intrinsics"]["color"]
        else:
            meta["intrinsics"]["depth_aligned"] = meta["intrinsics"]["depth_raw"]
    if depth_stream is not None and color_stream is not None:
        meta["extrinsics"]["depth_to_color"] = extrinsics_to_dict(
            depth_stream.get_extrinsics_to(color_stream)
        )
        meta["extrinsics"]["color_to_depth"] = extrinsics_to_dict(
            color_stream.get_extrinsics_to(depth_stream)
        )

    return meta, (color_stream is not None), (depth_stream is not None)


def unpack_bag(args: argparse.Namespace) -> int:
    bag_path = Path(args.bag_file).expanduser().resolve()
    if not bag_path.is_file():
        print(f"Error: .bag file not found: {bag_path}", file=sys.stderr)
        return 1

    out_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir is not None
        else bag_path.parent / f"{bag_path.stem}_unpacked"
    )
    if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
        print(
            f"Error: output directory is not empty: {out_dir}\n"
            "Pass --overwrite or choose a different --output-dir.",
            file=sys.stderr,
        )
        return 1

    rgb_dir = out_dir / "rgb"
    depth_dir = out_dir / "depth"
    rgb_dir.mkdir(parents=True, exist_ok=True)
    depth_dir.mkdir(parents=True, exist_ok=True)

    pipeline = rs.pipeline()
    cfg = rs.config()
    cfg.enable_device_from_file(str(bag_path), repeat_playback=False)
    profile = pipeline.start(cfg)

    playback = profile.get_device().as_playback()
    playback.set_real_time(False)

    align: rs.align | None = None
    if args.align_to == "color":
        align = rs.align(rs.stream.color)
    elif args.align_to == "depth":
        align = rs.align(rs.stream.depth)

    metadata, has_color, has_depth = _extract_metadata(profile, args.align_to)
    depth_scale = float(metadata.get("depth_scale_meters_per_unit", 0.001))
    duration_s = playback.get_duration().total_seconds()
    print(f"Unpacking {bag_path} ({duration_s:.2f} s) -> {out_dir} (align_to={args.align_to})")
    if args.depth_disparity_alpha != 0.0:
        print(f"Applying inverse-depth disparity correction: alpha={args.depth_disparity_alpha:+.6f} 1/m")

    t0_ms: float | None = None
    seen_motion: set[tuple[str, int]] = set()
    last_video_pair: tuple[int | None, int | None] | None = None
    seen_video_idx = 0
    saved_frames = 0
    saved_imu = 0
    accel_sum = np.zeros(3, dtype=np.float64)
    accel_count = 0

    frames_csv_path = out_dir / "frames.csv"
    imu_csv_path = out_dir / "imu.csv"

    try:
        with (
            frames_csv_path.open("w", newline="") as f_frames,
            imu_csv_path.open("w", newline="") as f_imu,
        ):
            frames_writer = csv.writer(f_frames)
            frames_writer.writerow(
                [
                    "frame_idx",
                    "rgb_file",
                    "depth_file",
                    "color_frame_number",
                    "depth_frame_number",
                    "color_timestamp_ms",
                    "depth_timestamp_ms",
                    "rel_time_s",
                ]
            )

            imu_writer = csv.writer(f_imu)
            imu_writer.writerow(
                [
                    "sensor",
                    "frame_number",
                    "timestamp_ms",
                    "rel_time_s",
                    "x",
                    "y",
                    "z",
                ]
            )

            while True:
                if playback.current_status() == rs.playback_status.stopped:
                    break
                try:
                    frameset = pipeline.wait_for_frames(timeout_ms=2000)
                except RuntimeError:
                    break

                # Extract IMU samples before align.process() so motion frames are preserved.
                for frame in frameset:
                    if not frame.is_motion_frame():
                        continue
                    stype = frame.get_profile().stream_type()
                    if stype == rs.stream.accel:
                        sensor = "accel"
                    elif stype == rs.stream.gyro:
                        sensor = "gyro"
                    else:
                        continue
                    fn = int(frame.get_frame_number())
                    key = (sensor, fn)
                    if key in seen_motion:
                        continue
                    seen_motion.add(key)

                    ts_ms = float(frame.get_timestamp())
                    if t0_ms is None:
                        t0_ms = ts_ms
                    rel_s = max(0.0, (ts_ms - t0_ms) / 1000.0)
                    data = frame.as_motion_frame().get_motion_data()
                    if sensor == "accel":
                        accel_sum += np.array([data.x, data.y, data.z], dtype=np.float64)
                        accel_count += 1
                    imu_writer.writerow(
                        [
                            sensor,
                            fn,
                            f"{ts_ms:.6f}",
                            f"{rel_s:.6f}",
                            f"{data.x:.9g}",
                            f"{data.y:.9g}",
                            f"{data.z:.9g}",
                        ]
                    )
                    saved_imu += 1

                processed = align.process(frameset) if align is not None else frameset
                color_frame = processed.get_color_frame() if has_color else None
                depth_frame = processed.get_depth_frame() if has_depth else None

                if (has_color and not color_frame) or (has_depth and not depth_frame):
                    continue
                if not color_frame and not depth_frame:
                    continue

                color_fn = int(color_frame.get_frame_number()) if color_frame else None
                depth_fn = int(depth_frame.get_frame_number()) if depth_frame else None
                video_pair = (color_fn, depth_fn)
                if video_pair == last_video_pair:
                    continue
                last_video_pair = video_pair

                if (seen_video_idx % max(1, args.stride)) != 0:
                    seen_video_idx += 1
                    continue
                seen_video_idx += 1

                rgb_rel = ""
                depth_rel = ""
                color_ts_ms: float | None = None
                depth_ts_ms: float | None = None

                if color_frame:
                    color_ts_ms = float(color_frame.get_timestamp())
                    if t0_ms is None:
                        t0_ms = color_ts_ms
                    rgb_name = f"{saved_frames:06d}.{args.rgb_format}"
                    rgb_rel = f"rgb/{rgb_name}"
                    save_rgb(
                        _color_frame_to_rgb(color_frame),
                        rgb_dir / rgb_name,
                        args.rgb_format,
                        args.jpg_quality,
                    )

                if depth_frame:
                    depth_ts_ms = float(depth_frame.get_timestamp())
                    if t0_ms is None:
                        t0_ms = depth_ts_ms
                    depth_name = f"{saved_frames:06d}.png"
                    depth_rel = f"depth/{depth_name}"
                    depth_raw = np.array(depth_frame.get_data(), copy=True)
                    if args.depth_disparity_alpha != 0.0:
                        depth_raw = correct_depth_disparity(
                            depth_raw, depth_scale, float(args.depth_disparity_alpha)
                        )
                    save_depth_png16(
                        depth_raw,
                        depth_dir / depth_name,
                    )

                ref_ts = color_ts_ms if color_ts_ms is not None else depth_ts_ms
                rel_s = max(0.0, ((ref_ts or 0.0) - (t0_ms or 0.0)) / 1000.0)
                frames_writer.writerow(
                    [
                        saved_frames,
                        rgb_rel,
                        depth_rel,
                        "" if color_fn is None else color_fn,
                        "" if depth_fn is None else depth_fn,
                        "" if color_ts_ms is None else f"{color_ts_ms:.6f}",
                        "" if depth_ts_ms is None else f"{depth_ts_ms:.6f}",
                        f"{rel_s:.6f}",
                    ]
                )
                saved_frames += 1

                if saved_frames % 100 == 0:
                    print(f"  saved {saved_frames} video frames, {saved_imu} IMU samples...")

                if args.max_frames is not None and saved_frames >= args.max_frames:
                    break
    finally:
        try:
            pipeline.stop()
        except Exception:
            pass

    metadata["source_bag"] = str(bag_path)
    metadata["duration_s"] = duration_s
    metadata["rgb_format"] = args.rgb_format
    metadata["stride"] = args.stride
    metadata["saved_video_frames"] = saved_frames
    metadata["saved_imu_samples"] = saved_imu
    metadata["t0_ms"] = t0_ms
    if args.depth_disparity_alpha != 0.0:
        metadata["depth_disparity_alpha"] = float(args.depth_disparity_alpha)
    if accel_count > 0:
        mean_accel = accel_sum / float(accel_count)
        pitch_deg, roll_deg = compute_pitch_roll_deg(
            float(mean_accel[0]), float(mean_accel[1]), float(mean_accel[2])
        )
        level_rot = compute_level_rotation(mean_accel)
        metadata["imu_leveling"] = {
            "accel_sample_count": accel_count,
            "mean_accel_m_s2": mean_accel.tolist(),
            "estimated_pitch_deg": pitch_deg,
            "estimated_roll_deg": roll_deg,
            "world_frame": "RDF (+X right, +Y down, +Z forward)",
            "world_from_camera_rotation": None if level_rot is None else level_rot.tolist(),
        }

    meta_path = out_dir / "metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    print(
        f"Done: {saved_frames} video framesets and {saved_imu} IMU samples written to {out_dir}"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Unpack a RealSense .db3 or .bag recording into aligned RGB frames, 16-bit depth PNGs, and IMU CSV."
    )
    parser.add_argument("bag_file", type=Path, help="Input .db3 or .bag recording.")
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (default: <bag_dir>/<bag_stem>_unpacked).",
    )
    parser.add_argument(
        "--align-to",
        choices=["color", "depth", "none"],
        default="color",
        help="Stream to spatially align frames to (default: color).",
    )
    parser.add_argument(
        "--rgb-format",
        choices=["png", "jpg"],
        default="png",
        help="Output image format for RGB frames (default: png).",
    )
    parser.add_argument(
        "--jpg-quality",
        type=int,
        default=95,
        help="JPEG quality when --rgb-format jpg is used (default: 95).",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=1,
        help="Save every Nth video frameset; all IMU samples are still exported (default: 1).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional cap on the number of video framesets to export.",
    )
    parser.add_argument(
        "--depth-disparity-alpha",
        type=float,
        default=0.0,
        help="Inverse-depth Tare correction alpha in 1/m: Z_new = Z_old / (1 + alpha * Z_old). Positive alpha pulls overly-far depths closer (default: 0.0).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow writing into an existing non-empty output directory.",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return unpack_bag(args)


if __name__ == "__main__":
    raise SystemExit(main())
