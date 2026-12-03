#!/usr/bin/env python3
"""Calibrate camera height, floor plane, and world-leveling pose for a fixed D455f.

Supports both:
  - A recorded .db3 / .bag file
  - An unpacked directory created by unpack_bag.py

Combines three complementary signals:
  1. RGB ArUco markers (4 floor markers + 2 side-wall markers, 4x4 dictionary, 267 mm default)
  2. Temporal-median 3D Depth floor plane (RANSAC + SVD refinement, guided by IMU gravity)
  3. Averaged IMU accelerometer gravity vector

Example:
  python calibrate_floor.py recordings/empty_floor.db3 --save-debug-image debug_aruco.png
  python calibrate_floor.py recordings/empty_floor_unpacked --show-rerun
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
from typing import Any
import warnings

import cv2
import numpy as np
from PIL import Image
import pyrealsense2 as rs


ARUCO_DICTS: dict[str, int] = {
    "4x4_50": cv2.aruco.DICT_4X4_50,
    "4x4_100": cv2.aruco.DICT_4X4_100,
    "4x4_250": cv2.aruco.DICT_4X4_250,
    "4x4_1000": cv2.aruco.DICT_4X4_1000,
}


@dataclass
class LoadedCapture:
    source_desc: str
    rgb_frames: list[np.ndarray]
    depth_frames: list[np.ndarray]
    depth_scale: float
    intrinsics: dict[str, Any]
    mean_accel: np.ndarray | None
    accel_count: int


def _fit_plane_svd(points: np.ndarray, ref_down: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Fit plane (centroid, unit_normal) to Nx3 points via SVD."""
    centroid = np.mean(points, axis=0)
    centered = points - centroid
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    normal = vt[-1].astype(np.float64)
    normal /= float(np.linalg.norm(normal))
    if ref_down is not None:
        if float(np.dot(normal, ref_down)) < 0.0:
            normal = -normal
    elif float(np.dot(centroid, normal)) < 0.0:
        normal = -normal
    return centroid, normal


def _angle_deg(v1: np.ndarray, v2: np.ndarray) -> float:
    dot = float(np.clip(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)), -1.0, 1.0))
    return math.degrees(math.acos(dot))


def compute_level_rotation(
    down_cam: np.ndarray,
    wall_normal_cam: np.ndarray | None = None,
) -> tuple[np.ndarray, str]:
    """Compute row-major 3x3 rotation (world <- camera) in RDF.

    Aligns world +Y with down_cam. If wall_normal_cam is provided, aligns world +X
    perpendicular to the wall and world +Z parallel to the wall (pointing forward);
    otherwise projects camera +Z onto the horizontal plane.
    """
    y_w = np.asarray(down_cam, dtype=np.float64)
    y_w = y_w / float(np.linalg.norm(y_w))

    if wall_normal_cam is not None:
        w = np.asarray(wall_normal_cam, dtype=np.float64)
        w_h = w - float(np.dot(w, y_w)) * y_w
        w_norm = float(np.linalg.norm(w_h))
        if w_norm > 1e-4:
            x_w = w_h / w_norm
            z_w = np.cross(x_w, y_w)
            z_w /= float(np.linalg.norm(z_w))
            if float(z_w[2]) < 0.0:
                x_w = -x_w
                z_w = -z_w
            return np.vstack([x_w, y_w, z_w]), "aruco_wall"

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
    return np.vstack([x_w, y_w, z_w]), "camera_forward"


def _intrinsics_from_rs(intr: rs.intrinsics) -> dict[str, Any]:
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


def _load_from_unpacked(dir_path: Path, num_frames: int) -> LoadedCapture:
    meta_path = dir_path / "metadata.json"
    frames_csv = dir_path / "frames.csv"
    if not meta_path.is_file() or not frames_csv.is_file():
        raise FileNotFoundError(
            f"Expected metadata.json and frames.csv in unpacked directory: {dir_path}"
        )

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    intr_block = meta.get("intrinsics", {})
    intr = intr_block.get("depth_aligned") or intr_block.get("color") or intr_block.get("depth_raw")
    if intr is None:
        raise ValueError(f"No camera intrinsics found in {meta_path}")
    depth_scale = float(meta.get("depth_scale_meters_per_unit", 0.001))

    rgb_frames: list[np.ndarray] = []
    depth_frames: list[np.ndarray] = []
    with frames_csv.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rgb_rel = row.get("rgb_file", "")
            depth_rel = row.get("depth_file", "")
            if rgb_rel:
                rgb_p = dir_path / rgb_rel
                if rgb_p.is_file():
                    rgb_frames.append(np.array(Image.open(rgb_p).convert("RGB"), dtype=np.uint8))
            if depth_rel:
                depth_p = dir_path / depth_rel
                if depth_p.is_file():
                    depth_frames.append(np.array(Image.open(depth_p), dtype=np.uint16))
            if max(len(rgb_frames), len(depth_frames)) >= num_frames:
                break

    mean_accel: np.ndarray | None = None
    accel_count = 0
    imu_csv = dir_path / "imu.csv"
    if imu_csv.is_file():
        accel_sum = np.zeros(3, dtype=np.float64)
        with imu_csv.open("r", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row.get("sensor") == "accel":
                    accel_sum += np.array(
                        [float(row["x"]), float(row["y"]), float(row["z"])],
                        dtype=np.float64,
                    )
                    accel_count += 1
        if accel_count > 0:
            mean_accel = accel_sum / float(accel_count)
    elif "imu_leveling" in meta and meta["imu_leveling"].get("mean_accel_m_s2"):
        mean_accel = np.array(meta["imu_leveling"]["mean_accel_m_s2"], dtype=np.float64)
        accel_count = int(meta["imu_leveling"].get("accel_sample_count", 0))

    return LoadedCapture(
        source_desc=str(dir_path),
        rgb_frames=rgb_frames,
        depth_frames=depth_frames,
        depth_scale=depth_scale,
        intrinsics=intr,
        mean_accel=mean_accel,
        accel_count=accel_count,
    )


def _load_from_bag(bag_path: Path, num_frames: int) -> LoadedCapture:
    pipeline = rs.pipeline()
    cfg = rs.config()
    cfg.enable_device_from_file(str(bag_path), repeat_playback=False)
    profile = pipeline.start(cfg)

    playback = profile.get_device().as_playback()
    playback.set_real_time(False)

    color_stream = None
    depth_stream = None
    for sp in profile.get_streams():
        if sp.stream_type() == rs.stream.color and color_stream is None:
            color_stream = sp.as_video_stream_profile()
        elif sp.stream_type() == rs.stream.depth and depth_stream is None:
            depth_stream = sp.as_video_stream_profile()

    if color_stream is None and depth_stream is None:
        pipeline.stop()
        raise RuntimeError(f"No color or depth streams found in {bag_path}")

    intr = _intrinsics_from_rs(
        color_stream.get_intrinsics() if color_stream is not None else depth_stream.get_intrinsics()
    )
    depth_scale = 0.001
    try:
        depth_scale = float(profile.get_device().first_depth_sensor().get_depth_scale())
    except RuntimeError:
        pass

    align = rs.align(rs.stream.color) if (color_stream is not None and depth_stream is not None) else None

    rgb_frames: list[np.ndarray] = []
    depth_frames: list[np.ndarray] = []
    accel_sum = np.zeros(3, dtype=np.float64)
    accel_count = 0
    seen_accel: set[int] = set()
    last_video_pair: tuple[int | None, int | None] | None = None

    try:
        while max(len(rgb_frames), len(depth_frames)) < num_frames:
            if playback.current_status() == rs.playback_status.stopped:
                break
            try:
                frameset = pipeline.wait_for_frames(timeout_ms=2000)
            except RuntimeError:
                break

            for f in frameset:
                if f.is_motion_frame() and f.get_profile().stream_type() == rs.stream.accel:
                    fn = int(f.get_frame_number())
                    if fn not in seen_accel:
                        seen_accel.add(fn)
                        d = f.as_motion_frame().get_motion_data()
                        accel_sum += np.array([d.x, d.y, d.z], dtype=np.float64)
                        accel_count += 1

            processed = align.process(frameset) if align is not None else frameset
            cf = processed.get_color_frame() if color_stream is not None else None
            df = processed.get_depth_frame() if depth_stream is not None else None
            if (color_stream is not None and not cf) or (depth_stream is not None and not df):
                continue

            pair = (
                int(cf.get_frame_number()) if cf else None,
                int(df.get_frame_number()) if df else None,
            )
            if pair == last_video_pair:
                continue
            last_video_pair = pair

            if cf:
                arr = np.array(cf.get_data(), dtype=np.uint8, copy=True)
                if cf.get_profile().format() == rs.format.bgr8:
                    arr = np.ascontiguousarray(arr[:, :, ::-1])
                rgb_frames.append(arr)
            if df:
                depth_frames.append(np.array(df.get_data(), dtype=np.uint16, copy=True))
    finally:
        try:
            pipeline.stop()
        except Exception:
            pass

    mean_accel = (accel_sum / float(accel_count)) if accel_count > 0 else None
    return LoadedCapture(
        source_desc=str(bag_path),
        rgb_frames=rgb_frames,
        depth_frames=depth_frames,
        depth_scale=depth_scale,
        intrinsics=intr,
        mean_accel=mean_accel,
        accel_count=accel_count,
    )


def load_frames_and_metadata(source: Path, num_frames: int) -> LoadedCapture:
    source = source.expanduser().resolve()
    if source.is_dir():
        return _load_from_unpacked(source, num_frames)
    if source.is_file():
        return _load_from_bag(source, num_frames)
    raise FileNotFoundError(f"Input path does not exist: {source}")


def calibrate_from_depth(
    depth_frames: list[np.ndarray],
    depth_scale: float,
    intrinsics: dict[str, Any],
    ref_down: np.ndarray | None,
    inlier_threshold_m: float = 0.015,
    max_imu_angle_deg: float = 15.0,
    stride: int = 4,
    ransac_iters: int = 600,
) -> dict[str, Any] | None:
    """Fit floor plane using temporal-median depth + IMU-guided RANSAC + SVD."""
    if not depth_frames:
        return None

    stack = np.stack(depth_frames, axis=0).astype(np.float32)
    valid_mask = stack > 0
    valid_counts = np.sum(valid_mask, axis=0)
    min_valid = max(1, int(0.3 * len(depth_frames)))

    masked = np.where(valid_mask, stack, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        median_raw = np.nanmedian(masked, axis=0)
    median_u16 = np.where(
        valid_counts >= min_valid,
        np.clip(np.round(np.nan_to_num(median_raw, nan=0.0)), 0, 65535),
        0,
    ).astype(np.uint16)
    median_m = median_u16.astype(np.float64) * depth_scale

    h, w = median_m.shape
    ys, xs = np.mgrid[0:h:stride, 0:w:stride]
    zs = median_m[0:h:stride, 0:w:stride]
    keep = (zs > 0.2) & (zs < 10.0)
    if int(np.count_nonzero(keep)) < 100:
        return None

    u = xs[keep].astype(np.float64)
    v = ys[keep].astype(np.float64)
    z = zs[keep].astype(np.float64)
    x = (u - float(intrinsics["ppx"])) * z / float(intrinsics["fx"])
    y = (v - float(intrinsics["ppy"])) * z / float(intrinsics["fy"])
    pts = np.stack([x, y, z], axis=-1)

    rng = np.random.default_rng(0)
    n_pts = pts.shape[0]
    best_inliers: np.ndarray | None = None
    best_count = 0

    for _ in range(ransac_iters):
        idx = rng.choice(n_pts, size=3, replace=False)
        p0, p1, p2 = pts[idx[0]], pts[idx[1]], pts[idx[2]]
        n = np.cross(p1 - p0, p2 - p0)
        norm_n = float(np.linalg.norm(n))
        if norm_n < 1e-6:
            continue
        n /= norm_n

        if ref_down is not None:
            if float(np.dot(n, ref_down)) < 0.0:
                n = -n
            if _angle_deg(n, ref_down) > max_imu_angle_deg:
                continue
        elif float(np.dot(p0, n)) < 0.0:
            n = -n

        d = float(np.dot(p0, n))
        dists = np.abs(pts @ n - d)
        inliers = dists < inlier_threshold_m
        count = int(np.count_nonzero(inliers))
        if count > best_count:
            best_count = count
            best_inliers = inliers

    if best_inliers is None or best_count < 30:
        return None

    inlier_pts = pts[best_inliers]
    centroid, normal = _fit_plane_svd(inlier_pts, ref_down=ref_down)
    # Re-collect inliers around refined SVD plane
    d_refined = float(np.dot(centroid, normal))
    final_inliers = np.abs(pts @ normal - d_refined) < inlier_threshold_m
    if int(np.count_nonzero(final_inliers)) >= 30:
        inlier_pts = pts[final_inliers]
        centroid, normal = _fit_plane_svd(inlier_pts, ref_down=ref_down)

    height_m = float(np.dot(centroid, normal))
    residuals = inlier_pts @ normal - height_m
    rmse_m = float(np.sqrt(np.mean(residuals**2)))

    return {
        "height_m": height_m,
        "floor_normal_cam": normal.tolist(),
        "floor_centroid_cam": centroid.tolist(),
        "rmse_m": rmse_m,
        "inlier_count": int(inlier_pts.shape[0]),
        "total_sampled_points": int(n_pts),
        "frames_medianed": len(depth_frames),
        "median_depth_m": median_m,
        "median_depth_u16": median_u16,
    }


def _classify_marker(
    marker_id: int,
    marker_normal_cam: np.ndarray,
    ref_down: np.ndarray | None,
    floor_ids: set[int] | None,
    wall_ids: set[int] | None,
) -> str:
    if floor_ids is not None and marker_id in floor_ids:
        return "floor"
    if wall_ids is not None and marker_id in wall_ids:
        return "wall"
    if floor_ids is not None or wall_ids is not None:
        if floor_ids is not None and wall_ids is not None:
            return "other"
    if ref_down is not None:
        ang = _angle_deg(marker_normal_cam, ref_down)
        ang_folded = min(ang, 180.0 - ang)
        if ang_folded <= 25.0:
            return "floor"
        if abs(90.0 - ang_folded) <= 25.0:
            return "wall"
    return "other"


def calibrate_from_aruco(
    rgb_frames: list[np.ndarray],
    intrinsics: dict[str, Any],
    aruco_dict_name: str,
    marker_size_mm: float,
    ref_down: np.ndarray | None,
    floor_ids: set[int] | None = None,
    wall_ids: set[int] | None = None,
    max_frames: int = 20,
    save_debug_image: Path | None = None,
) -> dict[str, Any] | None:
    """Detect 4x4 ArUco markers, average corners across frames, and fit floor/wall planes."""
    if not rgb_frames:
        return None

    dictionary = cv2.aruco.getPredefinedDictionary(ARUCO_DICTS[aruco_dict_name])
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(dictionary, params)

    K = np.array(
        [
            [float(intrinsics["fx"]), 0.0, float(intrinsics["ppx"])],
            [0.0, float(intrinsics["fy"]), float(intrinsics["ppy"])],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    dist = np.array(intrinsics.get("coeffs", [0.0, 0.0, 0.0, 0.0, 0.0]), dtype=np.float64)

    corner_accum: dict[int, list[np.ndarray]] = {}
    used_frames = rgb_frames[:max_frames]
    for rgb in used_frames:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        corners, ids, _ = detector.detectMarkers(gray)
        if ids is None:
            continue
        for c, mid in zip(corners, ids.flatten()):
            corner_accum.setdefault(int(mid), []).append(c.reshape(4, 2).astype(np.float64))

    if not corner_accum:
        return None

    s = marker_size_mm / 1000.0
    obj_pts = np.array(
        [
            [-s / 2.0, s / 2.0, 0.0],
            [s / 2.0, s / 2.0, 0.0],
            [s / 2.0, -s / 2.0, 0.0],
            [-s / 2.0, -s / 2.0, 0.0],
        ],
        dtype=np.float64,
    )

    markers_info: dict[int, dict[str, Any]] = {}
    for mid, obs_list in sorted(corner_accum.items()):
        avg_corners_2d = np.mean(np.stack(obs_list, axis=0), axis=0)
        ok, rvec, tvec = cv2.solvePnP(
            obj_pts, avg_corners_2d, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE
        )
        if not ok:
            continue
        rot_m, _ = cv2.Rodrigues(rvec)
        tvec_flat = tvec.reshape(3)
        marker_z = rot_m[:, 2]
        corners_3d = (rot_m @ obj_pts.T).T + tvec_flat
        role = _classify_marker(mid, marker_z, ref_down, floor_ids, wall_ids)
        markers_info[mid] = {
            "id": mid,
            "role": role,
            "detections": len(obs_list),
            "rvec": rvec.reshape(3),
            "tvec_cam_m": tvec_flat,
            "marker_normal_cam": marker_z,
            "corners_2d": avg_corners_2d,
            "corners_3d_cam": corners_3d,
        }

    if not markers_info:
        return None

    # Fallback clustering when neither explicit IDs nor ref_down are available
    if ref_down is None and floor_ids is None and wall_ids is None:
        mids = list(markers_info.keys())
        best_cluster: list[int] = []
        for m_seed in mids:
            n_seed = markers_info[m_seed]["marker_normal_cam"]
            cluster = [
                m
                for m in mids
                if min(
                    _angle_deg(markers_info[m]["marker_normal_cam"], n_seed),
                    180.0 - _angle_deg(markers_info[m]["marker_normal_cam"], n_seed),
                )
                <= 25.0
            ]
            if len(cluster) > len(best_cluster):
                best_cluster = cluster
        for m in best_cluster:
            markers_info[m]["role"] = "floor"

    floor_markers = [m for m in markers_info.values() if m["role"] == "floor"]
    wall_markers = [m for m in markers_info.values() if m["role"] == "wall"]

    floor_result: dict[str, Any] | None = None
    if floor_markers:
        floor_corners = np.vstack([m["corners_3d_cam"] for m in floor_markers])
        centroid, floor_normal = _fit_plane_svd(floor_corners, ref_down=ref_down)
        height_m = float(np.dot(centroid, floor_normal))
        residuals = np.abs(floor_corners @ floor_normal - height_m)
        per_marker_heights = {
            str(m["id"]): float(np.dot(m["tvec_cam_m"], floor_normal)) for m in floor_markers
        }
        floor_result = {
            "marker_ids": [m["id"] for m in floor_markers],
            "height_m": height_m,
            "floor_normal_cam": floor_normal.tolist(),
            "floor_centroid_cam": centroid.tolist(),
            "corner_rmse_m": float(np.sqrt(np.mean(residuals**2))),
            "corner_max_err_m": float(np.max(residuals)),
            "per_marker_heights_m": per_marker_heights,
        }

    wall_result: dict[str, Any] | None = None
    if wall_markers:
        wall_corners = np.vstack([m["corners_3d_cam"] for m in wall_markers])
        wall_centroid, wall_normal = _fit_plane_svd(wall_corners, ref_down=None)
        wall_to_floor_deg: float | None = None
        if floor_result is not None:
            fn = np.array(floor_result["floor_normal_cam"], dtype=np.float64)
            ang = _angle_deg(wall_normal, fn)
            wall_to_floor_deg = min(ang, 180.0 - ang)
        wall_result = {
            "marker_ids": [m["id"] for m in wall_markers],
            "wall_normal_cam": wall_normal.tolist(),
            "wall_centroid_cam": wall_centroid.tolist(),
            "wall_to_floor_angle_deg": wall_to_floor_deg,
        }

    pairwise_distances: dict[str, float] = {}
    sorted_ids = sorted(markers_info.keys())
    for i, id_a in enumerate(sorted_ids):
        for id_b in sorted_ids[i + 1 :]:
            dist_m = float(
                np.linalg.norm(
                    markers_info[id_a]["tvec_cam_m"] - markers_info[id_b]["tvec_cam_m"]
                )
            )
            pairwise_distances[f"{id_a}-{id_b}"] = dist_m

    if save_debug_image is not None:
        vis = cv2.cvtColor(rgb_frames[0], cv2.COLOR_RGB2BGR)
        role_colors = {
            "floor": (0, 220, 80),
            "wall": (255, 170, 0),
            "other": (160, 160, 160),
        }
        for m in markers_info.values():
            pts_2d = m["corners_2d"].astype(np.int32).reshape((-1, 1, 2))
            color = role_colors[m["role"]]
            cv2.polylines(vis, [pts_2d], True, color, 2, cv2.LINE_AA)
            cv2.drawFrameAxes(vis, K, dist, m["rvec"], m["tvec_cam_m"], s * 0.6, 2)
            cx, cy = np.mean(m["corners_2d"], axis=0).astype(int)
            cv2.putText(
                vis,
                f"ID {m['id']} ({m['role'].upper()})",
                (cx - 45, cy - 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
                cv2.LINE_AA,
            )
        save_debug_image.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(save_debug_image), vis)

    serialized_markers = {
        str(mid): {
            "id": m["id"],
            "role": m["role"],
            "detections": m["detections"],
            "center_cam_m": m["tvec_cam_m"].tolist(),
            "normal_cam": m["marker_normal_cam"].tolist(),
            "corners_3d_cam_m": m["corners_3d_cam"].tolist(),
        }
        for mid, m in markers_info.items()
    }

    return {
        "aruco_dict": aruco_dict_name,
        "marker_size_mm": marker_size_mm,
        "frames_scanned": len(used_frames),
        "markers": serialized_markers,
        "floor": floor_result,
        "wall": wall_result,
        "pairwise_center_distances_m": pairwise_distances,
    }


def _rotate_image(arr: np.ndarray, rotate_deg: int) -> np.ndarray:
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


def _rotate_intrinsics_dict(
    intr: dict[str, Any],
    rotate_deg: int,
) -> tuple[int, int, float, float, float, float]:
    """Transform pinhole intrinsics dict to match a clockwise image rotation."""
    w, h = int(intr["width"]), int(intr["height"])
    fx, fy = float(intr["fx"]), float(intr["fy"])
    ppx, ppy = float(intr["ppx"]), float(intr["ppy"])
    if rotate_deg == 0:
        return w, h, fx, fy, ppx, ppy
    if rotate_deg == 90:
        return h, w, fy, fx, (h - 1.0) - ppy, ppx
    if rotate_deg == 180:
        return w, h, fx, fy, (w - 1.0) - ppx, (h - 1.0) - ppy
    if rotate_deg == 270:
        return h, w, fy, fx, ppy, (w - 1.0) - ppx
    raise ValueError(f"Unsupported rotation angle: {rotate_deg}")


def _rotation_matrix_2d_in_3d(rotate_deg: int) -> np.ndarray:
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


def _show_in_rerun(
    capture: LoadedCapture,
    R_world_from_cam: np.ndarray,
    height_m: float,
    depth_result: dict[str, Any] | None,
    aruco_result: dict[str, Any] | None,
    rotate_deg: int = 0,
) -> None:
    import rerun as rr
    import rerun.blueprint as rrb

    bp = rrb.Blueprint(
        rrb.Horizontal(
            rrb.Spatial2DView(name="RGB", origin="world/camera/rgb"),
            rrb.Spatial2DView(name="Depth", origin="world/camera/depth"),
            rrb.Spatial3DView(name="3D Calibration", origin="world"),
            column_shares=[1.0, 1.0, 1.3],
        ),
        collapse_panels=True,
    )
    rr.init("d455f_floor_calibration")
    rr.spawn(default_blueprint=bp)
    rr.log("world", rr.ViewCoordinates.RDF, static=True)

    r2d = _rotation_matrix_2d_in_3d(rotate_deg)
    rr.log(
        "world/camera",
        rr.Transform3D(
            translation=[0.0, -float(height_m), 0.0],
            mat3x3=R_world_from_cam @ r2d.T,
        ),
        static=True,
    )
    w, h, fx, fy, ppx, ppy = _rotate_intrinsics_dict(capture.intrinsics, rotate_deg)
    rr.log(
        "world/camera/rgb",
        rr.Pinhole(
            focal_length=[fx, fy],
            principal_point=[ppx, ppy],
            resolution=[w, h],
            camera_xyz=rr.ViewCoordinates.RDF,
        ),
        static=True,
    )
    if capture.rgb_frames:
        rr.log("world/camera/rgb", rr.Image(_rotate_image(capture.rgb_frames[0], rotate_deg)), static=True)
    if depth_result is not None:
        med_u16 = _rotate_image(depth_result["median_depth_u16"], rotate_deg)
        meter_units = 1.0 / capture.depth_scale if capture.depth_scale > 0 else 1000.0
        rr.log(
            "world/camera/depth",
            rr.Pinhole(
                focal_length=[fx, fy],
                principal_point=[ppx, ppy],
                resolution=[w, h],
                camera_xyz=rr.ViewCoordinates.RDF,
            ),
            static=True,
        )
        rr.log(
            "world/camera/depth",
            rr.DepthImage(
                med_u16,
                meter=meter_units,
                colormap="turbo",
                depth_range=[0.3 * meter_units, 6.0 * meter_units],
            ),
            static=True,
        )

    # Draw a 4m x 4m reference grid on the Y = 0 floor plane
    grid_strips: list[list[list[float]]] = []
    for coord in np.linspace(-2.0, 2.0, 9):
        grid_strips.append([[float(coord), 0.0, 0.0], [float(coord), 0.0, 4.0]])
    for z_val in np.linspace(0.0, 4.0, 9):
        grid_strips.append([[-2.0, 0.0, float(z_val)], [2.0, 0.0, float(z_val)]])
    rr.log(
        "world/floor_grid",
        rr.LineStrips3D(grid_strips, colors=[[120, 220, 120]]),
        static=True,
    )

    if aruco_result is not None:
        t_world = np.array([0.0, -float(height_m), 0.0], dtype=np.float64)
        strips: list[list[list[float]]] = []
        colors: list[list[int]] = []
        labels: list[str] = []
        for m in aruco_result["markers"].values():
            c_cam = np.array(m["corners_3d_cam_m"], dtype=np.float64)
            c_world = (c_cam @ R_world_from_cam.T) + t_world
            loop = np.vstack([c_world, c_world[0:1]]).tolist()
            strips.append(loop)
            colors.append([0, 255, 100] if m["role"] == "floor" else [255, 180, 0])
            labels.append(f"ID {m['id']} ({m['role']})")
        if strips:
            rr.log(
                "world/aruco_markers",
                rr.LineStrips3D(strips, colors=colors, labels=labels),
                static=True,
            )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Calibrate D455f camera height, floor plane, and world pose using ArUco + Depth + IMU."
    )
    parser.add_argument(
        "source",
        type=Path,
        help="Input .db3/.bag file OR unpacked directory from unpack_bag.py.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output calibration JSON path (default: <source>/floor_calibration.json or <source_stem>_calibration.json).",
    )
    parser.add_argument(
        "--num-frames",
        type=int,
        default=60,
        help="Number of frames to aggregate (default: 60).",
    )
    parser.add_argument(
        "--aruco-frames",
        type=int,
        default=20,
        help="Max RGB frames to average ArUco corners over (default: 20).",
    )
    parser.add_argument(
        "--aruco-dict",
        choices=sorted(ARUCO_DICTS.keys()),
        default="4x4_50",
        help="OpenCV 4x4 ArUco dictionary (default: 4x4_50).",
    )
    parser.add_argument(
        "--marker-size-mm",
        type=float,
        default=267.0,
        help="Physical ArUco marker side length in millimeters (default: 267.0).",
    )
    parser.add_argument(
        "--floor-ids",
        type=int,
        nargs="*",
        default=None,
        help="Optional explicit ArUco marker IDs placed on the floor.",
    )
    parser.add_argument(
        "--wall-ids",
        type=int,
        nargs="*",
        default=None,
        help="Optional explicit ArUco marker IDs placed on the wall.",
    )
    parser.add_argument(
        "--inlier-threshold-m",
        type=float,
        default=0.015,
        help="RANSAC inlier threshold for depth floor fitting in meters (default: 0.015).",
    )
    parser.add_argument(
        "--max-imu-angle-deg",
        type=float,
        default=15.0,
        help="Max deviation from IMU gravity for depth floor candidates (default: 15.0).",
    )
    parser.add_argument(
        "--method",
        choices=["auto", "aruco", "depth", "imu"],
        default="auto",
        help="Primary calibration source (default: auto -> aruco if >=2 floor markers, else depth, then imu).",
    )
    parser.add_argument(
        "--no-wall-yaw",
        action="store_true",
        help="Do not align horizontal X/Z axes to detected side-wall ArUco markers.",
    )
    parser.add_argument(
        "--save-background-depth",
        type=Path,
        default=None,
        help="Path for 16-bit median background depth PNG (default: <out_stem>_bg_depth.png).",
    )
    parser.add_argument(
        "--no-save-background",
        action="store_true",
        help="Skip saving the 16-bit median background depth PNG.",
    )
    parser.add_argument(
        "--save-debug-image",
        type=Path,
        default=None,
        help="Optional output PNG showing detected ArUco markers, roles, and 3D axes.",
    )
    parser.add_argument(
        "--show-rerun",
        action="store_true",
        help="Open Rerun showing the leveled floor grid, depth cloud, and ArUco markers.",
    )
    parser.add_argument(
        "--portrait",
        action="store_true",
        help="Rotate Rerun preview 90 degrees clockwise for vertical camera mounting.",
    )
    parser.add_argument(
        "--rotate",
        type=int,
        choices=[0, 90, 180, 270],
        default=0,
        help="Clockwise rotation in degrees for --show-rerun display only (default: 0).",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    capture = load_frames_and_metadata(args.source, args.num_frames)
    imu_down: np.ndarray | None = None
    if capture.mean_accel is not None and float(np.linalg.norm(capture.mean_accel)) > 1e-3:
        imu_down = -capture.mean_accel / float(np.linalg.norm(capture.mean_accel))

    depth_result = calibrate_from_depth(
        capture.depth_frames,
        capture.depth_scale,
        capture.intrinsics,
        ref_down=imu_down,
        inlier_threshold_m=args.inlier_threshold_m,
        max_imu_angle_deg=args.max_imu_angle_deg,
    )

    aruco_ref_down = imu_down
    if aruco_ref_down is None and depth_result is not None:
        aruco_ref_down = np.array(depth_result["floor_normal_cam"], dtype=np.float64)

    floor_ids = set(args.floor_ids) if args.floor_ids is not None else None
    wall_ids = set(args.wall_ids) if args.wall_ids is not None else None
    aruco_result = calibrate_from_aruco(
        capture.rgb_frames,
        capture.intrinsics,
        aruco_dict_name=args.aruco_dict,
        marker_size_mm=args.marker_size_mm,
        ref_down=aruco_ref_down,
        floor_ids=floor_ids,
        wall_ids=wall_ids,
        max_frames=args.aruco_frames,
        save_debug_image=args.save_debug_image,
    )

    aruco_floor = None if aruco_result is None else aruco_result.get("floor")

    chosen_method = args.method
    if chosen_method == "auto":
        if aruco_floor is not None and len(aruco_floor["marker_ids"]) >= 2:
            chosen_method = "aruco"
        elif depth_result is not None:
            chosen_method = "depth"
        elif aruco_floor is not None:
            chosen_method = "aruco"
        else:
            chosen_method = "imu"

    if chosen_method == "aruco":
        if aruco_floor is None:
            print("Error: --method aruco selected, but no floor ArUco markers were detected.", file=sys.stderr)
            return 1
        down_cam = np.array(aruco_floor["floor_normal_cam"], dtype=np.float64)
        height_m = float(aruco_floor["height_m"])
    elif chosen_method == "depth":
        if depth_result is None:
            print("Error: --method depth selected, but depth floor fitting failed.", file=sys.stderr)
            return 1
        down_cam = np.array(depth_result["floor_normal_cam"], dtype=np.float64)
        height_m = float(depth_result["height_m"])
    else:
        if imu_down is None:
            print("Error: No ArUco floor markers, depth floor plane, or IMU data available.", file=sys.stderr)
            return 1
        down_cam = imu_down
        height_m = 0.0

    aruco_wall = None if aruco_result is None else aruco_result.get("wall")
    wall_normal_cam = (
        None
        if (args.no_wall_yaw or aruco_wall is None)
        else np.array(aruco_wall["wall_normal_cam"], dtype=np.float64)
    )
    R_world_from_cam, yaw_source = compute_level_rotation(
        down_cam, wall_normal_cam=wall_normal_cam
    )
    t_world_from_cam = np.array([0.0, -height_m, 0.0], dtype=np.float64)
    T_4x4 = np.eye(4, dtype=np.float64)
    T_4x4[:3, :3] = R_world_from_cam
    T_4x4[:3, 3] = t_world_from_cam

    wall_x_m: float | None = None
    if aruco_wall is not None:
        wall_c = np.array(aruco_wall["wall_centroid_cam"], dtype=np.float64)
        wall_x_m = float(np.dot(wall_c, R_world_from_cam[0]))

    # Cross-checks
    comparisons: dict[str, Any] = {}
    if aruco_floor is not None and depth_result is not None:
        comparisons["aruco_vs_depth_height_diff_mm"] = (
            aruco_floor["height_m"] - depth_result["height_m"]
        ) * 1000.0
        comparisons["aruco_vs_depth_normal_angle_deg"] = _angle_deg(
            np.array(aruco_floor["floor_normal_cam"]),
            np.array(depth_result["floor_normal_cam"]),
        )
    if aruco_floor is not None and imu_down is not None:
        comparisons["aruco_vs_imu_normal_angle_deg"] = _angle_deg(
            np.array(aruco_floor["floor_normal_cam"]), imu_down
        )
    if depth_result is not None and imu_down is not None:
        comparisons["depth_vs_imu_normal_angle_deg"] = _angle_deg(
            np.array(depth_result["floor_normal_cam"]), imu_down
        )

    out_path = args.output
    if out_path is None:
        src_resolved = args.source.expanduser().resolve()
        if src_resolved.is_dir():
            out_path = src_resolved / "floor_calibration.json"
        else:
            out_path = src_resolved.parent / f"{src_resolved.stem}_calibration.json"
    out_path = out_path.expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    bg_png_path: Path | None = None
    bg_png_rel: str | None = None
    if not args.no_save_background and depth_result is not None:
        bg_png_path = (
            args.save_background_depth.expanduser().resolve()
            if args.save_background_depth is not None
            else out_path.parent / f"{out_path.stem}_bg_depth.png"
        )
        bg_png_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(depth_result["median_depth_u16"]).save(bg_png_path, format="PNG")
        try:
            bg_png_rel = str(bg_png_path.relative_to(out_path.parent))
        except ValueError:
            bg_png_rel = str(bg_png_path)

    output_payload: dict[str, Any] = {
        "source": capture.source_desc,
        "world_frame": "RDF (+X right, +Y down, +Z forward; floor plane at Y = 0)",
        "primary_method": chosen_method,
        "yaw_source": yaw_source,
        "wall_x_m": wall_x_m,
        "camera_height_m": height_m,
        "depth_scale_meters_per_unit": capture.depth_scale,
        "intrinsics": capture.intrinsics,
        "background_depth_png": bg_png_rel,
        "floor_down_cam": down_cam.tolist(),
        "world_from_camera_rotation": R_world_from_cam.tolist(),
        "world_from_camera_translation_m": t_world_from_cam.tolist(),
        "world_from_camera_4x4": T_4x4.tolist(),
        "comparisons": comparisons,
        "aruco": aruco_result,
        "depth": (
            None
            if depth_result is None
            else {
                k: v
                for k, v in depth_result.items()
                if k not in ("median_depth_m", "median_depth_u16")
            }
        ),
        "imu": (
            None
            if imu_down is None
            else {
                "accel_samples": capture.accel_count,
                "mean_accel_m_s2": capture.mean_accel.tolist(),
                "down_cam": imu_down.tolist(),
            }
        ),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output_payload, indent=2) + "\n", encoding="utf-8")

    print(f"=== Floor & Pose Calibration ({chosen_method.upper()}) ===")
    print(f"Source        : {capture.source_desc}")
    print(f"Frames loaded : RGB={len(capture.rgb_frames)}, Depth={len(capture.depth_frames)}, Accel={capture.accel_count}")
    if aruco_result is not None:
        print(f"ArUco detected: {sorted(int(k) for k in aruco_result['markers'].keys())}")
        if aruco_floor is not None:
            print(
                f"  Floor markers {aruco_floor['marker_ids']}: height = {aruco_floor['height_m']:.4f} m "
                f"(corner RMSE = {aruco_floor['corner_rmse_m'] * 1000.0:.2f} mm)"
            )
        if aruco_result.get("wall") is not None:
            wall = aruco_result["wall"]
            ang_str = (
                "n/a"
                if wall["wall_to_floor_angle_deg"] is None
                else f"{wall['wall_to_floor_angle_deg']:.2f} deg"
            )
            print(f"  Wall markers  {wall['marker_ids']}: angle to floor = {ang_str}")
        if aruco_result["pairwise_center_distances_m"]:
            print("  Pairwise 3D marker distances (tape-measure check):")
            for pair, dist_m in aruco_result["pairwise_center_distances_m"].items():
                print(f"    {pair}: {dist_m:.3f} m")
    else:
        print("ArUco detected: none")

    if depth_result is not None:
        print(
            f"Depth floor   : height = {depth_result['height_m']:.4f} m "
            f"(RMSE = {depth_result['rmse_m'] * 1000.0:.2f} mm, "
            f"inliers = {depth_result['inlier_count']}/{depth_result['total_sampled_points']})"
        )
    if comparisons:
        print("Cross-checks  :")
        for k, v in comparisons.items():
            print(f"  {k}: {v:.3f}")

    print(f"\nHorizontal yaw: {yaw_source}" + ("" if wall_x_m is None else f" (side wall at X = {wall_x_m:.3f} m)"))
    print(f"Recommended Rerun flag: --height {height_m:.4f}")
    print(f"Saved calibration JSON: {out_path}")
    if bg_png_path is not None:
        print(f"Saved background depth: {bg_png_path}")
    if args.save_debug_image is not None and aruco_result is not None:
        print(f"Saved ArUco debug PNG : {args.save_debug_image}")

    if args.show_rerun:
        rotate_deg = 90 if (args.portrait and args.rotate == 0) else int(args.rotate)
        _show_in_rerun(
            capture,
            R_world_from_cam,
            height_m,
            depth_result,
            aruco_result,
            rotate_deg=rotate_deg,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
