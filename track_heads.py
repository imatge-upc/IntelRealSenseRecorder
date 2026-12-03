#!/usr/bin/env python3
"""Detect and track human head tops in Bird's-Eye-View (BEV) from D455f depth.

Uses the calibration JSON (and optional median background depth PNG) produced by
calibrate_floor.py to:
  1. Subtract static background (floor, walls, shelter, benches).
  2. Transform foreground 3D points into floor-aligned world coordinates (Y = 0 floor).
  3. Build a 2D BEV max-height grid in [min_height_m, max_height_m] and extract head peaks.
  4. Track heads across frames with a 2D Kalman filter + Hungarian assignment.
  5. Export trajectories to CSV and optionally visualize RGB projections + BEV + 3D in Rerun.

Example:
  python track_heads.py recordings/people.db3 -c recordings/floor_calibration.json --show-rerun --portrait
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, field
import json
from pathlib import Path
import sys
from typing import Any, Iterator

import cv2
import numpy as np
from PIL import Image
import pyrealsense2 as rs

from head_detectors import (
    BaseHeadDetector2D,
    HeadBox2D,
    YoloBoxHeadDetector,
    YoloRgbPoseHeadDetector,
    lift_head_boxes_to_3d,
    rotate_box,
    rotate_image,
)


PALETTE_RGB: list[tuple[int, int, int]] = [
    (66, 190, 101),
    (69, 137, 255),
    (255, 131, 43),
    (190, 90, 242),
    (250, 77, 86),
    (8, 189, 186),
    (241, 194, 27),
    (255, 126, 182),
]


def track_color(track_id: int) -> tuple[int, int, int]:
    return PALETTE_RGB[(track_id - 1) % len(PALETTE_RGB)]


def linear_sum_assignment_np(cost: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Solve rectangular minimum-cost linear assignment in pure NumPy."""
    n, m = cost.shape
    if n == 0 or m == 0:
        return np.empty(0, dtype=int), np.empty(0, dtype=int)

    transposed = False
    if n > m:
        cost = cost.T
        n, m = m, n
        transposed = True

    u = np.zeros(n + 1, dtype=np.float64)
    v = np.zeros(m + 1, dtype=np.float64)
    p = np.zeros(m + 1, dtype=int)
    way = np.zeros(m + 1, dtype=int)

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(m + 1, np.inf, dtype=np.float64)
        used = np.zeros(m + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = np.inf
            j1 = 0
            row_cost = cost[i0 - 1]
            for j in range(1, m + 1):
                if not used[j]:
                    cur = row_cost[j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    row_ind = np.empty(n, dtype=int)
    col_ind = np.empty(n, dtype=int)
    for j in range(1, m + 1):
        if p[j] > 0:
            row_ind[p[j] - 1] = p[j] - 1
            col_ind[p[j] - 1] = j - 1

    if transposed:
        return col_ind, row_ind
    return row_ind, col_ind


@dataclass
class Track:
    """2D constant-velocity Kalman filter tracking (x, z) on the floor plane."""

    track_id: int
    x: np.ndarray  # [x, z, vx, vz]
    P: np.ndarray
    height_m: float
    hits: int = 1
    age: int = 1
    time_since_update: int = 0
    confirmed: bool = False
    history: list[tuple[float, float]] = field(default_factory=list)
    height_window: list[float] = field(default_factory=list)

    @classmethod
    def create(cls, track_id: int, x_m: float, z_m: float, height_m: float) -> "Track":
        state = np.array([x_m, z_m, 0.0, 0.0], dtype=np.float64)
        P = np.diag([0.04, 0.04, 1.0, 1.0])
        return cls(
            track_id=track_id,
            x=state,
            P=P,
            height_m=height_m,
            history=[(x_m, z_m)],
            height_window=[height_m],
        )

    def predict(self, dt: float) -> None:
        F = np.array(
            [
                [1.0, 0.0, dt, 0.0],
                [0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        # Process noise tuned for human walking (~1.5 m/s^2 accel std)
        q_pos = 0.5 * (dt**2) * 1.5
        q_vel = dt * 1.5
        Q = np.diag([q_pos**2, q_pos**2, q_vel**2, q_vel**2])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        self.age += 1
        self.time_since_update += 1

    def update(self, x_m: float, z_m: float, height_m: float, min_hits: int) -> None:
        H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
        R_meas = np.diag([0.03**2, 0.03**2])
        z_vec = np.array([x_m, z_m], dtype=np.float64)
        y = z_vec - H @ self.x
        S = H @ self.P @ H.T + R_meas
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        I_KH = np.eye(4, dtype=np.float64) - K @ H
        self.P = I_KH @ self.P
        self.height_window.append(height_m)
        if len(self.height_window) > 9:
            self.height_window.pop(0)
        self.height_m = float(np.median(self.height_window))
        self.hits += 1
        self.time_since_update = 0
        if self.hits >= min_hits:
            self.confirmed = True
        self.history.append((float(self.x[0]), float(self.x[1])))
        if len(self.history) > 150:
            self.history.pop(0)


class HeadTracker:
    """Multi-object tracker associating BEV head peaks across frames."""

    def __init__(
        self,
        max_match_dist_m: float = 0.65,
        min_hits: int = 4,
        max_age: int = 15,
    ) -> None:
        self.max_match_dist_m = max_match_dist_m
        self.min_hits = min_hits
        self.max_age = max_age
        self._next_id = 1
        self.tracks: list[Track] = []
        self.confirmed_ids: set[int] = set()

    def step(
        self,
        detections: list[tuple[float, float, float]],
        dt: float,
    ) -> list[Track]:
        for trk in self.tracks:
            trk.predict(dt)

        matched_trk: set[int] = set()
        matched_det: set[int] = set()

        if self.tracks and detections:
            cost = np.zeros((len(self.tracks), len(detections)), dtype=np.float64)
            for ti, trk in enumerate(self.tracks):
                for di, (dx, dz, _) in enumerate(detections):
                    cost[ti, di] = float(np.hypot(trk.x[0] - dx, trk.x[1] - dz))

            row_ind, col_ind = linear_sum_assignment_np(cost)
            for ti, di in zip(row_ind, col_ind):
                if cost[ti, di] <= self.max_match_dist_m:
                    dx, dz, dh = detections[di]
                    self.tracks[ti].update(dx, dz, dh, self.min_hits)
                    if self.tracks[ti].confirmed:
                        self.confirmed_ids.add(self.tracks[ti].track_id)
                    matched_trk.add(int(ti))
                    matched_det.add(int(di))

        for di, (dx, dz, dh) in enumerate(detections):
            if di not in matched_det:
                trk = Track.create(self._next_id, dx, dz, dh)
                if self.min_hits <= 1:
                    trk.confirmed = True
                    self.confirmed_ids.add(trk.track_id)
                self.tracks.append(trk)
                self._next_id += 1

        self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_age]
        return [t for t in self.tracks if t.time_since_update == 0]


class HeadDetector:
    """Projects foreground depth to world coordinates and extracts BEV head peaks."""

    def __init__(
        self,
        intrinsics: dict[str, Any],
        depth_scale: float,
        R_world_from_cam: np.ndarray,
        t_world_from_cam: np.ndarray,
        bg_depth_u16: np.ndarray | None,
        bg_margin_m: float,
        min_height_m: float,
        max_height_m: float,
        roi_x: tuple[float, float],
        roi_z: tuple[float, float],
        cell_size_m: float,
        depth_stride: int,
        min_head_sep_m: float,
        min_head_area_m2: float,
    ) -> None:
        self.intrinsics = intrinsics
        self.depth_scale = depth_scale
        self.R = np.asarray(R_world_from_cam, dtype=np.float64)
        self.t = np.asarray(t_world_from_cam, dtype=np.float64)
        self.bg_margin_m = bg_margin_m
        self.min_height_m = min_height_m
        self.max_height_m = max_height_m
        self.x_min, self.x_max = float(roi_x[0]), float(roi_x[1])
        self.z_min, self.z_max = float(roi_z[0]), float(roi_z[1])
        self.cell_size_m = cell_size_m
        self.depth_stride = max(1, depth_stride)
        self.min_head_sep_m = min_head_sep_m
        self.min_head_cells = max(4, int(round(min_head_area_m2 / (cell_size_m**2))))

        self.nx = max(1, int(np.ceil((self.x_max - self.x_min) / cell_size_m)))
        self.nz = max(1, int(np.ceil((self.z_max - self.z_min) / cell_size_m)))

        w = int(intrinsics["width"])
        h = int(intrinsics["height"])
        ys, xs = np.mgrid[0:h:self.depth_stride, 0:w:self.depth_stride]
        self._ux = ((xs - float(intrinsics["ppx"])) / float(intrinsics["fx"])).astype(np.float64)
        self._uy = ((ys - float(intrinsics["ppy"])) / float(intrinsics["fy"])).astype(np.float64)

        self.bg_min_m: np.ndarray | None = None
        if bg_depth_u16 is not None and bg_depth_u16.shape == (h, w):
            bg_raw = (
                bg_depth_u16[0:h:self.depth_stride, 0:w:self.depth_stride].astype(np.float32)
                * float(depth_scale)
            )
            bg_filled = np.where(bg_raw > 0.0, bg_raw, np.float32(99.0))
            bg_eroded = cv2.erode(bg_filled, np.ones((3, 3), dtype=np.uint8))
            self.bg_min_m = np.where(bg_eroded < 90.0, bg_eroded, 0.0).astype(np.float64)

        r_nms = max(1, int(round(0.20 / cell_size_m)))
        self._nms_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * r_nms + 1, 2 * r_nms + 1)
        )
        self._cap_radius = max(1, int(round(0.15 / cell_size_m)))

    def compute_bev(self, depth_u16: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Project foreground depth pixels into world coords and return (bev, pts_fg, h_fg)."""
        d_sub = depth_u16[0 :: self.depth_stride, 0 :: self.depth_stride].astype(np.float64) * self.depth_scale
        valid = (d_sub > 0.25) & (d_sub < 9.0)
        if self.bg_min_m is not None:
            margin = np.maximum(self.bg_margin_m, 0.05 * self.bg_min_m)
            valid &= (self.bg_min_m <= 0.0) | (d_sub < (self.bg_min_m - margin))

        if int(np.count_nonzero(valid)) < 20:
            return (
                np.zeros((self.nz, self.nx), dtype=np.float32),
                np.empty((0, 3), dtype=np.float64),
                np.empty((0,), dtype=np.float64),
            )

        z_c = d_sub[valid]
        x_c = self._ux[valid] * z_c
        y_c = self._uy[valid] * z_c
        pts_cam = np.stack([x_c, y_c, z_c], axis=-1)
        pts_w = pts_cam @ self.R.T + self.t

        heights = -pts_w[:, 1]
        in_box = (
            (heights >= self.min_height_m)
            & (heights <= self.max_height_m)
            & (pts_w[:, 0] >= self.x_min)
            & (pts_w[:, 0] < self.x_max)
            & (pts_w[:, 2] >= self.z_min)
            & (pts_w[:, 2] < self.z_max)
        )
        pts_fg = pts_w[in_box]
        h_fg = heights[in_box]

        bev = np.zeros((self.nz, self.nx), dtype=np.float32)
        if pts_fg.shape[0] > 0:
            ix = np.clip(((pts_fg[:, 0] - self.x_min) / self.cell_size_m).astype(int), 0, self.nx - 1)
            iz = np.clip(((pts_fg[:, 2] - self.z_min) / self.cell_size_m).astype(int), 0, self.nz - 1)
            np.maximum.at(bev, (iz, ix), h_fg.astype(np.float32))
        return bev, pts_fg, h_fg

    def detect(
        self,
        depth_u16: np.ndarray,
    ) -> tuple[list[tuple[float, float, float]], np.ndarray, np.ndarray]:
        bev, pts_fg, h_fg = self.compute_bev(depth_u16)
        if pts_fg.shape[0] < self.min_head_cells:
            return [], bev, pts_fg

        occ = (bev > 0).astype(np.float32)
        num = cv2.GaussianBlur(bev, (5, 5), 1.0)
        den = cv2.GaussianBlur(occ, (5, 5), 1.0)
        smoothed = np.where(bev > 0, num / np.maximum(den, 1e-6), 0.0).astype(np.float32)

        dilated = cv2.dilate(smoothed, self._nms_kernel)
        is_peak = (smoothed >= self.min_height_m) & (smoothed >= dilated - 1e-6)
        peak_zs, peak_xs = np.nonzero(is_peak)
        if len(peak_zs) == 0:
            return [], bev, pts_fg

        order = np.argsort(-smoothed[peak_zs, peak_xs])
        accepted: list[tuple[float, float, float]] = []
        r_cap = self._cap_radius

        for idx in order:
            pz = int(peak_zs[idx])
            px = int(peak_xs[idx])
            z0 = max(0, pz - r_cap)
            z1 = min(self.nz, pz + r_cap + 1)
            x0 = max(0, px - r_cap)
            x1 = min(self.nx, px + r_cap + 1)

            patch = bev[z0:z1, x0:x1]
            raw_max = float(np.max(patch))
            if raw_max < self.min_height_m:
                continue

            support_mask = patch >= (raw_max - 0.35)
            if int(np.count_nonzero(support_mask)) < self.min_head_cells:
                continue

            cap_mask = patch >= (raw_max - 0.12)
            cz_rel, cx_rel = np.nonzero(cap_mask)
            cx_m = self.x_min + (float(np.mean(cx_rel)) + x0 + 0.5) * self.cell_size_m
            cz_m = self.z_min + (float(np.mean(cz_rel)) + z0 + 0.5) * self.cell_size_m

            # Measure height from the 3D point cloud inside the 15 cm head cylinder
            # rather than per-cell maxes, avoiding single-pixel stereo flying spikes.
            cyl_mask = (np.hypot(pts_fg[:, 0] - cx_m, pts_fg[:, 2] - cz_m) <= 0.15) & (
                h_fg >= (raw_max - 0.35)
            )
            if int(np.count_nonzero(cyl_mask)) >= 10:
                head_h = float(np.percentile(h_fg[cyl_mask], 95))
            else:
                head_h = float(np.percentile(patch[cap_mask], 85))

            if any(np.hypot(cx_m - ax, cz_m - az) < self.min_head_sep_m for ax, az, _ in accepted):
                continue

            accepted.append((cx_m, cz_m, head_h))

        return accepted, bev, pts_fg


def iter_frames(
    source: Path,
    stride: int,
    max_frames: int | None,
) -> Iterator[tuple[int, float, np.ndarray | None, np.ndarray]]:
    """Yield (frame_idx, timestamp_ms, rgb_u8, depth_u16) from unpacked dir or .db3/.bag."""
    source = source.expanduser().resolve()
    if source.is_dir():
        frames_csv = source / "frames.csv"
        if not frames_csv.is_file():
            raise FileNotFoundError(f"Expected frames.csv in {source}")
        yielded = 0
        with frames_csv.open("r", newline="") as f:
            for row_idx, row in enumerate(csv.DictReader(f)):
                if (row_idx % max(1, stride)) != 0:
                    continue
                depth_rel = row.get("depth_file", "")
                if not depth_rel:
                    continue
                depth_p = source / depth_rel
                if not depth_p.is_file():
                    continue
                depth_u16 = np.array(Image.open(depth_p), dtype=np.uint16)
                rgb_u8: np.ndarray | None = None
                rgb_rel = row.get("rgb_file", "")
                if rgb_rel and (source / rgb_rel).is_file():
                    rgb_u8 = np.array(Image.open(source / rgb_rel).convert("RGB"), dtype=np.uint8)
                ts_str = row.get("depth_timestamp_ms") or row.get("color_timestamp_ms") or "0"
                yield row_idx, float(ts_str), rgb_u8, depth_u16
                yielded += 1
                if max_frames is not None and yielded >= max_frames:
                    break
        return

    if not source.is_file():
        raise FileNotFoundError(f"Input source not found: {source}")

    pipeline = rs.pipeline()
    cfg = rs.config()
    cfg.enable_device_from_file(str(source), repeat_playback=False)
    profile = pipeline.start(cfg)
    playback = profile.get_device().as_playback()
    playback.set_real_time(False)

    has_color = any(sp.stream_type() == rs.stream.color for sp in profile.get_streams())
    align = rs.align(rs.stream.color) if has_color else None
    last_depth_fn: int | None = None
    seen = 0
    yielded = 0

    try:
        while True:
            if playback.current_status() == rs.playback_status.stopped:
                break
            try:
                frameset = pipeline.wait_for_frames(timeout_ms=2000)
            except RuntimeError:
                break

            processed = align.process(frameset) if align is not None else frameset
            df = processed.get_depth_frame()
            cf = processed.get_color_frame() if has_color else None
            if not df or (has_color and not cf):
                continue

            dfn = int(df.get_frame_number())
            if dfn == last_depth_fn:
                continue
            last_depth_fn = dfn

            if (seen % max(1, stride)) != 0:
                seen += 1
                continue
            seen += 1

            depth_u16 = np.array(df.get_data(), dtype=np.uint16, copy=True)
            rgb_u8 = None
            if cf:
                arr = np.array(cf.get_data(), dtype=np.uint8, copy=True)
                if cf.get_profile().format() == rs.format.bgr8:
                    arr = np.ascontiguousarray(arr[:, :, ::-1])
                rgb_u8 = arr

            yield seen - 1, float(df.get_timestamp()), rgb_u8, depth_u16
            yielded += 1
            if max_frames is not None and yielded >= max_frames:
                break
    finally:
        try:
            pipeline.stop()
        except Exception:
            pass


def _build_rerun_blueprint():
    import rerun.blueprint as rrb

    left = rrb.Spatial2DView(name="RGB + Head Projections", origin="world/camera/rgb")
    mid = rrb.Spatial2DView(name="BEV Height Map", origin="bev")
    right = rrb.Spatial3DView(name="3D Tracking", origin="world")
    return rrb.Blueprint(
        rrb.Horizontal(left, mid, right, column_shares=[1.0, 0.9, 1.3]),
        collapse_panels=True,
    )


def _render_bev_image(
    bev: np.ndarray,
    tracks: list[Track],
    detector: HeadDetector,
) -> np.ndarray:
    norm = np.clip(
        (bev - detector.min_height_m) / max(1e-3, detector.max_height_m - detector.min_height_m),
        0.0,
        1.0,
    )
    gray = np.where(bev > 0, (norm * 220.0 + 35.0), 0.0).astype(np.uint8)
    color_bgr = cv2.applyColorMap(gray, cv2.COLORMAP_TURBO)
    color_bgr[bev <= 0] = (24, 24, 28)

    # Upscale BEV 3x for crisp labels, and flip vertically so +Z points UP
    scale = 3
    color_bgr = cv2.resize(
        color_bgr[::-1], (detector.nx * scale, detector.nz * scale), interpolation=cv2.INTER_NEAREST
    )
    h_img = color_bgr.shape[0]

    def world_to_bev_px(xm: float, zm: float) -> tuple[int, int]:
        px = int(((xm - detector.x_min) / detector.cell_size_m) * scale)
        pz = int(((zm - detector.z_min) / detector.cell_size_m) * scale)
        return px, h_img - 1 - pz

    for trk in tracks:
        if not trk.confirmed:
            continue
        r, g, b = track_color(trk.track_id)
        bgr = (b, g, r)
        if len(trk.history) >= 2:
            pts = np.array([world_to_bev_px(hx, hz) for hx, hz in trk.history], dtype=np.int32)
            cv2.polylines(color_bgr, [pts], False, bgr, 2, cv2.LINE_AA)
        cx, cy = world_to_bev_px(float(trk.x[0]), float(trk.x[1]))
        cv2.circle(color_bgr, (cx, cy), 8, bgr, 2, cv2.LINE_AA)
        cv2.putText(
            color_bgr,
            f"ID {trk.track_id} ({trk.height_m:.2f}m)",
            (cx + 10, cy + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            bgr,
            1,
            cv2.LINE_AA,
        )

    return cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB)


def _draw_rgb_projections(
    rgb_u8: np.ndarray,
    tracks: list[Track],
    head_boxes: list[HeadBox2D],
    intrinsics: dict[str, Any],
    R_world_from_cam: np.ndarray,
    t_world_from_cam: np.ndarray,
    portrait: bool,
) -> np.ndarray:
    img_bgr = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
    if portrait:
        img_bgr = np.ascontiguousarray(np.rot90(img_bgr, k=-1))
    H_raw, W_raw = int(intrinsics["height"]), int(intrinsics["width"])
    fx, fy = float(intrinsics["fx"]), float(intrinsics["fy"])
    ppx, ppy = float(intrinsics["ppx"]), float(intrinsics["ppy"])
    R_cam_from_world = R_world_from_cam.T
    rot_deg = 90 if portrait else 0

    for box in head_boxes:
        bx1, by1, bx2, by2 = rotate_box(box, W_raw, H_raw, rot_deg)
        cv2.rectangle(
            img_bgr,
            (int(bx1), int(by1)),
            (int(bx2), int(by2)),
            (220, 220, 220),
            1,
            cv2.LINE_AA,
        )

    for trk in tracks:
        if not trk.confirmed:
            continue
        p_head_w = np.array([float(trk.x[0]), -trk.height_m, float(trk.x[1])], dtype=np.float64)
        p_floor_w = np.array([float(trk.x[0]), 0.0, float(trk.x[1])], dtype=np.float64)
        p_head_c = R_cam_from_world @ (p_head_w - t_world_from_cam)
        p_floor_c = R_cam_from_world @ (p_floor_w - t_world_from_cam)
        if p_head_c[2] <= 0.2:
            continue

        u = fx * (p_head_c[0] / p_head_c[2]) + ppx
        v = fy * (p_head_c[1] / p_head_c[2]) + ppy
        uf = fx * (p_floor_c[0] / max(0.2, p_floor_c[2])) + ppx
        vf = fy * (p_floor_c[1] / max(0.2, p_floor_c[2])) + ppy

        if portrait:
            u, v = (H_raw - 1.0) - v, u
            uf, vf = (H_raw - 1.0) - vf, uf

        r, g, b = track_color(trk.track_id)
        bgr = (b, g, r)
        if 0 <= u < img_bgr.shape[1] and 0 <= v < img_bgr.shape[0]:
            cv2.line(img_bgr, (int(u), int(v)), (int(uf), int(vf)), bgr, 2, cv2.LINE_AA)
            cv2.circle(img_bgr, (int(u), int(v)), 10, bgr, 3, cv2.LINE_AA)
            cv2.putText(
                img_bgr,
                f"ID {trk.track_id} ({trk.height_m:.2f}m)",
                (int(u) + 12, int(v) - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                bgr,
                2,
                cv2.LINE_AA,
            )

    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="BEV head-top detection and tracking from D455f depth recordings."
    )
    parser.add_argument(
        "source",
        type=Path,
        help="Input .db3/.bag file OR unpacked directory from unpack_bag.py.",
    )
    parser.add_argument(
        "-c",
        "--calibration",
        type=Path,
        required=True,
        help="Calibration JSON produced by calibrate_floor.py.",
    )
    parser.add_argument(
        "-o",
        "--output-csv",
        type=Path,
        default=None,
        help="Output tracks CSV path (default: <source_stem>_tracks.csv).",
    )
    parser.add_argument(
        "--detector",
        choices=["rgb-pose", "rgb-yolo", "depth-yolo", "bev"],
        default="rgb-pose",
        help="Head detector backend: rgb-pose (default), rgb-yolo, depth-yolo, or bev.",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default=None,
        help="YOLO weights path (defaults to yolo26n-pose.pt for rgb-pose; required for rgb-yolo/depth-yolo).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.35,
        help="YOLO detection confidence threshold (default: 0.35).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="YOLO inference device: auto, mps, cuda, or cpu (default: auto).",
    )
    parser.add_argument(
        "--depth-input-mode",
        choices=["gray", "turbo"],
        default="gray",
        help="8-bit depth preprocessing for depth-yolo and dataset export (default: gray).",
    )
    parser.add_argument(
        "--export-yolo-dataset",
        type=Path,
        default=None,
        help="Optional directory to export upright depth PNGs + YOLO head labels for training.",
    )
    parser.add_argument(
        "--bg-margin-m",
        type=float,
        default=0.15,
        help="Foreground depth margin closer than background depth in meters (default: 0.15).",
    )
    parser.add_argument(
        "--no-bg-sub",
        action="store_true",
        help="Disable background depth subtraction even if background_depth_png is present.",
    )
    parser.add_argument(
        "--min-height-m",
        type=float,
        default=None,
        help="Minimum head height above the floor in meters (default: 0.75 for YOLO, 1.10 for bev).",
    )
    parser.add_argument(
        "--max-height-m",
        type=float,
        default=2.05,
        help="Maximum head height above the floor in meters (default: 2.05).",
    )
    parser.add_argument(
        "--roi-x",
        type=float,
        nargs=2,
        default=[-3.0, 3.0],
        metavar=("X_MIN", "X_MAX"),
        help="World X ROI bounds in meters (default: -3.0 3.0).",
    )
    parser.add_argument(
        "--wall-margin-m",
        type=float,
        default=0.12,
        help="Auto-clamp ROI inside calibrated wall_x_m by this margin; 0 disables (default: 0.12).",
    )
    parser.add_argument(
        "--roi-z",
        type=float,
        nargs=2,
        default=[0.3, 6.0],
        metavar=("Z_MIN", "Z_MAX"),
        help="World Z ROI bounds in meters (default: 0.3 6.0).",
    )
    parser.add_argument(
        "--cell-size-m",
        type=float,
        default=0.03,
        help="BEV grid cell size in meters (default: 0.03).",
    )
    parser.add_argument(
        "--depth-stride",
        type=int,
        default=2,
        help="Pixel subsample stride when back-projecting depth (default: 2).",
    )
    parser.add_argument(
        "--min-head-sep-m",
        type=float,
        default=0.38,
        help="Minimum horizontal separation between distinct heads in meters (default: 0.38).",
    )
    parser.add_argument(
        "--min-head-area-m2",
        type=float,
        default=0.012,
        help="Minimum head-cap area in m^2 to suppress single-pixel noise (default: 0.012).",
    )
    parser.add_argument(
        "--max-match-dist-m",
        type=float,
        default=0.65,
        help="Maximum track-to-detection assignment distance in meters (default: 0.65).",
    )
    parser.add_argument(
        "--min-hits",
        type=int,
        default=5,
        help="Minimum matched frames before confirming a track (default: 5).",
    )
    parser.add_argument(
        "--max-age",
        type=int,
        default=15,
        help="Missed frames before retiring a lost track (default: 15).",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=1,
        help="Process every Nth video frame (default: 1).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional cap on the number of frames to process.",
    )
    parser.add_argument(
        "--show-rerun",
        action="store_true",
        help="Open Rerun showing RGB head projections, BEV height map, and 3D tracks.",
    )
    parser.add_argument(
        "--save-rrd",
        type=Path,
        default=None,
        help="Save Rerun visualization to an .rrd file instead of spawning a live viewer.",
    )
    parser.add_argument(
        "--portrait",
        action="store_true",
        help="Rotate RGB visualization 90 degrees clockwise in Rerun.",
    )
    return parser


def _build_bg_min_full_m(
    bg_depth_u16: np.ndarray | None,
    depth_scale: float,
) -> np.ndarray | None:
    if bg_depth_u16 is None:
        return None
    bg_raw = bg_depth_u16.astype(np.float32) * float(depth_scale)
    bg_filled = np.where(bg_raw > 0.0, bg_raw, np.float32(99.0))
    bg_eroded = cv2.erode(bg_filled, np.ones((3, 3), dtype=np.uint8))
    return np.where(bg_eroded < 90.0, bg_eroded, 0.0).astype(np.float64)


def _preprocess_depth_for_export(
    depth_u16: np.ndarray,
    depth_scale: float,
    mode: str,
    d_min: float = 0.3,
    d_max: float = 6.0,
) -> np.ndarray:
    d_m = depth_u16.astype(np.float32) * float(depth_scale)
    norm = np.clip((d_m - d_min) / max(1e-3, d_max - d_min), 0.0, 1.0)
    u8 = np.where(d_m > 0.0, norm * 255.0, 0.0).astype(np.uint8)
    if mode == "turbo":
        bgr = cv2.applyColorMap(u8, cv2.COLORMAP_TURBO)
        bgr[d_m <= 0.0] = (0, 0, 0)
        return bgr
    return u8


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    cal_path = args.calibration.expanduser().resolve()
    cal = json.loads(cal_path.read_text(encoding="utf-8"))
    intrinsics = cal.get("intrinsics")
    if intrinsics is None:
        print(f"Error: calibration JSON missing 'intrinsics': {cal_path}", file=sys.stderr)
        return 1

    depth_scale = float(cal.get("depth_scale_meters_per_unit", 0.001))
    R_world_from_cam = np.array(cal["world_from_camera_rotation"], dtype=np.float64)
    t_world_from_cam = np.array(cal["world_from_camera_translation_m"], dtype=np.float64)

    bg_depth_u16: np.ndarray | None = None
    if not args.no_bg_sub and cal.get("background_depth_png"):
        bg_p = Path(cal["background_depth_png"])
        if not bg_p.is_absolute():
            bg_p = cal_path.parent / bg_p
        if bg_p.is_file():
            bg_depth_u16 = np.array(Image.open(bg_p), dtype=np.uint16)

    roi_x_min, roi_x_max = float(args.roi_x[0]), float(args.roi_x[1])
    wall_x_m = cal.get("wall_x_m")
    if wall_x_m is not None and args.wall_margin_m > 0.0:
        wx = float(wall_x_m)
        if wx > 0.0:
            roi_x_max = min(roi_x_max, wx - args.wall_margin_m)
        else:
            roi_x_min = max(roi_x_min, wx + args.wall_margin_m)

    min_height_m = (
        float(args.min_height_m)
        if args.min_height_m is not None
        else (1.10 if args.detector == "bev" else 0.75)
    )
    rotate_deg = 90 if args.portrait else 0

    det_2d: BaseHeadDetector2D | None = None
    if args.detector == "rgb-pose":
        weights = args.weights or "yolo26n-pose.pt"
        det_2d = YoloRgbPoseHeadDetector(
            weights=weights, conf=args.conf, device=args.device, rotate_deg=rotate_deg
        )
    elif args.detector in ("rgb-yolo", "depth-yolo"):
        if not args.weights:
            print(
                f"Error: --weights is required when --detector {args.detector} is used.",
                file=sys.stderr,
            )
            return 1
        det_2d = YoloBoxHeadDetector(
            weights=args.weights,
            input_mode=("rgb" if args.detector == "rgb-yolo" else "depth"),
            conf=args.conf,
            device=args.device,
            rotate_deg=rotate_deg,
            depth_scale=depth_scale,
            depth_colormap=args.depth_input_mode,
        )

    bg_min_full_m = _build_bg_min_full_m(bg_depth_u16, depth_scale) if det_2d is not None else None

    detector = HeadDetector(
        intrinsics=intrinsics,
        depth_scale=depth_scale,
        R_world_from_cam=R_world_from_cam,
        t_world_from_cam=t_world_from_cam,
        bg_depth_u16=bg_depth_u16,
        bg_margin_m=args.bg_margin_m,
        min_height_m=min_height_m,
        max_height_m=args.max_height_m,
        roi_x=(roi_x_min, roi_x_max),
        roi_z=(args.roi_z[0], args.roi_z[1]),
        cell_size_m=args.cell_size_m,
        depth_stride=args.depth_stride,
        min_head_sep_m=args.min_head_sep_m,
        min_head_area_m2=args.min_head_area_m2,
    )
    tracker = HeadTracker(
        max_match_dist_m=args.max_match_dist_m,
        min_hits=args.min_hits,
        max_age=args.max_age,
    )

    export_dir: Path | None = None
    if args.export_yolo_dataset is not None:
        export_dir = args.export_yolo_dataset.expanduser().resolve()
        (export_dir / "images").mkdir(parents=True, exist_ok=True)
        (export_dir / "labels").mkdir(parents=True, exist_ok=True)
        (export_dir / "classes.txt").write_text("head\n", encoding="utf-8")

    use_rerun = args.show_rerun or (args.save_rrd is not None)
    rr_mod = None
    if use_rerun:
        import rerun as rr

        rr_mod = rr
        bp = _build_rerun_blueprint()
        rr.init("d455f_head_tracking")
        if args.save_rrd is not None:
            rrd_p = args.save_rrd.expanduser().resolve()
            rrd_p.parent.mkdir(parents=True, exist_ok=True)
            rr.save(str(rrd_p), default_blueprint=bp)
        else:
            rr.spawn(default_blueprint=bp)

        rr.log("world", rr.ViewCoordinates.RDF, static=True)
        strips: list[list[list[float]]] = []
        for x_val in np.linspace(args.roi_x[0], args.roi_x[1], 7):
            strips.append([[float(x_val), 0.0, args.roi_z[0]], [float(x_val), 0.0, args.roi_z[1]]])
        for z_val in np.linspace(args.roi_z[0], args.roi_z[1], 7):
            strips.append([[args.roi_x[0], 0.0, float(z_val)], [args.roi_x[1], 0.0, float(z_val)]])
        rr.log("world/floor_grid", rr.LineStrips3D(strips, colors=[[90, 140, 90]]), static=True)

    src_resolved = args.source.expanduser().resolve()
    out_csv = (
        args.output_csv.expanduser().resolve()
        if args.output_csv is not None
        else src_resolved.parent / f"{src_resolved.stem}_tracks.csv"
    )
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    t0_ms: float | None = None
    prev_ts_ms: float | None = None
    processed_frames = 0
    track_stats: dict[int, list[float]] = {}

    with out_csv.open("w", newline="") as f_csv:
        writer = csv.writer(f_csv)
        writer.writerow(
            [
                "frame_idx",
                "timestamp_ms",
                "rel_time_s",
                "track_id",
                "x_m",
                "z_m",
                "height_m",
                "vx_m_s",
                "vz_m_s",
                "confirmed",
            ]
        )

        for frame_idx, ts_ms, rgb_u8, depth_u16 in iter_frames(
            src_resolved, args.stride, args.max_frames
        ):
            if t0_ms is None:
                t0_ms = ts_ms
            dt = 1.0 / 30.0
            if prev_ts_ms is not None and ts_ms > prev_ts_ms:
                dt = min(0.5, (ts_ms - prev_ts_ms) / 1000.0)
            prev_ts_ms = ts_ms
            rel_s = max(0.0, (ts_ms - t0_ms) / 1000.0)

            head_boxes: list[HeadBox2D] = []
            if det_2d is not None:
                raw_boxes = det_2d.detect(rgb_u8, depth_u16)
                lifted = lift_head_boxes_to_3d(
                    raw_boxes,
                    depth_u16,
                    intrinsics,
                    depth_scale,
                    R_world_from_cam,
                    t_world_from_cam,
                    bg_min_full_m,
                    args.bg_margin_m,
                    min_height_m,
                    args.max_height_m,
                    (roi_x_min, roi_x_max),
                    (args.roi_z[0], args.roi_z[1]),
                )
                detections = [(x_m, z_m, h_m) for x_m, z_m, h_m, _ in lifted]
                head_boxes = [box for _, _, _, box in lifted]
                if use_rerun or export_dir is not None:
                    bev, pts_fg, _ = detector.compute_bev(depth_u16)
                else:
                    bev = np.zeros((detector.nz, detector.nx), dtype=np.float32)
                    pts_fg = np.empty((0, 3), dtype=np.float64)
            else:
                detections, bev, pts_fg = detector.detect(depth_u16)

            if export_dir is not None:
                raw_h, raw_w = depth_u16.shape[:2]
                dep_rot = rotate_image(depth_u16, rotate_deg)
                dep_vis = _preprocess_depth_for_export(dep_rot, depth_scale, args.depth_input_mode)
                exp_h, exp_w = dep_vis.shape[:2]
                stem = f"{frame_idx:06d}"
                cv2.imwrite(str(export_dir / "images" / f"{stem}.png"), dep_vis)
                lbl_lines: list[str] = []
                for box in head_boxes:
                    bx1, by1, bx2, by2 = rotate_box(box, raw_w, raw_h, rotate_deg)
                    cx = ((bx1 + bx2) * 0.5) / exp_w
                    cy = ((by1 + by2) * 0.5) / exp_h
                    bw = max(1.0, bx2 - bx1) / exp_w
                    bh = max(1.0, by2 - by1) / exp_h
                    lbl_lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                (export_dir / "labels" / f"{stem}.txt").write_text(
                    "\n".join(lbl_lines) + ("\n" if lbl_lines else ""), encoding="utf-8"
                )

            active_tracks = tracker.step(detections, dt)

            for trk in active_tracks:
                writer.writerow(
                    [
                        frame_idx,
                        f"{ts_ms:.6f}",
                        f"{rel_s:.6f}",
                        trk.track_id,
                        f"{trk.x[0]:.4f}",
                        f"{trk.x[1]:.4f}",
                        f"{trk.height_m:.4f}",
                        f"{trk.x[2]:.4f}",
                        f"{trk.x[3]:.4f}",
                        int(trk.confirmed),
                    ]
                )
                if trk.confirmed:
                    track_stats.setdefault(trk.track_id, []).append(trk.height_m)

            if use_rerun and rr_mod is not None:
                rr_mod.set_time("time", duration=rel_s)
                if rgb_u8 is not None:
                    rgb_vis = _draw_rgb_projections(
                        rgb_u8,
                        active_tracks,
                        head_boxes,
                        intrinsics,
                        R_world_from_cam,
                        t_world_from_cam,
                        args.portrait,
                    )
                    rr_mod.log("world/camera/rgb", rr_mod.Image(rgb_vis))

                bev_vis = _render_bev_image(bev, active_tracks, detector)
                rr_mod.log("bev", rr_mod.Image(bev_vis))

                if pts_fg.shape[0] > 0:
                    pts_vis = pts_fg[::4] if pts_fg.shape[0] > 4000 else pts_fg
                    rr_mod.log(
                        "world/foreground_points",
                        rr_mod.Points3D(pts_vis, radii=0.015, colors=[150, 180, 210]),
                    )
                else:
                    rr_mod.log("world/foreground_points", rr_mod.Points3D([]))

                confirmed_active = [t for t in active_tracks if t.confirmed]
                if confirmed_active:
                    head_pts = [[float(t.x[0]), -t.height_m, float(t.x[1])] for t in confirmed_active]
                    head_cols = [list(track_color(t.track_id)) for t in confirmed_active]
                    head_labels = [f"ID {t.track_id} ({t.height_m:.2f}m)" for t in confirmed_active]
                    drop_lines = [
                        [[float(t.x[0]), -t.height_m, float(t.x[1])], [float(t.x[0]), 0.0, float(t.x[1])]]
                        for t in confirmed_active
                    ]
                    trails = [
                        [[hx, -0.02, hz] for hx, hz in t.history]
                        for t in confirmed_active
                        if len(t.history) >= 2
                    ]
                    trail_cols = [
                        list(track_color(t.track_id))
                        for t in confirmed_active
                        if len(t.history) >= 2
                    ]
                    rr_mod.log(
                        "world/heads",
                        rr_mod.Points3D(head_pts, radii=0.08, colors=head_cols, labels=head_labels),
                    )
                    rr_mod.log(
                        "world/head_drops",
                        rr_mod.LineStrips3D(drop_lines, colors=head_cols),
                    )
                    if trails:
                        rr_mod.log(
                            "world/trails",
                            rr_mod.LineStrips3D(trails, colors=trail_cols),
                        )
                else:
                    rr_mod.log("world/heads", rr_mod.Points3D([]))
                    rr_mod.log("world/head_drops", rr_mod.LineStrips3D([]))

            processed_frames += 1
            if processed_frames % 100 == 0:
                print(
                    f"  processed {processed_frames} frames "
                    f"(confirmed tracks so far: {len(tracker.confirmed_ids)})..."
                )

    if use_rerun and rr_mod is not None:
        rr_mod.disconnect()

    print(f"=== Head Tracking Summary ({args.detector}) ===")
    print(f"Processed frames : {processed_frames}")
    print(f"Background sub   : {'enabled' if bg_depth_u16 is not None else 'disabled'}")
    print(f"Confirmed tracks : {len(tracker.confirmed_ids)}")
    for tid in sorted(track_stats.keys()):
        hs = track_stats[tid]
        print(f"  Track ID {tid}: {len(hs)} frames, mean head height = {np.mean(hs):.3f} m")
    print(f"Saved tracks CSV : {out_csv}")
    if export_dir is not None:
        print(f"Exported YOLO ds : {export_dir}")
    if args.save_rrd is not None:
        print(f"Saved Rerun RRD  : {args.save_rrd.expanduser().resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
