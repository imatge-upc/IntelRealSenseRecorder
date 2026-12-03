"""Pluggable 2D head-detector backends and 3D depth lifting utilities.

Designed so switching from the temporary RGB head detector (`rgb-pose` /
`rgb-yolo`) to a custom depth-only YOLO head detector (`depth-yolo`) requires
only changing CLI flags (`--detector depth-yolo --weights your_model.pt`) or
customizing `YoloBoxHeadDetector.preprocess_depth()`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Literal

import cv2
import numpy as np


@dataclass(frozen=True)
class HeadBox2D:
    """2D head bounding box in raw (unrotated) aligned sensor pixel coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float


def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def rotate_image(arr: np.ndarray, rotate_deg: int) -> np.ndarray:
    """Rotate a 2D or HxWxC image clockwise by 0, 90, 180, or 270 degrees."""
    if rotate_deg == 0:
        return arr
    if rotate_deg == 90:
        return np.ascontiguousarray(np.rot90(arr, k=-1))
    if rotate_deg == 180:
        return np.ascontiguousarray(np.rot90(arr, k=2))
    if rotate_deg == 270:
        return np.ascontiguousarray(np.rot90(arr, k=1))
    raise ValueError(f"Unsupported rotation angle: {rotate_deg}")


def rotate_box(
    box: HeadBox2D,
    raw_w: int,
    raw_h: int,
    rotate_deg: int,
) -> tuple[float, float, float, float]:
    """Map a HeadBox2D from raw sensor coords into rotated display/export coords."""
    x1, y1, x2, y2 = box.x1, box.y1, box.x2, box.y2
    if rotate_deg == 0:
        return x1, y1, x2, y2
    if rotate_deg == 90:
        return (raw_h - 1.0) - y2, x1, (raw_h - 1.0) - y1, x2
    if rotate_deg == 180:
        return (raw_w - 1.0) - x2, (raw_h - 1.0) - y2, (raw_w - 1.0) - x1, (raw_h - 1.0) - y1
    if rotate_deg == 270:
        return y1, (raw_w - 1.0) - x2, y2, (raw_w - 1.0) - x1
    raise ValueError(f"Unsupported rotation angle: {rotate_deg}")


def unrotate_box(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    raw_w: int,
    raw_h: int,
    rotate_deg: int,
    confidence: float,
) -> HeadBox2D:
    """Map a 2D box from rotated inference coords back to raw sensor coords."""
    if rotate_deg == 0:
        rx1, ry1, rx2, ry2 = x1, y1, x2, y2
    elif rotate_deg == 90:
        rx1, ry1, rx2, ry2 = y1, (raw_h - 1.0) - x2, y2, (raw_h - 1.0) - x1
    elif rotate_deg == 180:
        rx1, ry1, rx2, ry2 = (
            (raw_w - 1.0) - x2,
            (raw_h - 1.0) - y2,
            (raw_w - 1.0) - x1,
            (raw_h - 1.0) - y1,
        )
    elif rotate_deg == 270:
        rx1, ry1, rx2, ry2 = (raw_w - 1.0) - y2, x1, (raw_w - 1.0) - y1, x2
    else:
        raise ValueError(f"Unsupported rotation angle: {rotate_deg}")

    rx1 = float(np.clip(rx1, 0.0, raw_w - 1.0))
    rx2 = float(np.clip(rx2, 0.0, raw_w - 1.0))
    ry1 = float(np.clip(ry1, 0.0, raw_h - 1.0))
    ry2 = float(np.clip(ry2, 0.0, raw_h - 1.0))
    return HeadBox2D(
        x1=min(rx1, rx2),
        y1=min(ry1, ry2),
        x2=max(rx1, rx2),
        y2=max(ry1, ry2),
        confidence=float(confidence),
    )


class BaseHeadDetector2D(ABC):
    """Common interface for RGB and Depth 2D head detectors."""

    @abstractmethod
    def detect(
        self,
        rgb_u8: np.ndarray | None,
        depth_u16: np.ndarray,
    ) -> list[HeadBox2D]:
        """Return detected HeadBox2D instances in raw aligned sensor coordinates."""


class YoloRgbPoseHeadDetector(BaseHeadDetector2D):
    """Temporary RGB head detector using Ultralytics YOLO-pose person + head keypoints.

    Derives a tight head bounding box from nose/eyes/ears (or top of person box
    when facing directly away). Replace with YoloBoxHeadDetector(input_mode='depth')
    once your depth-only head detector weights are trained.
    """

    def __init__(
        self,
        weights: str = "yolo26n-pose.pt",
        conf: float = 0.35,
        device: str = "auto",
        rotate_deg: int = 0,
    ) -> None:
        from ultralytics import YOLO

        self.model = YOLO(weights)
        self.conf = conf
        self.device = resolve_device(device)
        self.rotate_deg = rotate_deg

    def detect(
        self,
        rgb_u8: np.ndarray | None,
        depth_u16: np.ndarray,
    ) -> list[HeadBox2D]:
        if rgb_u8 is None:
            raise RuntimeError("YoloRgbPoseHeadDetector requires RGB frames.")

        raw_h, raw_w = rgb_u8.shape[:2]
        rgb_rot = rotate_image(rgb_u8, self.rotate_deg)
        rot_h, rot_w = rgb_rot.shape[:2]
        bgr_rot = cv2.cvtColor(rgb_rot, cv2.COLOR_RGB2BGR)

        results = self.model.predict(
            bgr_rot, conf=self.conf, verbose=False, device=self.device
        )
        if not results:
            return []

        res = results[0]
        if res.boxes is None or len(res.boxes) == 0:
            return []

        boxes_xyxy = res.boxes.xyxy.cpu().numpy()
        boxes_conf = res.boxes.conf.cpu().numpy()
        kps_xy = res.keypoints.xy.cpu().numpy() if res.keypoints is not None else None
        kps_conf = (
            res.keypoints.conf.cpu().numpy()
            if res.keypoints is not None and res.keypoints.conf is not None
            else None
        )

        head_boxes: list[HeadBox2D] = []
        for idx, (pbox, pconf) in enumerate(zip(boxes_xyxy, boxes_conf)):
            px1, py1, px2, py2 = [float(v) for v in pbox]
            pw = max(1.0, px2 - px1)
            ph = max(1.0, py2 - py1)

            hx1, hy1, hx2, hy2 = self._extract_head_from_person(
                px1,
                py1,
                px2,
                py2,
                pw,
                ph,
                rot_w,
                rot_h,
                None if kps_xy is None else kps_xy[idx],
                None if kps_conf is None else kps_conf[idx],
            )
            head_boxes.append(
                unrotate_box(
                    hx1, hy1, hx2, hy2, raw_w, raw_h, self.rotate_deg, float(pconf)
                )
            )

        return head_boxes

    @staticmethod
    def _extract_head_from_person(
        px1: float,
        py1: float,
        px2: float,
        py2: float,
        pw: float,
        ph: float,
        img_w: int,
        img_h: int,
        kp_xy: np.ndarray | None,
        kp_conf: np.ndarray | None,
    ) -> tuple[float, float, float, float]:
        if kp_xy is not None and kp_conf is not None and len(kp_xy) >= 7:
            head_mask = (kp_conf[:5] >= 0.25) & (kp_xy[:5, 0] > 0) & (kp_xy[:5, 1] > 0)
            vis_head = kp_xy[:5][head_mask]
            sh_mask = (kp_conf[5:7] >= 0.25) & (kp_xy[5:7, 0] > 0) & (kp_xy[5:7, 1] > 0)
            vis_sh = kp_xy[5:7][sh_mask]

            if len(vis_head) >= 2:
                cx = float(np.mean(vis_head[:, 0]))
                hy = float(np.mean(vis_head[:, 1]))
                span = float(
                    max(
                        np.ptp(vis_head[:, 0]),
                        np.ptp(vis_head[:, 1]),
                    )
                )
                neck_span = 0.0
                if len(vis_sh) >= 1:
                    sh_y = float(np.mean(vis_sh[:, 1]))
                    neck_span = max(0.0, (sh_y - hy) * 1.35)
                side = max(span * 1.9, neck_span, 0.17 * ph, 24.0)
                # Face keypoints sit slightly below the crown; shift center upward slightly.
                cy = hy - 0.12 * side
                hx1 = max(0.0, max(px1 - 0.05 * pw, cx - side * 0.5))
                hx2 = min(img_w - 1.0, min(px2 + 0.05 * pw, cx + side * 0.5))
                hy1 = max(0.0, max(py1 - 0.04 * ph, cy - side * 0.5))
                hy2 = min(img_h - 1.0, min(py2, cy + side * 0.5))
                if hx2 - hx1 >= 10.0 and hy2 - hy1 >= 10.0:
                    return hx1, hy1, hx2, hy2

            if len(vis_head) == 1:
                cx, hy = float(vis_head[0, 0]), float(vis_head[0, 1])
                side = max(0.20 * ph, 26.0)
                cy = hy - 0.10 * side
                return (
                    max(0.0, cx - side * 0.5),
                    max(0.0, cy - side * 0.5),
                    min(img_w - 1.0, cx + side * 0.5),
                    min(img_h - 1.0, cy + side * 0.5),
                )

        # Fallback when facial keypoints are occluded (e.g. person facing directly away):
        # top crown region of the person bounding box.
        side = float(np.clip(0.24 * ph, 24.0, pw))
        cx = 0.5 * (px1 + px2)
        return (
            max(0.0, cx - side * 0.5),
            max(0.0, py1),
            min(img_w - 1.0, cx + side * 0.5),
            min(img_h - 1.0, py1 + side),
        )


class YoloBoxHeadDetector(BaseHeadDetector2D):
    """Drop-in YOLO detector for custom head-box models (RGB or Depth-only).

    To use your trained depth-only YOLOv26 head detector:
      1. Pass `--detector depth-yolo --weights path/to/your_yolo26_heads.pt`
      2. If your model was trained with a specific depth normalization/colormap,
         adjust `preprocess_depth()` below to match it.
    """

    def __init__(
        self,
        weights: str,
        input_mode: Literal["rgb", "depth"] = "depth",
        conf: float = 0.35,
        device: str = "auto",
        rotate_deg: int = 0,
        class_ids: list[int] | None = None,
        depth_scale: float = 0.001,
        depth_clip_m: tuple[float, float] = (0.3, 6.0),
        depth_colormap: Literal["gray", "turbo"] = "gray",
    ) -> None:
        from ultralytics import YOLO

        self.model = YOLO(weights)
        self.input_mode = input_mode
        self.conf = conf
        self.device = resolve_device(device)
        self.rotate_deg = rotate_deg
        self.class_ids = set(class_ids) if class_ids is not None else None
        self.depth_scale = depth_scale
        self.depth_clip_m = depth_clip_m
        self.depth_colormap = depth_colormap

    def preprocess_depth(self, depth_u16: np.ndarray) -> np.ndarray:
        """Convert 16-bit depth into a 3-channel uint8 BGR image for YOLO inference."""
        d_m = depth_u16.astype(np.float32) * float(self.depth_scale)
        d_min, d_max = float(self.depth_clip_m[0]), float(self.depth_clip_m[1])
        norm = np.clip((d_m - d_min) / max(1e-3, d_max - d_min), 0.0, 1.0)
        u8 = np.where(d_m > 0.0, (norm * 255.0), 0.0).astype(np.uint8)
        if self.depth_colormap == "turbo":
            bgr = cv2.applyColorMap(u8, cv2.COLORMAP_TURBO)
            bgr[d_m <= 0.0] = (0, 0, 0)
            return bgr
        return cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR)

    def detect(
        self,
        rgb_u8: np.ndarray | None,
        depth_u16: np.ndarray,
    ) -> list[HeadBox2D]:
        if self.input_mode == "rgb":
            if rgb_u8 is None:
                raise RuntimeError("YoloBoxHeadDetector(input_mode='rgb') requires RGB frames.")
            raw_h, raw_w = rgb_u8.shape[:2]
            img_bgr = cv2.cvtColor(rotate_image(rgb_u8, self.rotate_deg), cv2.COLOR_RGB2BGR)
        else:
            raw_h, raw_w = depth_u16.shape[:2]
            img_bgr = self.preprocess_depth(rotate_image(depth_u16, self.rotate_deg))

        results = self.model.predict(
            img_bgr, conf=self.conf, verbose=False, device=self.device
        )
        if not results:
            return []
        res = results[0]
        if res.boxes is None or len(res.boxes) == 0:
            return []

        xyxy = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        clss = res.boxes.cls.cpu().numpy().astype(int)

        out: list[HeadBox2D] = []
        for box, c, cls_id in zip(xyxy, confs, clss):
            if self.class_ids is not None and int(cls_id) not in self.class_ids:
                continue
            out.append(
                unrotate_box(
                    float(box[0]),
                    float(box[1]),
                    float(box[2]),
                    float(box[3]),
                    raw_w,
                    raw_h,
                    self.rotate_deg,
                    float(c),
                )
            )
        return out


def lift_head_boxes_to_3d(
    boxes: list[HeadBox2D],
    depth_u16: np.ndarray,
    intrinsics: dict[str, Any],
    depth_scale: float,
    R_world_from_cam: np.ndarray,
    t_world_from_cam: np.ndarray,
    bg_min_full_m: np.ndarray | None,
    bg_margin_m: float,
    min_height_m: float,
    max_height_m: float,
    roi_x: tuple[float, float],
    roi_z: tuple[float, float],
) -> list[tuple[float, float, float, HeadBox2D]]:
    """Lift 2D head boxes into calibrated 3D world coords (x_m, z_m, height_m, box)."""
    h_img, w_img = depth_u16.shape[:2]
    fx, fy = float(intrinsics["fx"]), float(intrinsics["fy"])
    ppx, ppy = float(intrinsics["ppx"]), float(intrinsics["ppy"])
    R = np.asarray(R_world_from_cam, dtype=np.float64)
    t = np.asarray(t_world_from_cam, dtype=np.float64)

    lifted: list[tuple[float, float, float, HeadBox2D]] = []
    for box in boxes:
        bw = box.x2 - box.x1
        bh = box.y2 - box.y1
        if bw < 4.0 or bh < 4.0:
            continue

        # Shrink by 20% per side to sample the head interior rather than background edges.
        margin_x = 0.20 * bw if bw >= 12.0 else 0.0
        margin_y = 0.20 * bh if bh >= 12.0 else 0.0
        x1 = max(0, int(np.floor(box.x1 + margin_x)))
        x2 = min(w_img, int(np.ceil(box.x2 - margin_x)))
        y1 = max(0, int(np.floor(box.y1 + margin_y)))
        y2 = min(h_img, int(np.ceil(box.y2 - margin_y)))
        if x2 <= x1 or y2 <= y1:
            continue

        crop_d = depth_u16[y1:y2, x1:x2].astype(np.float64) * depth_scale
        valid = (crop_d > 0.25) & (crop_d < 9.0)
        if int(np.count_nonzero(valid)) < 8:
            continue

        if bg_min_full_m is not None and bg_min_full_m.shape == (h_img, w_img):
            crop_bg = bg_min_full_m[y1:y2, x1:x2]
            margin = np.maximum(bg_margin_m, 0.05 * crop_bg)
            fg = valid & ((crop_bg <= 0.0) | (crop_d < (crop_bg - margin)))
            if int(np.count_nonzero(fg)) >= 8:
                valid = fg

        d_vals = crop_d[valid]
        # Keep only the closest surface cluster (the head itself) so wall/floor
        # pixels peeking behind the head box are excluded.
        d_near = float(np.percentile(d_vals, 20))
        head_mask = valid & (crop_d <= d_near + 0.25)
        ys_rel, xs_rel = np.nonzero(head_mask)
        if len(xs_rel) < 5:
            continue

        z_c = crop_d[ys_rel, xs_rel]
        u = xs_rel.astype(np.float64) + x1
        v = ys_rel.astype(np.float64) + y1
        x_c = (u - ppx) * z_c / fx
        y_c = (v - ppy) * z_c / fy
        pts_cam = np.stack([x_c, y_c, z_c], axis=-1)
        pts_w = pts_cam @ R.T + t

        x_m = float(np.median(pts_w[:, 0]))
        z_m = float(np.median(pts_w[:, 2]))
        height_m = float(np.percentile(-pts_w[:, 1], 90))

        if not (min_height_m <= height_m <= max_height_m):
            continue
        if not (roi_x[0] <= x_m < roi_x[1] and roi_z[0] <= z_m < roi_z[1]):
            continue

        lifted.append((x_m, z_m, height_m, box))

    return lifted
