#!/usr/bin/env python3
"""Offline SAM 3 auto-labeling pipeline for RGB-D unpacked recordings.

Reads an unpacked directory produced by `unpack_bag.py` (`rgb/`, `depth/`,
`frames.csv`, `metadata.json`) and optional `floor_calibration.json`, runs
SAM 3 text-prompted segmentation on the aligned RGB frames, filters candidate
head masks using 3D depth geometry (coverage, physical metric size, and height
above the calibrated floor), and exports an upright depth YOLO dataset ready
to train a depth-only head detector (e.g., YOLOv26).

Designed for headless Linux Slurm GPU clusters:
  - Zero `pyrealsense2` dependency
  - Supports both Ultralytics SAM 3 (`sam3.pt`) and official Meta `sam3`
  - Chunked temporal inference with overlap warmup to bound VRAM on 24 GB GPUs
  - Native Slurm array sharding (`--slurm-array`) for multi-GPU parallelism
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import tempfile
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Sequence

import cv2
import numpy as np


@dataclass(frozen=True)
class FrameEntry:
    """Metadata and file paths for one unpacked aligned RGB-D frameset."""

    frame_idx: int
    rgb_path: Path
    depth_path: Path
    rel_time_s: float


@dataclass(frozen=True)
class CalibrationData:
    """Camera intrinsics, depth scale, and optional floor-leveled pose."""

    fx: float
    fy: float
    ppx: float
    ppy: float
    depth_scale: float
    R_world_from_cam: np.ndarray | None
    t_world_from_cam: np.ndarray | None
    wall_x_m: float | None


@dataclass
class RawMaskDet:
    """Raw SAM 3 mask detection in upright (post-rotation) coordinates."""

    mask: np.ndarray  # boolean (H_rot, W_rot)
    score: float
    track_id: int | None = None


@dataclass
class EvaluatedDet:
    """Depth-validated (or rejected) head detection in upright coordinates."""

    box_xyxy: tuple[int, int, int, int]
    score: float
    track_id: int | None
    kept: bool
    reject_reason: str | None
    depth_m: float | None
    height_m: float | None
    phys_w_m: float | None
    phys_h_m: float | None
    coverage: float
    mask_rot: np.ndarray


@dataclass(frozen=True)
class FilterConfig:
    """Thresholds for cleaning masks and rejecting invalid 3D head candidates."""

    min_mask_pixels: int = 150
    min_depth_m: float = 0.4
    max_depth_m: float = 7.0
    min_depth_coverage: float = 0.40
    min_head_size_m: float = 0.10
    max_head_size_m: float = 0.42
    min_height_m: float = 0.65
    max_height_m: float = 2.15
    wall_margin_m: float | None = None


def rotate_image(img: np.ndarray, rotate_deg: int) -> np.ndarray:
    """Rotate an image clockwise by 0, 90, 180, or 270 degrees."""
    if rotate_deg == 0:
        return img.copy()
    if rotate_deg == 90:
        return np.ascontiguousarray(np.rot90(img, k=-1))
    if rotate_deg == 180:
        return np.ascontiguousarray(np.rot90(img, k=2))
    if rotate_deg == 270:
        return np.ascontiguousarray(np.rot90(img, k=1))
    raise ValueError(f"Unsupported rotation angle: {rotate_deg}")


def unrotate_mask(mask_rot: np.ndarray, rotate_deg: int) -> np.ndarray:
    """Map an upright boolean mask back to raw sensor coordinates."""
    if rotate_deg == 0:
        return np.ascontiguousarray(mask_rot.astype(bool, copy=False))
    if rotate_deg == 90:
        return np.ascontiguousarray(np.rot90(mask_rot, k=1).astype(bool, copy=False))
    if rotate_deg == 180:
        return np.ascontiguousarray(np.rot90(mask_rot, k=2).astype(bool, copy=False))
    if rotate_deg == 270:
        return np.ascontiguousarray(np.rot90(mask_rot, k=-1).astype(bool, copy=False))
    raise ValueError(f"Unsupported rotation angle: {rotate_deg}")


def encode_depth_image(
    depth_u16_rot: np.ndarray,
    depth_scale: float,
    depth_mode: Literal["gray", "turbo", "raw16"],
    depth_clip_m: tuple[float, float],
) -> np.ndarray:
    """Convert upright 16-bit depth into PNG-ready image matching YOLO training/inference."""
    if depth_mode == "raw16":
        return np.ascontiguousarray(depth_u16_rot.astype(np.uint16, copy=False))

    d_m = depth_u16_rot.astype(np.float32) * float(depth_scale)
    d_min, d_max = float(depth_clip_m[0]), float(depth_clip_m[1])
    norm = np.clip((d_m - d_min) / max(1e-3, d_max - d_min), 0.0, 1.0)
    u8 = np.where(d_m > 0.0, norm * 255.0, 0.0).astype(np.uint8)

    if depth_mode == "turbo":
        bgr = cv2.applyColorMap(u8, cv2.COLORMAP_TURBO)
        bgr[d_m <= 0.0] = (0, 0, 0)
        return bgr
    if depth_mode == "gray":
        return cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR)
    raise ValueError(f"Unsupported depth_mode: {depth_mode}")


def load_unpacked_frames(unpacked_dir: Path) -> list[FrameEntry]:
    """Load aligned RGB + Depth frame list from an unpacked recording directory."""
    frames_csv = unpacked_dir / "frames.csv"
    entries: list[FrameEntry] = []

    if frames_csv.is_file():
        with frames_csv.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rgb_rel = (row.get("rgb_file") or "").strip()
                depth_rel = (row.get("depth_file") or "").strip()
                if not rgb_rel or not depth_rel:
                    continue
                rgb_path = unpacked_dir / rgb_rel
                depth_path = unpacked_dir / depth_rel
                if not (rgb_path.is_file() and depth_path.is_file()):
                    continue
                frame_idx = int(row["frame_idx"])
                rel_time_s = float(row.get("rel_time_s") or 0.0)
                entries.append(
                    FrameEntry(
                        frame_idx=frame_idx,
                        rgb_path=rgb_path,
                        depth_path=depth_path,
                        rel_time_s=rel_time_s,
                    )
                )
        if entries:
            return entries

    # Fallback: pair sorted files in rgb/ and depth/ by matching filename stem.
    rgb_dir = unpacked_dir / "rgb"
    depth_dir = unpacked_dir / "depth"
    if not (rgb_dir.is_dir() and depth_dir.is_dir()):
        raise FileNotFoundError(
            f"Could not find frames.csv or both rgb/ and depth/ in {unpacked_dir}"
        )

    depth_by_stem = {
        p.stem: p for p in sorted(depth_dir.iterdir()) if p.suffix.lower() == ".png"
    }
    for idx, rgb_path in enumerate(sorted(rgb_dir.iterdir())):
        if rgb_path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
            continue
        depth_path = depth_by_stem.get(rgb_path.stem)
        if depth_path is None:
            continue
        frame_idx = int(rgb_path.stem) if rgb_path.stem.isdigit() else idx
        entries.append(
            FrameEntry(
                frame_idx=frame_idx,
                rgb_path=rgb_path,
                depth_path=depth_path,
                rel_time_s=0.0,
            )
        )

    if not entries:
        raise RuntimeError(f"No paired RGB/Depth frames found in {unpacked_dir}")
    return entries


def load_calibration(
    unpacked_dir: Path,
    calib_path: Path | None,
    camera_height_override_m: float | None = None,
) -> CalibrationData:
    """Load camera intrinsics, depth scale, and optional world_from_camera pose."""
    meta_path = unpacked_dir / "metadata.json"
    meta: dict[str, Any] = (
        json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    )

    if calib_path is not None:
        cal = json.loads(calib_path.read_text(encoding="utf-8"))
        intr = cal["intrinsics"]
        depth_scale = float(
            cal.get(
                "depth_scale_meters_per_unit",
                meta.get("depth_scale_meters_per_unit", 0.001),
            )
        )
        R_raw = cal.get("world_from_camera_rotation")
        t_raw = cal.get("world_from_camera_translation_m")
        R = np.asarray(R_raw, dtype=np.float64) if R_raw is not None else None
        t = np.asarray(t_raw, dtype=np.float64) if t_raw is not None else None
        if camera_height_override_m is not None and R is not None:
            t = np.array([0.0, -float(camera_height_override_m), 0.0], dtype=np.float64)
        wall_x_m = float(cal["wall_x_m"]) if cal.get("wall_x_m") is not None else None
        return CalibrationData(
            fx=float(intr["fx"]),
            fy=float(intr["fy"]),
            ppx=float(intr["ppx"]),
            ppy=float(intr["ppy"]),
            depth_scale=depth_scale,
            R_world_from_cam=R,
            t_world_from_cam=t,
            wall_x_m=wall_x_m,
        )

    if not meta:
        raise FileNotFoundError(
            f"Neither --calibration nor {meta_path} found; intrinsics are required."
        )

    intr_block = meta.get("intrinsics", {})
    intr = intr_block.get("depth_aligned") or intr_block.get("color")
    if intr is None:
        raise KeyError(f"Missing intrinsics.depth_aligned or intrinsics.color in {meta_path}")

    depth_scale = float(meta.get("depth_scale_meters_per_unit", 0.001))
    imu_block = meta.get("imu_leveling") or {}
    R_raw = imu_block.get("world_from_camera_rotation")
    R = np.asarray(R_raw, dtype=np.float64) if R_raw is not None else None
    t = (
        np.array([0.0, -float(camera_height_override_m), 0.0], dtype=np.float64)
        if (R is not None and camera_height_override_m is not None)
        else None
    )
    return CalibrationData(
        fx=float(intr["fx"]),
        fy=float(intr["fy"]),
        ppx=float(intr["ppx"]),
        ppy=float(intr["ppy"]),
        depth_scale=depth_scale,
        R_world_from_cam=R,
        t_world_from_cam=t,
        wall_x_m=None,
    )


def build_chunks(
    num_frames: int,
    chunk_size: int,
    chunk_overlap: int,
) -> list[tuple[int, int, int]]:
    """Split frame indices into overlapping temporal chunks for bounded-VRAM inference.

    Returns a list of `(infer_start, emit_start, emit_end)` index tuples into the
    already-strided frame sequence. Overlap frames preceding `emit_start` warm up
    SAM 3's temporal masklet confirmation without emitting duplicate outputs.
    """
    if num_frames <= 0:
        return []
    if chunk_size <= 0:
        return [(0, 0, num_frames)]

    overlap = max(0, chunk_overlap)
    chunks: list[tuple[int, int, int]] = []
    emit_start = 0
    while emit_start < num_frames:
        emit_end = min(emit_start + chunk_size, num_frames)
        infer_start = 0 if emit_start == 0 else max(0, emit_start - overlap)
        chunks.append((infer_start, emit_start, emit_end))
        emit_start = emit_end
    return chunks


def resolve_worker_slice(
    total_chunks: int,
    slurm_array: bool,
    worker_id: int | None,
    num_workers: int | None,
    chunk_index: int | None,
) -> tuple[int, int, list[int]]:
    """Determine `(resolved_worker_id, resolved_num_workers, assigned_chunk_indices)`."""
    if chunk_index is not None:
        if chunk_index < 0 or chunk_index >= total_chunks:
            raise ValueError(
                f"--chunk-index {chunk_index} out of range [0, {total_chunks - 1}]"
            )
        return chunk_index, total_chunks, [chunk_index]

    w_id = worker_id
    n_workers = num_workers

    if slurm_array:
        env_id = os.environ.get("SLURM_ARRAY_TASK_ID")
        env_count = os.environ.get("SLURM_ARRAY_TASK_COUNT")
        env_min = os.environ.get("SLURM_ARRAY_TASK_MIN")
        env_max = os.environ.get("SLURM_ARRAY_TASK_MAX")
        if env_id is None:
            raise RuntimeError(
                "--slurm-array was set, but SLURM_ARRAY_TASK_ID is not defined in the environment."
            )
        raw_id = int(env_id)
        min_id = int(env_min) if env_min is not None else 0
        if w_id is None:
            w_id = raw_id - min_id
        if n_workers is None:
            if env_count is not None:
                n_workers = int(env_count)
            elif env_max is not None:
                n_workers = int(env_max) - min_id + 1
            else:
                raise RuntimeError(
                    "SLURM_ARRAY_TASK_COUNT / SLURM_ARRAY_TASK_MAX not found; pass --num-workers."
                )

    resolved_w = 0 if w_id is None else int(w_id)
    resolved_n = 1 if n_workers is None else int(n_workers)
    if resolved_n < 1 or not (0 <= resolved_w < resolved_n):
        raise ValueError(
            f"Invalid worker slice: worker_id={resolved_w}, num_workers={resolved_n}"
        )

    assigned = [i for i in range(total_chunks) if (i % resolved_n) == resolved_w]
    return resolved_w, resolved_n, assigned


def _resize_mask_to(mask: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    th, tw = target_hw
    if mask.shape[:2] == (th, tw):
        return mask.astype(bool, copy=False)
    resized = cv2.resize(mask.astype(np.uint8), (tw, th), interpolation=cv2.INTER_NEAREST)
    return resized > 0


def _clear_cuda_cache() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _resolve_device(device: str) -> str:
    if device != "auto":
        return device
    import torch

    if torch.cuda.is_available():
        return "cuda:0"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class BaseSam3Backend(ABC):
    """Abstract SAM 3 segmentation backend operating on upright BGR frame chunks."""

    @abstractmethod
    def segment_chunk(
        self,
        frames_bgr: list[np.ndarray],
        prompt: str,
        scratch_dir: Path,
    ) -> list[list[RawMaskDet]]:
        """Run SAM 3 on a sequence of upright BGR frames and return detections per frame."""

    def close(self) -> None:
        """Release any allocated resources."""


class UltralyticsVideoSam3Backend(BaseSam3Backend):
    """SAM 3 video semantic tracking backend via `ultralytics.models.sam.SAM3VideoSemanticPredictor`."""

    def __init__(
        self,
        weights: str,
        conf: float,
        imgsz: int | None,
        device: str,
        use_fp16: bool,
    ) -> None:
        from ultralytics.models.sam import SAM3VideoSemanticPredictor

        resolved_dev = _resolve_device(device)
        overrides: dict[str, Any] = {
            "conf": float(conf),
            "task": "segment",
            "mode": "predict",
            "model": str(weights),
            "half": bool(use_fp16 and resolved_dev.startswith("cuda")),
            "device": resolved_dev,
            "save": False,
            "verbose": False,
        }
        if imgsz is not None:
            overrides["imgsz"] = int(imgsz)

        self.predictor = SAM3VideoSemanticPredictor(
            overrides=overrides,
            score_threshold_detection=float(conf),
        )

    def segment_chunk(
        self,
        frames_bgr: list[np.ndarray],
        prompt: str,
        scratch_dir: Path,
    ) -> list[list[RawMaskDet]]:
        if not frames_bgr:
            return []

        h, w = frames_bgr[0].shape[:2]
        with tempfile.TemporaryDirectory(dir=scratch_dir, prefix="sam3_vid_") as tmp:
            mp4_path = Path(tmp) / "chunk.mp4"
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(mp4_path), fourcc, 30.0, (w, h))
            if not writer.isOpened():
                raise RuntimeError(f"Failed to open cv2.VideoWriter at {mp4_path}")
            try:
                for frame in frames_bgr:
                    writer.write(frame)
            finally:
                writer.release()

            per_frame: list[list[RawMaskDet]] = []
            for res in self.predictor(source=str(mp4_path), text=[prompt], stream=True):
                frame_dets: list[RawMaskDet] = []
                if res.masks is not None and res.masks.data is not None:
                    masks_np = res.masks.data.detach().cpu().numpy() > 0.5
                    boxes = res.boxes
                    confs = (
                        boxes.conf.detach().cpu().numpy()
                        if boxes is not None and boxes.conf is not None
                        else np.ones(len(masks_np), dtype=np.float32)
                    )
                    ids = (
                        boxes.id.detach().cpu().numpy().astype(int)
                        if boxes is not None and getattr(boxes, "id", None) is not None
                        else [None] * len(masks_np)
                    )
                    for m_arr, score, tid in zip(masks_np, confs, ids):
                        frame_dets.append(
                            RawMaskDet(
                                mask=_resize_mask_to(m_arr, (h, w)),
                                score=float(score),
                                track_id=None if tid is None else int(tid),
                            )
                        )
                per_frame.append(frame_dets)

        _clear_cuda_cache()
        if len(per_frame) != len(frames_bgr):
            raise RuntimeError(
                f"Expected {len(frames_bgr)} frames from SAM3VideoSemanticPredictor, got {len(per_frame)}"
            )
        return per_frame


class UltralyticsImageSam3Backend(BaseSam3Backend):
    """Per-frame SAM 3 semantic predictor (`SAM3SemanticPredictor`), ideal for sparse strides."""

    def __init__(
        self,
        weights: str,
        conf: float,
        imgsz: int | None,
        device: str,
        use_fp16: bool,
    ) -> None:
        from ultralytics.models.sam import SAM3SemanticPredictor

        resolved_dev = _resolve_device(device)
        overrides: dict[str, Any] = {
            "conf": float(conf),
            "task": "segment",
            "mode": "predict",
            "model": str(weights),
            "half": bool(use_fp16 and resolved_dev.startswith("cuda")),
            "device": resolved_dev,
            "save": False,
            "verbose": False,
        }
        if imgsz is not None:
            overrides["imgsz"] = int(imgsz)

        self.predictor = SAM3SemanticPredictor(overrides=overrides)

    def segment_chunk(
        self,
        frames_bgr: list[np.ndarray],
        prompt: str,
        scratch_dir: Path,
    ) -> list[list[RawMaskDet]]:
        per_frame: list[list[RawMaskDet]] = []
        for frame in frames_bgr:
            h, w = frame.shape[:2]
            self.predictor.set_image(frame)
            results = self.predictor(text=[prompt])
            frame_dets: list[RawMaskDet] = []
            if results:
                res = results[0]
                if res.masks is not None and res.masks.data is not None:
                    masks_np = res.masks.data.detach().cpu().numpy() > 0.5
                    boxes = res.boxes
                    confs = (
                        boxes.conf.detach().cpu().numpy()
                        if boxes is not None and boxes.conf is not None
                        else np.ones(len(masks_np), dtype=np.float32)
                    )
                    for m_arr, score in zip(masks_np, confs):
                        frame_dets.append(
                            RawMaskDet(
                                mask=_resize_mask_to(m_arr, (h, w)),
                                score=float(score),
                                track_id=None,
                            )
                        )
            per_frame.append(frame_dets)
        _clear_cuda_cache()
        return per_frame


class MetaVideoSam3Backend(BaseSam3Backend):
    """Official Meta `facebookresearch/sam3` video predictor backend."""

    def __init__(self, weights: str | None, conf: float) -> None:
        from sam3.model_builder import build_sam3_video_predictor

        self.conf = float(conf)
        kwargs: dict[str, Any] = {}
        if weights and weights != "sam3.pt" and Path(weights).expanduser().is_file():
            kwargs["checkpoint_path"] = str(Path(weights).expanduser().resolve())
        self.predictor = build_sam3_video_predictor(**kwargs)

    @staticmethod
    def _to_numpy(arr: Any) -> np.ndarray:
        if hasattr(arr, "detach"):
            return arr.detach().cpu().numpy()
        return np.asarray(arr)

    def segment_chunk(
        self,
        frames_bgr: list[np.ndarray],
        prompt: str,
        scratch_dir: Path,
    ) -> list[list[RawMaskDet]]:
        if not frames_bgr:
            return []

        h, w = frames_bgr[0].shape[:2]
        per_frame: list[list[RawMaskDet]] = [[] for _ in frames_bgr]

        with tempfile.TemporaryDirectory(dir=scratch_dir, prefix="sam3_meta_") as tmp:
            jpeg_dir = Path(tmp) / "frames"
            jpeg_dir.mkdir(parents=True, exist_ok=True)
            for idx, frame in enumerate(frames_bgr):
                ok = cv2.imwrite(
                    str(jpeg_dir / f"{idx:06d}.jpg"),
                    frame,
                    [cv2.IMWRITE_JPEG_QUALITY, 95],
                )
                if not ok:
                    raise RuntimeError(f"Failed to write frame {idx} to {jpeg_dir}")

            resp = self.predictor.handle_request(
                {"type": "start_session", "resource_path": str(jpeg_dir)}
            )
            session_id = resp["session_id"]
            try:
                self.predictor.handle_request(
                    {
                        "type": "add_prompt",
                        "session_id": session_id,
                        "frame_index": 0,
                        "text": prompt,
                    }
                )
                for msg in self.predictor.handle_stream_request(
                    {
                        "type": "propagate_in_video",
                        "session_id": session_id,
                        "start_frame_idx": 0,
                    }
                ):
                    f_idx = int(msg["frame_index"])
                    if not (0 <= f_idx < len(per_frame)):
                        continue
                    outputs = msg.get("outputs") or {}
                    masks_raw = (
                        outputs.get("out_binary_masks")
                        if outputs.get("out_binary_masks") is not None
                        else outputs.get("masks")
                    )
                    if masks_raw is None:
                        continue
                    masks_np = self._to_numpy(masks_raw)
                    if masks_np.ndim == 4 and masks_np.shape[1] == 1:
                        masks_np = masks_np[:, 0]
                    if masks_np.ndim == 2:
                        masks_np = masks_np[None, ...]
                    if len(masks_np) == 0:
                        continue

                    probs_raw = (
                        outputs.get("out_probs")
                        if outputs.get("out_probs") is not None
                        else outputs.get("scores")
                    )
                    ids_raw = (
                        outputs.get("out_obj_ids")
                        if outputs.get("out_obj_ids") is not None
                        else outputs.get("obj_ids")
                    )
                    probs = (
                        self._to_numpy(probs_raw).reshape(-1)
                        if probs_raw is not None
                        else np.ones(len(masks_np), dtype=np.float32)
                    )
                    obj_ids = (
                        self._to_numpy(ids_raw).reshape(-1).astype(int).tolist()
                        if ids_raw is not None
                        else [None] * len(masks_np)
                    )

                    frame_dets: list[RawMaskDet] = []
                    for m_arr, prob, tid in zip(masks_np, probs, obj_ids):
                        score = float(prob)
                        if score < self.conf:
                            continue
                        mask_bool = m_arr > 0.5 if m_arr.dtype != bool else m_arr
                        frame_dets.append(
                            RawMaskDet(
                                mask=_resize_mask_to(mask_bool, (h, w)),
                                score=score,
                                track_id=None if tid is None else int(tid),
                            )
                        )
                    per_frame[f_idx] = frame_dets
            finally:
                try:
                    self.predictor.handle_request(
                        {"type": "close_session", "session_id": session_id}
                    )
                except Exception:
                    pass

        _clear_cuda_cache()
        return per_frame


def create_backend(args: argparse.Namespace) -> BaseSam3Backend:
    """Instantiate the requested SAM 3 backend."""
    if args.backend == "ultralytics":
        if args.mode == "video":
            return UltralyticsVideoSam3Backend(
                weights=args.weights,
                conf=args.conf,
                imgsz=args.imgsz,
                device=args.device,
                use_fp16=not args.no_fp16,
            )
        return UltralyticsImageSam3Backend(
            weights=args.weights,
            conf=args.conf,
            imgsz=args.imgsz,
            device=args.device,
            use_fp16=not args.no_fp16,
        )
    if args.backend == "meta":
        return MetaVideoSam3Backend(weights=args.weights, conf=args.conf)
    raise ValueError(f"Unsupported backend: {args.backend}")


def extract_largest_component(mask_rot: np.ndarray) -> tuple[np.ndarray, int]:
    """Keep only the largest 8-connected foreground component in a boolean mask."""
    u8 = mask_rot.astype(np.uint8, copy=False)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(u8, connectivity=8)
    if num_labels <= 1:
        return np.zeros_like(mask_rot, dtype=bool), 0
    areas = stats[1:, cv2.CC_STAT_AREA]
    best_idx = 1 + int(np.argmax(areas))
    best_area = int(areas[best_idx - 1])
    return (labels == best_idx), best_area


def evaluate_mask(
    raw_det: RawMaskDet,
    depth_u16_raw: np.ndarray,
    calib: CalibrationData,
    rotate_deg: int,
    cfg: FilterConfig,
) -> EvaluatedDet:
    """Clean a SAM 3 mask and validate it against 3D depth geometry."""
    clean_mask_rot, area = extract_largest_component(raw_det.mask)
    ys, xs = np.nonzero(clean_mask_rot)
    if len(xs) == 0 or area < cfg.min_mask_pixels:
        box = (
            (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
            if len(xs) > 0
            else (0, 0, 0, 0)
        )
        return EvaluatedDet(
            box_xyxy=box,
            score=raw_det.score,
            track_id=raw_det.track_id,
            kept=False,
            reject_reason="area",
            depth_m=None,
            height_m=None,
            phys_w_m=None,
            phys_h_m=None,
            coverage=0.0,
            mask_rot=clean_mask_rot,
        )

    x1, y1 = int(xs.min()), int(ys.min())
    x2, y2 = int(xs.max()) + 1, int(ys.max()) + 1
    box = (x1, y1, x2, y2)

    mask_raw = unrotate_mask(clean_mask_rot, rotate_deg)
    v_raw, u_raw = np.nonzero(mask_raw)
    if len(v_raw) == 0:
        return EvaluatedDet(
            box_xyxy=box,
            score=raw_det.score,
            track_id=raw_det.track_id,
            kept=False,
            reject_reason="area",
            depth_m=None,
            height_m=None,
            phys_w_m=None,
            phys_h_m=None,
            coverage=0.0,
            mask_rot=clean_mask_rot,
        )

    d_vals = depth_u16_raw[v_raw, u_raw].astype(np.float32) * float(calib.depth_scale)
    valid = (d_vals >= cfg.min_depth_m) & (d_vals <= cfg.max_depth_m)
    valid_count = int(np.count_nonzero(valid))
    coverage = float(valid_count) / float(len(v_raw))

    if coverage < cfg.min_depth_coverage or valid_count < 20:
        return EvaluatedDet(
            box_xyxy=box,
            score=raw_det.score,
            track_id=raw_det.track_id,
            kept=False,
            reject_reason="coverage",
            depth_m=None,
            height_m=None,
            phys_w_m=None,
            phys_h_m=None,
            coverage=coverage,
            mask_rot=clean_mask_rot,
        )

    d_valid = d_vals[valid]
    u_valid = u_raw[valid]
    v_valid = v_raw[valid]

    z_med = float(np.median(d_valid))
    inlier = np.abs(d_valid - z_med) <= 0.35
    if int(np.count_nonzero(inlier)) < 20:
        return EvaluatedDet(
            box_xyxy=box,
            score=raw_det.score,
            track_id=raw_det.track_id,
            kept=False,
            reject_reason="coverage",
            depth_m=z_med,
            height_m=None,
            phys_w_m=None,
            phys_h_m=None,
            coverage=coverage,
            mask_rot=clean_mask_rot,
        )

    d_in = d_valid[inlier].astype(np.float64)
    u_in = u_valid[inlier].astype(np.float64)
    v_in = v_valid[inlier].astype(np.float64)
    z_in_med = float(np.median(d_in))

    f_horiz, f_vert = (calib.fy, calib.fx) if rotate_deg in (90, 270) else (calib.fx, calib.fy)
    phys_w = float((x2 - x1) * z_in_med / f_horiz)
    phys_h = float((y2 - y1) * z_in_med / f_vert)

    if min(phys_w, phys_h) < cfg.min_head_size_m or max(phys_w, phys_h) > cfg.max_head_size_m:
        return EvaluatedDet(
            box_xyxy=box,
            score=raw_det.score,
            track_id=raw_det.track_id,
            kept=False,
            reject_reason="size",
            depth_m=z_in_med,
            height_m=None,
            phys_w_m=phys_w,
            phys_h_m=phys_h,
            coverage=coverage,
            mask_rot=clean_mask_rot,
        )

    height_m: float | None = None
    if calib.R_world_from_cam is not None and calib.t_world_from_cam is not None:
        x_cam = (u_in - calib.ppx) * d_in / calib.fx
        y_cam = (v_in - calib.ppy) * d_in / calib.fy
        pts_cam = np.stack([x_cam, y_cam, d_in], axis=-1)
        pts_world = pts_cam @ calib.R_world_from_cam.T + calib.t_world_from_cam
        # World +Y points down and floor plane is at Y = 0, so height above floor = -Y.
        height_m = float(np.percentile(-pts_world[:, 1], 95))
        if not (cfg.min_height_m <= height_m <= cfg.max_height_m):
            return EvaluatedDet(
                box_xyxy=box,
                score=raw_det.score,
                track_id=raw_det.track_id,
                kept=False,
                reject_reason="height",
                depth_m=z_in_med,
                height_m=height_m,
                phys_w_m=phys_w,
                phys_h_m=phys_h,
                coverage=coverage,
                mask_rot=clean_mask_rot,
            )

        if cfg.wall_margin_m is not None and calib.wall_x_m is not None:
            if float(np.median(pts_world[:, 0])) > (calib.wall_x_m - cfg.wall_margin_m):
                return EvaluatedDet(
                    box_xyxy=box,
                    score=raw_det.score,
                    track_id=raw_det.track_id,
                    kept=False,
                    reject_reason="wall",
                    depth_m=z_in_med,
                    height_m=height_m,
                    phys_w_m=phys_w,
                    phys_h_m=phys_h,
                    coverage=coverage,
                    mask_rot=clean_mask_rot,
                )

    return EvaluatedDet(
        box_xyxy=box,
        score=raw_det.score,
        track_id=raw_det.track_id,
        kept=True,
        reject_reason=None,
        depth_m=z_in_med,
        height_m=height_m,
        phys_w_m=phys_w,
        phys_h_m=phys_h,
        coverage=coverage,
        mask_rot=clean_mask_rot,
    )


def format_yolo_line(box_xyxy: tuple[int, int, int, int], img_w: int, img_h: int) -> str:
    """Format an integer pixel box as normalized YOLO `0 cx cy w h`."""
    x1, y1, x2, y2 = box_xyxy
    cx = float(np.clip(((x1 + x2) * 0.5) / float(img_w), 0.0, 1.0))
    cy = float(np.clip(((y1 + y2) * 0.5) / float(img_h), 0.0, 1.0))
    bw = float(np.clip((x2 - x1) / float(img_w), 0.0, 1.0))
    bh = float(np.clip((y2 - y1) / float(img_h), 0.0, 1.0))
    return f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def render_qa_overlay(
    rgb_bgr_rot: np.ndarray,
    depth_u16_rot: np.ndarray,
    depth_scale: float,
    depth_clip_m: tuple[float, float],
    evaluated: Sequence[EvaluatedDet],
    frame_idx: int,
) -> np.ndarray:
    """Draw side-by-side upright RGB + Turbo depth with kept (green) and rejected (red) boxes."""
    rgb_vis = rgb_bgr_rot.copy()
    depth_vis = encode_depth_image(depth_u16_rot, depth_scale, "turbo", depth_clip_m)

    for panel in (rgb_vis, depth_vis):
        overlay = panel.copy()
        for det in evaluated:
            color = (40, 220, 40) if det.kept else (40, 40, 235)
            overlay[det.mask_rot] = color
        cv2.addWeighted(overlay, 0.25, panel, 0.75, 0.0, dst=panel)

        for det in evaluated:
            x1, y1, x2, y2 = det.box_xyxy
            if x2 <= x1 or y2 <= y1:
                continue
            color = (40, 220, 40) if det.kept else (40, 40, 235)
            cv2.rectangle(panel, (x1, y1), (x2, y2), color, 2)
            if det.kept:
                parts = [f"{det.score:.2f}"]
                if det.height_m is not None:
                    parts.append(f"h={det.height_m:.2f}m")
                if det.depth_m is not None:
                    parts.append(f"z={det.depth_m:.1f}m")
                label = " ".join(parts)
            else:
                label = f"REJ:{det.reject_reason}"
                if det.reject_reason == "height" and det.height_m is not None:
                    label += f"({det.height_m:.2f}m)"
                elif det.reject_reason == "size" and det.phys_w_m is not None:
                    label += f"({det.phys_w_m:.2f}x{det.phys_h_m:.2f})"
            ty = max(16, y1 - 6)
            cv2.putText(
                panel,
                label,
                (x1, ty),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2,
                cv2.LINE_AA,
            )

    cv2.putText(
        rgb_vis,
        f"RGB frame {frame_idx}",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        depth_vis,
        f"Depth frame {frame_idx}",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return np.hstack([rgb_vis, depth_vis])


def _atomic_write_text(path: Path, content: str) -> None:
    """Atomically write text file via temp + os.replace so parallel Slurm tasks never race."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(content)
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def sanitize_prefix(unpacked_dir: Path, prefix_override: str | None) -> str:
    """Build a clean filename prefix so multiple recordings can share one dataset directory."""
    raw = prefix_override if prefix_override else unpacked_dir.name
    if not prefix_override and raw.endswith("_unpacked"):
        raw = raw[: -len("_unpacked")]
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("_")
    return cleaned or "seq"


def run_labeling_pipeline(
    args: argparse.Namespace,
    backend: BaseSam3Backend | None = None,
) -> dict[str, Any]:
    """Execute chunked SAM 3 labeling + 3D depth filtering for the assigned worker slice."""
    unpacked_dir = args.unpacked_dir.expanduser().resolve()
    out_dir = args.output_dir.expanduser().resolve()
    calib_path = args.calibration.expanduser().resolve() if args.calibration else None

    rotate_deg = 90 if args.portrait else int(args.rotate)
    all_entries = load_unpacked_frames(unpacked_dir)

    if args.start_frame > 0:
        all_entries = all_entries[args.start_frame :]
    if args.stride > 1:
        all_entries = all_entries[:: args.stride]
    if args.max_frames is not None:
        all_entries = all_entries[: args.max_frames]

    if not all_entries:
        raise RuntimeError("No frames left to process after start_frame/stride/max_frames filtering.")

    calib = load_calibration(unpacked_dir, calib_path, args.camera_height_m)
    if calib.R_world_from_cam is None or calib.t_world_from_cam is None:
        print(
            "[label_heads_sam3] Note: no world_from_camera pose with floor translation loaded; "
            "height-above-floor filtering is disabled (coverage & metric size checks remain active)."
        )

    effective_overlap = 0 if (args.backend == "ultralytics" and args.mode == "image") else args.chunk_overlap
    chunks = build_chunks(len(all_entries), args.chunk_size, effective_overlap)
    worker_id, num_workers, assigned_chunk_indices = resolve_worker_slice(
        total_chunks=len(chunks),
        slurm_array=args.slurm_array,
        worker_id=args.worker_id,
        num_workers=args.num_workers,
        chunk_index=args.chunk_index,
    )

    for sub in ("images", "labels", "stats"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    if args.qa_every > 0:
        (out_dir / "qa_overlays").mkdir(parents=True, exist_ok=True)
    if args.save_rgb:
        (out_dir / "rgb_upright").mkdir(parents=True, exist_ok=True)

    _atomic_write_text(out_dir / "classes.txt", "head\n")
    yaml_text = (
        f"path: {out_dir}\n"
        "train: images\n"
        "val: images\n"
        "names:\n"
        "  0: head\n"
    )
    _atomic_write_text(out_dir / "dataset.yaml", yaml_text)

    prefix = sanitize_prefix(unpacked_dir, args.prefix)
    filter_cfg = FilterConfig(
        min_mask_pixels=args.min_mask_pixels,
        min_depth_m=args.min_depth_m,
        max_depth_m=args.max_depth_m,
        min_depth_coverage=args.min_depth_coverage,
        min_head_size_m=args.min_head_size_m,
        max_head_size_m=args.max_head_size_m,
        min_height_m=args.min_height_m,
        max_height_m=args.max_height_m,
        wall_margin_m=args.wall_margin_m,
    )
    depth_clip_m = (float(args.depth_clip[0]), float(args.depth_clip[1]))

    stats: dict[str, Any] = {
        "worker_id": worker_id,
        "num_workers": num_workers,
        "assigned_chunks": assigned_chunk_indices,
        "total_chunks": len(chunks),
        "total_selected_frames": len(all_entries),
        "frames_exported": 0,
        "frames_skipped_empty": 0,
        "kept": 0,
        "rejected_area": 0,
        "rejected_coverage": 0,
        "rejected_size": 0,
        "rejected_height": 0,
        "rejected_wall": 0,
        "qa_overlays_written": 0,
        "elapsed_s": 0.0,
    }

    if not assigned_chunk_indices:
        print(
            f"[worker {worker_id}/{num_workers}] No chunks assigned (total_chunks={len(chunks)}). Exiting."
        )
        _atomic_write_text(
            out_dir / "stats" / f"worker_{worker_id:04d}.json",
            json.dumps(stats, indent=2) + "\n",
        )
        return stats

    scratch_root = (
        args.scratch_dir.expanduser().resolve()
        if args.scratch_dir is not None
        else Path(os.environ.get("SLURM_TMPDIR") or tempfile.gettempdir())
    )
    scratch_root.mkdir(parents=True, exist_ok=True)

    owns_backend = backend is None
    active_backend = backend if backend is not None else create_backend(args)
    t_start = time.monotonic()

    print(
        f"[worker {worker_id}/{num_workers}] Processing {len(assigned_chunk_indices)}/{len(chunks)} chunks "
        f"(backend={args.backend}/{args.mode}, prompt={args.prompt!r}, rotate={rotate_deg} deg)"
    )

    try:
        for c_idx in assigned_chunk_indices:
            infer_start, emit_start, emit_end = chunks[c_idx]
            chunk_entries = all_entries[infer_start:emit_end]

            frames_bgr_rot: list[np.ndarray] = []
            depths_raw: list[np.ndarray] = []
            for entry in chunk_entries:
                bgr = cv2.imread(str(entry.rgb_path), cv2.IMREAD_COLOR)
                if bgr is None:
                    raise RuntimeError(f"Failed to read RGB image: {entry.rgb_path}")
                d_u16 = cv2.imread(str(entry.depth_path), cv2.IMREAD_UNCHANGED)
                if d_u16 is None:
                    raise RuntimeError(f"Failed to read depth PNG: {entry.depth_path}")
                frames_bgr_rot.append(rotate_image(bgr, rotate_deg))
                depths_raw.append(d_u16)

            chunk_masks = active_backend.segment_chunk(frames_bgr_rot, args.prompt, scratch_root)
            if len(chunk_masks) != len(chunk_entries):
                raise RuntimeError(
                    f"Chunk {c_idx}: backend returned {len(chunk_masks)} frames, expected {len(chunk_entries)}"
                )

            emit_offset = emit_start - infer_start
            for local_idx in range(emit_offset, len(chunk_entries)):
                entry = chunk_entries[local_idx]
                rgb_rot = frames_bgr_rot[local_idx]
                d_raw = depths_raw[local_idx]
                d_rot = rotate_image(d_raw, rotate_deg)
                rot_h, rot_w = d_rot.shape[:2]

                evaluated = [
                    evaluate_mask(raw_det, d_raw, calib, rotate_deg, filter_cfg)
                    for raw_det in chunk_masks[local_idx]
                ]
                kept_dets = [d for d in evaluated if d.kept]

                for det in evaluated:
                    if det.kept:
                        stats["kept"] += 1
                    elif det.reject_reason == "area":
                        stats["rejected_area"] += 1
                    elif det.reject_reason == "coverage":
                        stats["rejected_coverage"] += 1
                    elif det.reject_reason == "size":
                        stats["rejected_size"] += 1
                    elif det.reject_reason == "height":
                        stats["rejected_height"] += 1
                    elif det.reject_reason == "wall":
                        stats["rejected_wall"] += 1

                if args.skip_empty_frames and not kept_dets:
                    stats["frames_skipped_empty"] += 1
                    continue

                stem = f"{prefix}_{entry.frame_idx:06d}"
                depth_img = encode_depth_image(
                    d_rot, calib.depth_scale, args.depth_mode, depth_clip_m
                )
                ok = cv2.imwrite(str(out_dir / "images" / f"{stem}.png"), depth_img)
                if not ok:
                    raise RuntimeError(f"Failed to write depth image {stem}.png")

                yolo_lines = [
                    format_yolo_line(d.box_xyxy, rot_w, rot_h) for d in kept_dets
                ]
                (out_dir / "labels" / f"{stem}.txt").write_text(
                    ("\n".join(yolo_lines) + "\n") if yolo_lines else "",
                    encoding="utf-8",
                )
                stats["frames_exported"] += 1

                if args.save_rgb:
                    cv2.imwrite(
                        str(out_dir / "rgb_upright" / f"{stem}.jpg"),
                        rgb_rot,
                        [cv2.IMWRITE_JPEG_QUALITY, 95],
                    )

                if args.qa_every > 0 and (stats["frames_exported"] - 1) % args.qa_every == 0:
                    qa_img = render_qa_overlay(
                        rgb_rot,
                        d_rot,
                        calib.depth_scale,
                        depth_clip_m,
                        evaluated,
                        entry.frame_idx,
                    )
                    cv2.imwrite(
                        str(out_dir / "qa_overlays" / f"{stem}.jpg"),
                        qa_img,
                        [cv2.IMWRITE_JPEG_QUALITY, 92],
                    )
                    stats["qa_overlays_written"] += 1

            print(
                f"  chunk {c_idx + 1}/{len(chunks)} done "
                f"(frames [{emit_start}..{emit_end - 1}], kept={stats['kept']})"
            )
    finally:
        if owns_backend:
            active_backend.close()

    stats["elapsed_s"] = round(time.monotonic() - t_start, 2)
    _atomic_write_text(
        out_dir / "stats" / f"worker_{worker_id:04d}.json",
        json.dumps(stats, indent=2) + "\n",
    )
    print(f"[worker {worker_id}/{num_workers}] Finished: {json.dumps(stats)}")
    return stats


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Auto-label human heads with SAM 3 + 3D depth filtering for YOLOv26 depth training."
    )
    parser.add_argument(
        "unpacked_dir",
        type=Path,
        help="Unpacked recording directory from unpack_bag.py (rgb/, depth/, frames.csv, metadata.json).",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        required=True,
        help="Output YOLO dataset directory (images/, labels/, classes.txt, dataset.yaml, qa_overlays/).",
    )
    parser.add_argument(
        "-c",
        "--calibration",
        type=Path,
        default=None,
        help="Path to floor_calibration.json (recommended so floor height filtering is enabled).",
    )

    model_grp = parser.add_argument_group("SAM 3 Backend & Prompt")
    model_grp.add_argument(
        "--backend",
        choices=["ultralytics", "meta"],
        default="ultralytics",
        help="SAM 3 implementation to use (default: ultralytics).",
    )
    model_grp.add_argument(
        "--mode",
        choices=["video", "image"],
        default="video",
        help="Inference mode for ultralytics backend: temporally tracked video or per-frame image (default: video).",
    )
    model_grp.add_argument(
        "--weights",
        type=str,
        default="sam3.pt",
        help="Path to sam3.pt (ultralytics) or optional local checkpoint path (meta).",
    )
    model_grp.add_argument(
        "--prompt",
        type=str,
        default="human head",
        help="Open-vocabulary text prompt for SAM 3 (default: 'human head').",
    )
    model_grp.add_argument(
        "--conf",
        type=float,
        default=0.35,
        help="Confidence threshold for SAM 3 detections (default: 0.35).",
    )
    model_grp.add_argument(
        "--imgsz",
        type=int,
        default=None,
        help="Optional inference image size override (leave unset to use SAM 3 default).",
    )
    model_grp.add_argument(
        "--device",
        type=str,
        default="auto",
        help="PyTorch device string: auto, cuda:0, cpu (default: auto).",
    )
    model_grp.add_argument(
        "--no-fp16",
        action="store_true",
        help="Disable FP16 half precision on CUDA (use FP32 instead).",
    )

    geom_grp = parser.add_argument_group("Orientation & Depth Export")
    geom_grp.add_argument(
        "--portrait",
        action="store_true",
        help="Shortcut for --rotate 90 (vertical RealSense D455f portrait mount).",
    )
    geom_grp.add_argument(
        "--rotate",
        type=int,
        choices=[0, 90, 180, 270],
        default=0,
        help="Clockwise rotation applied before SAM 3 and depth export (default: 0).",
    )
    geom_grp.add_argument(
        "--depth-mode",
        choices=["gray", "turbo", "raw16"],
        default="gray",
        help="Format of exported depth PNGs in images/ (default: gray, matching YoloBoxHeadDetector).",
    )
    geom_grp.add_argument(
        "--depth-clip",
        type=float,
        nargs=2,
        metavar=("MIN_M", "MAX_M"),
        default=[0.3, 6.0],
        help="Metric depth clip range for gray/turbo PNG encoding (default: 0.3 6.0).",
    )

    chunk_grp = parser.add_argument_group("Chunking & Slurm Sharding")
    chunk_grp.add_argument("--stride", type=int, default=1, help="Process every Nth frame (default: 1).")
    chunk_grp.add_argument("--start-frame", type=int, default=0, help="Skip first N frames (default: 0).")
    chunk_grp.add_argument("--max-frames", type=int, default=None, help="Maximum frames after stride.")
    chunk_grp.add_argument(
        "--chunk-size",
        type=int,
        default=200,
        help="Target emitted frames per SAM 3 video chunk (default: 200).",
    )
    chunk_grp.add_argument(
        "--chunk-overlap",
        type=int,
        default=8,
        help="Leading warmup frames prepended to each chunk > 0 (default: 8).",
    )
    chunk_grp.add_argument(
        "--slurm-array",
        action="store_true",
        help="Read SLURM_ARRAY_TASK_ID and SLURM_ARRAY_TASK_COUNT to shard chunks across workers.",
    )
    chunk_grp.add_argument("--worker-id", type=int, default=None, help="Explicit 0-based worker index.")
    chunk_grp.add_argument("--num-workers", type=int, default=None, help="Explicit total worker count.")
    chunk_grp.add_argument(
        "--chunk-index",
        type=int,
        default=None,
        help="Process only a single explicit 0-based chunk index.",
    )
    chunk_grp.add_argument(
        "--scratch-dir",
        type=Path,
        default=None,
        help="Temp directory for chunk video/JPEG files (defaults to $SLURM_TMPDIR or /tmp).",
    )

    out_grp = parser.add_argument_group("Dataset Output & QA")
    out_grp.add_argument(
        "--prefix",
        type=str,
        default=None,
        help="Filename prefix for exported images/labels (defaults to recording directory name).",
    )
    out_grp.add_argument(
        "--save-rgb",
        action="store_true",
        help="Also save upright RGB frames to rgb_upright/ for reference.",
    )
    out_grp.add_argument(
        "--skip-empty-frames",
        action="store_true",
        help="Do not write frames with 0 valid heads (by default keeps empty background negatives).",
    )
    out_grp.add_argument(
        "--qa-every",
        type=int,
        default=30,
        help="Write side-by-side RGB+Depth QA overlay every N exported frames, 0 disables (default: 30).",
    )

    flt_grp = parser.add_argument_group("3D Depth & Floor Geometry Filters")
    flt_grp.add_argument("--min-mask-pixels", type=int, default=150)
    flt_grp.add_argument("--min-depth-m", type=float, default=0.4)
    flt_grp.add_argument("--max-depth-m", type=float, default=7.0)
    flt_grp.add_argument("--min-depth-coverage", type=float, default=0.40)
    flt_grp.add_argument("--min-head-size-m", type=float, default=0.10)
    flt_grp.add_argument("--max-head-size-m", type=float, default=0.42)
    flt_grp.add_argument("--min-height-m", type=float, default=0.65)
    flt_grp.add_argument("--max-height-m", type=float, default=2.15)
    flt_grp.add_argument(
        "--camera-height-m",
        type=float,
        default=None,
        help="Optional override camera height above floor (enables height check with IMU rotation).",
    )
    flt_grp.add_argument(
        "--wall-margin-m",
        type=float,
        default=None,
        help="Optional margin from calibrated wall_x_m beyond which masks are rejected.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    run_labeling_pipeline(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
