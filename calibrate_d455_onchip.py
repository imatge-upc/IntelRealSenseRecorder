#!/usr/bin/env python3
"""Run On-Chip Calibration (OCC), Tare Calibration, or Factory Reset on a D455f.

On macOS 12+, live USB calibration requires sudo:
  sudo python calibrate_d455_onchip.py occ
  sudo python calibrate_d455_onchip.py tare --distance-mm 2000
  sudo python calibrate_d455_onchip.py reset
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import pyrealsense2 as rs


def _find_device(serial: str | None) -> tuple[rs.device, str]:
    ctx = rs.context()
    devices = ctx.query_devices()
    if len(devices) == 0:
        hint = (
            f"  - On macOS 12+, USB access requires sudo:\n"
            f"      sudo {sys.executable} {Path(__file__).name} occ"
            if sys.platform == "darwin"
            else "  - On Linux, verify udev rules are installed or run with sudo."
        )
        print(
            "Error: No RealSense device detected.\n"
            "  - Connect the D455f over a USB 3 cable.\n"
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


def _start_calib_pipeline(serial: str) -> tuple[rs.pipeline, rs.auto_calibrated_device]:
    pipeline = rs.pipeline()
    cfg = rs.config()
    cfg.enable_device(serial)
    cfg.enable_stream(rs.stream.depth, 256, 144, rs.format.z16, 90)
    profile = pipeline.start(cfg)
    for _ in range(10):
        pipeline.wait_for_frames(timeout_ms=3000)

    dev = profile.get_device()
    if not dev.is_auto_calibrated_device():
        pipeline.stop()
        raise RuntimeError("Connected device does not support auto-calibration.")
    return pipeline, dev.as_auto_calibrated_device()


def _format_health(health: object) -> str:
    if isinstance(health, (tuple, list)):
        vals = ", ".join(f"{float(v):+.4f}" for v in health)
        max_abs = max(abs(float(v)) for v in health)
    else:
        vals = f"{float(health):+.4f}"
        max_abs = abs(float(health))

    if max_abs < 0.25:
        verdict = "GOOD (< 0.25)"
    elif max_abs <= 0.75:
        verdict = "MODERATE IMPROVEMENT (0.25 - 0.75)"
    else:
        verdict = "LARGE IMPROVEMENT (> 0.75)"
    return f"[{vals}] -> {verdict}"


def _backup_and_apply(
    cal_dev: rs.auto_calibrated_device,
    new_table: list[int],
    backup_path: Path | None,
    apply_flash: bool,
) -> None:
    if backup_path is not None:
        old_table = cal_dev.get_calibration_table()
        backup_path = backup_path.expanduser().resolve()
        backup_path.parent.mkdir(parents=True, exist_ok=True)
        backup_path.write_bytes(bytes(old_table))
        print(f"Backed up previous calibration table to: {backup_path}")

    save = apply_flash
    if not save:
        ans = input("\nWrite new calibration table permanently to camera flash? [y/N]: ").strip().lower()
        save = ans in ("y", "yes")

    if save:
        cal_dev.set_calibration_table(new_table)
        cal_dev.write_calibration()
        print("New calibration saved to camera flash.")
    else:
        print("Calibration NOT written to flash (power-cycle camera to discard).")


def cmd_occ(args: argparse.Namespace) -> int:
    dev, serial = _find_device(args.serial)
    print(f"Connected: {dev.get_info(rs.camera_info.name)} (S/N: {serial})")
    pipeline, cal_dev = _start_calib_pipeline(serial)
    try:
        cfg_json = json.dumps(
            {
                "calib type": 0,
                "speed": args.speed,
                "scan parameter": args.scan,
            }
        )
        print(f"Running On-Chip Calibration (speed={args.speed}, scan={args.scan})...")
        print("Point the camera at a flat, well-lit textured wall/floor (~1-3 m away) and keep it still.")

        last_pct = [-1]

        def _on_progress(pct: float) -> None:
            p = int(pct)
            if p >= last_pct[0] + 10 or p == 100:
                last_pct[0] = p
                print(f"  progress: {pct:.0f}%")

        table, health = cal_dev.run_on_chip_calibration(
            cfg_json, _on_progress, args.timeout_ms
        )
        print(f"OCC finished. Health: {_format_health(health)}")
        _backup_and_apply(cal_dev, table, args.backup, args.apply)
    finally:
        try:
            pipeline.stop()
        except Exception:
            pass
    return 0


def cmd_tare(args: argparse.Namespace) -> int:
    dev, serial = _find_device(args.serial)
    print(f"Connected: {dev.get_info(rs.camera_info.name)} (S/N: {serial})")
    pipeline, cal_dev = _start_calib_pipeline(serial)
    try:
        cfg_json = json.dumps(
            {
                "speed": args.speed,
                "scan parameter": 0,
                "accuracy": args.accuracy,
            }
        )
        print(
            f"Running Tare Calibration against flat wall at {args.distance_mm:.1f} mm "
            f"(speed={args.speed}, accuracy={args.accuracy})..."
        )
        last_pct = [-1]

        def _on_progress(pct: float) -> None:
            p = int(pct)
            if p >= last_pct[0] + 10 or p == 100:
                last_pct[0] = p
                print(f"  progress: {pct:.0f}%")

        table, health = cal_dev.run_tare_calibration(
            float(args.distance_mm), cfg_json, _on_progress, args.timeout_ms
        )
        print(f"Tare finished. Health: {_format_health(health)}")
        _backup_and_apply(cal_dev, table, args.backup, args.apply)
    finally:
        try:
            pipeline.stop()
        except Exception:
            pass
    return 0


def cmd_reset(args: argparse.Namespace) -> int:
    dev, serial = _find_device(args.serial)
    print(f"Connected: {dev.get_info(rs.camera_info.name)} (S/N: {serial})")
    if not dev.is_auto_calibrated_device():
        print("Error: device does not support auto-calibration reset.", file=sys.stderr)
        return 1
    if not args.yes:
        ans = input("Reset camera to factory calibration? [y/N]: ").strip().lower()
        if ans not in ("y", "yes"):
            print("Cancelled.")
            return 0
    cal_dev = dev.as_auto_calibrated_device()
    cal_dev.reset_to_factory_calibration()
    time.sleep(0.5)
    print("Camera restored to factory calibration.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Intel RealSense D455f On-Chip Calibration (OCC) and Tare Calibration tool."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_occ = sub.add_parser(
        "occ",
        help="Run On-Chip Calibration (reduces depth plane-fit RMS & tilt bias).",
    )
    p_occ.add_argument(
        "--speed",
        type=int,
        choices=[0, 1, 2, 3],
        default=2,
        help="0=very fast, 1=fast, 2=medium, 3=slow (default: 2).",
    )
    p_occ.add_argument(
        "--scan",
        type=int,
        choices=[0, 1],
        default=0,
        help="0=intrinsic, 1=extrinsic (default: 0).",
    )
    p_occ.add_argument(
        "--timeout-ms",
        type=int,
        default=15000,
        help="Calibration timeout in milliseconds (default: 15000).",
    )
    p_occ.add_argument(
        "--backup",
        type=Path,
        default=Path("./d455_calib_backup.bin"),
        help="Path to save backup of previous calibration table (default: ./d455_calib_backup.bin).",
    )
    p_occ.add_argument(
        "--apply",
        action="store_true",
        help="Write calibration to camera flash without prompting.",
    )
    p_occ.add_argument("--serial", type=str, default=None, help="Optional camera serial number.")
    p_occ.set_defaults(func=cmd_occ)

    p_tare = sub.add_parser(
        "tare",
        help="Run Tare Calibration against a flat wall at a known tape-measured distance.",
    )
    p_tare.add_argument(
        "--distance-mm",
        type=float,
        required=True,
        help="Measured perpendicular distance from front glass to flat wall in millimeters.",
    )
    p_tare.add_argument(
        "--speed",
        type=int,
        choices=[0, 1, 2, 3],
        default=2,
        help="0=very fast, 1=fast, 2=medium, 3=slow (default: 2).",
    )
    p_tare.add_argument(
        "--accuracy",
        type=int,
        choices=[0, 1, 2, 3],
        default=2,
        help="0=very high, 1=high, 2=medium, 3=low (default: 2).",
    )
    p_tare.add_argument(
        "--timeout-ms",
        type=int,
        default=15000,
        help="Calibration timeout in milliseconds (default: 15000).",
    )
    p_tare.add_argument(
        "--backup",
        type=Path,
        default=Path("./d455_calib_backup.bin"),
        help="Path to save backup of previous calibration table (default: ./d455_calib_backup.bin).",
    )
    p_tare.add_argument(
        "--apply",
        action="store_true",
        help="Write calibration to camera flash without prompting.",
    )
    p_tare.add_argument("--serial", type=str, default=None, help="Optional camera serial number.")
    p_tare.set_defaults(func=cmd_tare)

    p_rst = sub.add_parser("reset", help="Reset device to factory calibration.")
    p_rst.add_argument("--yes", action="store_true", help="Skip confirmation prompt.")
    p_rst.add_argument("--serial", type=str, default=None, help="Optional camera serial number.")
    p_rst.set_defaults(func=cmd_reset)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
