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
import struct
import sys
import time

import numpy as np
import pyrealsense2 as rs


def _find_device(
    serial: str | None,
    exit_on_missing: bool = True,
) -> tuple[rs.device, str]:
    ctx = rs.context()
    devices = ctx.query_devices()
    if len(devices) == 0:
        if not exit_on_missing:
            raise RuntimeError("No RealSense device detected yet.")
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

    if not exit_on_missing:
        raise RuntimeError(f"RealSense device '{serial}' not enumerated yet.")
    print(f"Error: RealSense device with serial '{serial}' not found.", file=sys.stderr)
    sys.exit(1)


def _print_device_info(dev: rs.device, serial: str) -> None:
    name = dev.get_info(rs.camera_info.name)
    fw = (
        dev.get_info(rs.camera_info.firmware_version)
        if dev.supports(rs.camera_info.firmware_version)
        else "unknown"
    )
    usb = (
        dev.get_info(rs.camera_info.usb_type_descriptor)
        if dev.supports(rs.camera_info.usb_type_descriptor)
        else "unknown"
    )
    print(f"Connected: {name} (S/N: {serial}, FW: {fw}, USB: {usb})")
    if usb.startswith("2."):
        print(
            "Warning: Camera enumerated over USB 2.x; connect to a USB 3 port/cable if calibration fails.",
            file=sys.stderr,
        )


def _maybe_hw_reset(dev: rs.device, serial: str, hw_reset: bool) -> tuple[rs.device, str]:
    if not hw_reset:
        return dev, serial
    print("Performing hardware reset (waiting for USB re-enumeration)...")
    dev.hardware_reset()
    del dev
    time.sleep(4.0)
    deadline = time.monotonic() + 12.0
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        try:
            new_dev, new_serial = _find_device(serial, exit_on_missing=False)
            time.sleep(1.0)
            return new_dev, new_serial
        except RuntimeError as exc:
            last_err = exc
            time.sleep(1.0)
    if last_err is not None:
        raise last_err
    return _find_device(serial)


def _start_calib_pipeline(
    serial: str,
    width: int = 256,
    height: int = 144,
    fps: int = 90,
) -> tuple[rs.pipeline, rs.auto_calibrated_device, dict[rs.option, float]]:
    pipeline = rs.pipeline()
    cfg = rs.config()
    cfg.enable_device(serial)
    cfg.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
    profile = pipeline.start(cfg)

    dev = profile.get_device()
    depth_sensor = dev.first_depth_sensor()
    saved_opts: dict[rs.option, float] = {}
    for opt, target_val in (
        (rs.option.emitter_enabled, 1.0),
        (rs.option.thermal_compensation, 0.0),
    ):
        if depth_sensor.supports(opt):
            try:
                saved_opts[opt] = float(depth_sensor.get_option(opt))
                depth_sensor.set_option(opt, target_val)
            except RuntimeError:
                pass

    for _ in range(30):
        pipeline.wait_for_frames(timeout_ms=3000)
    time.sleep(0.5)

    if not dev.is_auto_calibrated_device():
        pipeline.stop()
        raise RuntimeError("Connected device does not support auto-calibration.")
    return pipeline, dev.as_auto_calibrated_device(), saved_opts


def _restore_calib_options(
    pipeline: rs.pipeline, saved_opts: dict[rs.option, float]
) -> None:
    if not saved_opts:
        return
    try:
        depth_sensor = pipeline.get_active_profile().get_device().first_depth_sensor()
        for opt, prev_val in saved_opts.items():
            try:
                depth_sensor.set_option(opt, prev_val)
            except RuntimeError:
                pass
    except RuntimeError:
        pass


def _measure_center_depth_mm(pipeline: rs.pipeline, samples: int = 15) -> float | None:
    """Measure median depth (mm) across the central 40% patch before Tare."""
    try:
        profile = pipeline.get_active_profile()
        depth_scale = float(profile.get_device().first_depth_sensor().get_depth_scale())
    except RuntimeError:
        depth_scale = 0.001

    medians_mm: list[float] = []
    for _ in range(samples):
        try:
            fs = pipeline.wait_for_frames(timeout_ms=3000)
        except RuntimeError:
            break
        df = fs.get_depth_frame()
        if not df:
            continue
        arr = np.array(df.get_data(), copy=True)
        h, w = arr.shape
        y0, y1 = int(h * 0.30), int(h * 0.70)
        x0, x1 = int(w * 0.30), int(w * 0.70)
        roi = arr[y0:y1, x0:x1]
        valid = roi[roi > 0]
        if valid.size > 0:
            medians_mm.append(float(np.median(valid)) * depth_scale * 1000.0)
    if not medians_mm:
        return None
    return float(np.median(medians_mm))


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
    _print_device_info(dev, serial)
    dev, serial = _maybe_hw_reset(dev, serial, args.hw_reset)
    pipeline, cal_dev, saved_opts = _start_calib_pipeline(serial)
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
        _restore_calib_options(pipeline, saved_opts)
        try:
            pipeline.stop()
        except Exception:
            pass
    return 0


def _run_tare_once(
    pipeline: rs.pipeline,
    cal_dev: rs.auto_calibrated_device,
    distance_mm: float,
    cfg_dict: dict[str, int],
    on_progress: object,
    timeout_ms: int,
    host_assist: bool,
) -> tuple[list[int], object]:
    cfg_json = json.dumps(cfg_dict)
    table, health = cal_dev.run_tare_calibration(
        float(distance_mm), cfg_json, on_progress, timeout_ms
    )
    if host_assist and len(table) == 0:
        deadline = time.monotonic() + 30.0
        while len(table) == 0:
            if time.monotonic() > deadline:
                raise RuntimeError("Host-assisted Tare calibration timed out after 30 s.")
            fs = pipeline.wait_for_frames(timeout_ms=5000)
            df = fs.get_depth_frame()
            if not df:
                continue
            table, health = cal_dev.process_calibration_frame(df, on_progress, 10000)
    return table, health


def cmd_tare(args: argparse.Namespace) -> int:
    dev, serial = _find_device(args.serial)
    _print_device_info(dev, serial)
    dev, serial = _maybe_hw_reset(dev, serial, args.hw_reset)

    width, height, fps = (1280, 720, 30) if args.host_assist else (256, 144, 90)
    pipeline, cal_dev, saved_opts = _start_calib_pipeline(
        serial, width=width, height=height, fps=fps
    )
    try:
        base_cfg: dict[str, int] = {
            "host assistance": 1 if args.host_assist else 0,
            "speed": args.speed,
            "scan parameter": 0,
            "step count": 20,
            "apply preset": 0 if args.no_preset else 1,
            "accuracy": args.accuracy,
            "data sampling": args.data_sampling,
            "depth": 0,
        }
        if args.host_assist:
            base_cfg["resize factor"] = 1

        before_mm = _measure_center_depth_mm(pipeline)
        if before_mm is not None:
            err_mm = before_mm - float(args.distance_mm)
            print(
                f"Pre-Tare center depth: {before_mm:.1f} mm "
                f"(target: {args.distance_mm:.1f} mm, error: {err_mm:+.1f} mm)"
            )
        mode_desc = "host-assist 1280x720" if args.host_assist else "on-chip 256x144"
        print(
            f"Running Tare Calibration ({mode_desc}) against flat wall at {args.distance_mm:.1f} mm "
            f"(speed={args.speed}, accuracy={args.accuracy}, sampling={args.data_sampling}, "
            f"apply_preset={base_cfg['apply preset']})..."
        )
        last_pct = [-1]

        def _on_progress(pct: float) -> None:
            p = int(pct)
            if p >= last_pct[0] + 10 or p == 100:
                last_pct[0] = p
                print(f"  progress: {pct:.0f}%")

        table: list[int] = []
        health: object = 0.0
        for attempt in range(1, 4):
            cfg_attempt = dict(base_cfg)
            if attempt == 3 and not args.no_preset and not args.host_assist:
                cfg_attempt["apply preset"] = 0
                print("  Attempt 3/3: retrying with 'apply preset'=0 to avoid mid-stream preset switch...")
            try:
                table, health = _run_tare_once(
                    pipeline=pipeline,
                    cal_dev=cal_dev,
                    distance_mm=float(args.distance_mm),
                    cfg_dict=cfg_attempt,
                    on_progress=_on_progress,
                    timeout_ms=args.timeout_ms,
                    host_assist=args.host_assist,
                )
                break
            except RuntimeError as exc:
                msg = str(exc)
                if ("HW not ready" in msg or "-7" in msg) and attempt < 3:
                    print(f"  Attempt {attempt}/3 failed ({msg}); waiting 1.0 s and draining frames...")
                    time.sleep(1.0)
                    for _ in range(15):
                        pipeline.wait_for_frames(timeout_ms=3000)
                    last_pct[0] = -1
                    continue
                raise

        print(f"Tare finished. Health: {_format_health(health)}")
        _backup_and_apply(cal_dev, table, args.backup, args.apply)
    finally:
        _restore_calib_options(pipeline, saved_opts)
        try:
            pipeline.stop()
        except Exception:
            pass
    return 0


def parse_d400_coefficients_table(data: bytes) -> dict[str, object]:
    """Parse a 512-byte D400 coefficients calibration table."""
    if len(data) != 512:
        raise ValueError(f"Expected 512-byte D400 calibration table, got {len(data)} bytes.")
    ver_hi, ver_lo, ttype, tsize, param, crc = struct.unpack_from("<BBHIII", data, 0)
    floats = struct.unpack_from("<37f", data, 16)
    int_l = floats[0:9]
    int_r = floats[9:18]
    rot_l = floats[18:27]
    rot_r = floats[27:36]
    baseline_mm = float(floats[36])
    return {
        "version": f"{ver_hi}.{ver_lo}",
        "table_type": int(ttype),
        "table_size": int(tsize),
        "param": int(param),
        "crc32": int(crc),
        "intrinsic_left": {
            "fx": float(int_l[0]),
            "fy": float(int_l[1]),
            "px": float(int_l[2]),
            "py": float(int_l[3]),
        },
        "intrinsic_right": {
            "fx": float(int_r[0]),
            "fy": float(int_r[1]),
            "px": float(int_r[2]),
            "py": float(int_r[3]),
        },
        "world2left_rot": [float(v) for v in rot_l],
        "world2right_rot": [float(v) for v in rot_r],
        "baseline_mm": baseline_mm,
    }


def _table_horizontal_ray_theta(tbl: dict[str, object]) -> float:
    il = tbl["intrinsic_left"]
    ir = tbl["intrinsic_right"]
    rl = tbl["world2left_rot"]
    rr = tbl["world2right_rot"]
    # float3x3 is stored column-major, so R(0, 2) is index 6 and R(2, 2) is index 8.
    theta_r = float(ir["px"]) / float(ir["fx"]) + float(rr[6]) / float(rr[8])
    theta_l = float(il["px"]) / float(il["fx"]) + float(rl[6]) / float(rl[8])
    return theta_r - theta_l


def compute_disparity_alpha_from_tables(old_bytes: bytes, new_bytes: bytes) -> dict[str, float]:
    """Compute inverse-depth Tare correction alpha (1/m) between old and new tables."""
    old_tbl = parse_d400_coefficients_table(old_bytes)
    new_tbl = parse_d400_coefficients_table(new_bytes)
    dtheta_rad = _table_horizontal_ray_theta(new_tbl) - _table_horizontal_ray_theta(old_tbl)
    baseline_mm = abs(float(new_tbl["baseline_mm"]) or float(old_tbl["baseline_mm"]))
    baseline_m = baseline_mm / 1000.0
    alpha = dtheta_rad / baseline_m if baseline_m > 0.0 else 0.0
    return {
        "alpha": float(alpha),
        "dtheta_rad": float(dtheta_rad),
        "dpx_right_norm": float(new_tbl["intrinsic_right"]["px"]) - float(old_tbl["intrinsic_right"]["px"]),
        "drot_right_02": float(new_tbl["world2right_rot"][6]) - float(old_tbl["world2right_rot"][6]),
        "baseline_mm": float(baseline_mm),
    }


def cmd_dump_table(args: argparse.Namespace) -> int:
    dev, serial = _find_device(args.serial)
    _print_device_info(dev, serial)
    if not dev.is_auto_calibrated_device():
        print("Error: device does not support auto-calibration table access.", file=sys.stderr)
        return 1
    cal_dev = dev.as_auto_calibrated_device()
    table_bytes = bytes(cal_dev.get_calibration_table())
    out_path = args.output.expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(table_bytes)
    info = parse_d400_coefficients_table(table_bytes)
    print(
        f"Saved {len(table_bytes)}-byte calibration table to: {out_path} "
        f"(baseline={info['baseline_mm']:.3f} mm, right px={info['intrinsic_right']['px']:.6f})"
    )
    return 0


def cmd_compute_alpha(args: argparse.Namespace) -> int:
    if args.old is not None and args.new is not None:
        old_bytes = args.old.expanduser().resolve().read_bytes()
        new_bytes = args.new.expanduser().resolve().read_bytes()
        res = compute_disparity_alpha_from_tables(old_bytes, new_bytes)
        print("Calibration table diff (old -> new):")
        print(f"  baseline       : {res['baseline_mm']:.3f} mm")
        print(f"  dpx_right_norm : {res['dpx_right_norm']:+.7f}")
        print(f"  drot_right(0,2): {res['drot_right_02']:+.7f}")
        print(f"  dtheta         : {res['dtheta_rad']:+.7f} rad")
        print(f"  alpha          : {res['alpha']:+.6f} 1/m")
        print(f"\nUse with unpack_bag.py:\n  --depth-disparity-alpha {res['alpha']:.6f}")
        return 0

    if args.pre_tare_mm is not None and args.target_mm is not None:
        alpha = (1000.0 / float(args.target_mm)) - (1000.0 / float(args.pre_tare_mm))
        print(f"  pre_tare_mm : {args.pre_tare_mm:.2f} mm")
        print(f"  target_mm   : {args.target_mm:.2f} mm")
        print(f"  alpha       : {alpha:+.6f} 1/m")
        print(f"\nUse with unpack_bag.py:\n  --depth-disparity-alpha {alpha:.6f}")
        return 0

    print(
        "Error: pass either (--old OLD.bin --new NEW.bin) or (--pre-tare-mm PRE --target-mm TGT).",
        file=sys.stderr,
    )
    return 1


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
    p_occ.add_argument(
        "--hw-reset",
        action="store_true",
        help="Perform device hardware reset before opening calibration pipeline.",
    )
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
        "--data-sampling",
        type=int,
        choices=[0, 1],
        default=0,
        help="0=polling, 1=interrupt (default: 0).",
    )
    p_tare.add_argument(
        "--host-assist",
        action="store_true",
        help="Use host-assisted Tare mode (1280x720 @ 30fps + process_calibration_frame).",
    )
    p_tare.add_argument(
        "--no-preset",
        action="store_true",
        help="Keep current visual preset instead of letting firmware switch to High Accuracy.",
    )
    p_tare.add_argument(
        "--hw-reset",
        action="store_true",
        help="Perform device hardware reset before opening calibration pipeline.",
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

    p_dump = sub.add_parser(
        "dump-table",
        help="Read and save the active 512-byte calibration table from the camera.",
    )
    p_dump.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("./d455_calib_current.bin"),
        help="Output .bin path (default: ./d455_calib_current.bin).",
    )
    p_dump.add_argument("--serial", type=str, default=None, help="Optional camera serial number.")
    p_dump.set_defaults(func=cmd_dump_table)

    p_alpha = sub.add_parser(
        "compute-alpha",
        help="Compute --depth-disparity-alpha (1/m) for unpack_bag.py from two .bin tables or Tare depths.",
    )
    p_alpha.add_argument("--old", type=Path, default=None, help="Backup pre-Tare .bin table.")
    p_alpha.add_argument("--new", type=Path, default=None, help="Current post-Tare .bin table.")
    p_alpha.add_argument("--pre-tare-mm", type=float, default=None, help="Pre-Tare measured depth in mm.")
    p_alpha.add_argument("--target-mm", type=float, default=None, help="True target distance in mm.")
    p_alpha.set_defaults(func=cmd_compute_alpha)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
