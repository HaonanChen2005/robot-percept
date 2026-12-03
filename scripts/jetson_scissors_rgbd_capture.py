#!/usr/bin/env python3
"""On-Jetson same-frame RGB + native-depth capture for scissors hinge-angle calibration.

Run ON THE JETSON (the lab workstation does not receive raw D435 images).
Camera-only subscription; no robot I/O. Refuses an existing output directory.

For each saved pair:
  * RGB and depth source stamps differ by <= --max-delta-ms (default 1 ms);
  * each Image has a CameraInfo with the exact same header (no info reuse);
  * live CameraInfo is compared with the FoundationPose reference calibration
    (848x480 color / 640x480 depth); a mismatch aborts (profile not restored?).

Output layout (<out>/):
  color_000000.png, depth_000000.png, ...   color = bgr8 PNG, depth = 16UC1 PNG (raw units)
  snapshot.json                             robot-scissors-tags compatible (streams.color[].file)
  pair_000/ ...                             same layout as capture_pair.py "capture/" dir
                                            (rgb/depth/color_info/depth_info .cdr, rgb.bin, depth.bin,
                                             rgb.png, depth.png, pair.json) -> feed to replay_frame0
Usage:
  python3 jetson_scissors_rgbd_capture.py OUT_DIR --state closed [--frames 3] [--note "..."]
  python3 jetson_scissors_rgbd_capture.py OUT_DIR --state open --protractor-deg 20
"""
import argparse
import hashlib
import json
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import rclpy
from rclpy.qos import qos_profile_sensor_data
from rclpy.serialization import serialize_message
from rosidl_runtime_py.convert import message_to_ordereddict
from sensor_msgs.msg import CameraInfo, Image

TOPICS = {
    "rgb": "/cameras/d435/color/image_raw",
    "depth": "/cameras/d435/depth/image_rect_raw",
    "color_info": "/cameras/d435/color/camera_info",
    "depth_info": "/cameras/d435/depth/camera_info",
}
DEFAULT_REF = "/home/nvidia/foundationpose/results/scissors-sameframe-joint-20261201T060251Z/top-replay.json"


def stamp(m):
    return m.header.stamp.sec * 1_000_000_000 + m.header.stamp.nanosec


def plain_info(m):
    d = json.loads(json.dumps(message_to_ordereddict(m)))
    d["frame_id"] = d.pop("header")["frame_id"]
    return d


def info_record(m):
    return {"width": m.width, "height": m.height, "distortion_model": m.distortion_model,
            "k": list(m.k), "d": list(m.d), "frame_id": m.header.frame_id}


def decode(rgb, depth):
    assert rgb.encoding in ("rgb8", "bgr8"), rgb.encoding
    assert depth.encoding == "16UC1" and not depth.is_bigendian, depth.encoding
    rows = np.frombuffer(bytes(rgb.data), np.uint8).reshape(rgb.height, rgb.step)
    color = rows[:, :rgb.width * 3].reshape(rgb.height, rgb.width, 3)
    if rgb.encoding == "rgb8":
        color = cv2.cvtColor(color, cv2.COLOR_RGB2BGR)
    drows = np.frombuffer(bytes(depth.data), np.uint8).reshape(depth.height, depth.step)
    dep = drows[:, :depth.width * 2].copy().view("<u2").reshape(depth.height, depth.width)
    return color, dep


def find_pair(q, max_delta_ns, last_rgb_ns, min_gap_ns):
    """Newest RGB (after the gap) with exact-header infos and a depth within max_delta."""
    for rgb in reversed(q["rgb"]):
        if stamp(rgb) <= last_rgb_ns + min_gap_ns:
            break
        ci = next((m for m in q["color_info"] if m.header == rgb.header), None)
        if ci is None:
            continue
        cands = sorted((d for d in q["depth"] if abs(stamp(d) - stamp(rgb)) <= max_delta_ns),
                       key=lambda d: abs(stamp(d) - stamp(rgb)))
        for depth in cands:
            di = next((m for m in q["depth_info"] if m.header == depth.header), None)
            if di is not None:
                return dict(rgb=rgb, depth=depth, color_info=ci, depth_info=di)
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--state", required=True, choices=["closed", "open"], help="scissors state for this capture")
    ap.add_argument("--frames", type=int, default=3, help="number of RGB-D pairs (default 3)")
    ap.add_argument("--min-gap-ms", type=float, default=200.0, help="min time between saved pairs")
    ap.add_argument("--max-delta-ms", type=float, default=1.0, help="max |rgb - depth| stamp difference")
    ap.add_argument("--timeout", type=float, default=30.0)
    ap.add_argument("--protractor-deg", type=float, default=None, help="manual reference angle, if measured")
    ap.add_argument("--note", default="")
    ap.add_argument("--ref-config", default=DEFAULT_REF,
                    help="JSON with calibration.color/depth to compare live CameraInfo against")
    ap.add_argument("--no-calib-check", action="store_true")
    a = ap.parse_args()

    ref = None
    if not a.no_calib_check:
        ref_path = Path(a.ref_config)
        if not ref_path.is_file():
            sys.exit(f"reference config not found: {ref_path} (use --no-calib-check to skip)")
        cal = json.loads(ref_path.read_text())["calibration"]
        ref = {"color": cal["color"], "depth": cal["depth"]}
        depth_unit_m = cal.get("depth_unit_m", 0.001)
    else:
        depth_unit_m = 0.001

    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=False)

    rclpy.init()
    node = rclpy.create_node("scissors_rgbd_pair_capture")
    q = {k: deque(maxlen=60) for k in TOPICS}
    for k, topic in TOPICS.items():
        typ = Image if k in ("rgb", "depth") else CameraInfo
        node.create_subscription(typ, topic, lambda m, k=k: q[k].append(m), qos_profile_sensor_data)

    max_delta_ns = int(a.max_delta_ms * 1e6)
    min_gap_ns = int(a.min_gap_ms * 1e6)
    color_recs, depth_recs, pairs = [], [], []
    last_rgb_ns = -(10 ** 18)
    calib_checked = ref is None
    deadline = time.monotonic() + a.timeout
    try:
        while len(pairs) < a.frames and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.02)
            if not calib_checked and q["color_info"] and q["depth_info"]:
                for key, which in (("color_info", "color"), ("depth_info", "depth")):
                    live = plain_info(q[key][-1])
                    if live != ref[which]:
                        diff = {f: (live.get(f), ref[which].get(f)) for f in set(live) | set(ref[which])
                                if live.get(f) != ref[which].get(f)}
                        raise RuntimeError(f"{which} CameraInfo differs from reference (live, ref): {diff}\n"
                                           "Check D435 profile (color 848,480,60) or pass --no-calib-check.")
                calib_checked = True
                print("calibration check: live CameraInfo == reference", flush=True)
            if not calib_checked:
                continue
            sel = find_pair(q, max_delta_ns, last_rgb_ns, min_gap_ns)
            if sel is None:
                continue
            i = len(pairs)
            rgb, depth = sel["rgb"], sel["depth"]
            color, dep = decode(rgb, depth)
            cname, dname = f"color_{i:06d}.png", f"depth_{i:06d}.png"
            assert cv2.imwrite(str(out / cname), color)
            assert cv2.imwrite(str(out / dname), dep)

            pdir = out / f"pair_{i:03d}"
            pdir.mkdir()
            for key, msg in sel.items():
                (pdir / f"{key}.cdr").write_bytes(serialize_message(msg))
            (pdir / "rgb.bin").write_bytes(bytes(rgb.data))
            (pdir / "depth.bin").write_bytes(bytes(depth.data))
            assert cv2.imwrite(str(pdir / "rgb.png"), color)
            assert cv2.imwrite(str(pdir / "depth.png"), dep)

            valid = dep > 0
            vm = dep[valid].astype(float) * depth_unit_m
            h, w = dep.shape
            centre = dep[h // 3:2 * h // 3, w // 3:2 * w // 3]
            stats = {"valid_fraction": float(valid.mean()),
                     "median_valid_m": float(np.median(vm)) if vm.size else None,
                     "centre_valid_fraction": float((centre > 0).mean())}
            rec = {"rgb_stamp_ns": stamp(rgb), "depth_stamp_ns": stamp(depth),
                   "pair_delta_ns": abs(stamp(rgb) - stamp(depth)),
                   "rgb_sha256": hashlib.sha256(bytes(rgb.data)).hexdigest(),
                   "depth_sha256": hashlib.sha256(bytes(depth.data)).hexdigest(),
                   "depth_unit_m": depth_unit_m, "depth_stats": stats,
                   "messages": {k: {f: v for f, v in message_to_ordereddict(m).items() if f != "data"}
                                for k, m in sel.items()},
                   "capture_unix_ns": time.time_ns(), "freshness_verified": False}
            if ref is not None:
                rec["calibration"] = {**ref, "depth_unit_m": depth_unit_m}
            (pdir / "pair.json").write_text(json.dumps(rec, indent=2, default=str) + "\n")

            color_recs.append({"file": cname, "pair_dir": pdir.name, "stamp_ns": stamp(rgb),
                               "encoding": rgb.encoding, "stored_encoding": "bgr8",
                               "camera_info": info_record(sel["color_info"])})
            depth_recs.append({"file": dname, "pair_dir": pdir.name, "stamp_ns": stamp(depth),
                               "encoding": depth.encoding, "stored_encoding": "16UC1",
                               "camera_info": info_record(sel["depth_info"])})
            pairs.append(rec)
            last_rgb_ns = stamp(rgb)
            print(f"[{i + 1}/{a.frames}] delta={rec['pair_delta_ns'] / 1e6:.3f} ms  "
                  f"depth valid={stats['valid_fraction']:.2f} centre={stats['centre_valid_fraction']:.2f} "
                  f"median={stats['median_valid_m']}", flush=True)
    finally:
        counts = {k: len(v) for k, v in q.items()}
        node.destroy_node()
        rclpy.shutdown()

    (out / "snapshot.json").write_text(json.dumps({
        "schema_version": 1, "status": "rgbd_same_frame_capture_for_scissors",
        "label": out.name, "scissors_state": a.state, "protractor_deg": a.protractor_deg, "note": a.note,
        "source": "jetson local subscription, rgb/depth stamp delta <= %.3f ms, exact-header CameraInfo"
                  % a.max_delta_ms,
        "topics": TOPICS, "depth_unit_m": depth_unit_m,
        "calibration_checked_against": None if ref is None else a.ref_config,
        "streams": {"color": color_recs, "depth": depth_recs},
        "queue_counts_at_exit": counts}, indent=2) + "\n")
    print(f"saved {len(pairs)}/{a.frames} RGB-D pairs to {out}  queue_counts={counts}")
    return 0 if len(pairs) == a.frames else 1


if __name__ == "__main__":
    sys.exit(main())
