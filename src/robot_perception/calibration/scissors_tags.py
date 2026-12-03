#!/usr/bin/env python3
"""Offline AprilTag reference for the scissors hinge angle; never a control input.

Two tag36h11 stickers are rigidly attached, one per scissors part (default ID 0 on
bottom, ID 1 on top). From recorded color frames this tool:

  detect     per-frame tag pose (IPPE_SQUARE), reprojection error, static jitter,
             pose-flip ambiguity and overlays; use it to check the sticker mounting.
  calibrate  from a manifest of static captures at several opening angles: measure the
             tag opening angle, define zero from the closed capture(s), compare with the
             protractor and, when FoundationPose part poses are supplied, fit
             joint = s * (theta_fp - theta0).

Small tags (~30 mm at 0.6-0.75 m is only ~20-30 px) make single-tag 6D orientation
unreliable: IPPE flips give tens of degrees of error. With --extrinsics (scissors lying
on a level table, tags facing up) the table normal is known in the camera frame. It is
used to (1) pick the non-flipped IPPE solution and (2) measure the opening as the
in-plane angle between the tags after back-projecting their corners onto that plane
("planar", primary). The free 6D hinge-axis fit is still reported as a diagnostic.

Input frames come from ``robot-calibrate rgbd-snapshot`` directories (color_*.png +
snapshot.json carrying per-frame CameraInfo), or any directory of color_*.png with
``--k fx,fy,cx,cy``. Only color is used. Outputs are created exclusively, never
overwritten. Conventions: T_A_B maps B coordinates into A; metres; quaternions xyzw.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import sys

from .common import CalibrationError, positive, read_json, require, vision, write_json

DICTIONARY = "DICT_APRILTAG_36h11"
# solvePnP IPPE_SQUARE order = OpenCV marker corner order (TL, TR, BR, BL); tag z out of the face.
CORNER_SIGNS = ((-1, 1), (1, 1), (1, -1), (-1, -1))
WARN = {"reproj_rms_px": 1.0, "rot_jitter_deg": 0.5, "trans_jitter_mm": 1.0,
        "min_side_px": 30.0, "ambiguity_ratio": 0.6, "detection_rate": 1.0,
        "off_axis_deg": 2.0, "tag_vs_protractor_deg": 3.0}


# ---------------------------------------------------------------- rotations

def _rot():
    from scipy.spatial.transform import Rotation
    return Rotation


def wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


def rotation_angle_deg(matrix):
    return float(math.degrees(_rot().from_matrix(matrix).magnitude()))


def mean_rotation(matrices):
    return _rot().from_matrix(list(matrices)).mean().as_matrix()


def twist_angle(matrix, axis):
    """Signed rotation of ``matrix`` about unit ``axis`` (swing-twist decomposition)."""
    _, np = vision()
    x, y, z, w = _rot().from_matrix(matrix).as_quat()
    return wrap(2.0 * math.atan2(float(np.dot([x, y, z], axis)), w))


def axis_rotation(axis, angle):
    _, np = vision()
    return _rot().from_rotvec(np.asarray(axis, float) * angle).as_matrix()


# ---------------------------------------------------------------- detection

def parse_sizes(items):
    sizes = {}
    for item in items:
        key, sep, value = item.partition("=")
        require(sep == "=" and key.strip().isdigit(), f"--tag-size must be ID=METRES, got {item!r}")
        size = float(value)
        require(positive(size) and size < 0.5, f"Tag {key} size must be the measured black border in metres")
        sizes[int(key)] = size
    return sizes


def load_frames(directory, k_override=None):
    """Return [(image_path, K 3x3, dist)] for color frames of one capture directory."""
    _, np = vision()
    directory = Path(directory)
    require(directory.is_dir(), f"Not a capture directory: {directory}")
    snapshot = directory / "snapshot.json"
    frames = []
    if k_override is None:
        require(snapshot.is_file(), f"{directory}: no snapshot.json; pass --k fx,fy,cx,cy explicitly")
        for record in read_json(snapshot)["streams"]["color"]:
            info = record["camera_info"]
            require(info["distortion_model"] in ("plumb_bob", "rational_polynomial"),
                    f"Unsupported distortion model {info['distortion_model']}")
            frames.append((directory / record["file"], np.array(info["k"], float).reshape(3, 3),
                           np.array(info["d"], float)))
    else:
        fx, fy, cx, cy = k_override
        k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
        for path in sorted(directory.glob("color_*.png")):
            frames.append((path, k, np.zeros(5)))
    require(frames, f"{directory}: no color frames")
    return frames


REFINE = ("contour", "none", "subpix", "apriltag")


def make_detector(refine="contour"):
    """Contour refinement is the default: on rendered 20-30 px tags SUBPIX biased the
    planar angle by 1.5-2.3 deg while CONTOUR stayed within ~0.5 deg."""
    cv2, _ = vision()
    require(refine in REFINE, f"corner refinement must be one of {REFINE}")
    method = getattr(cv2.aruco, f"CORNER_REFINE_{refine.upper()}")
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    if hasattr(cv2.aruco, "ArucoDetector"):
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = method
        detector = cv2.aruco.ArucoDetector(dictionary, params)
        return lambda gray: detector.detectMarkers(gray)
    params = cv2.aruco.DetectorParameters_create()
    params.cornerRefinementMethod = method
    return lambda gray: cv2.aruco.detectMarkers(gray, dictionary, parameters=params)


def tag_pose(corners, size, k, dist, normal=None):
    """IPPE_SQUARE pose T_cam_tag plus reprojection RMS and best/second error ratio.

    With ``normal`` (expected tag +z in the camera frame) the solution whose z axis is
    closer to it is chosen instead of the lower-error one: for small tags the two
    IPPE solutions have nearly equal error and the lower one is often the flip.
    """
    cv2, np = vision()
    half = size / 2.0
    obj = np.array([[sx * half, sy * half, 0.0] for sx, sy in CORNER_SIGNS])
    img = np.asarray(corners, float).reshape(4, 2)
    count, rvecs, tvecs, errors = cv2.solvePnPGeneric(obj, img, k, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    require(count >= 1, "IPPE_SQUARE failed")
    errors = np.asarray(errors, float).reshape(-1)
    order = np.argsort(errors)
    best = int(order[0])
    ratio = float(errors[order[0]] / errors[order[1]]) if count > 1 and errors[order[1]] > 0 else 0.0
    flipped = False
    if normal is not None and count > 1:
        align = [float(cv2.Rodrigues(rvecs[i])[0][:, 2] @ normal) for i in range(count)]
        choice = int(np.argmax(align))
        flipped, best = choice != best, choice
    rotation, _ = cv2.Rodrigues(rvecs[best])
    t = np.asarray(tvecs[best], float).reshape(3)
    projected, _ = cv2.projectPoints(obj, rvecs[best], tvecs[best], k, dist)
    rms = float(np.sqrt(np.mean(np.sum((projected.reshape(4, 2) - img) ** 2, axis=1))))
    sides = np.linalg.norm(img - np.roll(img, -1, axis=0), axis=1)
    tilt = None if normal is None else math.degrees(math.acos(max(-1.0, min(1.0, float(rotation[:, 2] @ normal)))))
    return {"R": rotation, "t": t, "reproj_rms_px": rms, "ambiguity_ratio": ratio,
            "min_side_px": float(sides.min()), "chose_higher_error_solution": flipped,
            "tilt_from_plane_deg": tilt}


def plane_basis(normal):
    _, np = vision()
    n = np.asarray(normal, float) / np.linalg.norm(normal)
    helper = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(helper, n)
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(n, e1), n  # right-handed, e1 x e2 = n


def planar_heading(corners, k, dist, normal):
    """In-plane heading (rad) of the tag x axis after back-projecting corners onto n.X = 1.

    The plane offset only scales the back-projected points, so angles do not depend on it.
    """
    cv2, np = vision()
    pts = cv2.undistortPoints(np.asarray(corners, float).reshape(-1, 1, 2), k, dist).reshape(4, 2)
    rays = np.hstack([pts, np.ones((4, 1))])
    e1, e2, n = plane_basis(normal)
    denom = rays @ n
    require(np.all(np.abs(denom) > 1e-6), "Tag ray parallel to table plane")
    xyz = rays / denom[:, None]
    uv = np.stack([xyz @ e1, xyz @ e2], axis=1)
    tl, tr, br, bl = uv
    x_dir, y_dir = (tr + br) - (tl + bl), (tl + tr) - (bl + br)
    # tag +y is tag +x rotated by +90 deg about the (up) normal; average both estimates.
    z = complex(*x_dir) / abs(complex(*x_dir)) + complex(*y_dir) / abs(complex(*y_dir)) * complex(0, -1)
    return math.atan2(z.imag, z.real)


def normal_from_extrinsics(path):
    """Table normal (base_link +z, table assumed level) in d435_color_optical_frame."""
    _, np = vision()
    record = read_json(path)
    for item in record.get("transforms", []):
        if item.get("from_frame") == "d435_color_optical_frame" and item.get("to_frame") == "base_link":
            r_base_cam = np.array(item["matrix"], float)[:3, :3]
            return r_base_cam.T @ np.array([0, 0, 1.0])
    raise CalibrationError(f"{path}: no d435_color_optical_frame -> base_link transform")


def detect_capture(directory, sizes, roles, k_override=None, overlay_dir=None, normal=None, refine="contour",
                   upscale=2):
    """Detect both tags in every frame of one static capture and summarise it.

    ``upscale`` > 1 detects on a cubic-upsampled image and maps corners back; on real
    848x480 frames with ~15-20 px tags this raised the detection rate from 13/30 to 25/30.
    """
    cv2, np = vision()
    require(type(upscale) is int and 1 <= upscale <= 4, "upscale must be an integer in [1,4]")
    base_detect = make_detector(refine)

    def detect(gray):
        if upscale == 1:
            return base_detect(gray)
        big = cv2.resize(gray, None, fx=upscale, fy=upscale, interpolation=cv2.INTER_CUBIC)
        corners, ids, rejected = base_detect(big)
        # pixel-centre convention: x_small = (x_big + 0.5) / s - 0.5
        corners = tuple(((c + 0.5) / upscale - 0.5).astype(np.float32) for c in corners)
        return corners, ids, rejected
    frames = load_frames(directory, k_override)
    per_frame, poses = [], {role: [] for role in roles}
    overlay_written = False
    for path, k, dist in frames:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        require(image is not None, f"Cannot read {path}")
        corners, ids, _ = detect(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
        found = {} if ids is None else {int(i): c for i, c in zip(ids.reshape(-1), corners)}
        row = {"file": path.name}
        for role, tag_id in roles.items():
            if tag_id not in found:
                row[role] = None
                continue
            pose = tag_pose(found[tag_id], sizes[tag_id], k, dist, normal)
            if normal is not None:
                pose["heading"] = planar_heading(found[tag_id], k, dist, normal)
            poses[role].append(pose)
            row[role] = {"reproj_rms_px": pose["reproj_rms_px"], "ambiguity_ratio": pose["ambiguity_ratio"],
                         "min_side_px": pose["min_side_px"], "t_cam_tag_m": pose["t"].tolist(),
                         "quat_cam_tag_xyzw": _rot().from_matrix(pose["R"]).as_quat().tolist(),
                         "chose_higher_error_solution": pose["chose_higher_error_solution"],
                         "tilt_from_plane_deg": pose["tilt_from_plane_deg"]}
        if row["bottom"] and row["top"]:
            r_rel = poses["bottom"][-1]["R"].T @ poses["top"][-1]["R"]
            row["R_bottomtag_toptag"] = r_rel.tolist()
            if normal is not None:
                row["planar_rel_rad"] = wrap(poses["top"][-1]["heading"] - poses["bottom"][-1]["heading"])
        per_frame.append(row)
        if overlay_dir is not None and not overlay_written:
            vis = image.copy()
            if ids is not None:
                cv2.aruco.drawDetectedMarkers(vis, corners, ids)
            for role, tag_id in roles.items():
                if row[role]:
                    pose = poses[role][-1]
                    rvec, _ = cv2.Rodrigues(pose["R"])
                    cv2.drawFrameAxes(vis, k, dist, rvec, pose["t"], sizes[tag_id] * 0.75, 2)
            ok, png = cv2.imencode(".png", vis)
            require(ok, "overlay encoding failed")
            with (Path(overlay_dir) / f"{Path(directory).name}_overlay.png").open("xb") as out:
                out.write(png.tobytes())
            overlay_written = True
    return summarise(directory, per_frame, poses, len(frames))


def summarise(directory, per_frame, poses, n_frames):
    _, np = vision()
    summary = {"capture": str(Path(directory).resolve()), "frames": n_frames, "warnings": []}
    for role, items in poses.items():
        rate = len(items) / n_frames
        entry = {"detected_frames": len(items), "detection_rate": rate}
        if items:
            mean_r = mean_rotation(p["R"] for p in items)
            ts = np.array([p["t"] for p in items])
            entry.update(
                quat_cam_tag_xyzw=_rot().from_matrix(mean_r).as_quat().tolist(),
                t_cam_tag_m=np.median(ts, axis=0).tolist(),
                distance_m=float(np.linalg.norm(np.median(ts, axis=0))),
                rot_jitter_deg=float(np.std([rotation_angle_deg(mean_r.T @ p["R"]) for p in items])
                                     if len(items) > 1 else 0.0),
                rot_jitter_max_deg=float(max(rotation_angle_deg(mean_r.T @ p["R"]) for p in items)),
                trans_jitter_mm=float(np.linalg.norm(ts.std(axis=0)) * 1000),
                reproj_rms_px_max=float(max(p["reproj_rms_px"] for p in items)),
                ambiguity_ratio_max=float(max(p["ambiguity_ratio"] for p in items)),
                min_side_px=float(min(p["min_side_px"] for p in items)))
            if items[0]["tilt_from_plane_deg"] is not None:
                entry["tilt_from_plane_deg_max"] = float(max(p["tilt_from_plane_deg"] for p in items))
                entry["higher_error_solution_frames"] = int(sum(p["chose_higher_error_solution"] for p in items))
                if entry["tilt_from_plane_deg_max"] > 25:
                    summary["warnings"].append(f"{role}: tag tilted {entry['tilt_from_plane_deg_max']:.0f} deg "
                                               "from table normal (flip or not lying flat)")
            for key, limit, bad in (("reproj_rms_px_max", WARN["reproj_rms_px"], lambda v, l: v > l),
                                    ("rot_jitter_max_deg", 2 * WARN["rot_jitter_deg"], lambda v, l: v > l),
                                    ("trans_jitter_mm", WARN["trans_jitter_mm"], lambda v, l: v > l),
                                    ("ambiguity_ratio_max", WARN["ambiguity_ratio"], lambda v, l: v > l),
                                    ("min_side_px", WARN["min_side_px"], lambda v, l: v < l)):
                if key == "ambiguity_ratio_max" and items[0]["tilt_from_plane_deg"] is not None:
                    continue  # flips are resolved by the table normal
                if bad(entry[key], limit):
                    summary["warnings"].append(f"{role}: {key}={entry[key]:.3g} (limit {limit})")
        if rate < WARN["detection_rate"]:
            summary["warnings"].append(f"{role}: detected in {len(items)}/{n_frames} frames")
        summary[role] = entry
    rels = [np.array(r["R_bottomtag_toptag"]) for r in per_frame if "R_bottomtag_toptag" in r]
    if rels:
        mean_rel = mean_rotation(rels)
        summary["R_bottomtag_toptag"] = mean_rel.tolist()
        summary["relative_jitter_max_deg"] = float(max(rotation_angle_deg(mean_rel.T @ r) for r in rels))
    planar = [r["planar_rel_rad"] for r in per_frame if "planar_rel_rad" in r]
    if planar:
        z = np.mean(np.exp(1j * np.array(planar)))
        mean = float(np.angle(z))
        summary["planar_rel_rad"] = mean
        summary["planar_rel_jitter_max_deg"] = float(max(abs(math.degrees(wrap(p - mean))) for p in planar))
    summary["per_frame"] = per_frame
    return summary


# ---------------------------------------------------------------- calibration math

def fit_hinge(rel_by_capture, protractor_deg, min_open_deg=5.0):
    """Fit hinge axis (bottom-tag frame), zero and sign from per-capture relative rotations.

    rel_by_capture: {id: R_bottomtag_toptag}; protractor_deg: {id: reading}. Captures with
    reading 0 define zero. Top rotates about a fixed axis a in the bottom-tag frame, so
    R(theta) = Rot_a(theta) @ R(0) and D_i = R_i @ R_ref.T = Rot_a(theta_i).
    """
    _, np = vision()
    closed = [cid for cid, deg in protractor_deg.items() if abs(deg) < 1e-9]
    require(closed, "Manifest needs at least one fully closed capture with protractor_deg = 0")
    r_ref = mean_rotation(rel_by_capture[c] for c in closed)
    deltas = {cid: r @ r_ref.T for cid, r in rel_by_capture.items()}
    rotvecs = {cid: _rot().from_matrix(d).as_rotvec() for cid, d in deltas.items()}
    open_ids = [cid for cid, v in rotvecs.items() if math.degrees(np.linalg.norm(v)) > min_open_deg]
    require(len(open_ids) >= 2, f"Need >= 2 captures opened more than {min_open_deg} deg to fit the hinge axis")
    stack = np.array([rotvecs[c] for c in open_ids])
    axis = np.linalg.svd(stack)[2][0]
    if sum(protractor_deg[c] * float(rotvecs[c] @ axis) for c in open_ids) < 0:
        axis = -axis  # positive angle = opening, as read on the protractor
    axis_spread = [math.degrees(math.acos(min(1.0, abs(float(v @ axis)) / np.linalg.norm(v)))) for v in stack]
    per_capture = {}
    for cid, d in deltas.items():
        theta = twist_angle(d, axis)
        off_axis = rotation_angle_deg(axis_rotation(axis, theta).T @ d)
        per_capture[cid] = {"theta_tag_deg": math.degrees(theta), "off_axis_deg": off_axis,
                            "protractor_deg": protractor_deg[cid],
                            "tag_minus_protractor_deg": math.degrees(theta) - protractor_deg[cid]}
    return {"axis_in_bottom_tag": axis.tolist(), "closed_captures": closed,
            "axis_spread_deg_max": float(max(axis_spread)), "per_capture": per_capture}


def fit_planar(planar_by_capture, protractor_deg):
    """Opening angle from the in-plane tag angle; zero = closed captures, sign = protractor."""
    _, np = vision()
    closed = [cid for cid, deg in protractor_deg.items() if abs(deg) < 1e-9]
    require(closed, "Manifest needs at least one fully closed capture with protractor_deg = 0")
    ref = float(np.angle(np.mean([np.exp(1j * planar_by_capture[c]) for c in closed])))
    theta = {cid: wrap(v - ref) for cid, v in planar_by_capture.items()}
    sign = 1.0 if sum(protractor_deg[c] * theta[c] for c in theta) >= 0 else -1.0
    per_capture = {}
    for cid, value in theta.items():
        deg = math.degrees(sign * value)
        per_capture[cid] = {"theta_tag_deg": deg, "protractor_deg": protractor_deg[cid],
                            "tag_minus_protractor_deg": deg - protractor_deg[cid]}
    return {"method": "planar_in_table_plane", "closed_captures": closed,
            "sign_about_table_normal": int(sign), "per_capture": per_capture}


def fp_candidate(q_bottom, q_top):
    """Doc convention: Rrel = Rb^T Rt, theta = atan2(Rrel[0,1], Rrel[0,0]), hinge axis [0,0,-1]."""
    rb = _rot().from_quat(q_bottom).as_matrix()
    rt = _rot().from_quat(q_top).as_matrix()
    rel = rb.T @ rt
    theta = math.atan2(rel[0, 1], rel[0, 0])
    residual = rotation_angle_deg(axis_rotation([0, 0, -1], theta).T @ rel)
    return theta, residual


def fit_zero_sign(theta_fp, theta_tag):
    """theta_tag ~= s * (theta_fp - theta0); s in {+1,-1}; also report a free-slope diagnostic."""
    _, np = vision()
    fp, tag = np.asarray(theta_fp, float), np.asarray(theta_tag, float)
    require(len(fp) >= 2 and np.ptp(tag) > math.radians(5), "Need FP poses at >= 2 clearly different angles")
    sign = 1.0 if float(np.cov(fp, tag)[0, 1]) >= 0 else -1.0
    theta0 = float(np.mean([wrap(f - sign * t) for f, t in zip(fp, tag)]))
    predicted = np.array([sign * wrap(f - theta0) for f in fp])
    residual = predicted - tag
    slope, intercept = np.polyfit(tag, fp, 1)
    return {"sign": int(sign), "theta0_rad": theta0, "theta0_deg": math.degrees(theta0),
            "residual_deg": np.degrees(residual).tolist(),
            "residual_rms_deg": float(math.degrees(np.sqrt(np.mean(residual ** 2)))),
            "residual_max_abs_deg": float(math.degrees(np.max(np.abs(residual)))),
            "bias_deg": float(math.degrees(np.mean(residual))),
            "diagnostic_free_slope_fp_vs_tag": float(slope),
            "diagnostic_free_intercept_deg": float(math.degrees(intercept))}


# ---------------------------------------------------------------- commands

def new_dir(path):
    path = Path(path)
    require(not path.exists() and not path.is_symlink(), f"Refusing existing output: {path}")
    path.mkdir(parents=True)
    return path


def roles_from(args, sizes):
    roles = {"bottom": args.bottom_id, "top": args.top_id}
    require(args.bottom_id != args.top_id, "bottom and top tag IDs must differ")
    for role, tag_id in roles.items():
        require(tag_id in sizes, f"No measured --tag-size for {role} tag ID {tag_id}")
    return roles


def print_capture(summary):
    name = Path(summary["capture"]).name
    parts = []
    for role in ("bottom", "top"):
        e = summary[role]
        if e["detected_frames"]:
            parts.append(f"{role}: {e['detected_frames']}/{summary['frames']} det, side {e['min_side_px']:.0f}px, "
                         f"reproj<={e['reproj_rms_px_max']:.2f}px, jitter {e['rot_jitter_max_deg']:.2f}deg/"
                         f"{e['trans_jitter_mm']:.2f}mm, amb {e['ambiguity_ratio_max']:.2f}")
        else:
            parts.append(f"{role}: NOT DETECTED")
    print(f"[{name}] " + " | ".join(parts))
    if "relative_jitter_max_deg" in summary:
        print(f"    relative bottom->top 6D jitter max {summary['relative_jitter_max_deg']:.2f} deg")
    if "planar_rel_rad" in summary:
        print(f"    planar top-bottom angle {math.degrees(summary['planar_rel_rad']):.2f} deg, "
              f"jitter max {summary['planar_rel_jitter_max_deg']:.2f} deg")
    for warning in summary["warnings"]:
        print(f"    WARNING {warning}")


def cmd_detect(args):
    sizes = parse_sizes(args.tag_size)
    roles = roles_from(args, sizes)
    normal = normal_from_extrinsics(args.extrinsics) if args.extrinsics else None
    out = new_dir(args.output)
    summaries = []
    for directory in args.capture:
        summary = detect_capture(directory, sizes, roles, args.k, out, normal, args.corner_refine, args.upscale)
        print_capture(summary)
        summaries.append(summary)
    write_json(out / "detections.json", {"status": "offline_reference_only", "dictionary": DICTIONARY,
                                         "roles": roles, "tag_sizes_m": {str(k): v for k, v in sizes.items()},
                                         "captures": summaries})
    print(f"wrote {out}")
    return 0 if all(not s["warnings"] for s in summaries) else 1


def cmd_calibrate(args):
    _, np = vision()
    sizes = parse_sizes(args.tag_size)
    roles = roles_from(args, sizes)
    manifest_path = Path(args.manifest)
    manifest = read_json(manifest_path)
    captures = manifest.get("captures")
    require(isinstance(captures, list) and captures, "manifest.captures must be a non-empty list")
    ids = [c.get("id") for c in captures]
    require(all(isinstance(i, str) and i for i in ids) and len(set(ids)) == len(ids), "capture ids must be unique strings")
    normal = normal_from_extrinsics(args.extrinsics) if args.extrinsics else None
    out = new_dir(args.output)
    summaries, rel, protractor, planar = {}, {}, {}, {}
    for capture in captures:
        directory = Path(capture["capture"])
        if not directory.is_absolute():
            directory = manifest_path.parent / directory
        summary = detect_capture(directory, sizes, roles, args.k, out, normal, args.corner_refine, args.upscale)
        print_capture(summary)
        summaries[capture["id"]] = summary
        if normal is not None and "planar_rel_rad" in summary:
            planar[capture["id"]] = summary["planar_rel_rad"]
        require("R_bottomtag_toptag" in summary, f"{capture['id']}: both tags never detected in the same frame")
        rel[capture["id"]] = np.array(summary["R_bottomtag_toptag"])
        require(type(capture.get("protractor_deg")) in (int, float), f"{capture['id']}: protractor_deg required")
        protractor[capture["id"]] = float(capture["protractor_deg"])
    try:
        six_dof = fit_hinge(rel, protractor)
    except CalibrationError:
        if normal is None:
            raise
        six_dof = None  # diagnostic only in table-plane mode
    if normal is not None:
        hinge = fit_planar(planar, protractor)
        hinge["table_normal_in_color_optical"] = normal.tolist()
        hinge["extrinsics"] = str(Path(args.extrinsics).resolve())
        if six_dof is not None:
            for cid, row in hinge["per_capture"].items():
                diag = six_dof["per_capture"][cid]
                row.update(theta_6dof_deg=diag["theta_tag_deg"], off_axis_deg=diag["off_axis_deg"])
            hinge["six_dof_diagnostic_axis_in_bottom_tag"] = six_dof["axis_in_bottom_tag"]
    else:
        hinge = dict(six_dof, method="six_dof_free_axis")
    result = {"status": "offline_reference_only_not_control_input", "dictionary": DICTIONARY, "roles": roles,
              "tag_sizes_m": {str(k): v for k, v in sizes.items()}, "manifest": str(manifest_path.resolve()),
              "hinge_from_tags": hinge, "warnings": []}
    if normal is None:
        result["warnings"].append("no --extrinsics: six-DoF tag angles are unreliable for small tags (IPPE flips)")
    for cid, row in hinge["per_capture"].items():
        if normal is None and row["off_axis_deg"] > WARN["off_axis_deg"]:
            result["warnings"].append(f"{cid}: tag off-axis residual {row['off_axis_deg']:.2f} deg")
        if "planar_rel_jitter_max_deg" in summaries[cid] and summaries[cid]["planar_rel_jitter_max_deg"] > 1.0:
            result["warnings"].append(f"{cid}: planar angle jitter {summaries[cid]['planar_rel_jitter_max_deg']:.2f} deg")
        if abs(row["tag_minus_protractor_deg"]) > WARN["tag_vs_protractor_deg"]:
            result["warnings"].append(f"{cid}: tag-protractor {row['tag_minus_protractor_deg']:+.2f} deg")
        result["warnings"].extend(f"{cid}: {w}" for w in summaries[cid]["warnings"])
    fp_ids = [c["id"] for c in captures if c.get("fp")]
    if fp_ids:
        theta_fp, theta_tag = [], []
        for capture in captures:
            if not capture.get("fp"):
                continue
            theta, residual = fp_candidate(capture["fp"]["bottom_quaternion_xyzw"],
                                           capture["fp"]["top_quaternion_xyzw"])
            row = hinge["per_capture"][capture["id"]]
            row.update(theta_fp_candidate_deg=math.degrees(theta), fp_hinge_residual_deg=residual)
            theta_fp.append(theta)
            theta_tag.append(math.radians(row["theta_tag_deg"]))
        fit = fit_zero_sign(theta_fp, theta_tag)
        for cid, err in zip(fp_ids, fit["residual_deg"]):
            hinge["per_capture"][cid]["fp_joint_minus_tag_deg"] = err
        result["fp_joint_mapping"] = {
            "formula": "physical_opening_rad = sign * wrap(theta_fp_candidate - theta0_rad); 0 = fully closed",
            "theta_fp_candidate": "atan2(Rrel[0,1], Rrel[0,0]), Rrel = R_bottom^T R_top (FP original_mesh_origin)",
            "sim_note": "equals simulator joint_pos only if sim zero is the closed pose and axis [0,0,-1] "
                        "opens positively; confirm against the URDF before use",
            **fit}
    write_json(out / "calibration.json", result)
    with (out / "per_capture.csv").open("x", newline="") as stream:
        keys = ["protractor_deg", "theta_tag_deg", "tag_minus_protractor_deg", "theta_6dof_deg", "off_axis_deg",
                "theta_fp_candidate_deg", "fp_hinge_residual_deg", "fp_joint_minus_tag_deg"]
        writer = csv.writer(stream)
        writer.writerow(["id"] + keys)
        for cid, row in hinge["per_capture"].items():
            writer.writerow([cid] + [("" if row.get(k) is None else f"{row[k]:.3f}") for k in keys])
    print(f"\nmethod: {hinge['method']}")
    if "axis_in_bottom_tag" in hinge:
        print("hinge axis in bottom-tag frame:", np.round(hinge["axis_in_bottom_tag"], 4).tolist(),
              f"(spread max {hinge['axis_spread_deg_max']:.2f} deg)")
    print(f"{'id':<16}{'protr':>8}{'tag':>9}{'tag-pr':>8}{'offax':>7}{'fp':>9}{'fp-tag':>8}")
    for cid, row in hinge["per_capture"].items():
        fp = row.get("theta_fp_candidate_deg")
        err = row.get("fp_joint_minus_tag_deg")
        print(f"{cid:<16}{row['protractor_deg']:>8.2f}{row['theta_tag_deg']:>9.2f}"
              f"{row['tag_minus_protractor_deg']:>8.2f}{'' if row.get('off_axis_deg') is None else format(row['off_axis_deg'], '7.2f'):>7}"
              f"{'' if fp is None else f'{fp:9.2f}':>9}{'' if err is None else f'{err:8.2f}':>8}")
    if fp_ids:
        m = result["fp_joint_mapping"]
        print(f"\nFP mapping: opening = {m['sign']:+d} * (theta_fp - {m['theta0_deg']:.3f} deg); "
              f"residual RMS {m['residual_rms_deg']:.2f} deg, max {m['residual_max_abs_deg']:.2f} deg, "
              f"free slope {m['diagnostic_free_slope_fp_vs_tag']:.3f}")
    for warning in result["warnings"]:
        print("WARNING", warning)
    print(f"wrote {out}")
    return 0


def parse_k(text):
    values = [float(x) for x in text.split(",")]
    require(len(values) == 4 and all(positive(v) for v in values), "--k must be fx,fy,cx,cy")
    return values


def parser():
    root = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = root.add_subparsers(dest="command", required=True)
    for name, helptext in (("detect", "Per-capture tag detection/pose quality check"),
                           ("calibrate", "Hinge axis, zero/sign and optional FP comparison from a manifest")):
        sub = commands.add_parser(name, help=helptext)
        sub.add_argument("--tag-size", action="append", required=True,
                         help="ID=METRES measured black outer border, e.g. 0=0.0300; repeat per ID")
        sub.add_argument("--bottom-id", type=int, default=0)
        sub.add_argument("--top-id", type=int, default=1)
        sub.add_argument("--k", type=parse_k, help="fx,fy,cx,cy when the capture has no snapshot.json")
        sub.add_argument("--extrinsics", help="Camera extrinsics JSON (T_base_color); enables table-plane mode. "
                                              "Requires scissors lying on a level table, tags facing up")
        sub.add_argument("--corner-refine", choices=REFINE, default="contour")
        sub.add_argument("--upscale", type=int, default=2, help="Detect on an N x upsampled image (1 = off)")
        sub.add_argument("--output", required=True, help="New directory; never overwritten")
    commands.choices["detect"].add_argument("capture", nargs="+", help="Capture directories (static scene each)")
    commands.choices["calibrate"].add_argument("--manifest", required=True, help="JSON: see docs")
    return root


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        return cmd_detect(args) if args.command == "detect" else cmd_calibrate(args)
    except (CalibrationError, KeyError, OSError, ValueError) as exc:
        print(f"scissors-tags failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
