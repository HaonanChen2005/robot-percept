"""Synthetic checks for the scissors AprilTag hinge reference (rendered tags, known hinge)."""
import contextlib
import io
import json
import math
from pathlib import Path
import tempfile
import unittest

from robot_perception.calibration import scissors_tags as st
from robot_perception.calibration.common import read_json, vision

cv2, np = vision()
from scipy.spatial.transform import Rotation  # noqa: E402

K = np.array([[603.6, 0, 430.9], [0, 603.4, 245.5], [0, 0, 1.0]])
SIZE = 0.030
HINGE_AXIS_B = np.array([0.05, -0.03, 1.0]) / np.linalg.norm([0.05, -0.03, 1.0])
PIVOT_B = np.array([0.035, 0.03, 0.0])
T_B_T0 = np.eye(4)
T_B_T0[:3, :3] = Rotation.from_euler("z", 8, degrees=True).as_matrix()
T_B_T0[:3, 3] = [0.065, -0.005, 0.002]
T_CAM_B = np.eye(4)
T_CAM_B[:3, :3] = Rotation.from_euler("xyz", [200, 10, 15], degrees=True).as_matrix()
T_CAM_B[:3, 3] = [-0.05, 0.0, 0.45]


def marker_image(tag_id, unit=40):
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    make = getattr(cv2.aruco, "generateImageMarker", None) or cv2.aruco.drawMarker
    black = make(dictionary, tag_id, 8 * unit)
    return cv2.copyMakeBorder(black, unit, unit, unit, unit, cv2.BORDER_CONSTANT, value=255), unit


def render(canvas, tag_id, t_cam_tag):
    img, unit = marker_image(tag_id)
    half = SIZE / 2
    obj = np.array([[sx * half, sy * half, 0.0] for sx, sy in st.CORNER_SIGNS])
    cam = (t_cam_tag[:3, :3] @ obj.T).T + t_cam_tag[:3, 3]
    proj = (K @ cam.T).T
    proj = proj[:, :2] / proj[:, 2:]
    lo, hi = unit - 0.5, 9 * unit - 0.5  # pixel-centre convention: outer edge of the black border
    src = np.array([[lo, lo], [hi, lo], [hi, hi], [lo, hi]], np.float32)
    h = cv2.getPerspectiveTransform(src, proj.astype(np.float32))
    size = (canvas.shape[1], canvas.shape[0])
    warped = cv2.warpPerspective(img, h, size, flags=cv2.INTER_AREA, borderValue=0)
    mask = cv2.warpPerspective(np.full_like(img, 255), h, size, flags=cv2.INTER_NEAREST, borderValue=0)
    canvas[mask > 0] = warped[mask > 0][:, None]


def top_pose(theta):
    rot = np.eye(4)
    rot[:3, :3] = Rotation.from_rotvec(HINGE_AXIS_B * theta).as_matrix()
    rot[:3, 3] = PIVOT_B - rot[:3, :3] @ PIVOT_B
    return rot @ T_B_T0


def camera_pose(distance):
    pose = T_CAM_B.copy()
    pose[2, 3] = distance
    return pose


def write_capture(directory, theta, frames=3, t_cam_b=T_CAM_B):
    directory.mkdir(parents=True)
    for i in range(frames):
        canvas = np.full((480, 848, 3), 200, np.uint8)
        render(canvas, 0, t_cam_b)
        render(canvas, 1, t_cam_b @ top_pose(theta))
        cv2.imwrite(str(directory / f"color_{i:06d}.png"), canvas)


def quiet(fn, *args):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args)


class HingeMathTests(unittest.TestCase):
    def test_fit_hinge_recovers_axis_angles_and_sign(self):
        rel, protractor = {}, {}
        for deg in (0, 12, 25, 40, 55):
            rel[f"a{deg}"] = top_pose(math.radians(deg))[:3, :3]
            protractor[f"a{deg}"] = deg + 0.5 * (deg > 0)
        result = st.fit_hinge(rel, protractor)
        self.assertGreater(float(np.dot(result["axis_in_bottom_tag"], HINGE_AXIS_B)), 0.9999)
        for deg in (0, 12, 25, 40, 55):
            row = result["per_capture"][f"a{deg}"]
            self.assertAlmostEqual(row["theta_tag_deg"], deg, places=6)
            self.assertLess(row["off_axis_deg"], 1e-6)

    def test_fit_zero_sign(self):
        tag = np.radians([0, 10, 20, 30, 45])
        fp = math.radians(4.0) - tag  # FP candidate decreases while opening
        fit = st.fit_zero_sign(fp, tag)
        self.assertEqual(fit["sign"], -1)
        self.assertAlmostEqual(fit["theta0_deg"], 4.0, places=6)
        self.assertLess(fit["residual_max_abs_deg"], 1e-9)

    def test_fp_candidate_matches_doc_convention(self):
        theta = math.radians(25.65)
        rb = Rotation.from_euler("xyz", [10, 20, 30], degrees=True)
        rt = rb * Rotation.from_rotvec([0, 0, -theta])
        got, residual = st.fp_candidate(rb.as_quat(), rt.as_quat())
        self.assertAlmostEqual(got, theta, places=9)
        self.assertLess(residual, 1e-6)


def extrinsics_file(path, normal_cam):
    """Write a T_base_color whose base +z maps to ``normal_cam`` in the optical frame."""
    e1, e2, n = st.plane_basis(normal_cam)
    t = np.eye(4)
    t[:3, :3] = np.stack([e1, e2, n], axis=1).T  # R_base_cam: rows are base axes in camera
    path.write_text(json.dumps({"transforms": [{"from_frame": "d435_color_optical_frame",
                                                "to_frame": "base_link", "matrix": t.tolist()}]}))


def tilted(normal, degrees):
    axis = np.cross(normal, [1.0, 0, 0])
    return Rotation.from_rotvec(axis / np.linalg.norm(axis) * math.radians(degrees)).apply(normal)


class RenderedPipelineTests(unittest.TestCase):
    def test_detect_pose_on_rendered_tags(self):
        with tempfile.TemporaryDirectory() as tmp:
            cap = Path(tmp) / "open20"
            write_capture(cap, math.radians(20))
            summary = st.detect_capture(cap, {0: SIZE, 1: SIZE}, {"bottom": 0, "top": 1},
                                        [K[0, 0], K[1, 1], K[0, 2], K[1, 2]], None, T_CAM_B[:3, 2])
            self.assertEqual(summary["bottom"]["detected_frames"], 3)
            self.assertEqual(summary["top"]["detected_frames"], 3)
            # Small-tag depth carries a ~2-3 % scale bias (corner localisation on ~36 px edges);
            # translation is not used by the angle measurement, hence the loose bound.
            t_err = np.linalg.norm(np.array(summary["bottom"]["t_cam_tag_m"]) - T_CAM_B[:3, 3])
            self.assertLess(t_err, 0.03 * np.linalg.norm(T_CAM_B[:3, 3]))
            r = Rotation.from_quat(summary["bottom"]["quat_cam_tag_xyzw"]).as_matrix()
            self.assertLess(st.rotation_angle_deg(T_CAM_B[:3, :3].T @ r), 3.0)
            self.assertAlmostEqual(math.degrees(summary["planar_rel_rad"]), 28.0, delta=1.0)  # 8 + 20 deg

    def test_planar_heading_independent_of_plane_offset_and_normal_sign_convention(self):
        corners = np.array([[400, 200], [440, 205], [436, 245], [396, 240]], float)
        n = T_CAM_B[:3, 2]
        a = st.planar_heading(corners, K, np.zeros(5), n)
        rotated = st.planar_heading(np.roll(corners, -1, axis=0), K, np.zeros(5), n)
        self.assertAlmostEqual(abs(math.degrees(st.wrap(rotated - a))), 90.0, delta=3.0)

    def test_calibrate_end_to_end_at_working_distance(self):
        angles = (0, 15, 30, 45, 60)
        theta0, sign = math.radians(3.0), -1
        base_b = Rotation.from_euler("xyz", [170, 5, -40], degrees=True)
        t_cam_b = camera_pose(0.70)  # ~23 px tag side, like the head D435 over the table
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            extrinsics_file(tmp / "extrinsics.json", tilted(t_cam_b[:3, 2], 2.0))  # imperfect level
            captures = []
            for deg in angles:
                write_capture(tmp / f"cap{deg}", math.radians(deg), t_cam_b=t_cam_b)
                theta_fp = theta0 + sign * math.radians(deg)
                top = base_b * Rotation.from_rotvec([0, 0, -theta_fp])
                captures.append({"id": f"a{deg}", "capture": f"cap{deg}", "protractor_deg": deg,
                                 "fp": {"bottom_quaternion_xyzw": base_b.as_quat().tolist(),
                                        "top_quaternion_xyzw": top.as_quat().tolist()}})
            (tmp / "manifest.json").write_text(json.dumps({"captures": captures}))
            argv = ["calibrate", "--manifest", str(tmp / "manifest.json"),
                    "--tag-size", f"0={SIZE}", "--tag-size", f"1={SIZE}",
                    "--k", "603.6,603.4,430.9,245.5", "--extrinsics", str(tmp / "extrinsics.json"),
                    "--output", str(tmp / "out")]
            self.assertEqual(quiet(st.main, argv), 0)
            result = read_json(tmp / "out" / "calibration.json")
            self.assertEqual(result["hinge_from_tags"]["method"], "planar_in_table_plane")
            for deg in angles:
                self.assertAlmostEqual(result["hinge_from_tags"]["per_capture"][f"a{deg}"]["theta_tag_deg"],
                                       deg, delta=1.0)
            mapping = result["fp_joint_mapping"]
            self.assertEqual(mapping["sign"], sign)
            self.assertAlmostEqual(mapping["theta0_deg"], 3.0, delta=1.0)
            self.assertLess(mapping["residual_max_abs_deg"], 1.0)
            self.assertTrue((tmp / "out" / "per_capture.csv").is_file())
            self.assertTrue((tmp / "out" / "cap0_overlay.png").is_file())
            self.assertEqual(quiet(st.main, argv), 2)  # outputs are never overwritten


if __name__ == "__main__":
    unittest.main()
