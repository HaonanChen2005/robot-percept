#!/usr/bin/env python3
"""Write the offline tracking-test results of one take into a ROS 2 bag (mcap).

usage: jetson_scissors_results_bag.py PAIRS RUN_BOTTOM RUN_TOP EVAL REPLAY_JSON OUT_BAG
                                      [--theta0-deg -2.92] [--bottom-mesh URI] [--top-mesh URI]
  PAIRS       bag_extract_pairs.py output (NNNNN/{rgb,depth,color_info,depth_info}.cdr + index.json)
  RUN_*       track_replay.py output dirs (result.json)
  EVAL        track_render.py output (joint.csv, overlay.mp4) + scissors_video_tags.py tags.csv
  REPLAY_JSON <part>-replay.json (T_base_from_color)

All messages use the recorded RGB header stamp of each pair, so they line up with the camera frames.
Topics:
  /cameras/d435/{color/image_raw,color/camera_info,depth/image_rect_raw,depth/camera_info}
                                   the exact pairs FP saw (raw bytes, original headers)
  /tf_static                       base_link -> d435_color_optical_frame (replay calibration)
  /tf                              base_link -> scissors_bottom, scissors_top (FP poses)
  /scissors/fp/{bottom,top}/pose   geometry_msgs/PoseStamped in base_link (original_mesh_origin)
  /scissors/fp/joint_state         sensor_msgs/JointState scissors_joint, rad = theta_fp - theta0
  /scissors/tag/joint_state        sensor_msgs/JointState scissors_joint from the tags (only frames
                                   where both tags were found)
  /scissors/fp/markers             visualization_msgs/MarkerArray, mesh_resource markers (file URIs)
  /scissors/eval/diagnostics       diagnostic_msgs/DiagnosticArray: opening_fp/tag/error deg,
                                   off_axis deg, tag tilt, valid flags, native latency
  /scissors/fp/overlay/compressed  sensor_msgs/CompressedImage (jpeg) of overlay.mp4
"""
import argparse, csv, json, math
from pathlib import Path
import numpy as np, cv2
import rosbag2_py
from rclpy.serialization import serialize_message, deserialize_message
from builtin_interfaces.msg import Time
from std_msgs.msg import Header
from sensor_msgs.msg import Image, CameraInfo, JointState, CompressedImage
from geometry_msgs.msg import PoseStamped, TransformStamped
from tf2_msgs.msg import TFMessage
from visualization_msgs.msg import Marker, MarkerArray
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
for n in ('pairs', 'run_bottom', 'run_top', 'eval', 'replay_json', 'out'): ap.add_argument(n, type=Path)
ap.add_argument('--theta0-deg', type=float, default=-2.92)
ap.add_argument('--bottom-mesh', default=''); ap.add_argument('--top-mesh', default='')
a = ap.parse_args()

index = json.loads((a.pairs / 'index.json').read_text())['pairs']
runs = {p: json.loads((r / 'result.json').read_text())['frames'] for p, r in (('bottom', a.run_bottom), ('top', a.run_top))}
joint = list(csv.DictReader(open(a.eval / 'joint.csv'))); tags = list(csv.DictReader(open(a.eval / 'tags.csv')))
n = min(len(index), len(runs['bottom']), len(runs['top']), len(joint), len(tags))
cal = json.loads(a.replay_json.read_text())['calibration']; T_bc = np.array(cal['T_base_from_color'])

def stamp(ns): return Time(sec=ns // 10**9, nanosec=ns % 10**9)
def hdr(ns, frame): return Header(stamp=stamp(ns), frame_id=frame)
def R2q(R):
    w = math.sqrt(max(0., 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2; x = math.sqrt(max(0., 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2
    y = math.sqrt(max(0., 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2; z = math.sqrt(max(0., 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2
    q = np.array([math.copysign(x, R[2, 1] - R[1, 2]), math.copysign(y, R[0, 2] - R[2, 0]), math.copysign(z, R[1, 0] - R[0, 1]), w])
    return q / np.linalg.norm(q)

w = rosbag2_py.SequentialWriter()
w.open(rosbag2_py.StorageOptions(uri=str(a.out), storage_id='mcap'), rosbag2_py.ConverterOptions('cdr', 'cdr'))
TOPICS = {'/cameras/d435/color/image_raw': 'sensor_msgs/msg/Image', '/cameras/d435/color/camera_info': 'sensor_msgs/msg/CameraInfo',
          '/cameras/d435/depth/image_rect_raw': 'sensor_msgs/msg/Image', '/cameras/d435/depth/camera_info': 'sensor_msgs/msg/CameraInfo',
          '/tf_static': 'tf2_msgs/msg/TFMessage', '/tf': 'tf2_msgs/msg/TFMessage',
          '/scissors/fp/bottom/pose': 'geometry_msgs/msg/PoseStamped', '/scissors/fp/top/pose': 'geometry_msgs/msg/PoseStamped',
          '/scissors/fp/joint_state': 'sensor_msgs/msg/JointState', '/scissors/tag/joint_state': 'sensor_msgs/msg/JointState',
          '/scissors/fp/markers': 'visualization_msgs/msg/MarkerArray', '/scissors/eval/diagnostics': 'diagnostic_msgs/msg/DiagnosticArray',
          '/scissors/fp/overlay/compressed': 'sensor_msgs/msg/CompressedImage'}
for i, (name, typ) in enumerate(TOPICS.items()):
    qos = ''
    if name == '/tf_static':  # latched, so players deliver it to late subscribers
        qos = '- history: 1\n  depth: 1\n  reliability: 1\n  durability: 1\n  deadline: {sec: 0, nsec: 0}\n  lifespan: {sec: 0, nsec: 0}\n  liveliness: 1\n  liveliness_lease_duration: {sec: 0, nsec: 0}\n  avoid_ros_namespace_conventions: false\n'
    w.create_topic(rosbag2_py.TopicMetadata(name=name, type=typ, serialization_format='cdr', offered_qos_profiles=qos))
def put(topic, msg, ns): w.write(topic, serialize_message(msg), ns)

t0 = index[0]['rgb_stamp_ns']
tf_s = TransformStamped(header=hdr(t0, 'base_link'), child_frame_id='d435_color_optical_frame')
tf_s.transform.translation.x, tf_s.transform.translation.y, tf_s.transform.translation.z = map(float, T_bc[:3, 3])
q = R2q(T_bc[:3, :3]); r = tf_s.transform.rotation; r.x, r.y, r.z, r.w = map(float, q)
put('/tf_static', TFMessage(transforms=[tf_s]), t0)

cap = cv2.VideoCapture(str(a.eval / 'overlay.mp4'))
mesh = {'bottom': a.bottom_mesh, 'top': a.top_mesh}; colour = {'bottom': (1., .1, .1), 'top': (.1, .85, .1)}
n_tag = 0
for k in range(n):
    s = index[k]['rgb_stamp_ns']
    d = a.pairs / f'{k:05d}'
    for key, topic in (('color_info', '/cameras/d435/color/camera_info'), ('depth_info', '/cameras/d435/depth/camera_info'),
                       ('depth', '/cameras/d435/depth/image_rect_raw'), ('rgb', '/cameras/d435/color/image_raw')):
        w.write(topic, (d / f'{key}.cdr').read_bytes(), s)
    tfs, markers = [], MarkerArray()
    for i, part in enumerate(('bottom', 'top')):
        f = runs[part][k]; assert f['rgb_stamp_ns'] == s, (part, k)
        ps = PoseStamped(header=hdr(s, 'base_link'))
        ps.pose.position.x, ps.pose.position.y, ps.pose.position.z = f['position_m']
        o = ps.pose.orientation; o.x, o.y, o.z, o.w = f['quaternion_xyzw']
        put(f'/scissors/fp/{part}/pose', ps, s)
        tf = TransformStamped(header=hdr(s, 'base_link'), child_frame_id='scissors_' + part)
        tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z = f['position_m']
        tf.transform.rotation = ps.pose.orientation; tfs.append(tf)
        if mesh[part]:
            m = Marker(header=hdr(s, 'base_link'), ns='scissors_fp', id=i, type=Marker.MESH_RESOURCE, action=Marker.ADD,
                       pose=ps.pose, mesh_resource=mesh[part])
            m.scale.x = m.scale.y = m.scale.z = 1.0; m.color.r, m.color.g, m.color.b = colour[part]; m.color.a = 0.6
            markers.markers.append(m)
    put('/tf', TFMessage(transforms=tfs), s)
    if markers.markers: put('/scissors/fp/markers', markers, s)
    jr, tr = joint[k], tags[k]; assert int(jr['k']) == int(tr['k']) == k
    fp_deg = float(jr['opening_deg'])
    put('/scissors/fp/joint_state', JointState(header=hdr(s, 'base_link'), name=['scissors_joint'], position=[math.radians(fp_deg)]), s)
    kv = {'k': k, 't_s': jr['t_s'], 'theta_fp_deg': jr['theta_fp_deg'], 'theta0_deg': a.theta0_deg, 'opening_fp_deg': fp_deg,
          'off_axis_deg': jr['off_axis_deg'], 'bottom_valid': runs['bottom'][k]['valid'], 'top_valid': runs['top'][k]['valid'],
          'lat_bottom_ms': jr['lat_bottom_ms'], 'lat_top_ms': jr['lat_top_ms'],
          'tag_bottom_found': tr['bottom_found'], 'tag_top_found': tr['top_found']}
    if tr['opening_tag_deg']:
        tag_deg = float(tr['opening_tag_deg']); n_tag += 1
        put('/scissors/tag/joint_state', JointState(header=hdr(s, 'base_link'), name=['scissors_joint'], position=[math.radians(tag_deg)]), s)
        kv.update(opening_tag_deg=tag_deg, error_fp_minus_tag_deg=fp_deg - tag_deg, tag_max_tilt_deg=tr['max_tilt_deg'])
    st = DiagnosticStatus(level=DiagnosticStatus.OK, name='scissors_fp_vs_tag', message='offline replay, lockstep 30 Hz',
                          values=[KeyValue(key=key, value=str(v)) for key, v in kv.items()])
    put('/scissors/eval/diagnostics', DiagnosticArray(header=hdr(s, 'base_link'), status=[st]), s)
    ok, img = cap.read()
    if ok:
        put('/scissors/fp/overlay/compressed', CompressedImage(header=hdr(s, 'd435_color_optical_frame'), format='jpeg',
            data=cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()), s)
del w
print(f'wrote {a.out}: {n} frames, tag opening on {n_tag}')
