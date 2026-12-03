"""Offline registration + persistent tracking of one scissors part on a recorded RGB-D sequence.

Runs INSIDE the FP container (fp_scene03_trt107_isaac_ros32), on an isolated domain
(ROS_DOMAIN_ID=175, ROS_LOCALHOST_ONLY=1, FP107_RUN_RECORDED=1), with the installed Coordinator
unchanged. It uses the Initialize action (registration graph + tracking graph), not RecognizeFrame0.

Frames are fed in LOCKSTEP: pair k is published only after the tracking output for pair k-1
arrived. So every recorded pair is tracked, whatever the compute speed. (Live, the native bridge
keeps only the newest waiting pair, so it skips frames when it is busy.) The coordinator ends the
session on the first invalid native output; the run then stops and reports how far it got.

usage: jetson_scissors_track_replay.py PART PAIRS_DIR MASK_DIR OUT_DIR [--max-frames N] [--repeat-first N]
  --repeat-first N  diagnostic: after registration, track pair 00000 again N times (same pixels,
                    stamps moved by 33.3 ms per step). A correct tracker must hold the pose still.
  --hinge-bottom R  diagnostic: R = result.json of a bottom run on the same PAIRS_DIR. After each top
                    output k, the next tracking seed becomes the hinge-constrained pose
                    R_bottom(k) * Rz(-theta_k), t_bottom(k), with theta_k = atan2(Rrel[0,1], Rrel[0,0]).
                    Needs the diagnostic bridge overlay with the seed_override input
                    (scissors-hinge-build-20261202); the deployed bridge does not have it.
  PAIRS_DIR  bag_extract_pairs.py output: NNNNN/{rgb,depth,color_info,depth_info}.cdr + index.json
  MASK_DIR   <part>_mask.bin + mask_info.json for pair 00000 (bound by RGB SHA256)
  root dir of this script must hold <part>-replay.json (same file as the frame0 replay)
Output: OUT_DIR/result.json (summary + one record per pair) and native.log.
"""
from pathlib import Path
import argparse, hashlib, json, os, threading, time, uuid
import rclpy
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.serialization import deserialize_message
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import Image, CameraInfo
from std_srvs.srv import Trigger
from fp107_interfaces.action import Initialize
from fp107_interfaces.msg import Mask, Observation
from fp107_interfaces.srv import SubmitMask, StopSession
from fp107_object_perception.coordinator import Coordinator
from rosidl_runtime_py.convert import message_to_ordereddict
from geometry_msgs.msg import PoseStamped
import numpy as np

assert os.environ.get('ROS_DOMAIN_ID') == '175' and os.environ.get('ROS_LOCALHOST_ONLY') == '1' and os.environ.get('FP107_RUN_RECORDED') == '1'
ap = argparse.ArgumentParser(); ap.add_argument('part'); ap.add_argument('pairs', type=Path); ap.add_argument('maskdir', type=Path)
ap.add_argument('out', type=Path); ap.add_argument('--max-frames', type=int, default=0); ap.add_argument('--repeat-first', type=int, default=0); ap.add_argument('--hinge-bottom', type=Path); args = ap.parse_args()
root = Path(__file__).resolve().parent; out = args.out.resolve(); out.mkdir(parents=True, exist_ok=False)
cfg_path = root / (args.part + '-replay.json'); cfg = json.loads(cfg_path.read_text())
index = json.loads((args.pairs / 'index.json').read_text())['pairs']
if args.max_frames: index = index[:args.max_frames]
KEYS = ('rgb', 'depth', 'color_info', 'depth_info')
def load(k):
    d = args.pairs / f'{k:05d}'
    return {key: deserialize_message((d / f'{key}.cdr').read_bytes(), Image if key in ('rgb', 'depth') else CameraInfo) for key in KEYS}
def stamp(h): return h.stamp.sec * 10**9 + h.stamp.nanosec
def q2R(q):
    x, y, z, w = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
def R2q(R):
    w = np.sqrt(max(0., 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2; x = np.sqrt(max(0., 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2
    y = np.sqrt(max(0., 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2; z = np.sqrt(max(0., 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2
    x, y, z = np.copysign(x, R[2, 1] - R[1, 2]), np.copysign(y, R[0, 2] - R[2, 0]), np.copysign(z, R[1, 0] - R[0, 1])
    q = np.array([x, y, z, w]); return q / np.linalg.norm(q)
hinge_bottom = json.loads(args.hinge_bottom.read_text())['frames'] if args.hinge_bottom else None
def shifted(m, dt_ns):
    for x in m.values():
        t = stamp(x.header) + dt_ns; x.header.stamp.sec, x.header.stamp.nanosec = t // 10**9, t % 10**9
    return m
mask_info = json.loads((args.maskdir / 'mask_info.json').read_text())
mask_bytes = (args.maskdir / (args.part + '_mask.bin')).read_bytes()
report = {'object_id': cfg['object_id'], 'part': args.part, 'pairs_dir': str(args.pairs.resolve()), 'n_pairs_requested': len(index),
          'mask_sha256': hashlib.sha256(mask_bytes).hexdigest(), 'feed': 'lockstep', 'repeat_first': args.repeat_first, 'hinge_bottom': str(args.hinge_bottom) if args.hinge_bottom else None, 'freshness_verified': False, 'live_session': False,
          'success': False, 'frames': []}

rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
node = Coordinator(str(cfg_path)); helper = Node('scissors_recorded_tracking')
executor = MultiThreadedExecutor(num_threads=6); executor.add_node(node); executor.add_node(helper)
thread = threading.Thread(target=executor.spin, daemon=True); thread.start()
action = ActionClient(helper, Initialize, '/fp107/initialize')
mask_client = helper.create_client(SubmitMask, '/fp107/submit_mask')
stop_client = helper.create_client(StopSession, '/fp107/stop_session')
pubs = {k: helper.create_publisher(Image if k in ('rgb', 'depth') else CameraInfo, cfg['topics'][k], QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)) for k in KEYS}
obs, obs_lock = {}, threading.Lock()
def on_obs(m):
    with obs_lock: obs.setdefault(m.source.rgb_stamp_ns, []).append((time.monotonic(), m))
helper.create_subscription(Observation, '/fp107/observations', on_obs, QoSProfile(depth=100, reliability=ReliabilityPolicy.RELIABLE))
feedback = []; attempt = None; handle = None; terminal = None; deadline = time.monotonic() + 3600

def until(test, seconds=120):
    end = min(deadline, time.monotonic() + seconds)
    while not test():
        if time.monotonic() > end: raise TimeoutError('phase timeout')
        if attempt is not None and attempt.stop.is_set(): raise RuntimeError('session stopped: ' + str(attempt.reason))
        time.sleep(.002)
def result(future, seconds=120): until(future.done, seconds); return future.result()
def obs_for(s, kind):
    with obs_lock: return next((m for t, m in obs.get(s, []) if m.kind == kind), None)

try:
    until(action.server_is_ready, 5)
    goal = Initialize.Goal(session_id=str(uuid.uuid4()), object_id=cfg['object_id'], timeout_sec=480., mask_timeout_sec=280.,
                           first_tracking_timeout_sec=120., max_snapshot_bytes=6220800)
    handle = result(action.send_goal_async(goal, feedback_callback=lambda m: feedback.append(m.feedback)))
    assert handle.accepted
    attempt = node._current; assert attempt is not None; terminal = handle.get_result_async()
    until(lambda: all(pubs[k].get_subscription_count() > 0 for k in ('color_info', 'depth_info')))
    status = helper.create_client(Trigger, attempt.namespace + '/input_status'); until(status.service_is_ready)
    if hinge_bottom:
        acks = set(); rel = QoSProfile(depth=4, reliability=ReliabilityPolicy.RELIABLE)
        helper.create_subscription(PoseStamped, attempt.namespace + '/seed_override_ack', lambda m: acks.add(stamp(m.header)), rel)
        seed_pub = helper.create_publisher(PoseStamped, attempt.namespace + '/seed_override', rel)
    def constrain(k, m):
        b = hinge_bottom[k]; assert b['rgb_stamp_ns'] == m.source.rgb_stamp_ns, 'bottom run uses other frames'
        Rb = q2R(b['quaternion_xyzw']); o = m.pose.orientation; Rt = q2R([o.x, o.y, o.z, o.w]); Rr = Rb.T @ Rt
        th = np.arctan2(Rr[0, 1], Rr[0, 0]); c, s_ = np.cos(th), np.sin(th)
        Rc = Rb @ np.array([[c, s_, 0], [-s_, c, 0], [0, 0, 1]])
        until(lambda: seed_pub.get_subscription_count() > 0, 10)
        msg = PoseStamped(); msg.header.frame_id = 'base_link'
        msg.header.stamp.sec, msg.header.stamp.nanosec = m.source.rgb_stamp_ns // 10**9, m.source.rgb_stamp_ns % 10**9
        msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = b['position_m']
        q = R2q(Rc); msg.pose.orientation.x, msg.pose.orientation.y, msg.pose.orientation.z, msg.pose.orientation.w = map(float, q)
        seed_pub.publish(msg); until(lambda: m.source.rgb_stamp_ns in acks, 10)
        report['frames'][-1].update(hinge_theta_deg=float(np.degrees(th)),
            hinge_correction_deg=float(np.degrees(np.arccos(np.clip((np.trace(Rt.T @ Rc) - 1) / 2, -1, 1)))))
    m0 = load(0)
    for k in ('color_info', 'depth_info'): pubs[k].publish(m0[k])
    until(lambda: all(p.get_subscription_count() > 0 for p in pubs.values()), 180)
    until(lambda: result(status.call_async(Trigger.Request())).success, 180)
    def publish_pair(m):
        for k in ('color_info', 'depth_info'): pubs[k].publish(m[k])
        pubs['depth'].publish(m['depth']); d = stamp(m['depth'].header)
        until(lambda: result(status.call_async(Trigger.Request())).message.endswith('depth_stamp_ns=' + str(d)), 10)
        pubs['rgb'].publish(m['rgb'])
    # frame 0 -> snapshot -> mask -> registration
    t_reg = time.monotonic(); publish_pair(m0)
    until(lambda: any(f.has_snapshot for f in feedback), 10)
    snap = next(f.snapshot for f in feedback if f.has_snapshot)
    assert bytes(snap.data) == bytes(m0['rgb'].data) and snap.frame.source.rgb_stamp_ns == index[0]['rgb_stamp_ns']
    assert hashlib.sha256(bytes(snap.data)).hexdigest() == mask_info['rgb_sha256'], 'mask belongs to another frame'
    assert len(mask_bytes) == snap.frame.width * snap.frame.height and set(mask_bytes) <= {0, 255} and 255 in mask_bytes
    accepted = result(mask_client.call_async(SubmitMask.Request(mask=Mask(frame=snap.frame, encoding='mono8', step=snap.frame.width, data=mask_bytes))))
    assert accepted.accepted, accepted.reason
    s0 = index[0]['rgb_stamp_ns']; until(lambda: obs_for(s0, Observation.REGISTRATION) is not None, 150)
    def record(k, m, kind_name, t_pub):
        p, q = m.pose.position, m.pose.orientation
        t_rx = next(t for t, x in obs[m.source.rgb_stamp_ns] if x is m)
        report['frames'].append({'k': k, 'kind': kind_name, 'valid': m.valid, 'state': m.state, 'rgb_stamp_ns': m.source.rgb_stamp_ns,
            'depth_stamp_ns': m.source.depth_stamp_ns, 'position_m': [p.x, p.y, p.z], 'quaternion_xyzw': [q.x, q.y, q.z, q.w],
            'native_latency_ms': (m.publish_monotonic_ns - m.submit_monotonic_ns) / 1e6, 'step_wall_ms': (t_rx - t_pub) * 1e3,
            'frame_contract_max_abs_error': m.frame_contract_max_abs_error})
    record(0, obs_for(s0, Observation.REGISTRATION), 'registration', t_reg)
    if hinge_bottom: constrain(0, obs_for(s0, Observation.REGISTRATION))
    n_track = args.repeat_first or len(index) - 1
    print(f'registration ok ({time.monotonic()-t_reg:.1f} s); tracking {n_track} pairs', flush=True)
    # tracking, lockstep
    for k in range(1, n_track + 1):
        mk = shifted(load(0), k * 33_333_333) if args.repeat_first else load(k)
        s = stamp(mk['rgb'].header); t_pub = time.monotonic()
        publish_pair(mk)
        until(lambda: obs_for(s, Observation.TRACKING) is not None, 15)
        record(k, obs_for(s, Observation.TRACKING), 'tracking', t_pub)
        if hinge_bottom: constrain(k, obs_for(s, Observation.TRACKING))
        if k % 100 == 0: print(f'tracked {k}/{n_track}', flush=True)
    report['success'] = True
except BaseException as exc:
    report.update(error_type=type(exc).__name__, error=str(exc))
    if attempt is not None: report['session_reason'] = str(attempt.reason)
    import traceback; traceback.print_exc()
finally:
    report['n_frames_ok'] = len(report['frames'])
    try:
        if attempt is not None and not attempt.stop.is_set() and stop_client.wait_for_service(timeout_sec=5):
            r = stop_client.call_async(StopSession.Request(session=attempt.session, reset=False))
            end = time.monotonic() + 15
            while not r.done() and time.monotonic() < end: time.sleep(.02)
            report['stop'] = message_to_ordereddict(r.result()) if r.done() else 'timeout'
        if terminal is not None:
            end = time.monotonic() + 15
            while not terminal.done() and time.monotonic() < end: time.sleep(.02)
            if terminal.done():
                report['action_status'] = terminal.result().status
                report['initialize_result'] = {k: v for k, v in message_to_ordereddict(terminal.result().result).items() if k in ('success', 'reason', 'has_registration', 'has_first_tracking')}
    except Exception as exc:
        report['stop_error'] = str(exc)
    node.close()
    if attempt is not None and attempt.graph is not None:
        (out / 'native.log').write_text(attempt.graph.tail)
        report['graph_returncode'] = attempt.graph.poll(); report['cleanup_confirmed'] = attempt.drained.is_set() and attempt.graph.poll() is not None
    executor.shutdown(timeout_sec=15); thread.join(15)
    action.destroy(); helper.destroy_node(); node.destroy_node(); rclpy.shutdown()
    (out / 'result.json').write_text(json.dumps(report, indent=1) + '\n')
    lat = [f['native_latency_ms'] for f in report['frames'][1:]]
    print('RESULT', json.dumps({k: report.get(k) for k in ('success', 'n_frames_ok', 'n_pairs_requested', 'error', 'session_reason', 'action_status')}),
          f'tracking native latency median {sorted(lat)[len(lat)//2]:.1f} ms' if lat else '', flush=True)
