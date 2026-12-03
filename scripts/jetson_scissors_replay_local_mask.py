"""One recorded-pair RecognizeFrame0, installed Coordinator unchanged; mask read from a local SAM2 file.

Copy of scissors-sameframe-joint-20261201T060251Z/replay_frame0.py. Only change: the mask comes from
MASK_DIR/<part>_mask.bin (bound to this pair by rgb_sha256 in MASK_DIR/mask_info.json) instead of the
unreachable 6.6.7.94:8876 HTTP server.
usage: replay_local_mask.py PART PAIR_DIR MASK_DIR OUT_DIR"""
from pathlib import Path
import base64,hashlib,json,os,sys,threading,time,urllib.request,urllib.error,uuid
import rclpy
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import QoSProfile,ReliabilityPolicy
from rclpy.serialization import deserialize_message
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import Image,CameraInfo
from std_srvs.srv import Trigger
from fp107_interfaces.action import RecognizeFrame0
from fp107_interfaces.msg import Mask
from fp107_interfaces.srv import SubmitMask
from fp107_object_perception.coordinator import Coordinator
from rosidl_runtime_py.convert import message_to_ordereddict

assert os.environ.get('ROS_DOMAIN_ID')=='175' and os.environ.get('ROS_LOCALHOST_ONLY')=='1' and os.environ.get('FP107_RUN_RECORDED')=='1'
root=Path(__file__).resolve().parent; part=sys.argv[1];cap=Path(sys.argv[2]).resolve();maskdir=Path(sys.argv[3]).resolve();out=Path(sys.argv[4]).resolve();out.mkdir(parents=True,exist_ok=False)
cfg=json.loads((root/(part+'-replay.json')).read_text());pair=json.loads((cap/'pair.json').read_text())
msgs={k:deserialize_message((cap/(k+'.cdr')).read_bytes(),Image if k in ('rgb','depth') else CameraInfo) for k in ('rgb','depth','color_info','depth_info')}
for k in ('rgb','depth'):assert hashlib.sha256(bytes(msgs[k].data)).hexdigest()==pair[k+'_sha256']
report={'object_id':cfg['object_id'],'freshness_verified':False,'live_session':False,'success':False,'same_pair':{k:pair[k] for k in ('rgb_stamp_ns','depth_stamp_ns','rgb_sha256','depth_sha256')},'restamped':False,'publish_count':{'rgb':0,'depth':0}}
mask_info=json.loads((maskdir/'mask_info.json').read_text());assert mask_info['rgb_sha256']==pair['rgb_sha256'],'mask belongs to another pair'
mask_bytes=(maskdir/(part+'_mask.bin')).read_bytes()
report.update(capture=str(cap),mask=str(maskdir/(part+'_mask.bin')),mask_sha256=hashlib.sha256(mask_bytes).hexdigest(),mask_area_px=sum(1 for b in mask_bytes if b))
rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
node=Coordinator(str(root/(part+'-replay.json')));helper=Node('scissors_recorded_one_pair')
executor=MultiThreadedExecutor(num_threads=6);executor.add_node(node);executor.add_node(helper)
thread=threading.Thread(target=executor.spin,daemon=True);thread.start()
action=ActionClient(helper,RecognizeFrame0,'/fp107/recognize_frame0')
mask_client=helper.create_client(SubmitMask,'/fp107/submit_mask')
pubs={k:helper.create_publisher(Image if k in ('rgb','depth') else CameraInfo,cfg['topics'][k],QoSProfile(depth=10,reliability=ReliabilityPolicy.RELIABLE)) for k in msgs}
feedback=[];attempt=None;handle=None;terminal=None;deadline=time.monotonic()+480

def until(test,seconds=120,check_attempt=True):
    end=min(deadline,time.monotonic()+seconds)
    while not test():
        if time.monotonic()>end:raise TimeoutError('recorded frame0 phase timeout')
        if check_attempt and attempt is not None and attempt.stop.is_set():raise RuntimeError(attempt.reason)
        time.sleep(.02)
def result(future,seconds=120,check_attempt=True):
    until(future.done,seconds,check_attempt);return future.result()
try:
    until(action.server_is_ready,5)
    goal=RecognizeFrame0.Goal(session_id=str(uuid.uuid4()),object_id=cfg['object_id'],timeout_sec=480.,mask_timeout_sec=280.,max_snapshot_bytes=6220800)
    handle=result(action.send_goal_async(goal,feedback_callback=lambda m:feedback.append(m.feedback)))
    assert handle.accepted
    attempt=node._current;assert attempt is not None
    terminal=handle.get_result_async()
    until(lambda:all(pubs[k].get_subscription_count()>0 for k in ('color_info','depth_info')))
    status=helper.create_client(Trigger,attempt.namespace+'/input_status');until(status.service_is_ready)
    for k in ('color_info','depth_info'):pubs[k].publish(msgs[k])
    until(lambda:all(p.get_subscription_count()>0 for p in pubs.values()))
    assert result(status.call_async(Trigger.Request())).success
    pubs['depth'].publish(msgs['depth']);report['publish_count']['depth']+=1
    def depth_received():
        response=result(status.call_async(Trigger.Request()))
        return response.success and response.message.endswith('depth_stamp_ns='+str(pair['depth_stamp_ns']))
    until(depth_received,10)
    pubs['rgb'].publish(msgs['rgb']);report['publish_count']['rgb']+=1
    until(lambda:any(f.has_snapshot for f in feedback),10)
    snap=next(f.snapshot for f in feedback if f.has_snapshot)
    assert bytes(snap.data)==bytes(msgs['rgb'].data)
    assert snap.frame.source.rgb_stamp_ns==pair['rgb_stamp_ns'] and snap.frame.source.depth_stamp_ns==pair['depth_stamp_ns']
    identity={'frame':message_to_ordereddict(snap.frame),'rgb_sha256':hashlib.sha256(bytes(snap.data)).hexdigest(),'depth_sha256':pair['depth_sha256']}
    (out/'wire-snapshot.json').write_text(json.dumps(identity,indent=2)+'\n')
    print('SNAPSHOT_JSON='+json.dumps(identity),flush=True)
    assert identity['rgb_sha256']==mask_info['rgb_sha256']
    assert len(mask_bytes)==snap.frame.width*snap.frame.height and set(mask_bytes)<={0,255} and 255 in mask_bytes
    accepted=result(mask_client.call_async(SubmitMask.Request(mask=Mask(frame=snap.frame,encoding='mono8',step=snap.frame.width,data=mask_bytes))))
    assert accepted.accepted,accepted.reason
    final=result(terminal,150,False);wire=final.result
    assert final.status==4 and wire.success and wire.drained and wire.has_registration
    reg=wire.registration
    assert reg.valid and reg.registration_count==1 and reg.frame_token==snap.frame.frame_token
    assert reg.source.rgb_stamp_ns==pair['rgb_stamp_ns'] and reg.source.depth_stamp_ns==pair['depth_stamp_ns']
    assert attempt.drained.is_set() and attempt.graph.poll() is not None
    p,q=reg.pose.position,reg.pose.orientation
    report.update(success=True,drained=True,result=message_to_ordereddict(wire),action_status=final.status,position_m=[p.x,p.y,p.z],quaternion_xyzw=[q.x,q.y,q.z,q.w],frame_id=reg.binding.pose_frame_id,pose_convention=reg.binding.pose_convention,registration_count=reg.registration_count,sequence=reg.sequence,session_id=reg.session.session_id,generation=reg.session.generation)
except BaseException as exc:
    report.update(error_type=type(exc).__name__,error=str(exc))
    import traceback;traceback.print_exc()
finally:
    if handle is not None and terminal is not None and not terminal.done():
        try:result(handle.cancel_goal_async(),15,False);result(terminal,15,False)
        except Exception as exc:report['cancel_error']=str(exc)
    node.close()
    if attempt is not None and attempt.graph is not None:
        (out/'native.log').write_text(attempt.graph.tail)
        report['graph_returncode']=attempt.graph.poll();report['cleanup_confirmed']=attempt.drained.is_set() and attempt.graph.poll() is not None
    executor.shutdown(timeout_sec=15);thread.join(15)
    action.destroy();helper.destroy_node();node.destroy_node();rclpy.shutdown()
    (out/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    print('RESULT_JSON='+json.dumps(report),flush=True)
