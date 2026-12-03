#!/bin/bash
# One offline FoundationPose registration of one scissors part on one recorded RGB-D pair (Jetson).
# usage: jetson_scissors_fp_run_one.sh PART POSE PAIR      e.g. bottom closed_a pair_000
#
# Runs jetson_scissors_replay_local_mask.py inside the FP container fp_scene03_trt107_isaac_ros32,
# on an isolated DDS domain (175, localhost only, FP107_RUN_RECORDED=1). It does not touch the live
# coordinator on domain 0. $R must be under ~/foundationpose/results (the container cannot see other
# home folders) and must hold:
#   replay_local_mask.py            copy of jetson_scissors_replay_local_mask.py
#   bottom-replay.json top-replay.json   from scissors-sameframe-joint-20261201T060251Z (unchanged)
#   container_env.list              env of the live coordinator, minus ROS_DOMAIN_ID/ROS_LOCALHOST_ONLY/
#                                   FASTRTPS profile/ROS_LOG_DIR: tr '\0' '\n' < /proc/<coordinator pid>/environ
#   data/rgbd_20261202/<pose>/pair_00N/        pairs from jetson_scissors_rgbd_capture.py
#   data/rgbd_20261202_masks/<pose>/pair_00N/  masks from scissors_sam2_part_masks.py + scissors_mask_finalize.py
# Output: $R/runs/<pose>/<pair>/<part>/result.json (+ native.log, wire-snapshot.json) and <part>.log.
set -u
R=${FP_RUN_DIR:-/home/nvidia/foundationpose/results/scissors-tag-fp-20261202}; part=$1; pose=$2; pair=$3
out=$R/runs/$pose/$pair/$part
mkdir -p $R/runs/$pose/$pair $R/ros-log
docker exec -u 1000:1000 --env-file $R/container_env.list -e ROS_DOMAIN_ID=175 -e ROS_LOCALHOST_ONLY=1 -e FP107_RUN_RECORDED=1 -e ROS_LOG_DIR=$R/ros-log -w $R fp_scene03_trt107_isaac_ros32   python3 $R/replay_local_mask.py $part $R/data/rgbd_20261202/$pose/$pair $R/data/rgbd_20261202_masks/$pose/$pair $out > $R/runs/$pose/$pair/$part.log 2>&1
rc=$?
python3 -c "import json,sys;d=json.load(open(sys.argv[1]));print(sys.argv[2],d.get(\"success\"),d.get(\"quaternion_xyzw\"),d.get(\"error\",\"\")[:300])" $out/result.json "$pose/$pair/$part rc=$rc"
