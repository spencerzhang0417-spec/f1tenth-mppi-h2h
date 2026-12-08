#!/usr/bin/env bash
# levine_sb/run.sh <name> <loops> [sb_replay.py arguments]
# The switchback through one Levine corner as the car would drive it: h2h_car_launch.py's nodes and parameters
# (car_stack), commands at 13 Hz, 0.2 s from command to steering, the car's understeer and a grip limit
# (latency_node.py steer_scale / ay_max). Pace from the environment:
#   V=3.0 A=2.5      ego v_max / a_lat          OV=3.0 OA=1.5   car ahead (defender)
#   AY=4.7           grip limit of the simulated ego [m/s^2]   CORNER=corner2   SET=4all
#   PD=0.12          localization: age of the particle-filter pose [s]
#   AD=0.2 SL=0.0    response: pure delay from command to steering [s] + first-order steering lag [s]
#   EGO='{"x":1}'    more ego parameters        OPP='{"x":1}'   more parameters of the car ahead
set +u
cd ~/sim_ws
source /opt/ros/jazzy/setup.bash; source install/setup.bash; source .venv/bin/activate
name=$1; loops=$2; shift 2
out=levine_sb/out/$name; mkdir -p $out
V=${V:-3.0}; A=${A:-2.5}; OV=${OV:-$V}; OA=${OA:-1.5}
SC="1.7:1.10,2.6:0.92,3.5:0.84,4.5:0.83,6.0:0.85"
ego=$(python3 -c "import json,sys; d={'v_max':$V,'a_lat':$A,'max_speed':$V+0.5,'bend_ay':$A,'v_min':min(1.0,0.6*$V)}; d.update(json.loads(sys.argv[1] or '{}')); print(json.dumps(d))" "${EGO:-}")
opp=$(python3 -c "import json,sys; d={'v_max':$OV,'a_lat':$OA,'max_speed':$OV+0.5}; d.update(json.loads(sys.argv[1] or '{}')); print(json.dumps(d))" "${OPP:-}")
TMPDIR=$PWD/$out timeout $((loops * 60 + 180)) src/lab8/scripts/sb_replay.py ${TRACK:-levine} ${CORNER:-corner2} --speed ${SET:-4all} ${MAP:+--map $MAP} --all \
  --approach ${APPROACH:-24} --tail ${TAIL:-18} --opp-straight ${OPP_STRAIGHT:-1.0} --loops $loops --no-foxglove \
  --ego-params "$ego" --opp-params "$opp" \
  --launch h2h_pass:=true --launch latency:=true --launch car_stack:=true \
  --launch "fusion_params:={\"rate\":13.0${FUSION:+,$FUSION}}" \
  --launch "latency_params:={\"pose_delay\":${PD:-0.12},\"actuation_delay\":${AD:-0.2},\"steer_lag\":${SL:-0.0},\"steer_scale\":\"$SC\",\"ay_max\":${AY:-4.7}}" \
  --launch h2h_log:=$PWD/$out/h2h.csv "$@" 2>&1 | grep -v "WARN\|deprecated" > $out/result.txt
L=$(ls -t $out/sb_replay_*.log | head -1)
grep "mppi_node\]" $L | grep "h2h -> \|cold reset" | sed 's/^\[[^]]*\] *//; s/\[INFO\] \[\([0-9]*\)\.[0-9]*\] /\1 /; s/\[WARN\] \[\([0-9]*\)\.[0-9]*\] /\1 /; s/\[mppi_node\]: //' > $out/events.txt
rm -f $out/launch_params_* $out/h2h_sim_*.yaml
echo "== $name V=$V A=$A OV=$OV OA=$OA AY=${AY:-4.7} $*"; cut -c1-220 $out/result.txt | grep "^pass"
