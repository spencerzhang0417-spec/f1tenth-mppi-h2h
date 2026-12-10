#!/usr/bin/env bash
# One of run_equal3.sh's cases over and over in the simulator, with the Foxglove viewer (ws://localhost:8766),
# exactly as the test ran it (scripts/sb_test.py defaults, the car ahead at 0.85 only up to the decision stretch,
# ordinary pass on, switchback on). Ctrl-C stops it.
#   ./show_case.sh a5        Track A tight_wide, 5 m/s (switchback in front 4 of 4)
#   ./show_case.sh c6sq      Track C square_mid, 6 m/s (3 of 4)
#   OFF=1 ./show_case.sh a5  the baseline: switchback off
cd /home/boyan/sim_ws
source /opt/ros/jazzy/setup.bash; source install/setup.bash; source .venv/bin/activate
export FASTDDS_BUILTIN_TRANSPORTS=UDPv4      # see run_equal3.sh
case "${1:-a5}" in
  a5)   T=sbt_a; C=tight_wide; S=5; Z=86.0,7.7,0.85 ;;
  c6sq) T=sbt_c; C=square_mid; S=6; Z=48.2,67.2,0.85 ;;
  *) echo "a5 or c6sq"; exit 1 ;;
esac
G=()
[ "${OFF:-0}" = 1 ] && G=(--ego-params '{"h2h_sb_min_gain": 99.0}')
exec src/lab8/scripts/sb_replay.py $T $C --speed $S --loops 0 --gap 3.0 --opp-delay 0.8 --approach 13 --tail 8 \
  --opp-straight 0.85 --launch h2h_pass:=true --launch opp_slow_zone:=$Z "${G[@]}"
