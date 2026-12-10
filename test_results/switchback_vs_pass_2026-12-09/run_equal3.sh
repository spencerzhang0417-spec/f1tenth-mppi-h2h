#!/usr/bin/env bash
# Equal straights into the corner. From a standing start two equal cars never close a gap (run_equal.sh / _equal2.sh:
# the attacker was 3-4.6 m behind at the decision and the switchback did not start), so the car ahead is slower
# (0.85) only from the start to where the decision stretch begins (--opp-straight-until decide), for the attacker to
# come up behind it. From there on both cars have the same speed on the straight, the same braking and the same a_lat:
# the defender is slower only in the corner, because its early-apex line is tighter. Pass on; baseline = switchback
# disarmed (h2h_sb_min_gain 99).
set -e
# (2026-12-10: after ~1000 simulator starts the DDS shared-memory transport hung every new launch -- map_server never
# came up. UDP on loopback instead.)
export FASTDDS_BUILTIN_TRANSPORTS=UDPv4
cd /home/boyan/sim_ws
source /opt/ros/jazzy/setup.bash; source install/setup.bash; source .venv/bin/activate
O=src/lab8/test_results/switchback_vs_pass_2026-12-09
T=src/lab8/scripts/sb_test.py
E='--opp defend --opp-straight 0.85 --opp-straight-until decide --launch h2h_pass:=true'
for k in 1 2 3 4; do
  python3 $T sbt_a --speeds 5,6 --corners tight_wide $E                  --out $O/eq3_on_$k
  python3 $T sbt_a --speeds 5,6 --corners tight_wide $E --min-gain 99    --out $O/eq3_off_$k
  python3 $T sbt_c --speeds 6 --corners acute_wide,square_mid $E               --out $O/eq3_on_$k
  python3 $T sbt_c --speeds 6 --corners acute_wide,square_mid $E --min-gain 99 --out $O/eq3_off_$k
done
echo ALL DONE
