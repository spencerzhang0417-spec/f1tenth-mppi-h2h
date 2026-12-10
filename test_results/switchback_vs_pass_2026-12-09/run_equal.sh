#!/usr/bin/env bash
# Slide 5 with equal straights: the car ahead is NOT slowed on the straight before the corner (--opp-straight 1.0).
# Both cars have the same v_max, a_lat 4.3 and a_lon; the defender is slower only in the corner, because its
# early-apex line is tighter. Ordinary pass on in both arms; baseline = switchback disarmed (h2h_sb_min_gain 99).
set -e
cd /home/boyan/sim_ws
source /opt/ros/jazzy/setup.bash; source install/setup.bash; source .venv/bin/activate
O=src/lab8/test_results/switchback_vs_pass_2026-12-09
T=src/lab8/scripts/sb_test.py
E='--opp defend --opp-straight 1.0 --launch h2h_pass:=true'
for k in 1 2 3 4; do
  python3 $T sbt_a --speeds 5,6 --corners tight_wide $E                  --out $O/eq_on_$k
  python3 $T sbt_a --speeds 5,6 --corners tight_wide $E --min-gain 99    --out $O/eq_off_$k
  python3 $T sbt_c --speeds 6 --corners acute_wide,square_mid $E               --out $O/eq_on_$k
  python3 $T sbt_c --speeds 6 --corners acute_wide,square_mid $E --min-gain 99 --out $O/eq_off_$k
done
echo ALL DONE
