#!/usr/bin/env bash
# Slide 5 again ("Results - Simulation vs. Baseline"), with the ordinary pass ON in both arms:
#   baseline       = every head-to-head behaviour (follow, pass on the straight, ...) with the switchback disarmed
#                    (h2h_sb_min_gain 99: no corner is armed)
#   switchback on  = the same, with the corner armed
# Same cases as the slide (scripts/sb_test.py, the car ahead covers the inside, 0.85 of its speed on the straight
# before the corner, both cars a_lat 4.3): Track A tight_wide at 5 and 6 m/s, Track C acute_wide and square_mid at
# 6 m/s. 4 runs per case and arm, the arms taken in turn.
set -e
cd /home/boyan/sim_ws
source /opt/ros/jazzy/setup.bash; source install/setup.bash; source .venv/bin/activate
O=src/lab8/test_results/switchback_vs_pass_2026-12-09
T=src/lab8/scripts/sb_test.py
for k in 1 2 3 4; do
  python3 $T sbt_a --speeds 5,6 --corners tight_wide --opp defend --launch h2h_pass:=true                  --out $O/on_$k
  python3 $T sbt_a --speeds 5,6 --corners tight_wide --opp defend --launch h2h_pass:=true --min-gain 99   --out $O/off_$k
  python3 $T sbt_c --speeds 6 --corners acute_wide,square_mid --opp defend --launch h2h_pass:=true                --out $O/on_$k
  python3 $T sbt_c --speeds 6 --corners acute_wide,square_mid --opp defend --launch h2h_pass:=true --min-gain 99 --out $O/off_$k
done
echo ALL DONE
