#!/usr/bin/env bash
# Control: the slide's own setting with today's code -- ordinary pass OFF, switchback on (sb_test.py's default).
# Tells whether the change against the slide comes from the pass being on or from the code since 2026-11-24.
set -e
cd /home/boyan/sim_ws
source /opt/ros/jazzy/setup.bash; source install/setup.bash; source .venv/bin/activate
O=src/lab8/test_results/switchback_vs_pass_2026-12-09
T=src/lab8/scripts/sb_test.py
for k in 1 2 3 4; do
  python3 $T sbt_a --speeds 5,6 --corners tight_wide --opp defend --out $O/passoff_on_$k
  python3 $T sbt_c --speeds 6 --corners acute_wide,square_mid --opp defend --out $O/passoff_on_$k
done
echo ALL DONE
