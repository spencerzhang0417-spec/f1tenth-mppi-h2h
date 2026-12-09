"""Head-to-head on the REAL CAR: MPPI + opponent tracking + follow / pass / switchback.

    ros2 launch mppi h2h_car_launch.py track:=<line set>                  # hold the deadman to drive
    ros2 launch mppi h2h_car_launch.py track:=<line set> dry_run:=true    # nothing reaches the motor
    ros2 launch mppi h2h_car_launch.py track:=<line set> h2h:=false       # alone: the raceline, obstacles
    ros2 launch mppi h2h_car_launch.py track:=<line set> h2h_pass:=false  # follow the car ahead, never pass
    ros2 launch mppi h2h_car_launch.py track:=<line set> switchback:=false  # follow + pass on straights
    ros2 launch mppi h2h_car_launch.py track:=<line set> v_max:=3.5 a_lat:=2.5
    ros2 launch mppi h2h_car_launch.py track:=<line set> role:=defender   # this car is the one to be passed

<line set> is what scripts/sb_setup_map.sh wrote for the map the particle filter is running on:
mppi/waypoints/<line set>_raceline.csv and <line set>_raceline_apex.json (e.g. mymap_v4all).
A raceline from another map is in another frame: the car then stands and says how far away it is.

Needs, started before: the car stack (VESC, ackermann_mux on /drive, laser on /scan, /joy) and the
particle filter with its map server (/pf/pose/odom, /map). The step-by-step way onto the track,
from a dry run to the switchback, is in the README ("On the car").

What starts here:
    pose_fusion_node.py   /pf/pose/odom (16 Hz, 0.125 s old) + /odom + /sensors/imu/raw
                          -> /fused/odom: the REAR AXLE's pose, now, 50 Hz
    mppi_node.py          /fused/odom + /odom (speed) + /scan + /map + /joy -> /drive

The parameters are those of car_launch.py (what ran on the car in race 2) with what the
head-to-head layer was developed with in the simulator (h2h_sim_launch.py with latency:=true,
which runs these same two nodes behind the car's delays), and three things that are for the car
only: the deadman, the pose watchdog and the raceline-distance check.

Different from race 2 on purpose:
  - The pose the controller gets is the rear axle's. The particle filter gives the LASER's pose
    (it publishes the transform map -> laser; bag wobble_1102_1939: the scan lies on the map's
    walls to 3.8 cm with the laser AT the pose and 6.4-7.7 cm with it 0.27 m ahead of it), and
    car_launch.py used that pose with lidar_offset 0.27: everything the scan saw was drawn 0.27 m
    further ahead than it was. Here the fused pose is moved back to the rear axle, the point the
    controller's model drives and the simulator's pose point, and the laser is 0.27 m ahead of it.
  - Speed commands from the speed the car will have when the command arrives (speed_cmd_predicted),
    the obstacle grid from the map (use_map_prior), walls not braked for (slow_ignore_walls).

v_max and a_lon default to what the car has driven (car_launch.py, top speed lowered to 3 m/s).
a_lat defaults to 3.7: 0.8 x the cornering limit measured on the floor of 2026-11-30 (steady
circles by hand at full lock, bags grip_left / grip_large_servo: 4.5-4.9 m/s^2, the radius opens
above ~3.9). Race 2 ran a_lat 1.69 (car_launch.py); on another floor measure again or start lower
(a_lat:=2.5). The simulator runs were at v_max 4, a_lat 4.3, a_lon 2.5.
"""
import importlib.util
import json
import os
import time

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

# name, default, description
ARGUMENTS = [
    ('track', '', "line set: <track>_raceline.csv and <track>_raceline_apex.json in mppi/waypoints"),
    ('raceline', '', "raceline csv, if not <track>_raceline.csv"),
    ('lines', '', "line set json, if not <track>_raceline_apex.json"),
    ('role', 'ego', "'ego' = follow / pass / switchback; 'defender' = the car to be passed: covers the "
                    "inside of the corners (the early-apex line), slow in them, no head-to-head logic; "
                    "'attack' = this car ALONE on the late-apex line of the line set (to see that line on the "
                    "floor before another car is on the track), no head-to-head logic. For both, sb_corners "
                    "picks the corners; elsewhere the car is on the raceline"),
    ('hallway', 'false', "true: a building's hallway (HALLWAY below): the map's walls are the walls, two cars fill "
                         "the width, and the car ahead covers the inside of the corners"),
    ('dry_run', 'false', 'true: commands go to /mppi/drive_dry instead of /drive (the car does not move by itself)'),
    ('h2h', 'true', 'false: no opponent logic at all (raceline + static obstacles)'),
    ('h2h_pass', 'true', 'false: follow only'),
    ('switchback', 'true', 'false: no switchback (follow, pass on straights)'),
    ('sb_corners', '', "switchback only in these corners of the line set, e.g. 'corner2' ('' = all it has)"),
    ('v_max', '3.0', '[m/s] top speed'),
    ('a_lat', '3.7', '[m/s^2] cornering (0.8 x the limit measured in steady circles, 4.5-4.9)'),
    ('a_lon', '2.53', '[m/s^2] accelerating / braking'),
    ('fusion_params', '', 'json of pose_fusion_node parameters over FUSION_NODE, e.g. \'{"blend_yaw": 0.5}\': take half of '
                          'each heading correction of the particle filter (the gyro in between); default: all of it'),
    ('a_lat_zones', '', "stretches with their own cornering limit: 'S0-S1:A_LAT,...' [m along the raceline, m/s^2], "
                        "e.g. '51.5-61.2:2.8' (final_track: the three corners before the last hairpin). '' = none"),
    ('defender_slow', '1.3', 'role:=defender: this many times slower through corners than a_lat gives'),
    ('deadman_button', '8', 'joy button to hold while driving (8 = left trigger of the 8BitDo pad); -1 = none'),
    ('fused_pose', 'true', 'false: the particle filter\'s pose as it is (no gyro on the car)'),
    ('opp_box', 'true', 'the car ahead carries the 12 cm rear box; false = the laser sees its whole body'),
    ('understeer', 'false', 'true: the model turns less with speed and lateral acceleration (UNDERSTEER '
                            'below). This set NOT driven on the car'),
    ('latency_split', 'false', 'true: the delay in two parts (LATENCY_SPLIT below: the commands of the last 0.15 s '
                               'replayed, then the last one held for the measured step time). NOT driven on the car'),
    ('bend_gentle', 'false', 'true: a detour comes back onto the line with curves for the speed of the raceline '
                             'there, not as sharp as the speed the car has now allows (mppi_node.py bend_gentle): '
                             'the car is not held at the speed it braked to. NOT driven on the car'),
    ('slow_on_path', 'false', 'true: while the detour plan is free, only obstacles on that plan slow the car, '
                              'not what it passes (mppi_node.py slow_on_path). NOT driven on the car'),
    ('dive_out', '0.0', '[m] > 0: in a tight corner, when the car ahead is this far outside of the raceline, the ego '
                        'keeps the raceline (the inside) and stops following it (h2h.py _dive), e.g. 0.7. 0 = off. '
                        'NOT driven on the car'),
    ('standing_speed', '1.8', '[m/s] the speed past an object that stands on the track (it may be a car that moves off). '
                              'It holds from 1.2 m before the object until 0.3 m after it'),
    ('standing_wall', '0.0', '[m] a standing object closer than this to a wall of the map is the edge of the track, '
                             'not a car: no speed limit and no car body for it. 0 = off. NOT driven on the car'),
    ('log', 'true', 'one csv line per control step in ~/h2h_logs: h2h_<time>.csv (ego only) and bend_<time>.csv '
                    '(the detour plan and what held the reference speed)'),
    ('params', '', 'json of mppi_node parameters that replace the ones set here, e.g. {"h2h_follow_time": 0.3}'),
]

# on top of car_launch.PARAMETERS
H2H_CAR = {
    'use_sim': False,
    'speed_scale': 1.0,
    'recovery': False,             # no backing up on its own next to another car
    'yaw_gain': 1.0,               # bag wobble_1102_1939: the car turns 1.02 x the model's yaw rate at ~2 m/s
    'use_map_prior': True,         # obstacle grid: the map + what the scan sees that is not on it
    # the 8 m grid centred 2 m ahead of the car (2 m behind .. 6 m ahead), as car_launch.py's grid_ahead
    # does for the grid without the map. The map's grid reads map_grid_ahead, which was 0 unless
    # params gave grid_ahead: race3_0001 / 0002 (v_max 6, 6 m per horizon) saw 4 m ahead
    'map_grid_ahead': 2.0,
    # above 4.4 m/s (on final_track: the main straight at v_max > 4.4) the detour is planned over v x 1.35 s
    # of path, up to 8 m, and the grid moves ahead with it; below, the 6 m of car_launch.py. Simulator,
    # v_max 6, a car parked on the raceline on the straight, 8 passes each: with 6 m the detour enters the
    # plan 5.6 m before the car and 4 passes were closer than 0.4 m (2 contacts, 4 wall hits); with this
    # 7.6 m, none closer than 0.61 m, no contact. NOT driven on the car yet; on the Jetson the plan should
    # take ~5 ms longer while it is in force (x1.28 on the laptop). 0 = off
    'bend_lookahead_fast': 8.0,
    'slow_ignore_walls': True,     # slow down for obstacles, not for the walls of the map
    'speed_cmd_predicted': True,   # speed command from the speed the car has when it arrives
    'h2h_start_hold': 0.0,
    # a moving car is one that has come 0.8 m along the track (bags race3_0002-0005: things next to
    # the track that are not on the map were 'moving cars' in 11-25 % of the scans, 1.4-7 % with this)
    # (0.4 since 2026-12-05: with h2h_wall_margin 0.45 the hoses are walls again, and at 0.8 a car driving
    # 2-3.6 m/s was a standing object until the ego was on its tail: bag run_1205_191651, T 131.8 and 203.6 s)
    'h2h_moving_travel': 0.4,
    # the walls are hoses that move: 2026-12-05 they stood 0.30-0.43 m (at most 0.7 m) inside the map's
    # walls at five places. A return within this of a map wall is the wall, for the obstacle grid (was
    # 0.15: each stretch a row of boxes, the detour plan flipped on the straight) and for the opponent
    # tracker and the slow-down (was 0.25: the hose end at s 46 was a car to follow). A car closer than
    # this to a wall is then not a car to the tracker; it still blocks its cells of the grid.
    # NOT driven on the car yet
    'obstacle_wall_margin': 0.45,
    'h2h_wall_margin': 0.45,
    # 2026-12-05, NOT driven on the car yet (each can be switched off in params:=):
    #   scan_yaw_fix: every scan turned until its walls lie on the map's (the pose's heading is off by 2-3 deg
    #     rms at speed; a standing box 5-9 m ahead was drawn 0.3-0.6 m to the side, run_1205_200613 T 277)
    #   h2h_cross: where a thing that moves sideways will be when the ego gets there is blocked too
    #     (run_1205_195528 T 139: the detour followed a box that crossed the straight)
    #   h2h_range 10 (6): things are tracked as far as the detour planner looks
    'scan_yaw_fix': True,
    'h2h_cross': True,
    'h2h_range': 10.0,
    #   h2h_look_far 10: a pass is decided and started from as far as the car ahead is tracked (was 4 m: the
    #     car is out of the obstacle grid from the moment it is tracked, and nothing was done about it until then)
    #   h2h_brake_decel 2.5: behind a car the ego brakes where the speed difference needs it at 2.5 m/s^2
    #   brake_direct: the caps on the speed act on the speed command at once
    #   (run_1205_210609 T 295: 7.2 m/s into the tail of a car at 3.5 on the straight)
    'h2h_look_far': 10.0,
    'h2h_brake_decel': 2.5,
    # 2026-12-08, NOT driven yet (bag sb_ego_01: two switchbacks, the ego never closer than 1.0 m behind the
    # defender's tail, 1.4 m/s at the apex, 2 m behind where the lines part):
    #   h2h_sb_commit: a started switchback is not given up when the car ahead moves to the outside
    #   h2h_sb_full_speed: the late-apex line at its own speeds, no dropping back on the way in
    # Still braked for: a car the ego is in line behind (h2h_brake_decel), and what the scan sees.
    # Driven with full speed on 2026-12-08 (sb_ego_02..010, run_1208_194611): behind a slow defender the ego
    # was at the crossing of the lines together with that car, which was crossing its line 0.85-1.0 m ahead;
    # it drove straight on for 0.45 s where it should have turned in, and was behind the defender's tail on
    # the outside (11 cm at the nearest; one contact). So the timing is on again (h2h_sb_full_speed False:
    # a car length behind the defender where the lines cross, then out on the inside), with the pace it is
    # timed against corrected (h2h_sb_slow_fix: in sb_ego_01 that pace was what made the ego wait at 1 m/s).
    # NOT driven yet in this combination.
    'h2h_sb_commit': True,
    'h2h_sb_full_speed': False,
    'h2h_sb_slow_fix': True,
    # 2026-12-08, NOT driven yet: the timing aims closer to the defender -- nose 0.10 m behind its tail where
    # the lines are a car's width apart (was 0.15), and where they cross 0.25 s of closing on top of that
    # (was 0.45 s: 1.05 m centre to centre at 0.7 m/s of closing, now 0.86 m). What is left if the defender
    # brakes there is the cap in line behind it (h2h_brake_decel).
    'h2h_sb_margin': 0.10,
    'h2h_sb_cross_time': 0.25,
    'brake_direct': True,
    # 2026-12-06: ... and on the raceline's own reference speed (the car was 2.5 m/s over it before it braked)
    'brake_direct_ref': True,
    # 2026-12-06, NOT driven yet (run_1205_215003: 93 s behind cars the ego is faster than, one pass):
    #   h2h_dv_same_place: is the ego faster? -- on the stretch the other car is on, not each where it is
    #   h2h_soft_margin 1.0: behind a car the acceleration is limited only where the gap is about to slow the ego
    'h2h_dv_same_place': True,
    'h2h_soft_margin': 1.0,
    # 2026-12-06, NOT driven yet: more attack in the corners (run_1206_121644: 81 s in the corners behind
    # cars at 2.2 m/s, twice braked to a stop 1.2 m beside one):
    #   h2h_keep_inside: beside a car on the inside of the next bend, the ego keeps its place
    #   h2h_drop_max 0.5 (1.5): dropping back behind a car, at most this much slower than it
    #   h2h_pace_now: a car of unknown pace is as fast as it drives now (was: as fast as the raceline)
    #   h2h_clear_side 0.8: a car 0.8+ m to the side of the raceline and of the ego is not followed
    #   h2h_grip_use 0.7 (0): next to a slow car the ego may be side by side on more curvature
    #     (h2h.Tactician._kappa_limits; its own note: a pass given up into a corner once ended at the wall)
    # 2026-12-06, NOT driven yet: less braking for things close to the car (run_1206_123019: 19 times below
    # 60 % of its own speed, 23 s). bend_v_min 2.5: floor of the detour-curve limit; narrow_speed 2.5 (1.5):
    # speed at a narrow gap on the plan; slow_min_factor 0.5 (0.3): lowest factor for a thing 0.3 m ahead
    # 2026-12-06, a test: does the car accelerate / brake harder than 3.3 m/s^2 when asked to? (a_lon 4.0 comes
    # from ~/setup_ros2.bash h2h)
    'accel_max': 4.5,
    'accel_min': -4.5,
    'bend_v_min': 2.5,
    'narrow_speed': 2.5,
    'slow_min_factor': 0.5,
    # FOLLOW keeps its gap again (False = only "can still brake" caps the speed: tried on the bench only)
    'h2h_gap_law': True,
    # 2026-12-06, NOT driven yet: from a standstill the first commands are full acceleration and at least 1 m/s
    'launch_speed': 1.0,
    # 2026-12-06: no more 0.25-0.37 s control steps every ~43 s from the garbage collector's full pass
    'gc_freeze': True,
    # 2026-12-06, NOT driven yet: the passing line's speeds without the bend behind the car (a pass on the
    # straight was driven at 5.5-6 m/s where the raceline has 7.3-8.2)
    'h2h_pass_profile_fix': True,
    # 2026-12-06, NOT driven yet: behind a car the detour plan's curve limit does not cap the speed
    'h2h_follow_no_bend_cap': True,
    'h2h_keep_inside': True,
    'h2h_drop_max': 0.5,
    'h2h_pace_now': True,
    'h2h_clear_side': 0.8,
    'h2h_grip_use': 0.7,
    # steering limit: what the servo has. vesc.yaml (gain -1.05, offset 0.54, servo 0.10..0.94, 0.02
    # inside the travel measured on a stand, 2026-11-30) allows +0.419 rad (left) .. -0.381 (right);
    # the driver clips anything beyond that (it logs each one). NOT driven yet beyond +-0.34: at
    # 0.34 by hand (bags grip_left / grip_large_servo) the radius at low speed was 0.82 m left,
    # 0.92 m right (the bicycle model: 0.93 m). car_launch.py has race 2's 0.25 right / 0.32 left
    'max_steer': 0.38,
    'max_steer_left': 0.41,
    'max_steer_right': 0.38,
    # the model's turn per side: driven radius at low speed against 0.33 / tan(command), by hand at
    # full lock on 2026-11-30 (bags grip_left, grip_large_servo, radius_041):
    #   left   0.30 rad 0.90 m (x1.19)   0.34 rad 0.82 m (x1.14)   0.41 rad 0.71 m (x1.07, ~1 s of data)
    #   right  0.30 rad 1.07 m (x1.00)   0.34 rad 0.92 m (x1.01)   0.381 rad 0.83 m (x0.99)
    # Left: the value at the limit, so the tightest left turn of the model is the car's (0.71 m; right
    # 0.83 m). Between 0.30 and 0.34 rad the car still turns left 6-10 % more than this model.
    # Nothing measured below 0.30 rad.
    'yaw_gain_left': 1.07,
    'yaw_gain_right': 1.0,
    # understeer: the model turns less with speed and with lateral acceleration (mppi_node.py understeer_k).
    # 0 = off. The constant gains above are right below 2 m/s only: the model's yaw rate is 1.3-1.75 x the
    # car's at 2-4 m/s in the corners. understeer:=true sets UNDERSTEER below (the four values go together)
    'understeer_k': 0.0,
    'understeer_ay': 0.0,
    # safety, car only
    'pose_timeout': 0.25,          # [s] without a pose: speed 0
    # [m] from the raceline: stand (wrong map, or no start pose). 0 = off. Was 1.5: it stopped the car
    # after every obstacle or spin that left it further out (2026-12-02), taken out on request. Without it
    # the car drives from wherever the localization says it is: check the pose in Foxglove before the start
    'max_line_dist': 0.0,
}
# fused_pose:=true: the rear axle's pose, up to date
FUSED_POSE = {
    'odom_topic': '/fused/odom',
    'latency_comp': 0.19,          # 0.045 control step + 0.125 steering + ~0.02 sensor age
    'lidar_offset': 0.27,          # laser ahead of the rear axle (tf base_link -> laser)
    'h2h_center_offset': 0.165,    # body center ahead of the rear axle
    'h2h_pose_lag': 0.0,
}
FUSION_NODE = {
    'pf_topic': '/pf/pose/odom',
    'odom_topic': '/odom',
    'imu_topic': '/sensors/imu/raw',
    'lag': 0.125,
    'lever': 0.27,                 # the particle filter's pose is the laser's
    'out_lever': 0.0,              # publish the rear axle's
    'pf_timeout': 0.3,             # [s] (the bag's longest gap between two poses: 0.11 s)
}
# fused_pose:=false: the particle filter's pose, 0.125 s old, of the laser
PF_POSE = {
    'odom_topic': '/pf/pose/odom',
    'latency_comp': 0.32,
    'lidar_offset': 0.0,
    'h2h_center_offset': -0.105,
    'h2h_pose_lag': 0.125,
}


# understeer:=true: fit of 11 bags (2026-11-30 and 12-02, driven by MPPI and by hand; mppi_node.py
# understeer_k): yaw rate = gain * v tan(delta) / (0.33 + understeer_k v^2), its lateral acceleration
# saturating at understeer_ay. The first set (understeer_k 0.016, gains 1.25 / 1.11, no saturation) made the
# car wobble and spin on the straight at 6 m/s (bag `understeer`): do not use it
UNDERSTEER = {
    'understeer_k': 0.009,
    'understeer_ay': 5.4,
    'yaw_gain_left': 1.33,
    'yaw_gain_right': 1.18,
}


# latency_split:=true (mppi_node.py latency_hold). latency_comp alone replays the commands of the last
# 0.19 s and stops at the start of the step. The delay measured in the bags is 0.23-0.25 s with h2h, of
# which ~0.15 s are commands that have not reached the pose yet (replay) and 0.07-0.09 s the time the step
# takes, with the last command held. Replaying the bags' own commands, heading the plan starts from against
# the heading the car had when the command acted, rms over 6 bags (command -> turn 0.13 s):
#                           constant gains    understeer:=true
#   latency_comp 0.19       0.128 rad         0.102
#   latency_comp 0.26       0.198             0.123     (driven: bag run_1202_124859, the wobble doubled)
#   latency_comp 0.15       0.106             0.111
#   0.15 + step time        0.135             0.089
# So: this goes with understeer:=true. With the constant gains the model turns too much, and a longer
# prediction only adds to that. For fused_pose:=true; the particle filter's own pose is 0.125 s older
LATENCY_SPLIT = {
    'latency_comp': 0.15,
    'latency_hold': -1.0,
}


# hallway:=true. H2H_CAR above is what was raced on final_track: a track of hoses, 2.5-3 m wide. A building's
# hallway (Levine, 2nd floor: 1.7-2.0 m between real walls, right-angle corners 8 m and 23 m apart) is
# another place, and three of those settings are wrong there. Simulator, the car's nodes behind its delays,
# understeer and grip limit (latency_node.py), v_max 3, a_lat 2.5, a defender on the early-apex line that is
# slow in corners (a_lat 1.5), switchback at corner 2, then on down the 23 m straight into corner 3
# (test_results/levine_car_2026-12-07):
#                                  passes  hit the inside wall of corner 3   contact with the car
#   as raced (H2H_CAR)   a_lat 2.5    5             1                              1
#                        a_lat 3.7    4             4                              0
#   h2h_keep_inside off  a_lat 2.5    7             0                              0
#   + the wall margins   a_lat 2.5    7             0                              0
HALLWAY = {
    # A switchback that ends half a car short leaves the ego next to the defender's rear wheel, on the
    # inside of the NEXT corner. With keep_inside it holds that place without a cap however far back it
    # is, the defender turns in to its early apex across it, and the ego is in the inside wall at 2.5-3 m/s.
    # Off, the ego keeps the place only when it is all but level with a car that is slow in corners, and
    # otherwise drops back behind it before the corner (h2h.py, FOLLOW next to a car; README, Levine with
    # the car's delays, 2026-11-28: the same thing 36 times in 177 laps before that rule)
    'h2h_keep_inside': False,
    # H2H_CAR's 0.45 m is for hoses that stand 0.3-0.7 m from where the map has them. Here the walls are
    # walls, and 0.45 m from each of them leaves 0.8-1.1 m in the middle of the hallway: a car on the inside
    # line of a corner (0.3-0.4 m from the wall) is "wall" for the tracker and for the obstacle grid, both.
    # Back to the nodes' own values. (In the simulator the defender was tracked through the corner with
    # either value.) If the walls then show up as rows of obstacles (the pose's heading off: /mppi markers,
    # FOLLOW without a car), raise them in params:= rather than drive with 0.45.
    'obstacle_wall_margin': 0.15,
    'h2h_wall_margin': 0.25,
}
# hallway:=true and the model's turn: tried and taken out again on 2026-12-08. Constant yaw gains in place of
# UNDERSTEER (0.85 left; right 1.0, then 0.80), because in left turns at 1-2.5 m/s the car's yaw rate was
# 0.73-0.93 x the bicycle model's (sb_ego_08, run_1208_194611). With them corner 2 alone was 0.06-0.11 m from
# the raceline at the apex (0.5-0.6 before), but the straight was not: 0.4-0.6 m left of the line for seconds
# (run_1208_200303), and out of corner 2 at 2.5-3 m/s a full swing to the inside wall and back across the
# hallway into the outside one, yaw rate 2.25 rad/s (run_1208_201328; right turns measured there: 0.94-0.97,
# not 0.80). A model without the tyres' limit (understeer_ay) or the cost on steering beyond it
# (steer_sat_penalty, in the `h2h` alias of the race) asks for such steering. The race's own model and
# settings: sb_car_launch.py.


def _car_parameters():
    """PARAMETERS of car_launch.py"""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'car_launch.py')
    spec = importlib.util.spec_from_file_location('car_launch', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return dict(mod.PARAMETERS)


def car_config(a):
    """mppi_node parameters for the launch arguments `a` (name -> string)"""
    yes = lambda k: str(a[k]).lower() == 'true'
    if not (a['track'] or a['raceline']):
        raise RuntimeError("h2h_car_launch.py: give track:=<line set> (see mppi/waypoints/*_raceline_apex.json)")
    if a['role'] not in ('ego', 'defender', 'attack'):
        raise RuntimeError(f"h2h_car_launch.py: role:={a['role']}? (ego, defender or attack)")
    defender, attack = a['role'] == 'defender', a['role'] == 'attack'
    lines = a['lines'] or (a['track'] + '_raceline_apex.json' if a['track'] else '')
    p = _car_parameters()
    p.update(H2H_CAR)
    p.update(FUSED_POSE if yes('fused_pose') else PF_POSE)
    v_max, a_lat = float(a['v_max']), float(a['a_lat'])
    if defender:
        a_lat /= float(a['defender_slow']) ** 2
    p.update({
        'waypoint_file': a['raceline'] or a['track'] + '_raceline.csv',
        'waypoint_direction': 'keep',
        'v_max': v_max, 'a_lat': a_lat, 'a_lon': float(a['a_lon']),
        'a_lat_zones': a['a_lat_zones'],
        # a detour around something on the path may ask the tyres for what the raceline asks, no more: no
        # curve of it sharper than a_lat / v^2, and the reference speed held to what its curves allow
        # (mppi_node.py bend_ay). Without it the plan around a car parked on the straight is a swerve of
        # R 0.76 m at any speed and nothing brakes: simulator with the car's understeer and a 4.7 m/s^2
        # grip limit, 5.5-5.8 m/s: rear-end hits in 3 of 4 runs; with 2.5: 12 passes, none touched.
        # NOT driven on the car yet. 0 = off
        'bend_ay': a_lat,
        'bend_gentle': yes('bend_gentle'),
        'slow_on_path': yes('slow_on_path'),
        'h2h_dive_out': float(a['dive_out']),
        'h2h_standing_speed': float(a['standing_speed']),
        'h2h_standing_wall': float(a['standing_wall']),
        'v_min': min(float(p['v_min']), 0.6 * v_max),
        'max_speed': v_max + 0.5,      # MPPI's cap: above the reference, or the reference is clipped to it
        'deadman_button': int(a['deadman_button']),
        'drive_topic': '/mppi/drive_dry' if yes('dry_run') else '/drive',
        'h2h': yes('h2h') and not (defender or attack),
        'h2h_pass': yes('h2h_pass'),
        'h2h_box': yes('opp_box'),
        'h2h_lines': lines if yes('switchback') and not (defender or attack) else '',
        'h2h_sb_corners': a['sb_corners'],
        # corners named in sb_corners are armed whatever gain the line set predicts for them. Left to the node's
        # h2h_sb_min_gain (1.0 m), levine_2nd_v4b corner2 (0.88 m for equal cars) is silently "not armed" and
        # the car only follows. (The line model's gain is a poor guide anyway: README, switchback test tracks.)
        'h2h_sb_min_gain': -9.0 if a['sb_corners'] else 1.0,
        'h2h_log': '',
    })
    if yes('hallway'):
        p.update(HALLWAY)
    if defender or attack:
        p.update({'line_set': lines, 'line_key': 'defend' if defender else 'attack', 'line_corners': a['sb_corners']})
    elif yes('log') and p['h2h']:
        log_dir = os.path.expanduser('~/h2h_logs')
        os.makedirs(log_dir, exist_ok=True)
        p['h2h_log'] = os.path.join(log_dir, time.strftime('h2h_%Y%m%d_%H%M%S.csv'))
    if yes('log'):
        log_dir = os.path.expanduser('~/h2h_logs')
        os.makedirs(log_dir, exist_ok=True)
        p['bend_log'] = os.path.join(log_dir, time.strftime('bend_%Y%m%d_%H%M%S.csv'))
    if yes('understeer'):
        p.update(UNDERSTEER)
    if yes('latency_split'):
        p.update(LATENCY_SPLIT)
        if not yes('fused_pose'):
            p['latency_comp'] += 0.125
    overrides = json.loads(a['params'] or '{}')
    if 'grid_ahead' in overrides and 'map_grid_ahead' not in overrides:
        overrides['map_grid_ahead'] = overrides['grid_ahead']
    p.update(overrides)
    return p


def car_nodes(a, remappings=None, extra=None, fusion_extra=None):
    """the nodes that run on the car. The simulator's launch file (car_stack:=true) starts the
    same ones with the car's topics remapped to the simulated ones and `extra` parameters."""
    p = car_config(a)
    p.update(extra or {})
    nodes = []
    if str(a['fused_pose']).lower() == 'true':
        nodes.append(Node(package='mppi', executable='pose_fusion_node.py', output='screen',
                          parameters=[{**FUSION_NODE, **json.loads(str(a.get('fusion_params', '') or '{}')),
                                       **(fusion_extra or {})}], remappings=remappings or []))
    nodes.append(Node(package='mppi', executable='mppi_node.py', output='screen',
                      parameters=[p], remappings=remappings or []))
    return nodes


def _setup(context):
    return car_nodes({name: LaunchConfiguration(name).perform(context) for name, _, _ in ARGUMENTS})


def generate_launch_description():
    return LaunchDescription([DeclareLaunchArgument(name, default_value=default, description=text)
                              for name, default, text in ARGUMENTS] + [OpaqueFunction(function=_setup)])
